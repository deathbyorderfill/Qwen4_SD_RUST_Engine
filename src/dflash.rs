//! Native CUDA-graphed DFlash2 speculative drafter for Qwen4-35B-A3B (`Qwen4-35B-A3B-Dflash2`).
//! 5 layers (D=2048, I=6144, 16Q/2KV x 128, sliding_window=2048), grouped 2-tap conv (G=16),
//! CandidateSelector (rank=256, top_k=16). Borrows target embed_tokens & lm_head.
use crate::args;
use crate::cuda::{self, DBuf, Func, Graph, Module, Pinned, Stream};
use crate::safetensors::View;
use crate::tc::Tc;
use crate::weights::Weights;
use std::collections::HashMap;
use std::path::PathBuf;
use std::time::Instant;

type R<T> = Result<T, Box<dyn std::error::Error>>;

pub const DF_D: usize = 2048;
pub const DF_I: usize = 6144;
pub const DF_NL: usize = 5;
pub const DF_NTAP: usize = 5;
pub const DF_MASK_ID: i32 = 248077;
pub const DF_TOPK: usize = 16;
pub const DF_TOPK_CH: usize = 32;
pub const DF_RANK: usize = 256;
pub const TREE_MAX: usize = 16;
const DF_RING: usize = 8;

#[derive(Clone, Debug)]
pub struct DraftTree {
    pub n: usize,
    pub toks: [u32; TREE_MAX],
    pub par: [i32; TREE_MAX],
    pub dep: [i32; TREE_MAX],
    pub msk: [u32; TREE_MAX],
    pub q: [f32; TREE_MAX],
}
pub fn default_dflash_dir() -> String {
    let home = std::env::var("HOME").unwrap_or_else(|_| ".".into());
    format!("{home}/models/Qwen4-35B-A3B-Dflash2")
}

fn env_bool(name: &str, default: bool) -> bool {
    match std::env::var(name).as_deref() {
        Ok("1") | Ok("true") => true,
        Ok("0") | Ok("false") => false,
        _ => default,
    }
}

struct DfLin { fmt: usize, n: usize, k: usize, w: u64, sc: u64, ws2: f32, _own: Vec<DBuf> }
impl DfLin {
    fn bf16(w: &Weights, name: &str) -> R<DfLin> {
        let t = w.get(&format!("{name}.weight")).ok_or(format!("dflash missing {name}.weight"))?;
        Ok(DfLin { fmt: crate::tc::BF16, n: t.info.shape[0], k: t.info.shape[1], w: t.ptr, sc: 0, ws2: 1.0, _own: vec![] })
    }
    fn maybe_quant(self, fp4: bool, mx8: bool, s: &Stream) -> R<DfLin> {
        if fp4 && self.k % 16 == 0 {
            let (c, sc, g) = crate::tc::requant4(self.w, 0, self.n, self.k, 1, s)?;
            let (wp, sp) = (c.ptr, sc.ptr);
            return Ok(DfLin { fmt: crate::tc::FP4, n: self.n, k: self.k, w: wp, sc: sp, ws2: g[0], _own: vec![c, sc] });
        }
        if mx8 && self.k % 32 == 0 {
            let (c, sc) = crate::tc::requant8(self.w, self.n, self.k, s)?;
            let (wp, sp) = (c.ptr, sc.ptr);
            return Ok(DfLin { fmt: crate::tc::MX8, n: self.n, k: self.k, w: wp, sc: sp, ws2: 1.0, _own: vec![c, sc] });
        }
        Ok(self)
    }
}

struct DfLayer {
    in_norm: u64,
    post_norm: u64,
    ac_base: u64,
    ac_proj: DfLin,
    mc_base: u64,
    mc_proj: DfLin,
    q: DfLin,
    k: DfLin,
    v: DfLin,
    o: DfLin,
    qn: u64,
    kn: u64,
    gate: DfLin,
    up: DfLin,
    down: DfLin,
}

struct DfK {
    tap_copy: Func,
    gather_cat: Func,
    rmsnorm_f32: Func,
    rmsnorm_bf16: Func,
    add_rmsnorm: Func,
    kv_write: Func,
    embed_block: Func,
    grouped_conv: Func,
    attn_prep: Func,
    attn: Func,
    attn_sk: Func,
    attn_sk_red: Func,
    attn_blk6: Func,
    attn_blk6_sk: Func,
    attn_tc: Func,
    attn_tc_sk: Func,
    swiglu: Func,
    gather_pred: Func,
    topk16_p1: Func,
    topk16_p1_bf16: Func,
    topk16_p2: Func,
    selector_walk: Func,
    selector_tree: Func,
    refine_prep: Func,
    embed_tokens: Func,
    refine_merge: Func,
}

pub struct DFlash2 {
    _w: Weights,
    _m: Module,
    k: DfK,
    pub tap_layers: [usize; DF_NTAP],
    pub block_size: usize,
    fc: DfLin,
    hidden_norm: u64,
    layers: Vec<DfLayer>,
    final_norm: u64,
    sel_proj: u64,
    pred_cb: u64,
    succ_cb: u64,
    inv_freq: DBuf,
    /// Optional DFlash2-only NVFP4 copy of target lm_head (100% lossless since target verifies!)
    df_head: Option<DfLin>,
    /// Compact 65,536-vocab active sub-head (3.8x less DRAM traffic for drafter; 100% 0-TV lossless since target verifies!)
    df_sub_head: Option<DfLin>,
    df_sub_ids: Option<DBuf>,
    pub sub_vocab_hi: u32,
    // Per-slot ring-buffer KV caches for the 5 draft layers: [nslot, kv_cap, 2, 128] bf16 (kv_cap <= 4096; bit-exact for DF_WIN=2048!)
    kc: Vec<DBuf>,
    vc: Vec<DBuf>,
    kv_cap: usize,
    mmax: usize,
    // Tap & context buffers
    pub tap_cat: DBuf,   // [mmax, 5*2048] bf16 written by target forward
    cat_gath: DBuf,      // [mmax, 5*2048] bf16 gathered committed rows
    ctx_f32: DBuf,       // [mmax, 2048] f32
    ctx_h: DBuf,         // [mmax, 2048] bf16
    ctx_k: DBuf,         // [mmax, 256] f32
    ctx_v: DBuf,         // [mmax, 256] f32
    ctx_meta: DBuf,      // [3*mmax] i32: idx, pos, slot
    h_ctx_meta: Pinned,  // ring-buffered pinned host staging for ctx_meta (DF_RING slots)
    ctx_meta_stride: usize,
    ctx_meta_slot: usize,
    use_attn_tc: bool,
    // Draft forward buffers (max_blk = nslot * 8 rows)
    max_blk: usize,
    x: DBuf,             // [max_blk, 2048] bf16
    res: DBuf,           // [max_blk, 2048] bf16
    x2: DBuf,            // [max_blk, 2048] bf16
    coeff: DBuf,         // [max_blk, 512] f32
    dq: DBuf,            // [max_blk, 2048] f32
    dk: DBuf,            // [max_blk, 256] f32
    dv: DBuf,            // [max_blk, 256] f32
    qout: DBuf,          // [max_blk, 2048] bf16
    aout: DBuf,          // [max_blk, 2048] bf16
    proj_f32: DBuf,      // [max_blk, 2048] f32
    mg: DBuf,            // [max_blk, 6144] f32
    mu: DBuf,            // [max_blk, 6144] f32
    mact: DBuf,          // [max_blk, 6144] bf16
    pred_h: DBuf,        // [max_blk, 2048] bf16
    sel_h: DBuf,         // [max_blk, 256] f32
    df_logits: DBuf,     // [max_blk, VOCAB] f32
    tmp_ids: DBuf,       // [max_blk, 32*16] i32
    tmp_vals: DBuf,      // [max_blk, 32*16] f32
    cand_ids: DBuf,      // [max_blk, 16] i32
    cand_vals: DBuf,     // [max_blk, 16] f32
    out_toks: DBuf,      // [max_blk] i32
    out_q: DBuf,         // [max_blk, 16] f32
    // DDTree output buffers (max TREE_MAX = 16 nodes per request)
    t_tok: DBuf, t_par: DBuf, t_dep: DBuf, t_msk: DBuf, t_q: DBuf,
    h_t_out: Pinned,     // [nslot * TREE_MAX * 20] bytes (tok, par, dep, msk, q packed)
    // 2-Pass Confidence-Guided Diffusion Refinement scratch buffers
    ref_toks: DBuf, ref_k: DBuf, p1_ids: DBuf, p1_vals: DBuf, p1_sel: DBuf,
    refine_en: bool, refine_tau: f32, refine_max: usize,
    tree_graphs: HashMap<(usize, usize, usize, bool), Graph>,
    // Single packed input buffer for draft_blocks (1 async H2D instead of 6 sync H2D + ctx_sync!)
    // Layout (aligned to 64B): anchors [nslot] | temps [nslot] | greedy [nslot] | rpos [max_blk] | rslot [max_blk] | unif [max_blk]
    d_in: DBuf,
    h_in: Pinned,
    in_stride: usize,
    in_slot: usize,
    off_temps: usize,
    off_greedy: usize,
    off_rpos: usize,
    off_rslot: usize,
    off_unif: usize,
    off_topp: usize,
    q_tscale: f32,
    q_topp: f32,
    h_out_toks: Pinned,
    h_cand_ids: Pinned,
    h_out_q: Pinned,
    graphs: HashMap<(usize, usize, bool), Graph>,
    use_graph: bool,
}

fn l1(f: &Func, g: u32, b: u32, s: &Stream, a: &mut [*mut std::ffi::c_void]) -> R<()> {
    unsafe { f.launch((g, 1, 1), (b, 1, 1), 0, s.s, a)?; }
    Ok(())
}
fn l2(f: &Func, g: (u32, u32), b: u32, s: &Stream, a: &mut [*mut std::ffi::c_void]) -> R<()> {
    unsafe { f.launch((g.0, g.1, 1), (b, 1, 1), 0, s.s, a)?; }
    Ok(())
}

impl DFlash2 {
    pub fn load(dir: &str, nslot: usize, maxpos: usize, mmax: usize, block_size: usize, lm_head_bf16: u64, s: &Stream) -> R<DFlash2> {
        let t0 = Instant::now();
        let v = View::open(&PathBuf::from(dir))?;
        let w = Weights::load(&v, &|_| true, false, false)?;
        let m = Module::load(cuda::cubin("dflash"))?;
        let k = DfK {
            tap_copy: m.func("df_tap_copy")?,
            gather_cat: m.func("df_gather_cat")?,
            rmsnorm_f32: m.func("df_rmsnorm_f32")?,
            rmsnorm_bf16: m.func("df_rmsnorm_bf16")?,
            add_rmsnorm: m.func("df_add_rmsnorm")?,
            kv_write: m.func("df_kv_write")?,
            embed_block: m.func("df_embed_block")?,
            grouped_conv: m.func("df_grouped_conv")?,
            attn_prep: m.func("df_attn_prep")?,
            attn: m.func("df_attn")?,
            attn_sk: m.func("df_attn_sk")?,
            attn_sk_red: m.func("df_attn_sk_red")?,
            attn_blk6: m.func("df_attn_blk6")?,
            attn_blk6_sk: m.func("df_attn_blk6_sk")?,
            attn_tc: m.func("df_attn_tc")?,
            attn_tc_sk: m.func("df_attn_tc_sk")?,
            swiglu: m.func("df_swiglu")?,
            gather_pred: m.func("df_gather_pred")?,
            topk16_p1: m.func("df_topk16_p1")?,
            topk16_p1_bf16: m.func("df_topk16_p1_bf16")?,
            topk16_p2: m.func("df_topk16_p2")?,
            selector_walk: m.func("df_selector_walk")?,
            selector_tree: m.func("df_selector_tree")?,
            refine_prep: m.func("df_refine_prep")?,
            embed_tokens: m.func("df_embed_tokens")?,
            refine_merge: m.func("df_refine_merge")?,
        };
        let p = |n: &str| w.ptr(n);
        let fp4 = env_bool("FERRITE_DF_FP4", true);
        let mx8 = !fp4 && env_bool("FERRITE_DF_MX8", env_bool("FERRITE_DENSE_MX8", false));
        let head_fp4 = env_bool("FERRITE_DF_HEAD_FP4", true) && lm_head_bf16 != 0;
        let fc = DfLin::bf16(&w, "fc")?.maybe_quant(fp4, mx8, s)?;
        let mut layers = Vec::with_capacity(DF_NL);
        for li in 0..DF_NL {
            let pre = format!("layers.{li}");
            layers.push(DfLayer {
                in_norm: p(&format!("{pre}.input_layernorm.weight")),
                post_norm: p(&format!("{pre}.post_attention_layernorm.weight")),
                ac_base: p(&format!("{pre}.attention_conv.base_kernel")),
                ac_proj: DfLin::bf16(&w, &format!("{pre}.attention_conv.kernel_projection"))?.maybe_quant(false, fp4 || mx8, s)?,
                mc_base: p(&format!("{pre}.mlp_conv.base_kernel")),
                mc_proj: DfLin::bf16(&w, &format!("{pre}.mlp_conv.kernel_projection"))?.maybe_quant(false, fp4 || mx8, s)?,
                q: DfLin::bf16(&w, &format!("{pre}.self_attn.q_proj"))?.maybe_quant(fp4, mx8, s)?,
                k: DfLin::bf16(&w, &format!("{pre}.self_attn.k_proj"))?.maybe_quant(fp4, mx8, s)?,
                v: DfLin::bf16(&w, &format!("{pre}.self_attn.v_proj"))?.maybe_quant(fp4, mx8, s)?,
                o: DfLin::bf16(&w, &format!("{pre}.self_attn.o_proj"))?.maybe_quant(fp4, mx8, s)?,
                qn: p(&format!("{pre}.self_attn.q_norm.weight")),
                kn: p(&format!("{pre}.self_attn.k_norm.weight")),
                gate: DfLin::bf16(&w, &format!("{pre}.mlp.gate_proj"))?.maybe_quant(fp4, mx8, s)?,
                up: DfLin::bf16(&w, &format!("{pre}.mlp.up_proj"))?.maybe_quant(fp4, mx8, s)?,
                down: DfLin::bf16(&w, &format!("{pre}.mlp.down_proj"))?.maybe_quant(fp4, mx8, s)?,
            });
        }
        let df_head = if head_fp4 {
            let (c, sc, g) = crate::tc::requant4(lm_head_bf16, 0, crate::model::VOCAB, DF_D, 1, s)?;
            let (wp, sp) = (c.ptr, sc.ptr);
            Some(DfLin { fmt: crate::tc::FP4, n: crate::model::VOCAB, k: DF_D, w: wp, sc: sp, ws2: g[0], _own: vec![c, sc] })
        } else { None };
        let sub_n: usize = std::env::var("FERRITE_DF_SUBVOCAB").ok().and_then(|v| v.parse().ok()).unwrap_or(98304);
        let sub_vocab_hi = if sub_n >= 1024 && sub_n < crate::model::VOCAB { (sub_n - 64) as u32 } else { 0u32 };
        let (df_sub_head, df_sub_ids) = if sub_vocab_hi > 0 {
            if let Some(ref h) = df_head {
                let mut idx: Vec<i32> = (0..sub_vocab_hi as i32).collect();
                for sp_id in 248044i32..(248044 + 64) { idx.push(sp_id); }
                let sw = crate::tc::gather_bytes(h.w, &idx, DF_D / 2, s)?;
                let ssc = crate::tc::gather_bytes(h.sc, &idx, DF_D / 16, s)?;
                let (wp, sp) = (sw.ptr, ssc.ptr);
                let di = DBuf::from_slice(&idx)?;
                (Some(DfLin { fmt: h.fmt, n: idx.len(), k: DF_D, w: wp, sc: sp, ws2: h.ws2, _own: vec![sw, ssc] }), Some(di))
            } else { (None, None) }
        } else { (None, None) };
        let inv_freq = DBuf::from_slice(&(0..64).map(|i| (1e7f64).powf(-(i as f64) / 64.0) as f32).collect::<Vec<f32>>())?;
        let kv_cap = maxpos.min(std::env::var("FERRITE_DF_KVCAP").ok().and_then(|v| v.parse().ok()).unwrap_or(4096usize).max(2048 + 64));
        let z = |n: usize| -> R<DBuf> { let b = DBuf::new(n)?; b.zero()?; Ok(b) };
        let mut kc = Vec::with_capacity(DF_NL);
        let mut vc = Vec::with_capacity(DF_NL);
        for _ in 0..DF_NL {
            kc.push(z(nslot * kv_cap * 256 * 2)?);
            vc.push(z(nslot * kv_cap * 256 * 2)?);
        }
        let max_blk = nslot * block_size.max(TREE_MAX);
        let shift: usize = std::env::var("FERRITE_DF_TAP_SHIFT").ok().and_then(|v| v.parse().ok()).unwrap_or(1);
        let tap_layers = [19 + shift, 23 + shift, 27 + shift, 31 + shift, 35 + shift];
        let use_graph = env_bool("FERRITE_GRAPH", true) && std::env::var("FERRITE_PROF").is_err();
        let align64 = |n: usize| (n + 63) & !63;
        let off_temps = align64(nslot * 4);
        let off_greedy = off_temps + align64(nslot * 4);
        let off_rpos = off_greedy + align64(nslot * 4);
        let off_rslot = off_rpos + align64(max_blk * 4);
        let off_unif = off_rslot + align64(max_blk * 4);
        let off_topp = off_unif + align64(max_blk * 4);
        let in_bytes = align64(off_topp + align64(nslot * 4));
        let ctx_meta_stride = align64(3 * mmax * 4 + 64);
        let use_attn_tc = env_bool("FERRITE_DF_ATTN_TC", true);
        eprintln!(
            "ferrite: DFlash2 loaded in {:.2} s (block_size={block_size}, fp4={fp4}, mx8={mx8}, head_fp4={head_fp4}, attn_tc={use_attn_tc}, tap={:?}, kv_cap={kv_cap}, kv={:.0} MiB)",
            t0.elapsed().as_secs_f64(),
            tap_layers,
            (DF_NL * 2 * nslot * kv_cap * 512) as f64 / 1048576.0
        );
        let hidden_norm = p("hidden_norm.weight");
        let final_norm = p("norm.weight");
        let sel_proj = p("candidate_selector.hidden_projection.weight");
        let pred_cb = p("candidate_selector.predecessor_codebook");
        let succ_cb = p("candidate_selector.successor_codebook");
        Ok(DFlash2 {
            _w: w, _m: m, k, tap_layers, block_size, fc,
            hidden_norm,
            layers,
            final_norm,
            sel_proj,
            pred_cb,
            succ_cb,
            inv_freq, df_head, df_sub_head, df_sub_ids, sub_vocab_hi, kc, vc, kv_cap, mmax,
            tap_cat: z(mmax * DF_NTAP * DF_D * 2)?,
            cat_gath: z(mmax * DF_NTAP * DF_D * 2)?,
            ctx_f32: z(mmax * DF_D * 4)?,
            ctx_h: z(mmax * DF_D * 2)?,
            ctx_k: z(mmax * 256 * 4)?,
            ctx_v: z(mmax * 256 * 4)?,
            ctx_meta: z(ctx_meta_stride)?,
            h_ctx_meta: Pinned::new(DF_RING * ctx_meta_stride)?,
            ctx_meta_stride,
            ctx_meta_slot: 0,
            use_attn_tc,
            max_blk,
            x: z(max_blk * DF_D * 2)?,
            res: z(max_blk * DF_D * 2)?,
            x2: z(max_blk * DF_D * 2)?,
            coeff: z(max_blk * 512 * 4)?,
            dq: z(max_blk * DF_D * 4)?,
            dk: z(max_blk * 256 * 4)?,
            dv: z(max_blk * 256 * 4)?,
            qout: z(max_blk * DF_D * 2)?,
            aout: z(max_blk * DF_D * 2)?,
            proj_f32: z(max_blk * DF_D * 4)?,
            mg: z(max_blk * DF_I * 4)?,
            mu: z(max_blk * DF_I * 4)?,
            mact: z(max_blk * DF_I * 2)?,
            pred_h: z(max_blk * DF_D * 2)?,
            sel_h: z(max_blk * DF_RANK * 4)?,
            df_logits: z(max_blk * crate::model::VOCAB * 4)?,
            tmp_ids: z(max_blk * DF_TOPK_CH * DF_TOPK * 4)?,
            tmp_vals: z(max_blk * DF_TOPK_CH * DF_TOPK * 4)?,
            cand_ids: z(max_blk * DF_TOPK * 4)?,
            cand_vals: z(max_blk * DF_TOPK * 4)?,
            out_toks: z(max_blk * 4)?,
            out_q: z(max_blk * DF_TOPK * 4)?,
            t_tok: z(nslot * TREE_MAX * 4)?,
            t_par: z(nslot * TREE_MAX * 4)?,
            t_dep: z(nslot * TREE_MAX * 4)?,
            t_msk: z(nslot * TREE_MAX * 4)?,
            t_q: z(nslot * TREE_MAX * 4)?,
            h_t_out: Pinned::new(nslot * TREE_MAX * 20 + 64)?,
            ref_toks: z(max_blk * 4)?,
            ref_k: z(nslot * 4)?,
            p1_ids: z(max_blk * DF_TOPK * 4)?,
            p1_vals: z(max_blk * DF_TOPK * 4)?,
            p1_sel: z(max_blk * DF_RANK * 4)?,
            refine_en: env_bool("FERRITE_DF_REFINE", false),
            refine_tau: std::env::var("FERRITE_DF_REFINE_TAU").ok().and_then(|x| x.parse().ok()).unwrap_or(0.65),
            refine_max: std::env::var("FERRITE_DF_REFINE_MAX").ok().and_then(|x| x.parse().ok()).unwrap_or(5),
            tree_graphs: HashMap::new(),
            d_in: z(in_bytes)?,
            h_in: Pinned::new(DF_RING * in_bytes)?,
            in_stride: in_bytes,
            in_slot: 0,
            off_temps, off_greedy, off_rpos, off_rslot, off_unif, off_topp,
            q_tscale: std::env::var("FERRITE_DF_QT").ok().and_then(|x| x.parse().ok()).unwrap_or(1.0),
            q_topp: std::env::var("FERRITE_DF_QP").ok().and_then(|x| x.parse().ok()).unwrap_or(1.0),
            h_out_toks: Pinned::new(max_blk * 4)?,
            h_cand_ids: Pinned::new(max_blk * DF_TOPK * 4)?,
            h_out_q: Pinned::new(max_blk * DF_TOPK * 4)?,
            graphs: HashMap::new(),
            use_graph,
        })
    }

    /// Called inside Model::forward_v right after hc_read_b(&l.ahc) when li is a tapped layer.
    pub fn record_tap(&self, li: usize, mixed_ptr: u64, m: usize, s: &Stream) -> R<()> {
        if let Some(ti) = self.tap_layers.iter().position(|&x| x == li) {
            let (cat, t_) = (self.tap_cat.ptr, ti as i32);
            l2(&self.k.tap_copy, ((DF_D / 256) as u32, m as u32), 256, s, &mut args![mixed_ptr, cat, t_])?;
        }
        Ok(())
    }

    /// Materialize committed target rows (row_idx, pos, slot) into the 5 draft layers' KV caches (100% async on `s`).
    pub fn absorb_ctx(&mut self, items: &[(i32, i32, i32)], tc: &Tc, skp: u64, s: &Stream) -> R<()> {
        let n = items.len();
        if n == 0 { return Ok(()); }
        if n > self.mmax { return Err(format!("dflash absorb_ctx: {n} > mmax {}", self.mmax).into()); }
        unsafe {
            let slot_ptr = self.h_ctx_meta.ptr.add(self.ctx_meta_slot * self.ctx_meta_stride);
            self.ctx_meta_slot = (self.ctx_meta_slot + 1) % DF_RING;
            let dst = std::slice::from_raw_parts_mut(slot_ptr as *mut i32, 3 * n);
            for (i, &(idx, pos, slot)) in items.iter().enumerate() {
                dst[i] = idx;
                dst[n + i] = pos;
                dst[2 * n + i] = slot;
            }
            cuda::htod_async(self.ctx_meta.ptr, slot_ptr, 3 * n * 4, s)?;
        }
        let mp = self.ctx_meta.ptr;
        let (p_idx, p_pos, p_slot) = (mp, mp + (n * 4) as u64, mp + (2 * n * 4) as u64);
        let (src, dst) = (self.tap_cat.ptr, self.cat_gath.ptr);
        l2(&self.k.gather_cat, (((DF_NTAP * DF_D) / 256) as u32, n as u32), 256, s, &mut args![src, p_idx, dst])?;
        // fc: [n, 10240] -> [n, 2048] f32 -> rmsnorm(hidden_norm) -> [n, 2048] bf16
        tc.dense(self.fc.fmt, self.fc.w, self.fc.sc, self.fc.ws2, self.cat_gath.ptr, DF_NTAP * DF_D, self.ctx_f32.ptr, DF_D, DF_D, DF_NTAP * DF_D, n, 4 * self.mmax, skp, s)?;
        let (cf, hn, ch) = (self.ctx_f32.ptr, self.hidden_norm, self.ctx_h.ptr);
        l1(&self.k.rmsnorm_f32, n as u32, 256, s, &mut args![cf, hn, ch])?;
        let kv_cap_ = self.kv_cap as i32;
        let ifr = self.inv_freq.ptr;
        for li in 0..DF_NL {
            let l = &self.layers[li];
            tc.multi(
                l.k.fmt,
                &[(l.k.w, l.k.sc, l.k.ws2, 256, self.ctx_k.ptr, 256), (l.v.w, l.v.sc, l.v.ws2, 256, self.ctx_v.ptr, 256)],
                self.ctx_h.ptr, DF_D, DF_D, n, 4 * self.mmax, skp, s,
            )?;
            let (dk, dv, kn, kc, vc) = (self.ctx_k.ptr, self.ctx_v.ptr, l.kn, self.kc[li].ptr, self.vc[li].ptr);
            l2(&self.k.kv_write, (2, n as u32), 128, s, &mut args![dk, dv, kn, ifr, p_pos, p_slot, kv_cap_, kc, vc])?;
        }
        Ok(())
    }

    /// Run DFlash2 draft forward for `reqs` = `[(slot, pos0, anchor_tok, temp, greedy)]`.
    /// Returns per request: `(draft_tokens [B-1], cand_ids [B-1][16], q_probs [B-1][16])`.
    #[allow(clippy::too_many_arguments)]
    /// The drafter's NVFP4 requant of lm_head: (fmt, codes, scales, global scale).
    pub fn head_fp4(&self) -> Option<(usize, u64, u64, f32)> { self.df_head.as_ref().map(|h| (h.fmt, h.w, h.sc, h.ws2)) }

    pub fn draft_blocks(
        &mut self,
        reqs: &[(usize, usize, u32, f32, bool, f32)],
        uniforms: &[f32],
        bsz_req: usize,
        use_sub: bool,
        embed_ptr: u64,
        lm_head: (usize, u64, u64, f32),
        tc: &Tc,
        skp: u64,
        s: &Stream,
    ) -> R<Vec<(Vec<u32>, Vec<[u32; DF_TOPK]>, Vec<[f32; DF_TOPK]>)>> {
        let bs = reqs.len();
        if bs == 0 { return Ok(vec![]); }
        let bsz = bsz_req.clamp(2, TREE_MAX.max(self.block_size));
        let npred = bsz - 1;
        let m = bs * bsz;
        let n_pred_tot = bs * npred;
        if m > self.max_blk { return Err(format!("dflash draft_blocks: {m} > max_blk {}", self.max_blk).into()); }
        let any_temp = reqs.iter().any(|r| !r.4);
        unsafe {
            let base = self.h_in.ptr.add(self.in_slot * self.in_stride);
            self.in_slot = (self.in_slot + 1) % DF_RING;
            let p_anc = std::slice::from_raw_parts_mut(base as *mut i32, bs);
            let p_tmp = std::slice::from_raw_parts_mut(base.add(self.off_temps) as *mut f32, bs);
            let p_grd = std::slice::from_raw_parts_mut(base.add(self.off_greedy) as *mut i32, bs);
            let p_pos = std::slice::from_raw_parts_mut(base.add(self.off_rpos) as *mut i32, m);
            let p_slt = std::slice::from_raw_parts_mut(base.add(self.off_rslot) as *mut i32, m);
            let p_tpp = std::slice::from_raw_parts_mut(base.add(self.off_topp) as *mut f32, bs);
            for (bi, &(slot, pos0, anc, temp, is_g, top_p)) in reqs.iter().enumerate() {
                p_anc[bi] = anc as i32;
                p_tmp[bi] = temp * self.q_tscale;
                p_tpp[bi] = if self.q_topp > 0.0 { self.q_topp } else { top_p };
                p_grd[bi] = is_g as i32;
                for j in 0..bsz {
                    p_pos[bi * bsz + j] = (pos0 + j) as i32;
                    p_slt[bi * bsz + j] = slot as i32;
                }
            }
            if !uniforms.is_empty() {
                let p_u = std::slice::from_raw_parts_mut(base.add(self.off_unif) as *mut f32, n_pred_tot);
                p_u.copy_from_slice(&uniforms[..n_pred_tot]);
            }
            let copy_bytes = if !uniforms.is_empty() { self.off_topp + bs * 4 } else { self.off_rslot + m * 4 };
            cuda::htod_async(self.d_in.ptr, base, copy_bytes, s)?;
        }
        let d_base = self.d_in.ptr;
        let anc_p = d_base;
        let tp_p = d_base + self.off_temps as u64;
        let gr_p = d_base + self.off_greedy as u64;
        let rpos_p = d_base + self.off_rpos as u64;
        let rslot_p = d_base + self.off_rslot as u64;
        let un_p = d_base + self.off_unif as u64;
        let tpp_p = d_base + self.off_topp as u64;
        let df_prof = std::env::var("FERRITE_DF_PROF").is_ok();
        let (mut t_lay, mut t_attn, mut t_head, mut t_tk) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
        if df_prof { s.sync()?; }
        let t_p0 = Instant::now();
        let use_sub = use_sub && self.df_sub_head.is_some() && self.df_sub_ids.is_some();
        let gkey = (bs, bsz, use_sub);
        let (mut capturing, mut replayed) = (false, false);
        if self.use_graph && !df_prof {
            if let Some(g) = self.graphs.get(&gkey) { s.launch_graph(g)?; replayed = true; }
            else if self.graphs.len() < 64 { s.begin_capture()?; capturing = true; }
        }
        if !replayed {
            let mm = m as u32;
            let b_i = bsz as i32;
            let mask_i = DF_MASK_ID;
            let (x_p, res_p, x2_p) = (self.x.ptr, self.res.ptr, self.x2.ptr);
            l2(&self.k.embed_block, ((DF_D / 256) as u32, mm), 256, s, &mut args![embed_ptr, anc_p, mask_i, b_i, x_p])?;
            let (ifr, kv_cap_) = (self.inv_freq.ptr, self.kv_cap as i32);
            let cap_m = 4 * self.mmax;
            for li in 0..DF_NL {
                let l = &self.layers[li];
                if li == 0 {
                    let nw = l.in_norm;
                    l1(&self.k.rmsnorm_bf16, mm, 256, s, &mut args![x_p, nw, x2_p, res_p])?;
                } else {
                    let nw = l.in_norm;
                    l1(&self.k.add_rmsnorm, mm, 256, s, &mut args![x_p, res_p, nw, x2_p])?;
                }
                tc.dense(l.ac_proj.fmt, l.ac_proj.w, l.ac_proj.sc, l.ac_proj.ws2, x2_p, DF_D, self.coeff.ptr, 512, 512, DF_D, m, cap_m, skp, s)?;
                let (cf_p, base_p, s0, f0) = (self.coeff.ptr, l.ac_base, 0i32, 0i32);
                l2(&self.k.grouped_conv, ((DF_D / 256) as u32, mm), 256, s, &mut args![x2_p, cf_p, base_p, b_i, s0, f0, x_p])?;
                tc.multi(
                    l.q.fmt,
                    &[
                        (l.q.w, l.q.sc, l.q.ws2, DF_D, self.dq.ptr, DF_D),
                        (l.k.w, l.k.sc, l.k.ws2, 256, self.dk.ptr, 256),
                        (l.v.w, l.v.sc, l.v.ws2, 256, self.dv.ptr, 256),
                    ],
                    x_p, DF_D, DF_D, m, cap_m, skp, s,
                )?;
                let (dq, dk, dv, qn, kn, qo, kc, vc) = (self.dq.ptr, self.dk.ptr, self.dv.ptr, l.qn, l.kn, self.qout.ptr, self.kc[li].ptr, self.vc[li].ptr);
                l2(&self.k.attn_prep, (18, mm), 128, s, &mut args![dq, dk, dv, qn, kn, ifr, rpos_p, rslot_p, kv_cap_, qo, kc, vc])?;
                let ta0 = if df_prof { s.sync()?; Instant::now() } else { t_p0 };
                let aout = self.aout.ptr;
                if self.use_attn_tc {
                    let nch = ((bsz + 7) / 8) as u32;
                    if bs <= 8 {
                        let tmp_p = self.df_logits.ptr;
                        let ns: i32 = if bs == 1 { (24 / (nch as i32)).max(8) } else if bs <= 4 { 8 } else { 4 };
                        unsafe { self.k.attn_tc_sk.launch((2, (bs as u32) * nch, ns as u32), (128, 1, 1), 0, s.s, &mut args![qo, kc, vc, rpos_p, rslot_p, kv_cap_, b_i, tmp_p])?; }
                        l2(&self.k.attn_sk_red, (16, mm), 128, s, &mut args![tmp_p, ns, aout])?;
                    } else {
                        unsafe { self.k.attn_tc.launch((2, bs as u32, nch), (128, 1, 1), 0, s.s, &mut args![qo, kc, vc, rpos_p, rslot_p, kv_cap_, b_i, aout])?; }
                    }
                } else {
                    let nch = ((bsz + 5) / 6) as u32;
                    if bs <= 4 {
                        let tmp_p = self.df_logits.ptr;
                        let ns: i32 = if bs == 1 { 8 } else { 4 };
                        unsafe { self.k.attn_blk6_sk.launch((2, (bs as u32) * nch, ns as u32), (256, 1, 1), 0, s.s, &mut args![qo, kc, vc, rpos_p, rslot_p, kv_cap_, b_i, tmp_p])?; }
                        l2(&self.k.attn_sk_red, (16, mm), 128, s, &mut args![tmp_p, ns, aout])?;
                    } else {
                        unsafe { self.k.attn_blk6.launch((2, bs as u32, nch), (256, 1, 1), 0, s.s, &mut args![qo, kc, vc, rpos_p, rslot_p, kv_cap_, b_i, aout])?; }
                    }
                }
                if df_prof { s.sync()?; t_attn += ta0.elapsed().as_secs_f64(); }
                tc.dense(l.o.fmt, l.o.w, l.o.sc, l.o.ws2, aout, DF_D, self.proj_f32.ptr, DF_D, DF_D, DF_D, m, cap_m, skp, s)?;
                let (pf_p, s1, f1) = (self.proj_f32.ptr, 1i32, 1i32);
                l2(&self.k.grouped_conv, ((DF_D / 256) as u32, mm), 256, s, &mut args![pf_p, cf_p, base_p, b_i, s1, f1, x_p])?;
                let pnw = l.post_norm;
                l1(&self.k.add_rmsnorm, mm, 256, s, &mut args![x_p, res_p, pnw, x2_p])?;
                tc.dense(l.mc_proj.fmt, l.mc_proj.w, l.mc_proj.sc, l.mc_proj.ws2, x2_p, DF_D, self.coeff.ptr, 512, 512, DF_D, m, cap_m, skp, s)?;
                let mbase = l.mc_base;
                l2(&self.k.grouped_conv, ((DF_D / 256) as u32, mm), 256, s, &mut args![x2_p, cf_p, mbase, b_i, s0, f0, x_p])?;
                tc.multi(
                    l.gate.fmt,
                    &[(l.gate.w, l.gate.sc, l.gate.ws2, DF_I, self.mg.ptr, DF_I), (l.up.w, l.up.sc, l.up.ws2, DF_I, self.mu.ptr, DF_I)],
                    x_p, DF_D, DF_D, m, cap_m, skp, s,
                )?;
                let (mg_p, mu_p, mact_p) = (self.mg.ptr, self.mu.ptr, self.mact.ptr);
                l2(&self.k.swiglu, ((DF_I / 256) as u32, mm), 256, s, &mut args![mg_p, mu_p, mact_p])?;
                tc.dense(l.down.fmt, l.down.w, l.down.sc, l.down.ws2, mact_p, DF_I, self.proj_f32.ptr, DF_D, DF_D, DF_I, m, cap_m, skp, s)?;
                l2(&self.k.grouped_conv, ((DF_D / 256) as u32, mm), 256, s, &mut args![pf_p, cf_p, mbase, b_i, s1, f1, x_p])?;
            }
            let fnw = self.final_norm;
            l1(&self.k.add_rmsnorm, mm, 256, s, &mut args![x_p, res_p, fnw, x2_p])?;
            let ph_p = self.pred_h.ptr;
            l2(&self.k.gather_pred, ((DF_D / 256) as u32, n_pred_tot as u32), 256, s, &mut args![x2_p, b_i, ph_p])?;
            if df_prof { s.sync()?; t_lay = t_p0.elapsed().as_secs_f64() - t_attn; }
            let th0 = if df_prof { Instant::now() } else { t_p0 };
            let (lm_fmt, lm_w, lm_sc, lm_ws2, lm_n, sub_p) = if use_sub {
                let h = self.df_sub_head.as_ref().unwrap();
                (h.fmt, h.w, h.sc, h.ws2, h.n, self.df_sub_ids.as_ref().unwrap().ptr)
            } else {
                match &self.df_head {
                    Some(h) => (h.fmt, h.w, h.sc, h.ws2, crate::model::VOCAB, 0u64),
                    None => (lm_head.0, lm_head.1, lm_head.2, lm_head.3, crate::model::VOCAB, 0u64),
                }
            };
            tc.dense(lm_fmt, lm_w, lm_sc, lm_ws2, ph_p, DF_D, self.df_logits.ptr, lm_n | crate::tc::BF16_OUT, lm_n, DF_D, n_pred_tot, cap_m, skp, s)?;
            if df_prof { s.sync()?; t_head = th0.elapsed().as_secs_f64(); }
            let ttk0 = if df_prof { Instant::now() } else { t_p0 };
            let (lg_p, v_i, ti_p, tv_p, cid_p, cval_p) = (self.df_logits.ptr, lm_n as i32, self.tmp_ids.ptr, self.tmp_vals.ptr, self.cand_ids.ptr, self.cand_vals.ptr);
            l2(&self.k.topk16_p1_bf16, (DF_TOPK_CH as u32, n_pred_tot as u32), 256, s, &mut args![lg_p, v_i, ti_p, tv_p])?;
            l1(&self.k.topk16_p2, n_pred_tot as u32, 256, s, &mut args![ti_p, tv_p, cid_p, cval_p, sub_p])?;
            if df_prof { s.sync()?; t_tk = ttk0.elapsed().as_secs_f64(); }
            let tsel0 = if df_prof { Instant::now() } else { t_p0 };
            tc.dense(crate::tc::BF16, self.sel_proj, 0, 1.0, ph_p, DF_D, self.sel_h.ptr, DF_RANK, DF_RANK, DF_D, n_pred_tot, cap_m, skp, s)?;
            let (sh_p, pcb, scb, np_i, ot_p, oq_p) = (
                self.sel_h.ptr, self.pred_cb, self.succ_cb, npred as i32, self.out_toks.ptr, self.out_q.ptr,
            );
            l1(&self.k.selector_walk, bs as u32, 256, s, &mut args![anc_p, cid_p, cval_p, sh_p, pcb, scb, tp_p, gr_p, un_p, tpp_p, np_i, ot_p, oq_p])?;
            if df_prof {
                s.sync()?;
                let t_sel = tsel0.elapsed().as_secs_f64();
                if bs == 1 || bs >= 32 {
                    eprintln!("df-prof bs={bs} B={bsz} sub={use_sub} (V={lm_n}): lay={:.2}ms attn={:.2}ms head={:.2}ms topk={:.2}ms sel={:.2}ms tot={:.2}ms",
                        t_lay*1e3, t_attn*1e3, t_head*1e3, t_tk*1e3, t_sel*1e3, (t_lay+t_attn+t_head+t_tk+t_sel)*1e3);
                }
            }
        }
        if capturing {
            let g = s.end_capture()?;
            s.launch_graph(&g)?;
            self.graphs.insert(gkey, g);
        }
        unsafe {
            cuda::dtoh_async(self.h_out_toks.ptr, self.out_toks.ptr, n_pred_tot * 4, s)?;
            cuda::dtoh_async(self.h_out_q.ptr, self.out_q.ptr, n_pred_tot * DF_TOPK * 4, s)?;
            if any_temp {
                cuda::dtoh_async(self.h_cand_ids.ptr, self.cand_ids.ptr, n_pred_tot * DF_TOPK * 4, s)?;
            }
        }
        s.sync()?;
        let toks = unsafe { std::slice::from_raw_parts(self.h_out_toks.ptr as *const i32, n_pred_tot) };
        let cids = if any_temp { unsafe { std::slice::from_raw_parts(self.h_cand_ids.ptr as *const i32, n_pred_tot * DF_TOPK) } } else { &[] };
        let qs = unsafe { std::slice::from_raw_parts(self.h_out_q.ptr as *const f32, n_pred_tot * DF_TOPK) };
        let mut res = Vec::with_capacity(bs);
        for b in 0..bs {
            let mut dt = Vec::with_capacity(npred);
            let mut dc = Vec::with_capacity(if any_temp { npred } else { 0 });
            let mut dq = Vec::with_capacity(npred);
            for e in 0..npred {
                let row = b * npred + e;
                dt.push(toks[row] as u32);
                let mut qa = [0f32; DF_TOPK];
                for c in 0..DF_TOPK { qa[c] = qs[row * DF_TOPK + c]; }
                dq.push(qa);
                if any_temp {
                    let mut ca = [0u32; DF_TOPK];
                    for c in 0..DF_TOPK { ca[c] = cids[row * DF_TOPK + c] as u32; }
                    dc.push(ca);
                }
            }
            res.push((dt, dc, dq));
        }
        Ok(res)
    }

    /// Run DFlash2 draft forward + DDTree best-first conditional tree construction (`tree_b` <= 16 nodes, node 0 = anchor).
    #[allow(clippy::too_many_arguments)]
    pub fn draft_tree(
        &mut self,
        reqs: &[(usize, usize, u32, f32, bool, f32)],
        bsz_req: usize,
        tree_b: usize,
        use_sub: bool,
        embed_ptr: u64,
        lm_head: (usize, u64, u64, f32),
        tc: &Tc,
        skp: u64,
        s: &Stream,
    ) -> R<Vec<DraftTree>> {
        let bs = reqs.len();
        if bs == 0 { return Ok(vec![]); }
        let bsz = bsz_req.clamp(2, TREE_MAX.max(self.block_size));
        let tb = tree_b.clamp(2, TREE_MAX);
        let npred = bsz - 1;
        let m = bs * bsz;
        let n_pred_tot = bs * npred;
        if m > self.max_blk { return Err(format!("dflash draft_tree: {m} > max_blk {}", self.max_blk).into()); }
        unsafe {
            let base = self.h_in.ptr.add(self.in_slot * self.in_stride);
            self.in_slot = (self.in_slot + 1) % DF_RING;
            let p_anc = std::slice::from_raw_parts_mut(base as *mut i32, bs);
            let p_tmp = std::slice::from_raw_parts_mut(base.add(self.off_temps) as *mut f32, bs);
            let p_grd = std::slice::from_raw_parts_mut(base.add(self.off_greedy) as *mut i32, bs);
            let p_pos = std::slice::from_raw_parts_mut(base.add(self.off_rpos) as *mut i32, m);
            let p_slt = std::slice::from_raw_parts_mut(base.add(self.off_rslot) as *mut i32, m);
            for (bi, &(slot, pos0, anc, temp, is_g, _)) in reqs.iter().enumerate() {
                p_anc[bi] = anc as i32;
                p_tmp[bi] = temp * self.q_tscale;
                p_grd[bi] = is_g as i32;
                for j in 0..bsz {
                    p_pos[bi * bsz + j] = (pos0 + j) as i32;
                    p_slt[bi * bsz + j] = slot as i32;
                }
            }
            cuda::htod_async(self.d_in.ptr, base, self.off_rslot + m * 4, s)?;
        }
        let d_base = self.d_in.ptr;
        let anc_p = d_base;
        let tp_p = d_base + self.off_temps as u64;
        let gr_p = d_base + self.off_greedy as u64;
        let rpos_p = d_base + self.off_rpos as u64;
        let rslot_p = d_base + self.off_rslot as u64;
        let use_sub = use_sub && self.df_sub_head.is_some() && self.df_sub_ids.is_some();
        let gkey = (bs, bsz, tb, use_sub);
        let (mut capturing, mut replayed) = (false, false);
        if self.use_graph {
            if let Some(g) = self.tree_graphs.get(&gkey) { s.launch_graph(g)?; replayed = true; }
            else if self.tree_graphs.len() < 64 { s.begin_capture()?; capturing = true; }
        }
        if !replayed {
            let mm = m as u32;
            let b_i = bsz as i32;
            let mask_i = DF_MASK_ID;
            let (x_p, res_p, x2_p) = (self.x.ptr, self.res.ptr, self.x2.ptr);
            l2(&self.k.embed_block, ((DF_D / 256) as u32, mm), 256, s, &mut args![embed_ptr, anc_p, mask_i, b_i, x_p])?;
            let (ifr, kv_cap_) = (self.inv_freq.ptr, self.kv_cap as i32);
            let cap_m = 4 * self.mmax;
            for li in 0..DF_NL {
                let l = &self.layers[li];
                if li == 0 {
                    let nw = l.in_norm;
                    l1(&self.k.rmsnorm_bf16, mm, 256, s, &mut args![x_p, nw, x2_p, res_p])?;
                } else {
                    let nw = l.in_norm;
                    l1(&self.k.add_rmsnorm, mm, 256, s, &mut args![x_p, res_p, nw, x2_p])?;
                }
                tc.dense(l.ac_proj.fmt, l.ac_proj.w, l.ac_proj.sc, l.ac_proj.ws2, x2_p, DF_D, self.coeff.ptr, 512, 512, DF_D, m, cap_m, skp, s)?;
                let (cf_p, base_p, s0, f0) = (self.coeff.ptr, l.ac_base, 0i32, 0i32);
                l2(&self.k.grouped_conv, ((DF_D / 256) as u32, mm), 256, s, &mut args![x2_p, cf_p, base_p, b_i, s0, f0, x_p])?;
                tc.multi(
                    l.q.fmt,
                    &[
                        (l.q.w, l.q.sc, l.q.ws2, DF_D, self.dq.ptr, DF_D),
                        (l.k.w, l.k.sc, l.k.ws2, 256, self.dk.ptr, 256),
                        (l.v.w, l.v.sc, l.v.ws2, 256, self.dv.ptr, 256),
                    ],
                    x_p, DF_D, DF_D, m, cap_m, skp, s,
                )?;
                let (dq, dk, dv, qn, kn, qo, kc, vc) = (self.dq.ptr, self.dk.ptr, self.dv.ptr, l.qn, l.kn, self.qout.ptr, self.kc[li].ptr, self.vc[li].ptr);
                l2(&self.k.attn_prep, (18, mm), 128, s, &mut args![dq, dk, dv, qn, kn, ifr, rpos_p, rslot_p, kv_cap_, qo, kc, vc])?;
                let aout = self.aout.ptr;
                if self.use_attn_tc {
                    let nch = ((bsz + 7) / 8) as u32;
                    if bs <= 8 {
                        let tmp_p = self.df_logits.ptr;
                        let ns: i32 = if bs == 1 { (24 / (nch as i32)).max(8) } else if bs <= 4 { 8 } else { 4 };
                        unsafe { self.k.attn_tc_sk.launch((2, (bs as u32) * nch, ns as u32), (128, 1, 1), 0, s.s, &mut args![qo, kc, vc, rpos_p, rslot_p, kv_cap_, b_i, tmp_p])?; }
                        l2(&self.k.attn_sk_red, (16, mm), 128, s, &mut args![tmp_p, ns, aout])?;
                    } else {
                        unsafe { self.k.attn_tc.launch((2, bs as u32, nch), (128, 1, 1), 0, s.s, &mut args![qo, kc, vc, rpos_p, rslot_p, kv_cap_, b_i, aout])?; }
                    }
                } else {
                    let nch = ((bsz + 5) / 6) as u32;
                    if bs <= 4 {
                        let tmp_p = self.df_logits.ptr;
                        let ns: i32 = if bs == 1 { 8 } else { 4 };
                        unsafe { self.k.attn_blk6_sk.launch((2, (bs as u32) * nch, ns as u32), (256, 1, 1), 0, s.s, &mut args![qo, kc, vc, rpos_p, rslot_p, kv_cap_, b_i, tmp_p])?; }
                        l2(&self.k.attn_sk_red, (16, mm), 128, s, &mut args![tmp_p, ns, aout])?;
                    } else {
                        unsafe { self.k.attn_blk6.launch((2, bs as u32, nch), (256, 1, 1), 0, s.s, &mut args![qo, kc, vc, rpos_p, rslot_p, kv_cap_, b_i, aout])?; }
                    }
                }
                tc.dense(l.o.fmt, l.o.w, l.o.sc, l.o.ws2, aout, DF_D, self.proj_f32.ptr, DF_D, DF_D, DF_D, m, cap_m, skp, s)?;
                let (pf_p, s1, f1) = (self.proj_f32.ptr, 1i32, 1i32);
                l2(&self.k.grouped_conv, ((DF_D / 256) as u32, mm), 256, s, &mut args![pf_p, cf_p, base_p, b_i, s1, f1, x_p])?;
                let pnw = l.post_norm;
                l1(&self.k.add_rmsnorm, mm, 256, s, &mut args![x_p, res_p, pnw, x2_p])?;
                tc.dense(l.mc_proj.fmt, l.mc_proj.w, l.mc_proj.sc, l.mc_proj.ws2, x2_p, DF_D, self.coeff.ptr, 512, 512, DF_D, m, cap_m, skp, s)?;
                let mbase = l.mc_base;
                l2(&self.k.grouped_conv, ((DF_D / 256) as u32, mm), 256, s, &mut args![x2_p, cf_p, mbase, b_i, s0, f0, x_p])?;
                tc.multi(
                    l.gate.fmt,
                    &[(l.gate.w, l.gate.sc, l.gate.ws2, DF_I, self.mg.ptr, DF_I), (l.up.w, l.up.sc, l.up.ws2, DF_I, self.mu.ptr, DF_I)],
                    x_p, DF_D, DF_D, m, cap_m, skp, s,
                )?;
                let (mg_p, mu_p, mact_p) = (self.mg.ptr, self.mu.ptr, self.mact.ptr);
                l2(&self.k.swiglu, ((DF_I / 256) as u32, mm), 256, s, &mut args![mg_p, mu_p, mact_p])?;
                tc.dense(l.down.fmt, l.down.w, l.down.sc, l.down.ws2, mact_p, DF_I, self.proj_f32.ptr, DF_D, DF_D, DF_I, m, cap_m, skp, s)?;
                l2(&self.k.grouped_conv, ((DF_D / 256) as u32, mm), 256, s, &mut args![pf_p, cf_p, mbase, b_i, s1, f1, x_p])?;
            }
            let fnw = self.final_norm;
            l1(&self.k.add_rmsnorm, mm, 256, s, &mut args![x_p, res_p, fnw, x2_p])?;
            let ph_p = self.pred_h.ptr;
            l2(&self.k.gather_pred, ((DF_D / 256) as u32, n_pred_tot as u32), 256, s, &mut args![x2_p, b_i, ph_p])?;
            let (lm_fmt, lm_w, lm_sc, lm_ws2, lm_n, sub_p) = if use_sub {
                let h = self.df_sub_head.as_ref().unwrap();
                (h.fmt, h.w, h.sc, h.ws2, h.n, self.df_sub_ids.as_ref().unwrap().ptr)
            } else {
                match &self.df_head {
                    Some(h) => (h.fmt, h.w, h.sc, h.ws2, crate::model::VOCAB, 0u64),
                    None => (lm_head.0, lm_head.1, lm_head.2, lm_head.3, crate::model::VOCAB, 0u64),
                }
            };
            tc.dense(lm_fmt, lm_w, lm_sc, lm_ws2, ph_p, DF_D, self.df_logits.ptr, lm_n | crate::tc::BF16_OUT, lm_n, DF_D, n_pred_tot, cap_m, skp, s)?;
            let (lg_p, v_i, ti_p, tv_p, cid_p, cval_p) = (self.df_logits.ptr, lm_n as i32, self.tmp_ids.ptr, self.tmp_vals.ptr, self.cand_ids.ptr, self.cand_vals.ptr);
            l2(&self.k.topk16_p1_bf16, (DF_TOPK_CH as u32, n_pred_tot as u32), 256, s, &mut args![lg_p, v_i, ti_p, tv_p])?;
            l1(&self.k.topk16_p2, n_pred_tot as u32, 256, s, &mut args![ti_p, tv_p, cid_p, cval_p, sub_p])?;
            tc.dense(crate::tc::BF16, self.sel_proj, 0, 1.0, ph_p, DF_D, self.sel_h.ptr, DF_RANK, DF_RANK, DF_D, n_pred_tot, cap_m, skp, s)?;
            let (sh_p, pcb, scb, np_i, tb_i) = (self.sel_h.ptr, self.pred_cb, self.succ_cb, npred as i32, tb as i32);
            if self.refine_en {
                let (rt_p, rk_p, p1i, p1v, p1s) = (self.ref_toks.ptr, self.ref_k.ptr, self.p1_ids.ptr, self.p1_vals.ptr, self.p1_sel.ptr);
                let (tau_f, maxu_i) = (self.refine_tau, self.refine_max as i32);
                l1(&self.k.refine_prep, bs as u32, 128, s, &mut args![anc_p, cid_p, cval_p, sh_p, pcb, scb, tp_p, gr_p, np_i, mask_i, tau_f, maxu_i, rt_p, rk_p, p1i, p1v, p1s])?;
                l2(&self.k.embed_tokens, ((DF_D / 256) as u32, mm), 256, s, &mut args![embed_ptr, rt_p, x_p])?;
                for li in 0..DF_NL {
                    let l = &self.layers[li];
                    if li == 0 {
                        let nw = l.in_norm;
                        l1(&self.k.rmsnorm_bf16, mm, 256, s, &mut args![x_p, nw, x2_p, res_p])?;
                    } else {
                        let nw = l.in_norm;
                        l1(&self.k.add_rmsnorm, mm, 256, s, &mut args![x_p, res_p, nw, x2_p])?;
                    }
                    tc.dense(l.ac_proj.fmt, l.ac_proj.w, l.ac_proj.sc, l.ac_proj.ws2, x2_p, DF_D, self.coeff.ptr, 512, 512, DF_D, m, cap_m, skp, s)?;
                    let (cf_p, base_p, s0, f0) = (self.coeff.ptr, l.ac_base, 0i32, 0i32);
                    l2(&self.k.grouped_conv, ((DF_D / 256) as u32, mm), 256, s, &mut args![x2_p, cf_p, base_p, b_i, s0, f0, x_p])?;
                    tc.multi(
                        l.q.fmt,
                        &[
                            (l.q.w, l.q.sc, l.q.ws2, DF_D, self.dq.ptr, DF_D),
                            (l.k.w, l.k.sc, l.k.ws2, 256, self.dk.ptr, 256),
                            (l.v.w, l.v.sc, l.v.ws2, 256, self.dv.ptr, 256),
                        ],
                        x_p, DF_D, DF_D, m, cap_m, skp, s,
                    )?;
                    let (dq, dk, dv, qn, kn, qo, kc, vc) = (self.dq.ptr, self.dk.ptr, self.dv.ptr, l.qn, l.kn, self.qout.ptr, self.kc[li].ptr, self.vc[li].ptr);
                    l2(&self.k.attn_prep, (18, mm), 128, s, &mut args![dq, dk, dv, qn, kn, ifr, rpos_p, rslot_p, kv_cap_, qo, kc, vc])?;
                    let aout = self.aout.ptr;
                    if m <= 16 {
                        let tmp_p = self.df_logits.ptr;
                        let ns = 4i32;
                        unsafe { self.k.attn_sk.launch((2, mm, ns as u32), (256, 1, 1), 0, s.s, &mut args![qo, kc, vc, rpos_p, rslot_p, kv_cap_, tmp_p])?; }
                        l2(&self.k.attn_sk_red, (16, mm), 128, s, &mut args![tmp_p, ns, aout])?;
                    } else {
                        l2(&self.k.attn, (2, mm), 256, s, &mut args![qo, kc, vc, rpos_p, rslot_p, kv_cap_, aout])?;
                    }
                    tc.dense(l.o.fmt, l.o.w, l.o.sc, l.o.ws2, aout, DF_D, self.proj_f32.ptr, DF_D, DF_D, DF_D, m, cap_m, skp, s)?;
                    let (pf_p, s1, f1) = (self.proj_f32.ptr, 1i32, 1i32);
                    l2(&self.k.grouped_conv, ((DF_D / 256) as u32, mm), 256, s, &mut args![pf_p, cf_p, base_p, b_i, s1, f1, x_p])?;
                    let pnw = l.post_norm;
                    l1(&self.k.add_rmsnorm, mm, 256, s, &mut args![x_p, res_p, pnw, x2_p])?;
                    tc.dense(l.mc_proj.fmt, l.mc_proj.w, l.mc_proj.sc, l.mc_proj.ws2, x2_p, DF_D, self.coeff.ptr, 512, 512, DF_D, m, cap_m, skp, s)?;
                    let mbase = l.mc_base;
                    l2(&self.k.grouped_conv, ((DF_D / 256) as u32, mm), 256, s, &mut args![x2_p, cf_p, mbase, b_i, s0, f0, x_p])?;
                    tc.multi(
                        l.gate.fmt,
                        &[(l.gate.w, l.gate.sc, l.gate.ws2, DF_I, self.mg.ptr, DF_I), (l.up.w, l.up.sc, l.up.ws2, DF_I, self.mu.ptr, DF_I)],
                        x_p, DF_D, DF_D, m, cap_m, skp, s,
                    )?;
                    let (mg_p, mu_p, mact_p) = (self.mg.ptr, self.mu.ptr, self.mact.ptr);
                    l2(&self.k.swiglu, ((DF_I / 256) as u32, mm), 256, s, &mut args![mg_p, mu_p, mact_p])?;
                    tc.dense(l.down.fmt, l.down.w, l.down.sc, l.down.ws2, mact_p, DF_I, self.proj_f32.ptr, DF_D, DF_D, DF_I, m, cap_m, skp, s)?;
                    l2(&self.k.grouped_conv, ((DF_D / 256) as u32, mm), 256, s, &mut args![pf_p, cf_p, mbase, b_i, s1, f1, x_p])?;
                }
                l1(&self.k.add_rmsnorm, mm, 256, s, &mut args![x_p, res_p, fnw, x2_p])?;
                l2(&self.k.gather_pred, ((DF_D / 256) as u32, n_pred_tot as u32), 256, s, &mut args![x2_p, b_i, ph_p])?;
                tc.dense(lm_fmt, lm_w, lm_sc, lm_ws2, ph_p, DF_D, self.df_logits.ptr, lm_n | crate::tc::BF16_OUT, lm_n, DF_D, n_pred_tot, cap_m, skp, s)?;
                l2(&self.k.topk16_p1_bf16, (DF_TOPK_CH as u32, n_pred_tot as u32), 256, s, &mut args![lg_p, v_i, ti_p, tv_p])?;
                l1(&self.k.topk16_p2, n_pred_tot as u32, 256, s, &mut args![ti_p, tv_p, cid_p, cval_p, sub_p])?;
                tc.dense(crate::tc::BF16, self.sel_proj, 0, 1.0, ph_p, DF_D, self.sel_h.ptr, DF_RANK, DF_RANK, DF_D, n_pred_tot, cap_m, skp, s)?;
                l1(&self.k.refine_merge, n_pred_tot as u32, 128, s, &mut args![rk_p, np_i, p1i, p1v, p1s, cid_p, cval_p, sh_p])?;
            }
            let (tt, tp, td, tm, tq) = (self.t_tok.ptr, self.t_par.ptr, self.t_dep.ptr, self.t_msk.ptr, self.t_q.ptr);
            l1(&self.k.selector_tree, bs as u32, 256, s, &mut args![anc_p, cid_p, cval_p, sh_p, pcb, scb, tp_p, gr_p, np_i, tb_i, tt, tp, td, tm, tq])?;
        }
        if capturing {
            let g = s.end_capture()?;
            s.launch_graph(&g)?;
            self.tree_graphs.insert(gkey, g);
        }
        let ntot = bs * tb;
        let chunk = ntot * 4;
        unsafe {
            let hb = self.h_t_out.ptr;
            cuda::dtoh_async(hb, self.t_tok.ptr, chunk, s)?;
            cuda::dtoh_async(hb.add(chunk), self.t_par.ptr, chunk, s)?;
            cuda::dtoh_async(hb.add(2 * chunk), self.t_dep.ptr, chunk, s)?;
            cuda::dtoh_async(hb.add(3 * chunk), self.t_msk.ptr, chunk, s)?;
            cuda::dtoh_async(hb.add(4 * chunk), self.t_q.ptr, chunk, s)?;
        }
        s.sync()?;
        let mut out = Vec::with_capacity(bs);
        unsafe {
            let hb = self.h_t_out.ptr;
            let rt = std::slice::from_raw_parts(hb as *const i32, ntot);
            let rp = std::slice::from_raw_parts(hb.add(chunk) as *const i32, ntot);
            let rd = std::slice::from_raw_parts(hb.add(2 * chunk) as *const i32, ntot);
            let rm = std::slice::from_raw_parts(hb.add(3 * chunk) as *const u32, ntot);
            let rq = std::slice::from_raw_parts(hb.add(4 * chunk) as *const f32, ntot);
            for bi in 0..bs {
                let mut tr = DraftTree { n: tb, toks: [0; TREE_MAX], par: [-1; TREE_MAX], dep: [0; TREE_MAX], msk: [0; TREE_MAX], q: [0.0; TREE_MAX] };
                for u in 0..tb {
                    let i = bi * tb + u;
                    tr.toks[u] = rt[i] as u32; tr.par[u] = rp[i]; tr.dep[u] = rd[i]; tr.msk[u] = rm[i]; tr.q[u] = rq[i];
                }
                out.push(tr);
            }
        }
        Ok(out)
    }
}
