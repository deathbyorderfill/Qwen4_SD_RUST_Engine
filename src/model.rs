//! ferrite-qwen4: Qwen4-35B-A3B-NVFP4 batched + CUDA-graphed forward engine (GDN 30 + QSA 10, PLE layer 1 FP8, MoE 256 top-8 NVFP4, MTP).
use crate::args;
use crate::cuda::{self, DBuf, Device, Func, Module, Pinned, Stream};
use crate::fp::{e4m3_to_f32, f32_to_bf16};
use crate::json::Json;
use crate::safetensors::View;
use crate::weights::Weights;
use std::ffi::c_void;
use std::path::PathBuf;
use std::time::Instant;

type R<T> = Result<T, Box<dyn std::error::Error>>;
pub const D: usize = 2048;
pub const SD: usize = 8192;
/// Lab: extra snapshots kept per slot (FERRITE_XSNAP, default 0 = one resume point per slot as before).
pub fn xsnap() -> usize { std::env::var("FERRITE_XSNAP").ok().and_then(|v| v.parse().ok()).unwrap_or(0) }
const HC_R: usize = 256;
const HC_DN: usize = 260;
pub const NL: usize = 40;
const GDN_NV: usize = 32;
const GDN_VDIM: usize = 4096;
const GDN_BA: usize = 64;
const ATTN_NQ: usize = 16;
const ATTN_QG: usize = 8192;
const ATTN_QOUT: usize = 4096;
const MOE_NE: usize = 256;
const MOE_TOPK: usize = 8;
const MOE_NSLOTS: usize = 9;
const MOE_I: usize = 512;
const MOE_GU_TOT: usize = 8192;
const MOE_ACT_TOT: usize = 4096;
const MOE_SWIGLU_TOT: usize = 4608;
const PLE_HD: usize = 128;
const PLE_SHARD_ROWS: usize = 1250028;
pub const VOCAB: usize = 248320;
const EOS: i64 = 248044;
/// FP4-screened head: candidates re-scored per logit row, and the most logit rows a pass may have to use it.
const H2_K: usize = 256;
const H2_MAXNL: usize = 32; // buffers; the default limit stays 31 (32 with FERRITE_SMALLM32)

// Row-dependence bisect taps (test-rowbisect only): when armed, forward_v runs un-graphed, syncs after every stage and copies
// one row of each intermediate tensor to the host. kind: 0 bf16, 1 f32, 2 i32.
thread_local! { static TAPS: std::cell::RefCell<Option<(usize, Vec<(String, u8, Vec<u8>)>)>> = const { std::cell::RefCell::new(None) }; }
pub fn taps_begin(row: usize) { TAPS.with(|t| *t.borrow_mut() = Some((row, vec![]))); }
pub fn taps_end() -> Vec<(String, u8, Vec<u8>)> { TAPS.with(|t| t.borrow_mut().take().map(|x| x.1).unwrap_or_default()) }
fn taps_row() -> Option<usize> { TAPS.with(|t| t.borrow().as_ref().map(|x| x.0)) }

/// FERRITE_PIPE_RACEFIX (default 1): bit 30 of the row count of gdn_ba_mma_b / router_gate_mma_b = barrier after each K step
fn pipe_fix() -> i32 {
    static P: std::sync::OnceLock<i32> = std::sync::OnceLock::new();
    *P.get_or_init(|| if env_bool("FERRITE_PIPE_RACEFIX", true) { 1 << 30 } else { 0 })
}
fn env_bool(name: &str, default: bool) -> bool {
    match std::env::var(name).as_deref() {
        Ok("1") | Ok("true") => true,
        Ok("0") | Ok("false") => false,
        _ => default,
    }
}
fn env_usize(name: &str, default: usize) -> usize {
    std::env::var(name).ok().and_then(|v| v.parse().ok()).unwrap_or(default)
}

#[repr(C)] #[derive(Clone, Copy)]
struct ExpPtr { gc: u64, gs: u64, uc: u64, us: u64, dc: u64, ds: u64, wg: f32, wu: f32, wd: f32, pad: f32 }

/// Dense linear projection: native BF16 (fmt=0) or optional load-time requantized MXFP8 (fmt=3) / NVFP4 (fmt=1).
struct Lin { fmt: usize, n: usize, k: usize, w: u64, sc: u64, ws2: f32, _own: Vec<DBuf> }
impl Lin {
    fn bf16(w: &Weights, name: &str) -> R<Lin> {
        let t = w.get(&format!("{name}.weight")).ok_or(format!("missing {name}.weight"))?;
        Ok(Lin { fmt: crate::tc::BF16, n: t.info.shape[0], k: t.info.shape[1], w: t.ptr, sc: 0, ws2: 1.0, _own: vec![] })
    }
    fn to_mx8(self, s: &Stream) -> R<Lin> {
        if self.fmt != crate::tc::BF16 || self.k % 32 != 0 { return Ok(self); }
        let (c, sc) = crate::tc::requant8_async(self.w, self.n, self.k, s)?;
        let (wp, sp) = (c.ptr, sc.ptr);
        Ok(Lin { fmt: crate::tc::MX8, n: self.n, k: self.k, w: wp, sc: sp, ws2: 1.0, _own: vec![c, sc] })
    }
    fn to_fp4(self, s: &Stream) -> R<Lin> {
        if self.fmt != crate::tc::BF16 || self.k % 16 != 0 { return Ok(self); }
        let (c, sc, g) = crate::tc::requant4(self.w, 0, self.n, self.k, 1, s)?;
        let (wp, sp) = (c.ptr, sc.ptr);
        Ok(Lin { fmt: crate::tc::FP4, n: self.n, k: self.k, w: wp, sc: sp, ws2: g[0], _own: vec![c, sc] })
    }
    fn to_q2(self, s: &Stream) -> R<Lin> {
        if self.fmt != crate::tc::BF16 || self.k % 512 != 0 { return Ok(self); }
        let (c, sc, g) = crate::tc::requant2(self.w, self.n, self.k, s)?;
        let (wp, sp) = (c.ptr, sc.ptr);
        Ok(Lin { fmt: crate::tc::Q2G32, n: self.n, k: self.k, w: wp, sc: sp, ws2: g, _own: vec![c, sc] })
    }
}

struct Hc {
    norm: u64,
    down: u64,
    inject: u64,
    up: u64,
    /// Optional MXFP8 requantized (down_c, down_s, up_c, up_s)
    mx: Option<(DBuf, DBuf, DBuf, DBuf)>,
    /// Optional permuted BF16 up weight for fused upmix (row 4d+s)
    up_perm_bf: Option<DBuf>,
    /// opt-pre3 FERRITE_HCF: fragment-permuted MXFP8 (down_f, down_sf, up_f, up_sf) for the row-tile HC kernels (kernels/hcf.cu)
    fr: Option<(DBuf, DBuf, DBuf, DBuf)>,
}
enum Mix {
    Gdn { qkv: Lin, z: Lin, b: u64, a: u64, conv: u64, a_log: u64, dt_bias: u64, norm: u64, out: Lin },
    Attn { q: Lin, k: Lin, v: Lin, qn: u64, kn: u64, o: Lin, idx: u64, iqn: u64, ikn: u64 },
}
struct Layer {
    ahc: Hc,
    mhc: Hc,
    mix: Mix,
    gate: u64,
    sgate: u64,
    sg: Lin,
    su: Lin,
    sd: Lin,
    experts: DBuf,
    gu_fmt: usize,
    dn_fmt: usize,
    gu_h16: bool,
    dn_h16: bool,
    gu_h32: bool,
    dn_h32: bool,
    /// pf-exp FERRITE_PFX_NV4 (track B, NOT exact): ExpPtr table of a resident NVFP4 copy of this layer's routed experts
    /// (unrotated basis), used instead of the SF4D64 experts for prefill passes with m >= FERRITE_PFX_NV4_MIN
    experts_nv4: Option<DBuf>,
}
struct Ple {
    key: u64,
    val: u64,
    nk: u64,
    nq: u64,
    nc: u64,
    cw: u64,
    mult: [i64; 3],
    off: [i64; 16],
    size: [i64; 16],
    g: f32,
    shards: Vec<(usize, usize)>,
    gtab: u64,
    _gtab_buf: Option<DBuf>,
}
struct Mtp {
    norm_e: u64,
    norm_h: u64,
    fc_e: Lin,
    fc_h: Lin,
    layer: Layer,
    mixer: Hc,
    /// Optional NVFP4 requantized MTP routed experts (ExpPtr table, buffers)
    ep4: Option<(DBuf, Vec<DBuf>)>,
}

pub struct Model {
    _d: Device,
    pub view: View,
    _w: Weights,
    _lm20_bufs: Vec<DBuf>,
    use_h16: bool,
    s: Stream,
    /// FERRITE_HC_OVL (opt-pre): side stream + events for the strip read chains (HC down/act/up of strip i on s2 while
    /// the write-back of strip i+1 runs on s)
    s2: Stream,
    ovl_ev: Vec<cuda::Event>,
    layers: Vec<Layer>,
    ple: Ple,
    embed: u64,
    fin: Hc,
    lm_head: Lin,
    lm_head_fp4: Option<Lin>,
    lm_head_q2: Option<Lin>,
    head_margin: f32,
    inv_freq: DBuf,
    pub bat: Option<Batch>,
    mtp: Option<Mtp>,
    dflash: Option<crate::dflash::DFlash2>,
    /// Execution order: virtual layer -> weight layer. Identity unless FERRITE_LOOP=a-b repeats a core block
    /// (FERRITE_LOOP_PASSES total passes); each virtual layer has its own recurrent state / KV cache.
    vl: Vec<usize>,
    /// Virtual indices where an extra pass starts / the index after it ends, for the FERRITE_LOOP_ALPHA blend.
    loop_marks: Vec<(usize, usize, f32)>,
    /// set by prompt scoring (engine::score_job): every row's final hidden state is read after the pass, so FERRITE_PF_TAIL must not skip the last layer
    pub keep_final: bool,
    loop_alpha: f32,
    /// Prompt-scoring state (/v1/completions logprobs), set up on first use.
    score: Option<ScoreK>,
}

/// Exact prompt scoring: the checkpoint's own BF16 lm_head (never the screened / requantized decode heads) and a full-vocab
/// log-sum-exp kernel, run over at most `vcap` hidden rows at a time so the f32 logits stay inside the existing buffer.
struct ScoreK { _m: Module, lse: Func, head: Lin, tgt: DBuf, out: DBuf }

/// Score of one hidden row: log P(target) (NaN without a target), the argmax token and its log-probability, and the
/// log-sum-exp of the row.
#[derive(Clone, Copy, Debug)]
pub struct RowScore { pub lp: f32, pub top: u32, pub top_lp: f32, pub lse: f32 }

fn launch(f: &Func, grid: u32, block: u32, smem: u32, s: &Stream, a: &mut [*mut c_void]) -> R<()> {
    unsafe { f.launch((grid, 1, 1), (block, 1, 1), smem, s.s, a)?; }
    Ok(())
}
fn launch2(f: &Func, grid: (u32, u32), block: u32, smem: u32, s: &Stream, a: &mut [*mut c_void]) -> R<()> {
    unsafe { f.launch((grid.0, grid.1, 1), (block, 1, 1), smem, s.s, a)?; }
    Ok(())
}

#[derive(Clone, Copy, Debug)]
pub struct Row { pub slot: usize, pub tok: u32, pub pos: usize, pub logits: bool }

struct Kb {
    bf: Vec<Func>, fp4: Vec<Func>,
    embed: Func, to_bf16: Func, hc_norm: Func, hc_inject: Func, hc_act: Func, hc_act_mx8: Func, hc_mix: Func, hc_mixp: Func, hc_wb: Func, hc_wb_norm: Func, hc_wb_norm_s4: Func, hc_wb_rinv: Func, hc_wb_rinv_v4: Func, ple_nr_x: Func, ple_conv_x: Func, ple_tail_x: Func,
    gdn_conv: Func, gdn_conv_pf: Func, gdn_conv_par: Func, gdn_head: Func, gdn_ba_mma: Func, conv_commit: Func, gdn_commit: Func,
    gpre: Func, gscan: Func, gscan_w32: Func, gscan_k4: Func, gscan_lazy_k4: Func, gpost: Func, gcommit2: Func, ccommit2: Func, gcommit_all: Func, ccommit_all: Func,
    gwy_prep: Func, gwy_recur: Func, gwy_prep_f: Func, gwy_recur_f: Func, gpre_gb_f: Func, gdn_conv_par_f: Func, gwy_combo_f: Func,
    gwy_prep_cf: Func, gwy_combo_cf: Func, gconv_st_cf: Func, gwy_combo_cfp: Func, gwy_combo_cx: Func, gwy_prep_cv: Func, gwy_combo_cv: Func, gwy_prep_cq: Func, gwy_combo_cq: Func,
    attn_prep: Func, attn: Func, attn_tc: Func, attn_tc_l2: Func, attn_tc_direct: Func, attn_tc_direct_x2: Func, attn_tc_direct_abl: Func, attn_tc_fa8: Func, attn_tc_fa8_seg: Func, attn_tc_qsa_union16: Func, attn_tc_qsa_union8: Func, attn_tc_qsa_union8p: Func, attn_tc_qsa_union4: Func, attn_comb: Func,
    qprep: Func, qpool: Func, qsel: Func, qscore_tc: Func, qscore_tc_x: Func, qscore_tc_xu: Func, qscore_tc_xr: Func, qscore_graph: Func, qtopk: Func, qtopk256: Func,
    ple_apply_tree: Func, ple_commit_tree: Func, gdn_conv_tree: Func, gdn_treewy: Func, gdn_commit_tree_all: Func, gdn_conv_commit_tree_all: Func,
    attn_prep_tree: Func, attn_tc_tree: Func, attn_kv_compact_tree: Func, qsa_prep_tree: Func,
    topk: Func, topk_h16: Func, topk_h32: Func, sgate_dot: Func, router_gate_mma: Func, swiglu: Func, swiglu_h16: Func, swiglu_h32: Func, shared_swiglu: Func, ple: Func, ple_commit: Func, pleg: Func,
    gather: Func, argmax: Func, argmax_bf16: Func, skred: Func, tk64_p1: Func, tk64_p2: Func, tk_hist: Func, tk_collect: Func, tk_hist_bf16: Func, tk_collect_bf16: Func, tk_rank: Func, h2_rescore: Func,
    rms: Func, addst: Func, gsd: Func, btab: Func, amaxp: Func, lerp: Func,
    /// opt-pre3 FERRITE_HCF row-tile HC kernels: [down_w2, down_w1], [up_s2, up_s4, up_s8]
    hcf_dn: Vec<Func>, hcf_up: Vec<Func>, hcf_epi: Func, hcf_gpp: Func,
    /// pf-hc FERRITE_HCG kernels (kernels/hcg.cu): stream-grouped HC up, row-fused mixer HC epilogue + fin
    hcg_up: Func, hcg_mixwb: Func,
}
struct LayerSlots {
    conv: Option<DBuf>, st: Option<DBuf>,
    kc: Option<DBuf>, vc: Option<DBuf>, ikc: Option<DBuf>, pooled: Option<DBuf>,
    snap_conv: Option<DBuf>, snap_st: Option<DBuf>,
}
pub struct Bb {
    h: DBuf, normed: DBuf, rinv: DBuf, dn: DBuf, act256: DBuf, inj_a: DBuf, inj_m: DBuf, up: DBuf, mixed: DBuf, mixed_h16: DBuf,
    p_qkv: DBuf, z: DBuf, ba: DBuf, gact: DBuf, gout: DBuf, branch: DBuf, sd_out: DBuf,
    qg: DBuf, kf: DBuf, vf: DBuf, qout: DBuf, gated: DBuf,
    rlog: DBuf, slog: DBuf, gu_out: DBuf, eact: DBuf, dn_out: DBuf, wts: DBuf, ids: DBuf, gu_tab: DBuf, dn_tab: DBuf,
    sgo: DBuf, suo: DBuf, sact: DBuf, emb: DBuf, keys: DBuf, vals: DBuf,
    lmx: DBuf, pub logits: DBuf, amax: DBuf, margin: DBuf, meta: DBuf,
    iqk: DBuf, iq: DBuf, qkeys: DBuf, sel: DBuf, ncomp: DBuf,
    gbuf: DBuf, dbuf: DBuf, kbuf: DBuf, gbuf2: DBuf, dbuf2: DBuf, kbuf2: DBuf, pend_gdn: DBuf, curb: DBuf, gbuf_p: DBuf, kbuf_p: DBuf, nrb: DBuf, cseg: DBuf, skp: DBuf,
    mhs: DBuf, men: DBuf, meo: DBuf, mhn: DBuf, mhsp: DBuf, gidx: DBuf, pmax: DBuf, pids: DBuf,
    apart: DBuf, aml: DBuf, gq: DBuf, gbeta: DBuf, gy: DBuf,
    gdn_ents: DBuf, n_gdn: usize,
    attn_ents: DBuf, n_attn: usize, tree_meta: DBuf,
    tk_tmp_i: DBuf, tk_tmp_v: DBuf, tk_out_i: DBuf, tk_out_v: DBuf, tkp: DBuf, tk_hist: DBuf, tk_cnt: DBuf, tk_cv: DBuf, tk_ci: DBuf,
    h2_w: DBuf, h2_s: DBuf, h2_y: DBuf,
    wy_w: DBuf, wy_u: DBuf, wy_a: DBuf, wy_kdec: DBuf, wy_qs: DBuf, wy_gs: DBuf, wy_meta: DBuf, wy_max_ch: usize, wy_carry: DBuf,
}
pub struct Batch {
    _m: Module,
    _mx: Module,
    k: Kb,
    pub mmax: usize,
    pub vcap: usize,
    pub qsa_b: usize,
    pub nslot: usize,
    pub maxpos: usize,
    ls: Vec<LayerSlots>,
    tails: DBuf,
    hist: Vec<[i64; 2]>,
    pub b: Bb,
    h_meta: Pinned,
    h_pids: Pinned,
    h_cseg: Pinned,
    cseg_ring: usize, cseg_ix: std::cell::Cell<usize>,
    h_pend_gdn: Pinned,
    pend_gdn: Vec<(i32, i32)>,
    gbuf_cur: usize,
    pend_gdn_buf: usize,
    lazy_gdn: bool,
    h_tree_meta: Pinned,
    h_amax: Pinned,
    h_margin: Pinned,
    last_nl: std::cell::Cell<usize>,
    logits_fp4: std::cell::Cell<bool>,
    logits_bf16: std::cell::Cell<bool>,
    head_calls: std::cell::Cell<u64>,
    head_fallbacks: std::cell::Cell<u64>,
    h_tk_i: Pinned,
    h_tk_v: Pinned,
    h_tkp: Pinned,
    h_h2y: Pinned,
    /// FP4-screened head: screen all rows with the NVFP4 lm_head, re-score the top H2_K candidates exactly (MXFP8).
    head2: bool,
    h2_maxnl: usize,
    h2_margin_g: f32,
    h2_margin_s: f32,
    h2_rows: std::cell::Cell<usize>,
    h2_top: std::cell::RefCell<Vec<(Vec<(u32, f32)>, f32)>>,
    h2_stats: std::cell::Cell<(u64, u64, u64)>,
    /// Sampled passes: compute the exact top-64 of every logit row inside the pass (one readback instead of one per token).
    want_tk: std::cell::Cell<bool>,
    tk_rows: std::cell::Cell<usize>,
    h_wy_meta: Pinned,
    pub long_rows: u64,
    pub qsa: bool,
    attn_tc: bool,
    gdn_scan_min: usize,
    gdn_wy_min: usize,
    st_bytes: usize,
    gdn_rowround: bool,
    gdn_racefix: bool,
    h2_self: bool,
    hc_perm: bool,
    prof: Option<std::cell::RefCell<(Instant, Vec<(&'static str, f64, u64)>, u64)>>,
    last_seg: Vec<(usize, usize, usize)>,
    last_toks: Vec<u32>,
    pre_hist: Vec<[i64; 2]>,
    last_verify: bool,
    snap_tails: DBuf,
    snap_hist: Vec<[i64; 2]>,
    tc: Option<crate::tc::Tc>,
    ent: DBuf,
    nexp: DBuf,
    prs: DBuf,
    graphs: Option<std::cell::RefCell<std::collections::HashMap<(usize, usize, usize, bool, bool), cuda::Graph>>>,
    graph_max: usize,
    tgraphs: Option<std::cell::RefCell<std::collections::HashMap<(usize, bool, bool, bool), cuda::Graph>>>,
    mgraphs: Option<std::cell::RefCell<std::collections::HashMap<(usize, usize, usize, bool), cuda::Graph>>>,
    mls: Option<LayerSlots>,
    loop_save: Option<DBuf>,
    /// FERRITE_RESET_ASYNC: reset_slot zeroes the slot state with async memsets on the model stream (no host syncs) and
    /// skips slots whose state is still all zero (slot_clean: never written since enable_batch / the last reset)
    reset_async: bool,
    slot_clean: Vec<bool>,
    /// FERRITE_CHUNK_ASYNC: a pass that returns nothing to the host (no logit rows) ends without a stream sync, so the host
    /// prepares the next pass while this one runs. meta_ev marks the point after the pass's pinned-buffer uploads; the next
    /// pass waits on it before it rewrites the pinned staging buffers (at most one pass in flight).
    chunk_async: bool,
    meta_ev: cuda::Event,
    in_flight: std::cell::Cell<bool>,
}

fn pick_mt(k: usize) -> usize { for mt in [16usize, 8, 4, 2] { if mt * k * 2 <= 96 * 1024 { return mt; } } 1 }
fn mt_idx(mt: usize) -> usize { match mt { 1 => 0, 2 => 1, 4 => 2, 8 => 3, _ => 4 } }

impl Model {
    pub fn load(view: &str) -> R<Model> {
        let t_load = Instant::now();
        let d = Device::open(0)?;
        let v = View::open(&PathBuf::from(view))?;
        let want_mtp = std::env::var("FERRITE_SPEC").map(|s| s == "mtp").unwrap_or(false);
        let nl = env_usize("FERRITE_NL", NL);
        let ple_gpu = env_bool("FERRITE_PLE_GPU", true);
        let want = |n: &str| {
            if let Some(r) = n.strip_prefix("model.language_model.layers.") {
                return r.split('.').next().unwrap().parse::<usize>().unwrap() < nl
                    && (ple_gpu || !n.contains("ngram_embedding.shard"));
            }
            n.starts_with("model.language_model.") || n.starts_with("lm_head.") || (want_mtp && n.starts_with("mtp."))
        };
        let dense_fp4 = env_bool("FERRITE_DENSE_FP4", false);
        let dense_mx8 = env_bool("FERRITE_DENSE_MX8", true);
        let head_mx8 = env_bool("FERRITE_HEAD_MX8", true);
        let head_fp4 = env_bool("FERRITE_HEAD_FP4", false);
        let head_margin = std::env::var("FERRITE_HEAD_MARGIN").ok().and_then(|x| x.parse::<f32>().ok()).unwrap_or(1.2);
        let shared_fp4 = env_bool("FERRITE_SHARED_FP4", false) || dense_fp4;
        let fp4_out = env_bool("FERRITE_FP4_OUT", false) || dense_fp4;
        let fp4_z = env_bool("FERRITE_FP4_Z", false) || dense_fp4;
        let fp4_qkv = env_bool("FERRITE_FP4_QKV", false) || dense_fp4;
        let fp4_attn = env_bool("FERRITE_FP4_ATTN", false) || dense_fp4;
        let fp4_edge_mx8 = env_bool("FERRITE_FP4_EDGE_MX8", false);
        let hc_mx8 = env_bool("FERRITE_HC_MX8", true);
        let hc_perm = env_bool("FERRITE_HC_UPPERM", true);
        let allow_h16 = env_bool("FERRITE_MOE_H16", true);
        let mut is_any_lm20 = false;
        let mut layer_gu_fmt = vec![crate::tc::FP4; nl];
        let mut layer_dn_fmt = vec![crate::tc::FP4; nl];
        let mut layer_lm20 = vec![false; nl];
        for li in 0..nl {
            let gu_wk = v.info(&format!("model.language_model.layers.{li}.mlp.experts.0.gate_proj.weight"))
                .and_then(|ti| if ti.shape.len() == 2 { Some(ti.shape[1]) } else { None }).unwrap_or(0);
            let gu_sk = v.info(&format!("model.language_model.layers.{li}.mlp.experts.0.gate_proj.weight_scale"))
                .and_then(|ti| if ti.shape.len() == 2 { Some(ti.shape[1]) } else { None }).unwrap_or(0);
            let dn_wk = v.info(&format!("model.language_model.layers.{li}.mlp.experts.0.down_proj.weight"))
                .and_then(|ti| if ti.shape.len() == 2 { Some(ti.shape[1]) } else { None }).unwrap_or(0);
            let dn_sk = v.info(&format!("model.language_model.layers.{li}.mlp.experts.0.down_proj.weight_scale"))
                .and_then(|ti| if ti.shape.len() == 2 { Some(ti.shape[1]) } else { None }).unwrap_or(0);
            if gu_wk == D / 4 && gu_sk == D / 8 { layer_gu_fmt[li] = crate::tc::FP2D8; }
            if dn_wk == MOE_I / 4 && dn_sk == MOE_I / 8 { layer_dn_fmt[li] = crate::tc::FP2D8; }
            if gu_wk == D * 9 / 32 && gu_sk == D / 64 { layer_gu_fmt[li] = crate::tc::SF4D32; }
            if gu_wk == D * 5 / 16 && gu_sk == D / 64 { layer_gu_fmt[li] = crate::tc::SF4D64; }
            if dn_wk == MOE_I * 9 / 32 && dn_sk == MOE_I / 64 { layer_dn_fmt[li] = crate::tc::SF4D32; }
            if dn_wk == MOE_I * 5 / 16 && dn_sk == MOE_I / 64 { layer_dn_fmt[li] = crate::tc::SF4D64; }
            if gu_wk == D / 4 && gu_sk == D / 16 { layer_lm20[li] = true; is_any_lm20 = true; }
        }
        let is_lm20 = is_any_lm20;
        let n_gu_fp2 = layer_gu_fmt.iter().filter(|&&f| f == crate::tc::FP2D8).count();
        let n_dn_fp2 = layer_dn_fmt.iter().filter(|&&f| f == crate::tc::FP2D8).count();
        let n_gu_sf4d = layer_gu_fmt.iter().filter(|&&f| f == crate::tc::SF4D32 || f == crate::tc::SF4D64).count();
        let n_dn_sf4d = layer_dn_fmt.iter().filter(|&&f| f == crate::tc::SF4D32 || f == crate::tc::SF4D64).count();
        let moe_mode = std::env::var("FERRITE_MOE_MODE").unwrap_or_else(|_| "auto".into()).to_ascii_lowercase();
        match moe_mode.as_str() {
            "auto" | "" => {}
            "nvfp4" | "fp4" => {
                if n_gu_fp2 > 0 || n_dn_fp2 > 0 || n_gu_sf4d > 0 || n_dn_sf4d > 0 || is_lm20 {
                    return Err(format!("FERRITE_MOE_MODE=nvfp4 refused non-NVFP4 checkpoint (fp2d8={n_gu_fp2}/{n_dn_fp2}, sf4d={n_gu_sf4d}/{n_dn_sf4d})").into());
                }
            }
            "nvfp2" | "sf4d" | "fp2" => {
                if n_gu_fp2 == 0 && n_dn_fp2 == 0 && n_gu_sf4d == 0 && n_dn_sf4d == 0 && !is_lm20 {
                    return Err(format!("FERRITE_MOE_MODE={moe_mode} requires an NVFP2/SF4D quantized checkpoint, got pure NVFP4").into());
                }
            }
            other => return Err(format!("unknown FERRITE_MOE_MODE={other} (expected auto|nvfp4|nvfp2|sf4d)").into()),
        }
        let use_h16 = ((n_gu_fp2 > 0 || n_dn_fp2 > 0) && allow_h16) || n_gu_sf4d > 0 || n_dn_sf4d > 0;
        let is_temp = |n: &str| {
            if !n.starts_with("model.language_model.") || !n.ends_with(".weight") { return false; }
            if is_lm20 && n.contains(".mlp.experts.") { return true; }
            if hc_mx8 && (n.ends_with(".input_mix_weight_down.weight") || n.ends_with(".input_mix_weight_up.weight")) { return true; }
            if hc_perm && n.ends_with(".input_mix_weight_up.weight") { return true; }
            if (dense_mx8 || fp4_qkv) && n.ends_with(".linear_attn.in_proj_qkv.weight") { return true; }
            if (dense_mx8 || fp4_z) && n.ends_with(".linear_attn.in_proj_z.weight") { return true; }
            if (dense_mx8 || fp4_out) && (n.ends_with(".linear_attn.out_proj.weight") || n.ends_with(".self_attn.o_proj.weight")) { return true; }
            if (dense_mx8 || fp4_attn) && (n.ends_with(".self_attn.q_proj.weight") || n.ends_with(".self_attn.k_proj.weight") || n.ends_with(".self_attn.v_proj.weight")) { return true; }
            if (dense_mx8 || shared_fp4) && (n.ends_with(".shared_expert.gate_proj.weight") || n.ends_with(".shared_expert.up_proj.weight") || n.ends_with(".shared_expert.down_proj.weight")) { return true; }
            false
        };
        let mut w = Weights::load_split(&v, &want, &is_temp, true, true)?;
        let s = Stream::new()?;
        let p = |n: &str| w.ptr(n);
        let mk_lin = |name: &str, mx8: bool, fp4: bool| -> R<Lin> {
            let l = Lin::bf16(&w, name)?;
            if fp4 { l.to_fp4(&s) } else if mx8 { l.to_mx8(&s) } else { Ok(l) }
        };
        let mk_hc = |pre: &str, inject: bool| Hc {
            norm: p(&format!("{pre}.hc_norm.weight")),
            down: p(&format!("{pre}.input_mix_weight_down.weight")),
            inject: if inject { p(&format!("{pre}.block_inject_weight.weight")) } else { 0 },
            up: p(&format!("{pre}.input_mix_weight_up.weight")),
            mx: None,
            up_perm_bf: None,
            fr: None,
        };
        let mut layers = Vec::with_capacity(nl);
        let mut lm20_bufs: Vec<DBuf> = Vec::new();
        let lm20_mod = if is_lm20 { Some(Module::load(cuda::cubin("basic"))?) } else { None };
        let lm20_fn = if let Some(ref m) = lm20_mod { Some(m.func("lm20_to_nvfp4")?) } else { None };
        let t_lm20 = Instant::now();
        for li in 0..nl {
            let pre = format!("model.language_model.layers.{li}");
            // FERRITE_FP4_EDGE_N (pf-dense, default 4): layers kept MXFP8 at each end with FERRITE_FP4_EDGE_MX8
            let edge_n = env_usize("FERRITE_FP4_EDGE_N", 4);
            let allow_fp4 = !fp4_edge_mx8 || (li >= edge_n && li + edge_n < nl);
            let mix = if li % 4 == 3 {
                Mix::Attn {
                    q: mk_lin(&format!("{pre}.self_attn.q_proj"), dense_mx8, fp4_attn && allow_fp4)?,
                    k: mk_lin(&format!("{pre}.self_attn.k_proj"), dense_mx8, fp4_attn && allow_fp4)?,
                    v: mk_lin(&format!("{pre}.self_attn.v_proj"), dense_mx8, fp4_attn && allow_fp4)?,
                    qn: p(&format!("{pre}.self_attn.q_norm.weight")),
                    kn: p(&format!("{pre}.self_attn.k_norm.weight")),
                    o: mk_lin(&format!("{pre}.self_attn.o_proj"), dense_mx8, fp4_out && allow_fp4)?,
                    idx: p(&format!("{pre}.self_attn.indexer.index_qk_proj.weight")),
                    iqn: p(&format!("{pre}.self_attn.indexer.q_layernorm.weight")),
                    ikn: p(&format!("{pre}.self_attn.indexer.k_layernorm.weight")),
                }
            } else {
                let la = format!("{pre}.linear_attn");
                Mix::Gdn {
                    qkv: mk_lin(&format!("{la}.in_proj_qkv"), dense_mx8, fp4_qkv && allow_fp4)?,
                    z: mk_lin(&format!("{la}.in_proj_z"), dense_mx8, fp4_z && allow_fp4)?,
                    b: p(&format!("{la}.in_proj_b.weight")),
                    a: p(&format!("{la}.in_proj_a.weight")),
                    conv: p(&format!("{la}.conv1d.weight")),
                    a_log: p(&format!("{la}.A_log")),
                    dt_bias: p(&format!("{la}.dt_bias")),
                    norm: p(&format!("{la}.norm.weight")),
                    out: mk_lin(&format!("{la}.out_proj"), dense_mx8, fp4_out && allow_fp4)?,
                }
            };
            let mut ex = Vec::with_capacity(MOE_NE);
            if let Some(ref f_exp) = lm20_fn {
                let n2 = (MOE_I * D / 4) as usize;
                let n4 = (MOE_I * D / 2) as usize;
                let lbuf = DBuf::new(MOE_NE * 3 * n4)?;
                for e in 0..MOE_NE {
                    let ep = format!("{pre}.mlp.experts.{e}");
                    let sc = |m: &str| v.f32_scalar(&format!("{ep}.{m}.weight_scale_2")).unwrap();
                    let base = lbuf.ptr + (e * 3 * n4) as u64;
                    let (dg, du, dd) = (base, base + n4 as u64, base + (2 * n4) as u64);
                    let (sg, su, sd) = (
                        p(&format!("{ep}.gate_proj.weight")),
                        p(&format!("{ep}.up_proj.weight")),
                        p(&format!("{ep}.down_proj.weight")),
                    );
                    let nb = n2 as u64;
                    let grid = ((n2 as u32 + 255) / 256).min(1024);
                    unsafe {
                        f_exp.launch((grid, 1, 1), (256, 1, 1), 0, s.s, &mut args![sg, dg, nb])?;
                        f_exp.launch((grid, 1, 1), (256, 1, 1), 0, s.s, &mut args![su, du, nb])?;
                        f_exp.launch((grid, 1, 1), (256, 1, 1), 0, s.s, &mut args![sd, dd, nb])?;
                    }
                    ex.push(ExpPtr {
                        gc: dg, gs: p(&format!("{ep}.gate_proj.weight_scale")),
                        uc: du, us: p(&format!("{ep}.up_proj.weight_scale")),
                        dc: dd, ds: p(&format!("{ep}.down_proj.weight_scale")),
                        wg: sc("gate_proj"), wu: sc("up_proj"), wd: sc("down_proj"), pad: 0.0,
                    });
                }
                lm20_bufs.push(lbuf);
            } else {
                for e in 0..MOE_NE {
                    let ep = format!("{pre}.mlp.experts.{e}");
                    let sc = |m: &str| v.f32_scalar(&format!("{ep}.{m}.weight_scale_2")).unwrap();
                    ex.push(ExpPtr {
                        gc: p(&format!("{ep}.gate_proj.weight")), gs: p(&format!("{ep}.gate_proj.weight_scale")),
                        uc: p(&format!("{ep}.up_proj.weight")),   us: p(&format!("{ep}.up_proj.weight_scale")),
                        dc: p(&format!("{ep}.down_proj.weight")), ds: p(&format!("{ep}.down_proj.weight_scale")),
                        wg: sc("gate_proj"), wu: sc("up_proj"), wd: sc("down_proj"), pad: 0.0,
                    });
                }
            }
            let sh_fp4 = shared_fp4 && allow_fp4;
            let (sg, su, sd) = (
                mk_lin(&format!("{pre}.mlp.shared_expert.gate_proj"), dense_mx8, sh_fp4)?,
                mk_lin(&format!("{pre}.mlp.shared_expert.up_proj"), dense_mx8, sh_fp4)?,
                mk_lin(&format!("{pre}.mlp.shared_expert.down_proj"), dense_mx8, sh_fp4)?,
            );
            let gu_fmt = layer_gu_fmt[li];
            let dn_fmt = layer_dn_fmt[li];
            layers.push(Layer {
                ahc: mk_hc(&format!("{pre}.attn_hyper_connection"), true),
                mhc: mk_hc(&format!("{pre}.mlp_hyper_connection"), true),
                mix,
                gate: p(&format!("{pre}.mlp.gate.weight")),
                sgate: p(&format!("{pre}.mlp.shared_expert_gate.weight")),
                sg, su, sd,
                experts: DBuf::from_slice(&ex)?,
                gu_fmt,
                dn_fmt,
                gu_h16: gu_fmt == crate::tc::FP2D8 && allow_h16,
                dn_h16: dn_fmt == crate::tc::FP2D8 && allow_h16,
                gu_h32: gu_fmt == crate::tc::SF4D32 || gu_fmt == crate::tc::SF4D64,
                dn_h32: dn_fmt == crate::tc::SF4D32 || dn_fmt == crate::tc::SF4D64,
                experts_nv4: None,
            });
        }
        // PLE (layer 1): 128 FP8 E4M3 shards x [1250028, 128] + scalar F32 weight_scale
        let pp = "model.language_model.layers.1.ple";
        let i64s = |n: &str| -> Vec<i64> { v.bytes(n).unwrap().chunks(8).map(|c| i64::from_le_bytes(c.try_into().unwrap())).collect() };
        let mult = i64s(&format!("{pp}.ple_embedding.layer_multipliers"));
        let off = i64s(&format!("{pp}.ple_embedding.ngram_heads_offsets"));
        let size = i64s(&format!("{pp}.ple_embedding.ngram_heads_vocab_sizes"));
        let mut shards = Vec::with_capacity(128);
        for sh in 0..128 {
            let wi = v.info(&format!("{pp}.ple_embedding.ngram_embedding.shard_{sh}.weight")).ok_or("missing ple shard")?;
            if wi.shape[0] != PLE_SHARD_ROWS || wi.shape[1] != PLE_HD {
                return Err(format!("unexpected PLE shard_{sh} shape {:?}", wi.shape).into());
            }
            shards.push((wi.file, wi.offset));
        }
        let g = v.f32_scalar(&format!("{pp}.ple_embedding.ngram_embedding.weight_scale")).ok_or("missing ple weight_scale")?;
        let (gtab, gtab_buf) = if ple_gpu {
            let t: Vec<u64> = (0..128).map(|sh| w.ptr(&format!("{pp}.ple_embedding.ngram_embedding.shard_{sh}.weight"))).collect();
            let b = DBuf::from_slice(&t)?;
            (b.ptr, Some(b))
        } else { (0, None) };
        let ple = Ple {
            key: p(&format!("{pp}.key_proj.weight")), val: p(&format!("{pp}.value_proj.weight")),
            nk: p(&format!("{pp}.norm_key.weight")), nq: p(&format!("{pp}.norm_query.weight")),
            nc: p(&format!("{pp}.norm_conv.weight")), cw: p(&format!("{pp}.conv1d.weight")),
            mult: [mult[0], mult[1], mult[2]],
            off: off.try_into().map_err(|_| "offsets")?,
            size: size.try_into().map_err(|_| "sizes")?,
            g, shards, gtab, _gtab_buf: gtab_buf,
        };
        let mtp = if want_mtp {
            let pre = "mtp.layers.0";
            let mix = Mix::Attn {
                q: Lin::bf16(&w, &format!("{pre}.self_attn.q_proj"))?,
                k: Lin::bf16(&w, &format!("{pre}.self_attn.k_proj"))?,
                v: Lin::bf16(&w, &format!("{pre}.self_attn.v_proj"))?,
                qn: p(&format!("{pre}.self_attn.q_norm.weight")),
                kn: p(&format!("{pre}.self_attn.k_norm.weight")),
                o: Lin::bf16(&w, &format!("{pre}.self_attn.o_proj"))?,
                idx: p(&format!("{pre}.self_attn.indexer.index_qk_proj.weight")),
                iqn: p(&format!("{pre}.self_attn.indexer.q_layernorm.weight")),
                ikn: p(&format!("{pre}.self_attn.indexer.k_layernorm.weight")),
            };
            let gu = p(&format!("{pre}.mlp.experts.gate_up_proj"));
            let dn = p(&format!("{pre}.mlp.experts.down_proj"));
            if gu == 0 || dn == 0 { return Err("mtp experts missing".into()); }
            let ex: Vec<ExpPtr> = (0..MOE_NE as u64).map(|e| ExpPtr {
                gc: gu + e * (2 * MOE_I * D * 2) as u64, gs: 0,
                uc: gu + e * (2 * MOE_I * D * 2) as u64 + (MOE_I * D * 2) as u64, us: 0,
                dc: dn + e * (D * MOE_I * 2) as u64, ds: 0,
                wg: 1.0, wu: 1.0, wd: 1.0, pad: 0.0,
            }).collect();
            let layer = Layer {
                ahc: mk_hc(&format!("{pre}.attn_hyper_connection"), true),
                mhc: mk_hc(&format!("{pre}.mlp_hyper_connection"), true),
                mix,
                gate: p(&format!("{pre}.mlp.gate.weight")),
                sgate: p(&format!("{pre}.mlp.shared_expert_gate.weight")),
                sg: Lin::bf16(&w, &format!("{pre}.mlp.shared_expert.gate_proj"))?,
                su: Lin::bf16(&w, &format!("{pre}.mlp.shared_expert.up_proj"))?,
                sd: Lin::bf16(&w, &format!("{pre}.mlp.shared_expert.down_proj"))?,
                experts: DBuf::from_slice(&ex)?,
                gu_fmt: crate::tc::BF16,
                dn_fmt: crate::tc::BF16,
                gu_h16: false,
                dn_h16: false,
                gu_h32: false,
                dn_h32: false,
                experts_nv4: None,
            };
            let ep4 = if env_bool("FERRITE_MTP_FP4", true) {
                let t0 = Instant::now();
                let (gcb, gsb, gg) = crate::tc::requant4(gu, 2 * MOE_I * D, MOE_I, D, MOE_NE, &s)?;
                let (ucb, usb, ug) = crate::tc::requant4(gu + (MOE_I * D * 2) as u64, 2 * MOE_I * D, MOE_I, D, MOE_NE, &s)?;
                let (dcb, dsb, dg) = crate::tc::requant4(dn, D * MOE_I, D, MOE_I, MOE_NE, &s)?;
                let ex4: Vec<ExpPtr> = (0..MOE_NE as u64).map(|e| ExpPtr {
                    gc: gcb.ptr + e * (MOE_I * D / 2) as u64, gs: gsb.ptr + e * (MOE_I * D / 16) as u64,
                    uc: ucb.ptr + e * (MOE_I * D / 2) as u64, us: usb.ptr + e * (MOE_I * D / 16) as u64,
                    dc: dcb.ptr + e * (D * MOE_I / 2) as u64, ds: dsb.ptr + e * (D * MOE_I / 16) as u64,
                    wg: gg[e as usize], wu: ug[e as usize], wd: dg[e as usize], pad: 0.0,
                }).collect();
                eprintln!("ferrite: MTP experts requantized to NVFP4 in {:.2} s", t0.elapsed().as_secs_f64());
                Some((DBuf::from_slice(&ex4)?, vec![gcb, gsb, ucb, usb, dcb, dsb]))
            } else { None };
            Some(Mtp {
                norm_e: p("mtp.pre_fc_norm_embedding.weight"),
                norm_h: p("mtp.pre_fc_norm_hidden.weight"),
                fc_e: Lin::bf16(&w, "mtp.fc_embedding")?,
                fc_h: Lin::bf16(&w, "mtp.fc_hidden")?,
                layer,
                mixer: mk_hc("mtp.hyper_connection_mixer", false),
                ep4,
            })
        } else { None };
        let mut fin = mk_hc("model.language_model.hyper_connection_mixer", false);
        if hc_mx8 || hc_perm {
            let t0 = Instant::now();
            let pm = Module::load(cuda::cubin("tcg"))?;
            let pf = if hc_perm { Some(pm.func("permute_hc_rows")?) } else { None };
            let q8f = if hc_mx8 { Some(pm.func("q8_quant")?) } else { None };
            let hcf_mod = if hcf() != 0 && hc_perm { Some(Module::load(cuda::cubin("hcf"))?) } else { None };
            let hcf_perm = match &hcf_mod { Some(m) => Some(m.func("hcf_perm")?), None => None };
            // pf-hc FERRITE_HCG bit 1: the up fragments are stream-grouped (hcg_perm_up) for hcg_up16 instead of hcf_perm's order
            let hcg_up_perm = if hcf_mod.is_some() && hcg() & 1 != 0 { Some(Module::load(cuda::cubin("hcg"))?.func("hcg_perm_up")?) } else { None };
            let mut tmp_drop: Vec<DBuf> = Vec::new();
            let mut q = |h: &mut Hc| -> R<()> {
                if hc_mx8 {
                    let q8 = q8f.as_ref().unwrap();
                    let (dc, ds) = (DBuf::new(HC_R * SD)?, DBuf::new(HC_R * (SD / 32))?);
                    let (k_, dcp, dsp, hdn) = (SD as i32, dc.ptr, ds.ptr, h.down);
                    unsafe { q8.launch((HC_R as u32, 1, 1), ((SD / 32) as u32, 1, 1), 0, s.s, &mut args![hdn, k_, dcp, dsp])?; }
                    let (mut uc, mut us) = (DBuf::new(SD * HC_R)?, DBuf::new(SD * (HC_R / 32))?);
                    let (uk_, ucp, usp, hup) = (HC_R as i32, uc.ptr, us.ptr, h.up);
                    unsafe { q8.launch((SD as u32, 1, 1), ((HC_R / 32) as u32, 1, 1), 0, s.s, &mut args![hup, uk_, ucp, usp])?; }
                    if let Some(pf) = &pf {
                        let (uc2, us2) = (DBuf::new(SD * HC_R)?, DBuf::new(SD * (HC_R / 32))?);
                        let (a, b, c, d2, rb1, rb2) = (uc.ptr, uc2.ptr, us.ptr, us2.ptr, HC_R as i32, (HC_R / 32) as i32);
                        unsafe {
                            pf.launch((SD as u32, 1, 1), (64, 1, 1), 0, s.s, &mut args![a, b, rb1])?;
                            pf.launch((SD as u32, 1, 1), (64, 1, 1), 0, s.s, &mut args![c, d2, rb2])?;
                        }
                        tmp_drop.push(uc); tmp_drop.push(us);
                        uc = uc2; us = us2;
                    }
                    if let Some(pp) = &hcf_perm {
                        // opt-pre3: fragment-permuted copies for the row-tile kernels (same bytes, mma lane order)
                        let (df, dsf) = (DBuf::new(HC_R * SD)?, DBuf::new((HC_R / 16) * (SD / 128) * 128)?);
                        let (uf, usf) = (DBuf::new(SD * HC_R)?, DBuf::new((SD / 16) * (HC_R / 128) * 128)?);
                        let (n1, k1, n2, k2) = (HC_R as i32, SD as i32, SD as i32, HC_R as i32);
                        let (a1, b1, c1, d1, a2, b2, c2, d2) = (dc.ptr, ds.ptr, df.ptr, dsf.ptr, uc.ptr, us.ptr, uf.ptr, usf.ptr);
                        unsafe {
                            pp.launch(((HC_R / 16) as u32, (SD / 32) as u32, 1), (32, 1, 1), 0, s.s, &mut args![a1, b1, n1, k1, c1, d1])?;
                            if let Some(gp) = &hcg_up_perm {
                                gp.launch(((SD / 16) as u32, (HC_R / 32) as u32, 1), (32, 1, 1), 0, s.s, &mut args![a2, b2, c2, d2])?;
                            } else {
                                pp.launch(((SD / 16) as u32, (HC_R / 32) as u32, 1), (32, 1, 1), 0, s.s, &mut args![a2, b2, n2, k2, c2, d2])?;
                            }
                        }
                        h.fr = Some((df, dsf, uf, usf));
                    }
                    h.mx = Some((dc, ds, uc, us));
                } else if let Some(pf) = &pf {
                    let up2 = DBuf::new(SD * HC_R * 2)?;
                    let (a, b, rb) = (h.up, up2.ptr, (HC_R * 2) as i32);
                    unsafe { pf.launch((SD as u32, 1, 1), (64, 1, 1), 0, s.s, &mut args![a, b, rb])?; }
                    h.up_perm_bf = Some(up2);
                }
                Ok(())
            };
            for l in layers.iter_mut() { q(&mut l.ahc)?; q(&mut l.mhc)?; }
            q(&mut fin)?;
            s.sync()?;
            drop(tmp_drop);
            eprintln!("ferrite: HC prep (mx8={hc_mx8}, perm={hc_perm}) in {:.2} s", t0.elapsed().as_secs_f64());
        }
        let head_q2 = env_bool("FERRITE_HEAD_Q2", true) && head_mx8;
        let lm_head = mk_lin("lm_head", head_mx8, false)?;
        let lm_head_fp4 = if head_fp4 { Some(mk_lin("lm_head", false, true)?) } else { None };
        let lm_head_q2 = if head_q2 { Some(Lin::bf16(&w, "lm_head")?.to_q2(&s)?) } else { None };
        s.sync()?;
        let embed = p("model.language_model.embed_tokens.weight");
        let freed_temp = w.drop_temp();
        let inv_freq = DBuf::from_slice(&(0..32).map(|i| (1e7f64).powf(-(i as f64) / 32.0) as f32).collect::<Vec<f32>>())?;
        if dense_mx8 || dense_fp4 || head_mx8 || head_fp4 || head_q2 || shared_fp4 || hc_mx8 || fp4_out || fp4_z || fp4_qkv || fp4_attn {
            eprintln!("ferrite: load-time quant dense_mx8={dense_mx8} fp4(out={fp4_out},z={fp4_z},qkv={fp4_qkv},attn={fp4_attn},sh={shared_fp4},edge_mx8={fp4_edge_mx8}) head(mx8={head_mx8},fp4={head_fp4},q2={head_q2},margin={head_margin}) hc_mx8={hc_mx8} hc_perm={hc_perm} (freed {:.2} GiB dead BF16)", freed_temp as f64 / 1073741824.0);
        }
        if is_lm20 {
            s.sync()?;
            eprintln!("ferrite: expanded NVFP2 lm20 experts -> bit-exact E2M1 ({nl} layers) in {:.2} s", t_lm20.elapsed().as_secs_f64());
        }
        eprintln!("ferrite: Model::load complete in {:.2} s (ple_gpu={ple_gpu}, mtp={want_mtp}, fp2d8_gu={n_gu_fp2}/{nl}, fp2d8_dn={n_dn_fp2}/{nl}, sf4d_gu={n_gu_sf4d}/{nl}, sf4d_dn={n_dn_sf4d}/{nl}, h16={use_h16}, lm20={is_lm20})", t_load.elapsed().as_secs_f64());
        let mut vl: Vec<usize> = (0..layers.len()).collect();
        let mut loop_marks = vec![];
        let loop_alpha = std::env::var("FERRITE_LOOP_ALPHA").ok().and_then(|x| x.parse::<f32>().ok()).unwrap_or(1.0);
        if let Ok(spec) = std::env::var("FERRITE_LOOP") {
            let (a, b) = spec.split_once('-').and_then(|(a, b)| Some((a.parse::<usize>().ok()?, b.parse::<usize>().ok()?))).ok_or("FERRITE_LOOP must be a-b")?;
            let passes = env_usize("FERRITE_LOOP_PASSES", 2).max(1);
            let loop_gate1 = std::env::var("FERRITE_LOOP_GATE1").ok().and_then(|x| x.parse::<f32>().ok()).unwrap_or(1.0);
            if a < 2 || b < a || b + 1 >= layers.len() { return Err("FERRITE_LOOP: need 2 <= a <= b < last layer".into()); }
            vl = (0..a).collect();
            for p in 0..passes {
                let st = vl.len();
                vl.extend(a..=b);
                // Blend factor of this pass's update: FERRITE_LOOP_GATE1 for the first pass (GLM-5.4-style conservative first write;
                // 0 = the unlooped model exactly), FERRITE_LOOP_ALPHA for the extra passes.
                let g = if p == 0 { loop_gate1 } else { loop_alpha };
                if g != 1.0 { loop_marks.push((st, vl.len(), g)); }
            }
            vl.extend(b + 1..layers.len());
            eprintln!("ferrite: LOOPED core layers {a}..={b} x{passes} (gate1 {loop_gate1}, alpha {loop_alpha}) -> {} virtual layers", vl.len());
        }
        // pf-exp FERRITE_PFX_NV4 (track B, NOT exact; default off): load the routed experts of an NVFP4 checkpoint (1 = the
        // default ~/models/Qwen4-35B-A3B-NVFP4, or a path) as a second, prefill-only expert table (+16.9 GiB).
        if let Ok(dir) = std::env::var("FERRITE_PFX_NV4") {
            if !dir.is_empty() && dir != "0" {
                let dir = if dir == "1" { format!("{}/models/Qwen4-35B-A3B-NVFP4", std::env::var("HOME").unwrap_or_default()) } else { dir };
                let t0 = Instant::now();
                let v4 = View::open(&PathBuf::from(&dir))?;
                let want4 = |n: &str| {
                    if let Some(r) = n.strip_prefix("model.language_model.layers.") {
                        return r.split('.').next().unwrap().parse::<usize>().unwrap() < nl && n.contains(".mlp.experts.")
                            && (n.ends_with(".weight") || n.ends_with(".weight_scale"));
                    }
                    false
                };
                let mut w4 = Weights::load(&v4, &want4, true, false)?;
                for li in 0..nl {
                    let pre = format!("model.language_model.layers.{li}");
                    let mut ex4 = Vec::with_capacity(MOE_NE);
                    for e in 0..MOE_NE {
                        let ep = format!("{pre}.mlp.experts.{e}");
                        let sc = |m: &str| v4.f32_scalar(&format!("{ep}.{m}.weight_scale_2")).unwrap();
                        let gi = v4.info(&format!("{ep}.gate_proj.weight")).ok_or("nv4: missing expert")?;
                        if gi.shape.len() != 2 || gi.shape[1] != D / 2 { return Err("FERRITE_PFX_NV4: checkpoint experts are not NVFP4".into()); }
                        ex4.push(ExpPtr {
                            gc: w4.ptr(&format!("{ep}.gate_proj.weight")), gs: w4.ptr(&format!("{ep}.gate_proj.weight_scale")),
                            uc: w4.ptr(&format!("{ep}.up_proj.weight")),   us: w4.ptr(&format!("{ep}.up_proj.weight_scale")),
                            dc: w4.ptr(&format!("{ep}.down_proj.weight")), ds: w4.ptr(&format!("{ep}.down_proj.weight_scale")),
                            wg: sc("gate_proj"), wu: sc("up_proj"), wd: sc("down_proj"), pad: 0.0,
                        });
                    }
                    layers[li].experts_nv4 = Some(DBuf::from_slice(&ex4)?);
                }
                eprintln!("ferrite: FERRITE_PFX_NV4 loaded {:.2} GiB of NVFP4 routed experts from {dir} in {:.2} s (prefill m >= {})",
                    w4.bytes as f64 / (1u64 << 30) as f64, t0.elapsed().as_secs_f64(), env_usize("FERRITE_PFX_NV4_MIN", 1024));
                lm20_bufs.extend(w4.arenas.drain(..));
            }
        }
        let s2 = Stream::with_priority(-(env_usize("FERRITE_HC_OVL_PRIO", 0) as i32))?;
        let ovl_ev = (0..17).map(|_| cuda::Event::new_sync()).collect::<Result<Vec<_>, _>>()?;
        Ok(Model { _d: d, view: v, _w: w, _lm20_bufs: lm20_bufs, use_h16, s, s2, ovl_ev, layers, ple, embed, fin, lm_head, lm_head_fp4, lm_head_q2, head_margin, inv_freq, bat: None, mtp, dflash: None, vl, loop_marks, loop_alpha, score: None, keep_final: false })
    }

    pub fn enable_batch(&mut self, nslot: usize, maxpos: usize, mmax: usize) -> R<()> {
        let m = Module::load(cuda::cubin("fwdb"))?;
        let f = |n: &str| -> R<Func> {
            let f = m.func(n)?;
            if n.contains("gemm") || n == "gdn_head_b" || n == "ple_apply_b" || n == "ple_apply_tree_b" || n == "router_gate_mma_b" || n == "attn_tc_qsa_union16" || n == "attn_tc_qsa_union8" || n == "attn_tc_qsa_union8p" || n == "attn_tc_qsa_union4" || n == "attn_tc_fa8" || n == "attn_tc_fa8_seg" || n == "qsa_score_tc_x" || n == "qsa_score_tc_xu" || n == "qsa_score_tc_xr" {
                f.set_max_dyn_smem(if n.contains("gemm") { 96 * 1024 } else if n == "attn_tc_qsa_union16" || n == "router_gate_mma_b" { 84 * 1024 } else if n == "attn_tc_qsa_union8" || n == "attn_tc_qsa_union8p" { 92 * 1024 } else if n == "qsa_score_tc_x" || n == "qsa_score_tc_xu" || n == "qsa_score_tc_xr" { 49152 } else { 66 * 1024 })?;
            } else if n.starts_with("gdn_wy_") {
                f.set_max_dyn_smem(48 * 1024)?;
            }
            Ok(f)
        };
        let ach = env_usize("FERRITE_ATTN_CHUNK", 512);
        if ach != 512 { m.set_global_i32("g_attn_chunk", (ach.clamp(32, 4096) / 32 * 32) as i32)?; }
        let mx = Module::load(cuda::cubin("hcx"))?;
        let gdn_fp16 = env_bool("FERRITE_GDN_FP16", true);
        let st_bytes: usize = if gdn_fp16 { 2 } else { 4 };
        let k = Kb {
            ple_nr_x: mx.func("ple_nr_x")?, ple_conv_x: mx.func("ple_conv_x")?, ple_tail_x: mx.func("ple_tail_x")?,
            bf: vec![f("bf16_gemm_m1")?, f("bf16_gemm_m2")?, f("bf16_gemm_m4")?, f("bf16_gemm_m8")?, f("bf16_gemm_m16")?],
            fp4: vec![f("fp4_gemm_m1")?, f("fp4_gemm_m2")?, f("fp4_gemm_m4")?, f("fp4_gemm_m8")?, f("fp4_gemm_m16")?],
            embed: f("embed_b")?, to_bf16: f("to_bf16_b")?, hc_norm: f("hc_norm_b")?, hc_inject: f("hc_inject_b")?, hc_act: f("hc_act_b")?, hc_act_mx8: f("hc_act_mx8_b")?,
            hc_mix: f("hc_mix_b")?, hc_mixp: f("hc_mix_p")?, hc_wb: f("hc_writeback_b")?, hc_wb_norm: f("hc_wb_norm_b")?, hc_wb_norm_s4: f(if env_bool("FERRITE_HCWB_PF", false) { "hc_wb_norm_s4p_b" } else { "hc_wb_norm_s4_b" })?, hc_wb_rinv: f("hc_wb_rinv_b")?, hc_wb_rinv_v4: f("hc_wb_rinv_v4_b")?,
            gdn_conv: f("gdn_conv_v4_b")?, gdn_conv_pf: f("gdn_conv_v4_pf_b")?, gdn_conv_par: f("gdn_conv_par_b")?, gdn_head: f("gdn_head_b")?, gdn_ba_mma: f("gdn_ba_mma_b")?, conv_commit: f("gdn_conv_commit_b")?, gdn_commit: f("gdn_commit_b")?,
            gpre: f("gdn_pre_b")?, gscan: f("gdn_scan_b")?, gscan_w32: f("gdn_scan_w32_b")?,
            gscan_k4: f(if gdn_fp16 { "gdn_scan_k4_h16_b" } else { "gdn_scan_k4_b" })?,
            // opt-dec2 FERRITE_GDN_PF=1: latency-trimmed lazy FP16 scan (state + pending rows read before the PDL wait), bit-identical
            gscan_lazy_k4: f(if gdn_fp16 { if gdn_pf() & 1 != 0 { "gdn_lazy_scan_h16_pf_b" } else { "gdn_lazy_scan_k4_h16_b" } } else { "gdn_lazy_scan_k4_b" })?,
            gpost: f("gdn_post_b")?, gcommit2: f("gdn_commit2_b")?, ccommit2: f("gdn_conv_commit2_b")?,
            gcommit_all: f(if gdn_fp16 { "gdn_commit_all_h16_b" } else { "gdn_commit_all_b" })?, ccommit_all: f("gdn_conv_commit_all_b")?,
            gwy_prep: f("gdn_wy_prep_b")?,
            gwy_recur: f(if gdn_fp16 { "gdn_wy_recur_f_h16" } else { "gdn_wy_recur_b" })?,
            gwy_prep_f: f("gdn_wy_prep_f")?,
            gwy_recur_f: f(if gdn_fp16 { "gdn_wy_recur_f_h16" } else { "gdn_wy_recur_f" })?,
            gpre_gb_f: f("gdn_pre_gb_f")?, gdn_conv_par_f: f("gdn_conv_par_f")?,
            gwy_prep_cf: f("gdn_wy_prep_cf")?, gwy_combo_cf: f("gdn_wy_combo_cf_h16")?, gconv_st_cf: f("gdn_conv_state_cf")?, gwy_combo_cfp: f("gdn_wy_combo_cfp_h16")?, gwy_combo_cx: f("gdn_wy_combo_cx_h16")?, gwy_prep_cv: f("gdn_wy_prep_cv")?, gwy_combo_cv: f("gdn_wy_combo_cv_h16")?, gwy_prep_cq: f("gdn_wy_prep_cq")?, gwy_combo_cq: f("gdn_wy_combo_cq_h16")?,
            gwy_combo_f: f(if gdn_fp16 { "gdn_wy_combo_f_h16" } else { "gdn_wy_combo_f" })?,
            attn_prep: f("attn_prep_b")?, attn: f("attn_b")?, attn_tc: f(if env_bool("FERRITE_ATTN_PF", false) { "attn_tc_pf_b" } else { "attn_tc_b" })?, attn_tc_l2: f("attn_tc_l2_b")?, attn_tc_direct: f("attn_tc_direct_b")?, attn_tc_direct_x2: f("attn_tc_direct_x2")?, attn_tc_direct_abl: f("attn_tc_direct_abl")?, attn_tc_fa8: f("attn_tc_fa8")?, attn_tc_fa8_seg: f("attn_tc_fa8_seg")?, attn_tc_qsa_union16: f("attn_tc_qsa_union16")?, attn_tc_qsa_union8: f("attn_tc_qsa_union8")?, attn_tc_qsa_union8p: f("attn_tc_qsa_union8p")?, attn_tc_qsa_union4: f("attn_tc_qsa_union4")?, attn_comb: f("attn_tc_combine_b")?,
            qprep: f("qsa_prep_b")?, qpool: f("qsa_pool_b")?, qsel: f("qsa_select_b")?, qscore_tc: f("qsa_score_tc_b")?, qscore_tc_x: f("qsa_score_tc_x")?, qscore_tc_xu: f("qsa_score_tc_xu")?, qscore_tc_xr: f("qsa_score_tc_xr")?, qscore_graph: f("qsa_score_graph_b")?, qtopk: f("qsa_topk512_b")?, qtopk256: f("qsa_topk512_256_b")?,
            ple_apply_tree: f("ple_apply_tree_b")?, ple_commit_tree: f("ple_commit_tree_b")?, gdn_conv_tree: f("gdn_conv_tree_b")?,
            gdn_treewy: f(if gdn_fp16 { "gdn_treewy_h16_b" } else { "gdn_treewy_b" })?,
            gdn_commit_tree_all: f(if gdn_fp16 { "gdn_commit_tree_all_h16_b" } else { "gdn_commit_tree_all_b" })?, gdn_conv_commit_tree_all: f("gdn_conv_commit_tree_all_b")?,
            attn_prep_tree: f("attn_prep_tree_b")?, attn_tc_tree: f("attn_tc_tree_b")?, attn_kv_compact_tree: f("attn_kv_compact_tree_b")?, qsa_prep_tree: f("qsa_prep_tree_b")?,
            topk: f("moe_topk_b")?, topk_h16: f("moe_topk_h16_b")?, topk_h32: f("moe_topk_h32_b")?, sgate_dot: f("sgate_dot_b")?, router_gate_mma: f("router_gate_mma_b")?, swiglu: f("moe_swiglu_b")?, swiglu_h16: f("moe_swiglu_h16_b")?, swiglu_h32: f("moe_swiglu_h32_b")?, shared_swiglu: f("shared_swiglu_b")?, ple: f("ple_apply_b")?, ple_commit: f("ple_commit_b")?, pleg: f("ple_gather_b")?,
            gather: f("gather_rows")?, argmax: f("argmax_b")?, argmax_bf16: f("argmax_b_bf16")?, skred: f("splitk_reduce")?,
            tk64_p1: f("target_topk64_p1")?, tk64_p2: f("target_topk64_p2")?, tk_hist: f("target_tk_hist")?, tk_collect: f("target_tk_collect")?, tk_hist_bf16: f("target_tk_hist_bf16")?, tk_collect_bf16: f("target_tk_collect_bf16")?, tk_rank: f("target_tk_rank")?, h2_rescore: f("h2_rescore_mx8_b")?,
            rms: f("rmsnorm_rows")?, addst: f("mtp_add_streams")?, gsd: f("gather_sd")?, btab: f("bf16_tab_gemv")?, amaxp: f("argmax_p")?, lerp: f("loop_lerp_b")?,
            hcf_dn: { let hm = Module::load(cuda::cubin("hcf"))?; vec![hm.func("hcf_down_w2")?, hm.func("hcf_down_w1")?, hm.func("hcf_down_t16")?, hm.func("hcf_down_ws")?] },
            hcf_epi: Module::load(cuda::cubin("hcf"))?.func("hcf_mixwb_epi")?,
            hcf_gpp: Module::load(cuda::cubin("hcf"))?.func("hcf_gpost_pack")?,
            hcf_up: { let hm = Module::load(cuda::cubin("hcf"))?; vec![hm.func("hcf_up_s2")?, hm.func("hcf_up_s4")?, hm.func("hcf_up_s8")?, hm.func("hcf_up_wst")?] },
            hcg_up: Module::load(cuda::cubin("hcg"))?.func("hcg_up16")?,
            hcg_mixwb: Module::load(cuda::cubin("hcg"))?.func("hcg_mixwb_fin")?,
        };
        if maxpos % 4 != 0 { return Err("maxpos must be a multiple of 4".into()); }
        let z = |n: usize| -> R<DBuf> { let b = DBuf::new(n)?; b.zero()?; Ok(b) };
        let nsn = nslot * (1 + xsnap());
        let mut ls = Vec::with_capacity(self.vl.len());
        let nvl = self.vl.len();
        for l in self.vl.iter().map(|&w| &self.layers[w]) {
            ls.push(match &l.mix {
                Mix::Gdn { .. } => LayerSlots {
                    conv: Some(z(nslot * 3 * SD * 2)?),
                    st: Some(z(nslot * GDN_NV * 128 * 128 * st_bytes)?),
                    kc: None, vc: None, ikc: None, pooled: None,
                    snap_conv: Some(z(nsn * 3 * SD * 2)?),
                    snap_st: Some(z(nsn * GDN_NV * 128 * 128 * st_bytes)?),
                },
                Mix::Attn { .. } => LayerSlots {
                    conv: None, st: None,
                    kc: Some(z(nslot * maxpos * 512 * 2)?), vc: Some(z(nslot * maxpos * 512 * 2)?),
                    ikc: Some(z(nslot * maxpos * 128 * 2)?), pooled: Some(z(nslot * (maxpos / 4) * 128)?),
                    snap_conv: None, snap_st: None,
                },
            });
        }
        let mm = mmax;
        let vcap_def = if nslot >= 32 { 640 } else { 256 };
        let vcap = env_usize("FERRITE_VCAP", vcap_def).max(64).min(mm);
        let qsa_b = env_usize("FERRITE_QSA_B", 256).max(64).min(mm);
        let attn_tc = env_bool("FERRITE_ATTN_TC", true);
        let skp_bytes = if env_bool("FERRITE_TC_PLANFREE", false) { (48 << 10) * 4 * mm.max(64) } else if mm >= 1024 { 32 << 20 } else { 16 << 20 };
        #[repr(C)] #[derive(Clone, Copy)]
        struct GdnEnt { st: u64, conv: u64, li: i32, pad: i32 }
        #[repr(C)] #[derive(Clone, Copy)]
        struct AttnCompactEnt { kc: u64, vc: u64, ikc: u64, pad: u64 }
        let mut gents = Vec::new();
        let mut aents = Vec::new();
        let qsa = env_bool("FERRITE_QSA", true);
        for (li, lsl) in ls.iter().enumerate() {
            if let (Some(c), Some(st)) = (&lsl.conv, &lsl.st) {
                gents.push(GdnEnt { st: st.ptr, conv: c.ptr, li: li as i32, pad: 0 });
            }
            if let (Some(kc), Some(vc)) = (&lsl.kc, &lsl.vc) {
                let ikc = if qsa { lsl.ikc.as_ref().map(|b| b.ptr).unwrap_or(0) } else { 0 };
                aents.push(AttnCompactEnt { kc: kc.ptr, vc: vc.ptr, ikc, pad: 0 });
            }
        }
        let n_gdn = gents.len();
        let gdn_ents = if gents.is_empty() { z(32)? } else { DBuf::from_slice(&gents)? };
        let n_attn = aents.len();
        let attn_ents = if aents.is_empty() { z(32)? } else { DBuf::from_slice(&aents)? };
        let wy_max_ch = (mm + 63) / 64 + nslot;
        let has_mtp = self.mtp.is_some();
        let b = Bb {
            h: z(mm * SD * 2)?, normed: z(mm * SD * 2)?, rinv: z(mm * 16)?, dn: z(mm * HC_DN * 4)?, act256: z(mm * HC_R * 2)?,
            inj_a: z(mm * 16)?, inj_m: z(mm * 16)?, up: z(mm * SD * 4)?, mixed: z(mm * D * 2)?, mixed_h16: z(if self.use_h16 { mm * D * 2 } else { 16 })?,
            p_qkv: z(mm * SD * 2)?, z: z(mm * GDN_VDIM * 2)?, ba: z(mm * GDN_BA * 4)?, gact: z(mm * SD * 2)?,
            gout: z(mm * GDN_VDIM * 2)?, branch: z(mm * D * 2)?, sd_out: z(mm * D * 2)?,
            qg: z(mm * ATTN_QG * 2)?, kf: z(mm * 512 * 4)?, vf: z(mm * 512 * 4)?,
            qout: z(mm * ATTN_QOUT * 2)?, gated: z(mm * ATTN_QOUT * 2)?,
            rlog: z(mm * MOE_NE * 4)?, slog: z(mm * 4)?, gu_out: z(mm * MOE_GU_TOT * 4)?,
            eact: z(mm * MOE_ACT_TOT * 2)?, dn_out: z(mm * MOE_NSLOTS * D * 4)?, wts: z(mm * MOE_NSLOTS * 4)?,
            ids: z(mm * MOE_TOPK * 4)?, gu_tab: z(16)?, dn_tab: z(16)?,
            sgo: z(mm * MOE_I * 4)?, suo: z(mm * MOE_I * 4)?, sact: z(mm * MOE_I * 2)?,
            emb: z(mm * D * 2)?, keys: z(mm * SD * 4)?, vals: z(mm * D * 4)?,
            lmx: z(vcap * D * 2)?, logits: z(vcap * VOCAB * 4)?, amax: z(vcap * 4)?, margin: z(vcap * 4)?, meta: z(mm * 7 * 4 + 64)?,
            iqk: z(mm * 640 * 4)?, iq: z(mm * 512 * 2)?, qkeys: z(qsa_b * (maxpos / 4) * 2)?, sel: z(mm * 512 * 4)?, ncomp: z(mm * 4)?,
            gbuf: z(nvl * vcap * GDN_NV * 4)?, dbuf: z(nvl * vcap * GDN_VDIM * 4)?, kbuf: z(nvl * vcap * 2048 * 4)?,
            gbuf2: z(if env_bool("FERRITE_GDN_LAZY", true) { nvl * vcap * GDN_NV * 4 } else { 16 })?,
            dbuf2: z(if env_bool("FERRITE_GDN_LAZY", true) { nvl * vcap * GDN_VDIM * 4 } else { 16 })?,
            kbuf2: z(if env_bool("FERRITE_GDN_LAZY", true) { nvl * vcap * 2048 * 4 } else { 16 })?,
            pend_gdn: z(nslot * 8 + 64)?,
            curb: z(nvl * vcap * SD * 2)?, gbuf_p: z(mm * GDN_NV * 4)?, kbuf_p: z(mm * 2048 * 4)?,
            nrb: z(mm * SD * 2)?, cseg: z(vcap * 12 + 64)?, skp: z(skp_bytes)?,
            mhs: z(if has_mtp { mm * SD * 2 } else { 16 })?, men: z(if has_mtp { mm * D * 2 } else { 16 })?,
            meo: z(if has_mtp { mm * D * 4 } else { 16 })?, mhn: z(if has_mtp { mm * SD * 2 } else { 16 })?,
            mhsp: z(if has_mtp { mm * SD * 4 } else { 16 })?, gidx: z(if has_mtp { mm * 4 } else { 16 })?,
            pmax: z(if has_mtp { mm * 4 } else { 16 })?, pids: z(mm * 16 * 4)?,
            apart: if attn_tc { z(32.min(mm) * 2 * 16 * 16 * 256 * 4)? } else { z(16)? },
            aml: if attn_tc { z(32.min(mm) * 2 * 16 * 16 * 2 * 4)? } else { z(16)? },
            gq: z(mm * 2048 * 4)?, gbeta: z(mm * GDN_NV * 4)?, gy: z(mm * GDN_VDIM * 2)?,
            gdn_ents, n_gdn,
            attn_ents, n_attn, tree_meta: z(1024)?,
            tk_tmp_i: z(vcap * 64 * 64 * 4)?, tk_tmp_v: z(vcap * 64 * 64 * 4)?,
            tk_out_i: z(vcap * 64 * 4)?, tk_out_v: z(vcap * 64 * 4)?, tkp: z((vcap * 64 * 8).max(H2_MAXNL * H2_K * 8))?,
            tk_hist: z(vcap * 256 * 4)?, tk_cnt: z(vcap * 4)?, tk_cv: z(vcap * 1024 * 4)?, tk_ci: z(vcap * 1024 * 4)?,
            h2_w: z(H2_MAXNL * H2_K * D)?, h2_s: z(H2_MAXNL * H2_K * (D / 32))?, h2_y: z(H2_MAXNL * H2_MAXNL * H2_K * 4)?,
            wy_w: z(wy_max_ch * GDN_NV * 64 * 128 * 2)?,
            wy_u: z(wy_max_ch * GDN_NV * 64 * 128 * 2)?,
            wy_a: z(wy_max_ch * GDN_NV * 64 * 64 * 2)?,
            wy_kdec: z(wy_max_ch * GDN_NV * 64 * 128 * 2)?,
            wy_qs: z(wy_max_ch * GDN_NV * 64 * 128 * 2)?,
            wy_gs: z(wy_max_ch * GDN_NV * 4)?,
            wy_meta: z((wy_max_ch * 7 + nslot * 3 + 32) * 4)?,
            wy_max_ch,
            wy_carry: z(GDN_NV * 128 * 128 * 4)?,
        };
        if env_bool("FERRITE_L2_PIN", false) {
            let max_l2 = self._d.attr(cuda::attr::MAX_PERSISTING_L2).max(0) as usize;
            let pin_sz = b.h.bytes.min(max_l2).min(16 << 20);
            if pin_sz > 0 {
                let _ = cuda::set_persisting_l2_size(pin_sz);
                let _ = self.s.set_l2_window(b.h.ptr, pin_sz, 1.0);
            }
        }
        let tails = z(nslot * 9 * SD * 2)?;
        let snap_tails = z(nsn * 9 * SD * 2)?;
        let mls = if self.mtp.is_some() {
            Some(LayerSlots {
                conv: None, st: None,
                kc: Some(z(nslot * maxpos * 512 * 2)?), vc: Some(z(nslot * maxpos * 512 * 2)?),
                ikc: Some(z(nslot * maxpos * 128 * 2)?), pooled: Some(z(nslot * (maxpos / 4) * 128 * 2)?),
                snap_conv: None, snap_st: None,
            })
        } else { None };
        let use_tc = env_bool("FERRITE_TC", true);
        let use_graph = env_bool("FERRITE_GRAPH", true) && std::env::var("FERRITE_PROF").is_err();
        let tc = if use_tc {
            let mut t = crate::tc::Tc::load()?;
            t.skp_bytes = skp_bytes;
            if t.bf16out {
                let d = z(mm * MOE_TOPK * D * 2)?;
                t.dn_bf = d.ptr;
                t.dn_bf_buf = Some(d);
            }
            if t.gx.gx3.get() != 0 {
                // pf-dense FERRITE_GX3: stage-blocked copies of the prefill MXFP8 dense weights, built once here
                let mut v: Vec<(u64, u64, usize, usize)> = vec![];
                for l in &self.layers {
                    let mut ls: Vec<&Lin> = vec![&l.sg, &l.su, &l.sd];
                    match &l.mix { Mix::Gdn { qkv, z, out, .. } => ls.extend([qkv, z, out]), Mix::Attn { q, k, v: vv, o, .. } => ls.extend([q, k, vv, o]) }
                    for li in ls { if li.fmt == crate::tc::MX8 && t.gx.gx3_ok(&[(li.w, li.sc, li.ws2, li.n, 0, 0)], li.k) { v.push((li.w, li.sc, li.n, li.k)); } }
                }
                let by = t.gx.prebuild_w(&v, &self.s)?;
                // operand scratch for the largest pass (8: K = 2048 activations, 9: K = 4096 mix_out operand)
                // (touched now: the first GPU write to fresh unified memory pays page faults, ~40 ms in the first chunk)
                for (bi, kk) in [(8usize, 2048usize), (9, 4096)] {
                    let by = crate::tc::Gx::blk_bytes(mm, kk);
                    let p = t.gx.scratch(bi, by, &self.s)?;
                    crate::cuda::zero_async(p, by, &self.s)?;
                }
                self.s.sync()?;
                eprintln!("[gx3] stage-blocked dense weights: {} matrices, {:.2} GiB", v.len(), by as f64 / (1u64 << 30) as f64);
            }
            Some(t)
        } else { None };
        self.bat = Some(Batch {
            _m: m, _mx: mx, k, mmax, vcap, qsa_b, nslot, maxpos, ls, tails, hist: vec![[EOS, EOS]; nslot], b,
            h_meta: Pinned::new(mm * 7 * 4 + 64)?,
            h_pids: Pinned::new(mm * 16 * 4 + 64)?,
            h_cseg: Pinned::new((vcap * 12 + 64) * env_usize("FERRITE_CSEG_RING", 8).clamp(1, 64))?,
            cseg_ring: env_usize("FERRITE_CSEG_RING", 8).clamp(1, 64), cseg_ix: std::cell::Cell::new(0),
            h_pend_gdn: Pinned::new(nslot * 8 + 64)?,
            pend_gdn: vec![(0, 0); nslot],
            gbuf_cur: 0,
            pend_gdn_buf: 0,
            lazy_gdn: env_bool("FERRITE_GDN_LAZY", true),
            h_tree_meta: Pinned::new(1024)?,
            h_amax: Pinned::new(vcap * 4 + 64)?,
            h_margin: Pinned::new(vcap * 4 + 64)?,
            last_nl: std::cell::Cell::new(0),
            logits_fp4: std::cell::Cell::new(false),
            logits_bf16: std::cell::Cell::new(false),
            head_calls: std::cell::Cell::new(0),
            head_fallbacks: std::cell::Cell::new(0),
            h_tk_i: Pinned::new(vcap * 64 * 4 + 64)?,
            h_tk_v: Pinned::new(vcap * 64 * 4 + 64)?,
            h_tkp: Pinned::new((vcap * 64 * 8).max(H2_MAXNL * H2_K * 8) + 64)?,
            h_h2y: Pinned::new(H2_MAXNL * H2_MAXNL * H2_K * 4 + 64)?,
            head2: env_bool("FERRITE_HEAD2", true),
            h2_maxnl: env_usize("FERRITE_HEAD2_MAXNL", crate::tc::tiled_from() - 1).min(H2_MAXNL),
            h2_margin_g: std::env::var("FERRITE_HEAD2_MARGIN_G").ok().and_then(|x| x.parse().ok()).unwrap_or(4.0),
            h2_margin_s: std::env::var("FERRITE_HEAD2_MARGIN_S").ok().and_then(|x| x.parse().ok()).unwrap_or(2.7),
            h2_rows: std::cell::Cell::new(0), h2_top: Default::default(), h2_stats: std::cell::Cell::new((0, 0, 0)),
            want_tk: std::cell::Cell::new(false), tk_rows: std::cell::Cell::new(0),
            h_wy_meta: Pinned::new((wy_max_ch * 7 + nslot * 3 + 32) * 4)?,
            long_rows: 0, qsa, attn_tc,
            hc_perm: env_bool("FERRITE_HC_UPPERM", true),
            gdn_scan_min: if env_bool("FERRITE_GDN_SCAN", true) { env_usize("FERRITE_GDN_SCAN_MIN", 1) } else { usize::MAX },
            gdn_wy_min: if env_bool("FERRITE_GDN_WY", true) { env_usize("FERRITE_GDN_WY_MIN", 128) } else { usize::MAX },
            st_bytes,
            gdn_rowround: env_bool("FERRITE_GDN_ROWROUND", crate::tc::rowinv()),
            gdn_racefix: env_bool("FERRITE_GDN_RACEFIX", true),
            h2_self: env_bool("FERRITE_HEAD2_SELF", crate::tc::rowinv()),
            prof: std::env::var("FERRITE_PROF").ok().map(|_| std::cell::RefCell::new((Instant::now(), vec![], 0))),
            last_seg: vec![], last_toks: vec![], pre_hist: vec![], last_verify: false,
            snap_tails, snap_hist: vec![[EOS, EOS]; nsn], mls, tc,
            ent: z((MOE_NE + mm * MOE_TOPK / 16 + 1) * 12)?, nexp: z(16)?, prs: z(mm * MOE_TOPK * 4)?,
            graphs: if use_graph { Some(Default::default()) } else { None },
            tgraphs: if use_graph { Some(Default::default()) } else { None },
            mgraphs: if use_graph { Some(Default::default()) } else { None },
            graph_max: env_usize("FERRITE_GRAPH_MAX", 64),
            loop_save: if !self.loop_marks.is_empty() { Some(z(mm * SD * 2)?) } else { None },
            reset_async: env_bool("FERRITE_RESET_ASYNC", false),
            slot_clean: vec![true; nslot],
            chunk_async: env_bool("FERRITE_CHUNK_ASYNC", false),
            meta_ev: cuda::Event::new()?,
            in_flight: std::cell::Cell::new(false),
        });
        let spec_env = std::env::var("FERRITE_SPEC").unwrap_or_else(|_| {
            if std::path::Path::new(&crate::dflash::default_dflash_dir()).exists() { "dflash2".into() } else { String::new() }
        });
        if spec_env == "dflash2" {
            let dir = std::env::var("FERRITE_DFLASH_DIR").unwrap_or_else(|_| crate::dflash::default_dflash_dir());
            let bsz = env_usize("FERRITE_DF_BLOCK", 10).clamp(2, 12);
            let lm_bf16 = self._w.ptr("lm_head.weight");
            self.dflash = Some(crate::dflash::DFlash2::load(&dir, nslot, maxpos, mmax, bsz, lm_bf16, &self.s)?);
        }
        Ok(())
    }

    fn flush_pend_gdn(&mut self, keep_slots: Option<&[bool]>) -> R<()> {
        let mut cseg: Vec<i32> = Vec::new();
        let pend_buf;
        {
            let bt = self.bat.as_mut().ok_or("batch not enabled")?;
            pend_buf = bt.pend_gdn_buf;
            for sl in 0..bt.nslot {
                let (r0, n) = bt.pend_gdn[sl];
                if n > 0 && keep_slots.map(|k| !k[sl]).unwrap_or(true) {
                    cseg.extend_from_slice(&[r0, n, sl as i32]);
                    bt.pend_gdn[sl] = (0, 0);
                }
            }
        }
        if cseg.is_empty() { return Ok(()); }
        let bt = self.bat.as_ref().unwrap();
        let b = &bt.b;
        if b.n_gdn == 0 { return Ok(()); }
        unsafe {
            // The copy is asynchronous: it reads the pinned buffer when the stream gets to it. Two commits (or a commit and a
            // pending-GDN flush) with queued work ahead of them used to share one staging buffer, so the first commit could run
            // with the second one's segments (seen after a drafter absorb: the prompt was committed with the wrong rows).
            // FERRITE_CSEG_RING staging slots (default 8, 1 = old) are used in turn; every pass ends with a stream sync.
            let hp = bt.h_cseg.ptr.add((bt.cseg_ix.get() % bt.cseg_ring) * (bt.vcap * 12 + 64));
            bt.cseg_ix.set(bt.cseg_ix.get() + 1);
            std::ptr::copy_nonoverlapping(cseg.as_ptr() as *const u8, hp, cseg.len() * 4);
            cuda::htod_async(b.cseg.ptr, hp, cseg.len() * 4, &self.s)?;
        }
        let ns = (cseg.len() / 3) as u32;
        let (cs, mmx_i, ents_p, ng_i) = (b.cseg.ptr, bt.vcap as i32, b.gdn_ents.ptr, b.n_gdn as i32);
        let (gb_p, db_p, kb_p) = if pend_buf == 0 {
            (b.gbuf.ptr, b.dbuf.ptr, b.kbuf.ptr)
        } else {
            (b.gbuf2.ptr, b.dbuf2.ptr, b.kbuf2.ptr)
        };
        let rr_i = bt.gdn_rowround as i32;
                launch2(&bt.k.gcommit_all, (GDN_NV as u32, 4 * (b.n_gdn as u32) * ns), 128, 0, &self.s, &mut args![ents_p, ng_i, gb_p, db_p, kb_p, mmx_i, cs, rr_i])?;
        Ok(())
    }

    pub fn reset_slot(&mut self, slot: usize) -> R<()> {
        if self.bat.as_ref().map(|b| b.reset_async).unwrap_or(false) {
            let bt = self.bat.as_mut().unwrap();
            bt.pend_gdn[slot] = (0, 0);
            bt.hist[slot] = [EOS, EOS];
            if bt.slot_clean[slot] { return Ok(()); }
            let stb = bt.st_bytes;
            let s = &self.s;
            for l in &bt.ls {
                if let Some(c) = &l.conv { cuda::zero_async(c.ptr + (slot * 3 * SD * 2) as u64, 3 * SD * 2, s)?; }
                if let Some(st) = &l.st { cuda::zero_async(st.ptr + (slot * GDN_NV * 128 * 128 * stb) as u64, GDN_NV * 128 * 128 * stb, s)?; }
            }
            cuda::zero_async(bt.tails.ptr + (slot * 9 * SD * 2) as u64, 9 * SD * 2, s)?;
            bt.slot_clean[slot] = true;
            return Ok(());
        }
        if let Some(bt) = self.bat.as_mut() { bt.slot_clean[slot] = true; }
        self.s.sync()?;
        let bt = self.bat.as_mut().ok_or("batch not enabled")?;
        bt.pend_gdn[slot] = (0, 0);
        let stb = bt.st_bytes;
        for l in &bt.ls {
            if let Some(c) = &l.conv { c.zero_range(slot * 3 * SD * 2, 3 * SD * 2)?; }
            if let Some(s) = &l.st { s.zero_range(slot * GDN_NV * 128 * 128 * stb, GDN_NV * 128 * 128 * stb)?; }
        }
        bt.tails.zero_range(slot * 9 * SD * 2, 9 * SD * 2)?;
        bt.hist[slot] = [EOS, EOS];
        self._d.sync()?;
        Ok(())
    }

    pub fn snapshot_slot(&mut self, slot: usize, save: bool) -> R<()> { self.snapshot_at(slot, slot, save, false) }

    /// Extra snapshot `j` of a slot (lab: several resume points per slot). Index space after the nslot main ones.
    pub fn snapshot_slot_x(&mut self, slot: usize, j: usize, save: bool) -> R<()> {
        let n = self.bat.as_ref().ok_or("batch not enabled")?.nslot;
        self.snapshot_at(slot, n + slot * xsnap() + j, save, true)
    }

    fn snapshot_at(&mut self, slot: usize, sidx: usize, save: bool, only: bool) -> R<()> {
        if save {
            // An extra snapshot is taken between passes, while other slots may be mid-decode: their deferred updates must
            // stay deferred (flushing them early changes their rounding path, and with it their output).
            if only { let n = self.bat.as_ref().ok_or("batch not enabled")?.nslot; let keep: Vec<bool> = (0..n).map(|i| i != slot).collect(); self.flush_pend_gdn(Some(&keep))?; }
            else { self.flush_pend_gdn(None)?; }
        }
        let bt = self.bat.as_mut().ok_or("batch not enabled")?;
        if !save { bt.pend_gdn[slot] = (0, 0); bt.slot_clean[slot] = false; }
        let cp = |live: &DBuf, snap: &DBuf, unit: usize| -> R<()> {
            let (lo, so) = ((slot * unit) as u64, (sidx * unit) as u64);
            let (src, dst) = if save { (live.ptr + lo, snap.ptr + so) } else { (snap.ptr + so, live.ptr + lo) };
            Ok(cuda::copy_d2d(dst, src, unit, &self.s)?)
        };
        let stb = bt.st_bytes;
        for l in &bt.ls {
            if let (Some(c), Some(sc)) = (&l.conv, &l.snap_conv) { cp(c, sc, 3 * SD * 2)?; }
            if let (Some(st), Some(ss)) = (&l.st, &l.snap_st) { cp(st, ss, GDN_NV * 128 * 128 * stb)?; }
        }
        cp(&bt.tails, &bt.snap_tails, 9 * SD * 2)?;
        if save { bt.snap_hist[sidx] = bt.hist[slot]; } else { bt.hist[slot] = bt.snap_hist[sidx]; }
        Ok(())
    }

    fn ple_ids(ple: &Ple, hist: &mut [i64; 2], tok: u32) -> [i32; 16] {
        let seq = [hist[0], hist[1], tok as i64];
        let p = 2usize;
        let before = (0..p).rev().find(|&q| seq[q] == EOS).map(|q| q as i64).unwrap_or(-1);
        let inseg = p as i64 - (before + 1);
        let sh = |s: usize| if inseg >= s as i64 { seq[p - s] } else { EOS };
        let (t0, t1, t2) = (sh(0), sh(1), sh(2));
        let m = ple.mult;
        let mix2 = t0.wrapping_mul(m[0]) ^ t1.wrapping_mul(m[1]);
        let mix3 = mix2 ^ t2.wrapping_mul(m[2]);
        let mut out = [0i32; 16];
        for hd in 0..16 {
            let mixv = if hd < 8 { mix2 } else { mix3 };
            out[hd] = (mixv.rem_euclid(ple.size[hd]) + ple.off[hd]) as i32;
        }
        *hist = [hist[1], tok as i64];
        out
    }
    fn ple_row(ple: &Ple, view: &View, hist: &mut [i64; 2], tok: u32, emb: &mut [u16]) {
        let ids = Self::ple_ids(ple, hist, tok);
        for hd in 0..16 {
            let id = ids[hd] as usize;
            let (sh_i, row) = (id / PLE_SHARD_ROWS, id % PLE_SHARD_ROWS);
            let (file, woff) = ple.shards[sh_i];
            let bytes = &view.maps[file].bytes()[woff + row * PLE_HD..woff + row * PLE_HD + PLE_HD];
            for j in 0..PLE_HD {
                emb[hd * PLE_HD + j] = f32_to_bf16(e4m3_to_f32(bytes[j]) * ple.g);
            }
        }
    }

    fn tap(&self, vi: usize, name: &str, ptr: u64, stride: usize, n: usize, kind: u8) -> R<()> {
        let Some(row) = taps_row() else { return Ok(()) };
        self.s.sync()?;
        if row == usize::MAX - 1 {
            // all-rows mode: one FNV hash per row of the last pass
            let m = self.bat.as_ref().unwrap().last_toks.len();
            let mut raw = vec![0u8; m * stride];
            unsafe { cuda::dtoh_raw(raw.as_mut_ptr(), ptr, m * stride)?; }
            let mut v = Vec::with_capacity(m * 8);
            for r in 0..m {
                let mut h = 0xcbf29ce484222325u64;
                for c in raw[r * stride..r * stride + n].chunks(8) { let mut w = [0u8; 8]; w[..c.len()].copy_from_slice(c); h ^= u64::from_le_bytes(w); h = h.wrapping_mul(0x100000001b3); }
                v.extend_from_slice(&h.to_le_bytes());
            }
            TAPS.with(|t| t.borrow_mut().as_mut().unwrap().1.push((format!("L{vi:02} {name}"), 9, v)));
            return Ok(());
        }
        let mut v = vec![0u8; n];
        unsafe { cuda::dtoh_raw(v.as_mut_ptr(), ptr + (row * stride) as u64, n)?; }
        TAPS.with(|t| t.borrow_mut().as_mut().unwrap().1.push((format!("L{vi:02} {name}"), kind, v)));
        Ok(())
    }
    fn mark(&self, name: &'static str) -> R<()> {
        let Some(p) = &self.bat.as_ref().unwrap().prof else { return Ok(()) };
        self.s.sync()?;
        let mut p = p.borrow_mut();
        let dt = p.0.elapsed().as_secs_f64();
        if let Some(e) = p.1.iter_mut().find(|e| e.0 == name) { e.1 += dt; e.2 += 1; } else { p.1.push((name, dt, 1)); }
        p.0 = Instant::now();
        Ok(())
    }
    /// FERRITE_SUBPROF=1 (with FERRITE_PROF=1): extra marks inside the HC strip / mix_wb stages (measurement only)
    fn smark(&self, name: &'static str) -> R<()> { if subprof() { self.mark(name) } else { Ok(()) } }
    pub fn prof_report(&self) -> Option<String> {
        let p = self.bat.as_ref()?.prof.as_ref()?;
        let mut p = p.borrow_mut();
        if p.2 == 0 { return None; }
        let tot: f64 = p.1.iter().map(|e| e.1).sum();
        let mut s = format!("prof {} passes, {:.2} ms/pass:", p.2, tot * 1e3 / p.2 as f64);
        let mut v = p.1.clone(); v.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
        for e in v { s += &format!(" {} {:.2}", e.0, e.1 * 1e3 / p.2 as f64); }
        p.1.clear(); p.2 = 0;
        Some(s)
    }

    fn plan(&self, n: usize, k: usize) -> (usize, usize) {
        let nosplit = env_bool("FERRITE_SPLITK", true) == false;
        let mut ks = 1usize;
        let m = self.bat.as_ref().unwrap().mmax;
        if !nosplit {
            let nb = |ks: usize| ((n + 31) / 32) * ks;
            for c in 1..=(k / 256) {
                if k % (c * 256) != 0 || c * m * n * 4 > 16 << 20 { continue; }
                ks = c;
                if nb(c) >= 96 { break; }
            }
        }
        (pick_mt(k / ks), ks)
    }
    fn skred(&self, ks: usize, m: usize, n: usize, y: u64, ldy: usize, scale: f32) -> R<()> {
        let bt = self.bat.as_ref().unwrap();
        let (p, ks_, m_, n_, ldy_) = (bt.b.skp.ptr, ks as i32, m as i32, n as i32, ldy as i32);
        launch(&bt.k.skred, ((m * n + 255) / 256) as u32, 256, 0, &self.s, &mut args![p, ks_, m_, n_, y, ldy_, scale])
    }
    fn gbf(&self, w: u64, x: u64, ldx: usize, y: u64, ldy: usize, n: usize, k: usize, m: usize) -> R<()> {
        let bt = self.bat.as_ref().unwrap();
        if let Some(tc) = &bt.tc { return tc.dense(crate::tc::BF16, w, 0, 1.0, x, ldx, y, ldy, n, k, m, 4 * bt.mmax, bt.b.skp.ptr, &self.s); }
        let (mt, ks) = self.plan(n, k);
        let yy = if ks > 1 { bt.b.skp.ptr } else { y };
        let (ldx_, ldy_, n_, k_, m_) = (ldx as i32, ldy as i32, n as i32, k as i32, m as i32);
        unsafe { bt.k.bf[mt_idx(mt)].launch((((n + 31) / 32) as u32, ((m + mt - 1) / mt) as u32, ks as u32), (256, 1, 1), (mt * (k / ks) * 2) as u32, self.s.s, &mut args![w, x, ldx_, yy, ldy_, n_, k_, m_])?; }
        if ks > 1 { self.skred(ks, m, n, y, ldy, 1.0)?; }
        Ok(())
    }
    /// kernel-family class of the following GEMM calls (see Tc::warp_w_maxm): 1 warp-streaming stage, 2 tensor-core stage, 0 legacy
    fn kcls(&self, c: u8) { if let Some(tc) = self.bat.as_ref().and_then(|b| b.tc.as_ref()) { tc.cls.set(c); } }
    fn glin(&self, l: &Lin, x: u64, ldx: usize, y: u64, ldy: usize, m: usize) -> R<()> {
        let bt = self.bat.as_ref().unwrap();
        if let Some(tc) = &bt.tc { return tc.dense(l.fmt, l.w, l.sc, l.ws2, x, ldx, y, ldy, l.n, l.k, m, 4 * bt.mmax, bt.b.skp.ptr, &self.s); }
        if l.fmt == crate::tc::BF16 { return self.gbf(l.w, x, ldx, y, ldy, l.n, l.k, m); }
        if l.fmt == crate::tc::FP4 {
            let (mt, ks) = self.plan(l.n, l.k);
            let yy = if ks > 1 { bt.b.skp.ptr } else { y };
            let (w, sc, ws2, ldx_, ldy_, n_, k_, m_) = (l.w, l.sc, l.ws2, ldx as i32, ldy as i32, l.n as i32, l.k as i32, m as i32);
            unsafe { bt.k.fp4[mt_idx(mt)].launch((((l.n + 31) / 32) as u32, ((m + mt - 1) / mt) as u32, ks as u32), (256, 1, 1), (mt * (l.k / ks) * 2) as u32, self.s.s, &mut args![w, sc, ws2, x, ldx_, yy, ldy_, n_, k_, m_])?; }
            if ks > 1 { self.skred(ks, m, l.n, y, ldy, l.ws2)?; }
            return Ok(());
        }
        Err("MXFP8 requires FERRITE_TC=1".into())
    }
    fn gmulti(&self, fmt: usize, mats: &[(u64, u64, f32, usize, u64, usize)], x: u64, ldx: usize, k: usize, m: usize) -> R<()> {
        let bt = self.bat.as_ref().unwrap();
        if let Some(tc) = &bt.tc {
            if env_bool("FERRITE_TC_MULTI", true) {
                return tc.multi(fmt, mats, x, ldx, k, m, 4 * bt.mmax, bt.b.skp.ptr, &self.s);
            }
        }
        for &(w, ws, ws2, n, y, ldy) in mats {
            let l = Lin { fmt, n, k, w, sc: ws, ws2, _own: vec![] };
            self.glin(&l, x, ldx, y, ldy, m)?;
        }
        Ok(())
    }

    fn gmulti_mix(&self, mats: &[(usize, u64, u64, f32, usize, u64, usize)], x: u64, ldx: usize, k: usize, m: usize) -> R<()> {
        let bt = self.bat.as_ref().unwrap();
        if let Some(tc) = &bt.tc {
            if env_bool("FERRITE_TC_MULTI", true) {
                return tc.multi_mix(mats, x, ldx, k, m, 4 * bt.mmax, bt.b.skp.ptr, &self.s);
            }
        }
        for &(fmt, w, ws, ws2, n, y, ldy) in mats {
            let l = Lin { fmt, n, k, w, sc: ws, ws2, _own: vec![] };
            self.glin(&l, x, ldx, y, ldy, m)?;
        }
        Ok(())
    }

    fn hc_read_b(&self, hc: &Hc, inj: u64, m: usize, skip_norm: bool, skip_inject: bool, rinv: bool) -> R<()> {
        let bt = self.bat.as_ref().unwrap(); let b = &bt.b; let mm = m as u32;
        let (h, nw, nr) = (b.h.ptr, hc.norm, b.normed.ptr);
        if rinv {
            // FERRITE_MEMX bit 1: normed was not stored by the write-back; both HC GEMMs rebuild it from h, rinv and the norm weights
            let (tc, x) = (bt.tc.as_ref().unwrap(), hc.mx.as_ref().unwrap());
            let rv = b.rinv.ptr;
            tc.hc_down_h(x.0.ptr, x.1.ptr, h, rv, nw, b.dn.ptr, HC_DN, m, &self.s)?;
            self.mark("hcr_down")?;
            let (dn, a256) = (b.dn.ptr, b.act256.ptr);
            if hc.inject != 0 && !skip_inject { return Err("memx: inject must come from the write-back".into()); }
            let xs_p = a256 + (m * HC_R) as u64;
            launch(&bt.k.hc_act_mx8, mm, HC_R as u32, 0, &self.s, &mut args![dn, a256, xs_p])?;
            self.mark("hcr_act")?;
            return tc.upmix_h_pq(x.2.ptr, x.3.ptr, a256, xs_p, m, h, rv, nw, b.mixed.ptr, &self.s);
        }
        if !skip_norm {
            launch2(&bt.k.hc_norm, (4, mm), 1024, 0, &self.s, &mut args![h, nw, nr])?;
            self.mark("hcr_norm")?;
        }
        let mx = match (&bt.tc, &hc.mx) { (Some(tc), Some(x)) => Some((tc, x)), _ => None };
        let need_inj = hc.inject != 0 && !skip_inject;
        let (dn, a256) = (b.dn.ptr, b.act256.ptr);
        let injp: u64 = if need_inj { inj } else { 0 };
        let mut did_act = false;
        if let Some((tc, x)) = mx {
            if m < 64 && tc.hc_down_act_decode(x.0.ptr, x.1.ptr, hc.inject, nr, m, dn, a256, injp, b.skp.ptr, &self.s)? {
                did_act = true;
            } else if need_inj && m >= 64 {
                tc.dense(crate::tc::MX8, x.0.ptr, x.1.ptr, 1.0, nr, SD, dn, HC_DN, HC_R, SD, m, 4 * bt.mmax, b.skp.ptr, &self.s)?;
                let iw = hc.inject;
                launch(&bt.k.hc_inject, mm, 256, 0, &self.s, &mut args![iw, nr, dn])?;
            } else if need_inj {
                tc.multi_mix(&[
                    (crate::tc::MX8, x.0.ptr, x.1.ptr, 1.0, HC_R, dn, HC_DN),
                    (crate::tc::BF16, hc.inject, 0, 1.0, 4, dn + (HC_R * 4) as u64, HC_DN),
                ], nr, SD, SD, m, 4 * bt.mmax, b.skp.ptr, &self.s)?;
            } else {
                tc.dense(crate::tc::MX8, x.0.ptr, x.1.ptr, 1.0, nr, SD, dn, HC_DN, HC_R, SD, m, 4 * bt.mmax, b.skp.ptr, &self.s)?;
            }
        } else if need_inj {
            self.gmulti(crate::tc::BF16, &[(hc.down, 0, 1.0, HC_R, dn, HC_DN), (hc.inject, 0, 1.0, 4, dn + (HC_R * 4) as u64, HC_DN)], nr, SD, SD, m)?;
        } else {
            self.gbf(hc.down, nr, SD, dn, HC_DN, HC_R, SD, m)?;
        }
        self.mark("hcr_down")?;
        if !did_act {
            launch(&bt.k.hc_act, mm, HC_R as u32, 0, &self.s, &mut args![dn, a256, injp])?;
        }
        self.mark("hcr_act")?;
        if let (Some((tc, x)), true) = (mx, bt.hc_perm) {
            return tc.upmix(crate::tc::MX8, x.2.ptr, x.3.ptr, a256, m, nr, b.mixed.ptr, &self.s);
        }
        if let (Some(tc), Some(up_bf)) = (&bt.tc, &hc.up_perm_bf) {
            return tc.upmix(crate::tc::BF16, up_bf.ptr, 0, a256, m, nr, b.mixed.ptr, &self.s);
        }
        if let Some((tc, x)) = mx {
            tc.dense(crate::tc::MX8, x.2.ptr, x.3.ptr, 1.0, a256, HC_R, b.up.ptr, SD, SD, HC_R, m, 4 * bt.mmax, b.skp.ptr, &self.s)?;
        } else {
            self.gbf(hc.up, a256, HC_R, b.up.ptr, SD, SD, HC_R, m)?;
        }
        let (up, mxd) = (b.up.ptr, b.mixed.ptr);
        launch2(&bt.k.hc_mix, ((D / 256) as u32, mm), 256, 0, &self.s, &mut args![up, nr, mxd])
    }

    fn wb_moe_b(&self, m: usize, bf: bool, moe_acc: i32) -> R<()> {
        let bt = self.bat.as_ref().unwrap(); let b = &bt.b;
        let (h, nul, sl, wt, ns, inj, sd_bf) = (b.h.ptr, 0u64, b.dn_out.ptr, b.wts.ptr, if moe_acc < 0 { moe_acc } else { MOE_NSLOTS as i32 }, b.inj_m.ptr, b.sd_out.ptr);
        let sbp: u64 = if bf && moe_acc == 0 { bt.tc.as_ref().map(|t| t.dn_bf).unwrap_or(0) } else { 0 };
        launch2(&bt.k.hc_wb, ((D / 256) as u32, m as u32), 256, 0, &self.s, &mut args![h, nul, sl, wt, ns, inj, sbp, sd_bf])
    }
    fn wb_moe_norm_b(&self, m: usize, bf: bool, moe_acc: i32, next_nw: u64, next_inj_w: u64, next_inj_out: u64, rinv: bool) -> R<bool> {
        let bt = self.bat.as_ref().unwrap(); let b = &bt.b;
        let (h, nul, sl, wt, ns, inj, sd_bf, nr) = (b.h.ptr, 0u64, b.dn_out.ptr, b.wts.ptr, if moe_acc < 0 { moe_acc } else { MOE_NSLOTS as i32 }, b.inj_m.ptr, b.sd_out.ptr, b.normed.ptr);
        let sbp: u64 = if bf && moe_acc == 0 { bt.tc.as_ref().map(|t| t.dn_bf).unwrap_or(0) } else { 0 };
        if rinv {
            let rv = b.rinv.ptr;
            launch(&bt.k.hc_wb_rinv_v4, m as u32, 256, 0, &self.s, &mut args![h, nul, sl, wt, ns, inj, sbp, sd_bf, next_nw, rv, next_inj_w, next_inj_out])?;
            return Ok(next_inj_w != 0);
        }
        if m < 64 {
            launch2(&bt.k.hc_wb_norm_s4, (4, m as u32), 512, 0, &self.s, &mut args![h, nul, sl, wt, ns, inj, sbp, sd_bf, next_nw, nr])?;
            Ok(false)
        } else {
            launch(&bt.k.hc_wb_norm, m as u32, 1024, 0, &self.s, &mut args![h, nul, sl, wt, ns, inj, sbp, sd_bf, next_nw, nr, next_inj_w, next_inj_out])?;
            Ok(next_inj_w != 0)
        }
    }
    /// opt-pre3: HC down + act + up/mix for one strip with the row-tile kernels where FERRITE_HCF enables them
    #[allow(clippy::too_many_arguments)]
    fn hc_tail_strip(&self, hc: &Hc, h_p: u64, rv_p: u64, dn_p: u64, a256_p: u64, mix_p: u64, ms: usize, rs: &Stream, ovl: bool, pre: &str) -> R<()> {
        let bt = self.bat.as_ref().unwrap();
        let (tc, x) = (bt.tc.as_ref().unwrap(), hc.mx.as_ref().unwrap());
        let nw = hc.norm;
        let xs_p = a256_p + (ms * HC_R) as u64;
        let fr = hc.fr.as_ref();
        let sd = if pre == "m" { "m_down" } else { "s_down" };
        let mi = ms as i32;
        if let (Some(f), true) = (fr, hcf() & 1 != 0) {
            let dw = hcf_dw();
            // DW 2: 8 warps x 2 fragments (CTA = all 256 rows), 1: 8 x 1 (two CTAs per token tile), 16: 16 warps x 1 (512 threads)
            // 3: warp-specialised (8 mma + 4 quantiser warps, 384 threads)
            let (ki, tn, nth) = match dw { 1 => (1, 128, 256), 16 => (2, 256, 512), 3 => (3, 256, 384), _ => (0, 256, 256) };
            let k = &bt.k.hcf_dn[ki];
            let smem = (32 * tn * 4).max(2 * (32 * 144 + 128) + 512) as u32;
            let (wf, sf, nul, ldd) = (f.0.ptr, f.1.ptr, 0u64, HC_DN as i32);
            launch2(k, (((ms + 31) / 32) as u32, (256 / tn) as u32), nth, smem, rs, &mut args![wf, sf, h_p, rv_p, nw, mi, nul, ldd, a256_p, xs_p])?;
            if !ovl { self.smark(sd)?; }
        } else {
            tc.hc_down_h(x.0.ptr, x.1.ptr, h_p, rv_p, nw, dn_p, HC_DN, ms, rs)?;
            if !ovl { self.smark(sd)?; }
            launch(&bt.k.hc_act_mx8, ms as u32, HC_R as u32, 0, rs, &mut args![dn_p, a256_p, xs_p])?;
            if !ovl { self.smark(if pre == "m" { "m_act" } else { "s_act" })?; }
        }
        if let (Some(f), true) = (fr, hcg() & 1 != 0) {
            // pf-hc: stream-grouped up (weights permuted by hcg_perm_up at load), 2 CTAs/SM, epilogue in registers
            let smem = (2 * 16 * (272 + 8 + 528 + 16)) as u32;
            let g = env_usize("FERRITE_HCG_UG", 96).clamp(1, 1024) as u32;
            let (wf, sf) = (f.2.ptr, f.3.ptr);
            launch(&bt.k.hcg_up, g, 256, smem, rs, &mut args![wf, sf, a256_p, xs_p, mi, h_p, rv_p, nw, mix_p])?;
        } else if let (Some(f), true) = (fr, hcf() & 2 != 0) {
            let us = hcf_us();
            let (wf, sf) = (f.2.ptr, f.3.ptr);
            if us == 0 {
                let smem = (2 * (32 * 272 + 256 + 8192 + 512) + 2048 + 256) as u32; // = HU_SMEM
                let g = env_usize("FERRITE_HCF_UG", 96).clamp(1, 1024) as u32;
                launch(&bt.k.hcf_up[3], g, 256, smem, rs, &mut args![wf, sf, a256_p, xs_p, mi, h_p, rv_p, nw, mix_p])?;
            } else {
            let k = &bt.k.hcf_up[match us { 2 => 0, 8 => 2, _ => 1 }];
            let smem = (32 * 272 + 256 + 512) as u32;
            launch2(k, (((ms + 31) / 32) as u32, us as u32), 256, smem, rs, &mut args![wf, sf, a256_p, xs_p, mi, h_p, rv_p, nw, mix_p])?;
            }
        } else {
            tc.upmix_h_pq(x.2.ptr, x.3.ptr, a256_p, xs_p, ms, h_p, rv_p, nw, mix_p, rs)?;
        }
        if !ovl { self.smark(if pre == "m" { "m_up" } else { "s_up" })?; }
        Ok(())
    }
    /// L2-Resident HC Strip Execution (2026-12-12): runs wb -> hcr_down -> hc_act -> upmix_h in 1024-row strips (16 MiB of h!)
    /// so h stays 100% resident in GB10's 24 MiB L2 cache instead of streaming 64 MiB x 3 to/from DRAM!
    #[allow(clippy::too_many_arguments)]
    fn wb_hc_read_stripped(&self, is_moe: bool, moe_acc: i32, prev_inj: u64, hc: &Hc, next_inj_out: u64, m: usize, strip: usize) -> R<()> {
        let bt = self.bat.as_ref().unwrap(); let b = &bt.b;
        let tc = bt.tc.as_ref().unwrap();
        let sbp_base: u64 = if is_moe && moe_acc == 0 { tc.dn_bf } else { 0 };
        let ns: i32 = if !is_moe { 0 } else if moe_acc < 0 { moe_acc } else { MOE_NSLOTS as i32 };
        let (nw, inj_w) = (hc.norm, hc.inject);
        let strip = if strip == 0 { m } else { strip };
        let ovl = hc_ovl() & 1 != 0 && m > strip && (m + strip - 1) / strip < self.ovl_ev.len();
        for (si, r0) in (0..m).step_by(strip).enumerate() {
            let ms = (m - r0).min(strip);
            let h_p = b.h.ptr + (r0 * SD * 2) as u64;
            let rv_p = b.rinv.ptr + (r0 * 16) as u64;
            let dn_p = b.dn.ptr + (r0 * HC_DN * 4) as u64;
            let a256_p = b.act256.ptr + (r0 * HC_R * 2) as u64;
            let mix_p = b.mixed.ptr + (r0 * D * 2) as u64;
            let pinj_p = prev_inj + (r0 * 16) as u64;
            let ninj_p = if next_inj_out != 0 { next_inj_out + (r0 * 16) as u64 } else { 0u64 };
            if is_moe {
                let sl_p = b.dn_out.ptr + if moe_acc < 0 { (r0 * D * 4) as u64 } else { (r0 * MOE_NSLOTS * D * 4) as u64 };
                let wt_p = b.wts.ptr + (r0 * MOE_NSLOTS * 4) as u64;
                let sb_p = if sbp_base != 0 { sbp_base + (r0 * MOE_TOPK * D * 2) as u64 } else { 0u64 };
                let sd_p = b.sd_out.ptr + (r0 * D * 2) as u64;
                let nul = 0u64;
                launch(&bt.k.hc_wb_rinv_v4, ms as u32, 256, 0, &self.s, &mut args![h_p, nul, sl_p, wt_p, ns, pinj_p, sb_p, sd_p, nw, rv_p, inj_w, ninj_p])?;
            } else {
                let br_p = b.branch.ptr + (r0 * D * 2) as u64;
                let (nul, z0) = (0u64, 0i32);
                launch(&bt.k.hc_wb_rinv_v4, ms as u32, 256, 0, &self.s, &mut args![h_p, br_p, nul, nul, z0, pinj_p, nul, nul, nw, rv_p, inj_w, ninj_p])?;
            }
            let rs = if ovl { self.ovl_ev[si].record(&self.s)?; self.ovl_ev[si].wait_on(&self.s2)?; &self.s2 } else { self.smark("s_wb")?; &self.s };
            self.hc_tail_strip(hc, h_p, rv_p, dn_p, a256_p, mix_p, ms, rs, ovl, "s")?;
        }
        if ovl { let e = &self.ovl_ev[16]; e.record(&self.s2)?; e.wait_on(&self.s)?; }
        Ok(())
    }
    /// Fused mix_out + HC writeback + L2-resident HC read (eliminates branch DRAM round-trip + 40 wb_branch launches!)
    #[allow(clippy::too_many_arguments)]
    #[allow(clippy::too_many_arguments)]
    fn mix_wb_hc_read_stripped(&self, mo: &Lin, x_ptr: u64, k_dim: usize, prev_inj: u64, hc: &Hc, next_inj_out: u64, m: usize, strip: usize, prepacked: Option<(u64, u64)>) -> R<()> {
        let bt = self.bat.as_ref().unwrap(); let b = &bt.b;
        let tc = bt.tc.as_ref().unwrap();
        let (nw, inj_w) = (hc.norm, hc.inject);
        let fl = if mo.fmt == crate::tc::FP4 { 1 } else { 3 };
        // pf-dense FERRITE_GX3: stage-blocked operand + bulk-copy GEMM (same decision as the GDN post packer above)
        let use3 = fl == 3 && self.mix3_ok(mo, strip);
        let blk_rows = |r0: usize| (r0 / 128 * (k_dim / 64) * 8448) as u64;
        let (xq_all, xs_all) = if use3 {
            (if let Some(pp) = prepacked { pp.0 } else { tc.gx.pack_x3(x_ptr, k_dim, k_dim, m, 9, &self.s)? }, 0)
        } else if let (Some(pp), true) = (prepacked, fl == 3) {
            pp
        } else if fl == 1 {
            tc.gx.pack_nv4(x_ptr, k_dim, k_dim, m, 6, &self.s)?
        } else {
            tc.gx.pack_mx8(x_ptr, k_dim, k_dim, m, 0, &self.s)?
        };
        self.smark("m_pack")?;
        let fused_strip = env_bool("FERRITE_MIX_WB_STRIP", false);
        // opt-pre3 FERRITE_HCF bit 4: plain GEMM -> bf16 branch, then gemmwb's own epilogue per strip (bit-identical)
        let split = hcf() & 4 != 0 && fl == 3 && !fused_strip;
        let mut ss_split = 0u64;
        let split_strip_gemm = split && hcf() & 8 != 0;
        if split && !split_strip_gemm && use3 {
            tc.gx.dense3(&[(mo.w, mo.sc, mo.ws2, D, b.branch.ptr, D | crate::tc::BF16_OUT)], xq_all, k_dim, m, &self.s)?;
            self.smark("m_gemm")?;
        } else if split && !split_strip_gemm {
            tc.gx.dense(fl, &[(mo.w, mo.sc, mo.ws2, D, b.branch.ptr, D | crate::tc::BF16_OUT)], xq_all, xs_all, k_dim, m, &self.s)?;
            self.smark("m_gemm")?;
        }
        if split {
            ss_split = tc.gx.scratch(4, m * 20 * 4 * 16, &self.s)?;
        } else if !fused_strip {
            tc.gx.dense_mix_wb(fl, mo.w, mo.sc, mo.ws2, xq_all, xs_all, k_dim, m, b.h.ptr, prev_inj, nw, inj_w, b.rinv.ptr, next_inj_out, &self.s)?;
            self.smark("m_gemmwb")?;
        }
        let strip = if strip == 0 { m } else { strip };
        let ovl = (fused_strip || split) && hc_ovl() & 2 != 0 && m > strip && (m + strip - 1) / strip < self.ovl_ev.len();
        let (x_rb, xs_rb) = if fl == 1 { (k_dim / 2, k_dim / 16) } else { (k_dim, k_dim / 32) };
        for (si, r0) in (0..m).step_by(strip).enumerate() {
            let ms = (m - r0).min(strip);
            let h_p = b.h.ptr + (r0 * SD * 2) as u64;
            let rv_p = b.rinv.ptr + (r0 * 16) as u64;
            let dn_p = b.dn.ptr + (r0 * HC_DN * 4) as u64;
            let a256_p = b.act256.ptr + (r0 * HC_R * 2) as u64;
            let mix_p = b.mixed.ptr + (r0 * D * 2) as u64;
            if fused_strip {
                let xq_p = xq_all + (r0 * x_rb) as u64;
                let xs_p = xs_all + (r0 * xs_rb) as u64;
                let pinj_p = prev_inj + (r0 * 16) as u64;
                let ninj_p = next_inj_out + (r0 * 16) as u64;
                tc.gx.dense_mix_wb(fl, mo.w, mo.sc, mo.ws2, xq_p, xs_p, k_dim, ms, h_p, pinj_p, nw, inj_w, rv_p, ninj_p, &self.s)?;
                if !ovl { self.smark("m_gemmwb")?; }
            }
            if split_strip_gemm {
                // bit 8: the GEMM per strip too, so its bf16 branch strip is still in L2 for the epilogue (rows independent)
                if use3 {
                    tc.gx.dense3(&[(mo.w, mo.sc, mo.ws2, D, b.branch.ptr + (r0 * D * 2) as u64, D | crate::tc::BF16_OUT)], xq_all + blk_rows(r0), k_dim, ms, &self.s)?;
                } else {
                let (xq_p, xs_p) = (xq_all + (r0 * x_rb) as u64, xs_all + (r0 * xs_rb) as u64);
                tc.gx.dense(fl, &[(mo.w, mo.sc, mo.ws2, D, b.branch.ptr + (r0 * D * 2) as u64, D | crate::tc::BF16_OUT)], xq_p, xs_p, k_dim, ms, &self.s)?;
                }
                self.smark("m_gemm")?;
            }
            if split {
                let (br_p, pinj_p, ninj_p, ss_p, mi) = (b.branch.ptr + (r0 * D * 2) as u64, prev_inj + (r0 * 16) as u64, next_inj_out + (r0 * 16) as u64, ss_split + (r0 * 16 * 20 * 4) as u64, ms as i32);
                if hcg() & 2 != 0 {
                    // pf-hc FERRITE_HCG bit 2: epilogue + fin in one row-per-CTA kernel (same partials, same tile order)
                    launch(&bt.k.hcg_mixwb, ms as u32, 512, 0, &self.s, &mut args![br_p, mi, h_p, pinj_p, nw, inj_w, rv_p, ninj_p])?;
                } else {
                launch2(&bt.k.hcf_epi, (((ms + 7) / 8) as u32, 16), 256, 0, &self.s, &mut args![br_p, mi, h_p, pinj_p, nw, inj_w, ss_p])?;
                tc.gx.hc_fin(ss_p, ms, rv_p, ninj_p, &self.s)?;
                }
                self.smark("m_epi")?;
            }
            let rs = if ovl { self.ovl_ev[si].record(&self.s)?; self.ovl_ev[si].wait_on(&self.s2)?; &self.s2 } else { &self.s };
            self.hc_tail_strip(hc, h_p, rv_p, dn_p, a256_p, mix_p, ms, rs, ovl, "m")?;
        }
        if ovl { let e = &self.ovl_ev[16]; e.record(&self.s2)?; e.wait_on(&self.s)?; }
        Ok(())
    }
    /// pf-dense FERRITE_GX3: the mix_out GEMM of the split HC path (FERRITE_HCF bit 4) runs on a stage-blocked operand
    fn mix3_ok(&self, mo: &Lin, strip: usize) -> bool {
        let Some(tc) = self.bat.as_ref().and_then(|b| b.tc.as_ref()) else { return false };
        hcf() & 4 != 0 && !env_bool("FERRITE_MIX_WB_STRIP", false) && mo.fmt == crate::tc::MX8 && mo.n == D && (strip == 0 || strip % 128 == 0)
            && tc.gx.gx3_ready(&[(mo.w, mo.sc, mo.ws2, D, 0, 0)], mo.k)
    }
    fn wb_branch_norm_b(&self, m: usize, inj: u64, next_nw: u64, next_inj_w: u64, next_inj_out: u64, rinv: bool) -> R<bool> {
        let bt = self.bat.as_ref().unwrap(); let b = &bt.b;
        let (h, br, nul, z0, nr) = (b.h.ptr, b.branch.ptr, 0u64, 0i32, b.normed.ptr);
        if rinv {
            let rv = b.rinv.ptr;
            launch(&bt.k.hc_wb_rinv_v4, m as u32, 256, 0, &self.s, &mut args![h, br, nul, nul, z0, inj, nul, nul, next_nw, rv, next_inj_w, next_inj_out])?;
            return Ok(next_inj_w != 0);
        }
        if m < 64 {
            launch2(&bt.k.hc_wb_norm_s4, (4, m as u32), 512, 0, &self.s, &mut args![h, br, nul, nul, z0, inj, nul, nul, next_nw, nr])?;
            Ok(false)
        } else {
            launch(&bt.k.hc_wb_norm, m as u32, 1024, 0, &self.s, &mut args![h, br, nul, nul, z0, inj, nul, nul, next_nw, nr, next_inj_w, next_inj_out])?;
            Ok(next_inj_w != 0)
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn attn_rows(&self, qo: u64, kcp: u64, vcp: u64, qg: u64, pp: u64, ps: u64, maxpos: i32, gt: u64, selp: u64, ncp: u64, mm: u32) -> R<()> {
        let bt = self.bat.as_ref().unwrap(); let (kb, s) = (&bt.k, &self.s);
        if bt.attn_tc {
            let abl = attn_abl();
            let dm = crate::tc::tiled_from() as u32; // split-K decode attention below this row count (apart/aml hold 32 rows)
            if mm >= dm && abl != 0 {
                launch2(&kb.attn_tc_direct_abl, (2, mm), 128, 0, s, &mut args![qo, kcp, vcp, qg, pp, ps, maxpos, selp, ncp, gt, abl])?;
            } else if mm >= 64 && attnx() & 1 != 0 {
                launch2(&kb.attn_tc_direct_x2, (2, mm), 128, ATTN_X2_SMEM, s, &mut args![qo, kcp, vcp, qg, pp, ps, maxpos, selp, ncp, gt])?;
            } else if mm >= dm {
                launch2(&kb.attn_tc_direct, (2, mm), 128, 0, s, &mut args![qo, kcp, vcp, qg, pp, ps, maxpos, selp, ncp, gt])?;
            } else {
                let (pa, ml) = (bt.b.apart.ptr, bt.b.aml.ptr);
                // opt-fix FERRITE_ATTN_L2PF=D (default 0 = off): attn_tc_pf_b + L2 bulk prefetch D tiles ahead (bit-identical)
                // FERRITE_ATTN_X=1: attn_tc_l2_b (QSA indices staged in SMEM, zero-Q rows not stored); FERRITE_ATTN_L2PF=D adds the
                // L2 prefetch in passes of <= FERRITE_ATTN_L2PF_MAXM rows (default 8; more rows duplicate the requests)
                let (ax, d, dmax) = attn_x();
                let pfd = if mm as usize <= dmax { d } else { 0 } | if ax & 1 != 0 { 256 } else { 0 };
                if pfd > 0 {
                    unsafe { kb.attn_tc_l2.launch((16, 2, mm), (128, 1, 1), 0, s.s, &mut args![qo, kcp, vcp, pp, ps, maxpos, selp, ncp, pa, ml, pfd])?; }
                } else {
                    unsafe { kb.attn_tc.launch((16, 2, mm), (128, 1, 1), 0, s.s, &mut args![qo, kcp, vcp, pp, ps, maxpos, selp, ncp, pa, ml])?; }
                }
                launch2(&kb.attn_comb, (ATTN_NQ as u32, mm), 256, 0, s, &mut args![pa, ml, qg, pp, ncp, gt])?;
            }
        } else {
            launch2(&kb.attn, (ATTN_NQ as u32, mm), 256, 0, s, &mut args![qo, kcp, vcp, qg, pp, ps, maxpos, gt, selp, ncp])?;
        }
        Ok(())
    }

    pub fn forward(&mut self, rows: &[Row]) -> R<Vec<(usize, u32)>> { self.forward_v(rows, false) }

    pub fn forward_v(&mut self, rows: &[Row], verify: bool) -> R<Vec<(usize, u32)>> {
        let t_host0 = Instant::now();
        let m = rows.len();
        {
            let bt = self.bat.as_ref().ok_or("batch not enabled")?;
            if m == 0 || m > bt.mmax { return Err(format!("pass of {m} rows (max {})", bt.mmax).into()); }
            // the previous pass may still be queued: its uploads must have read the pinned staging buffers first
            if bt.in_flight.get() { bt.meta_ev.sync()?; bt.in_flight.set(false); }
        }
        let mut seg: Vec<i32> = vec![];
        let mut seen = vec![false; self.bat.as_ref().unwrap().nslot];
        for (i, r) in rows.iter().enumerate() {
            let bt = self.bat.as_ref().unwrap();
            if r.slot >= bt.nslot || r.pos >= bt.maxpos { return Err(format!("row {i}: slot {} pos {} out of range", r.slot, r.pos).into()); }
            if i == 0 || rows[i - 1].slot != r.slot {
                if seen[r.slot] { return Err("rows of a slot must be contiguous".into()); }
                seen[r.slot] = true;
                if i > 0 { let l = seg.len(); seg[l - 2] = i as i32; }
                seg.extend_from_slice(&[i as i32, 0, r.slot as i32]);
            } else if rows[i - 1].pos + 1 != r.pos { return Err("positions within a slot must be consecutive".into()); }
        }
        { let l = seg.len(); seg[l - 2] = m as i32; }
        let nseg = seg.len() / 3;
        {
            let bt = self.bat.as_mut().unwrap();
            bt.last_seg = (0..nseg).map(|i| (seg[3 * i] as usize, (seg[3 * i + 1] - seg[3 * i]) as usize, seg[3 * i + 2] as usize)).collect();
            for i in 0..nseg { bt.slot_clean[seg[3 * i + 2] as usize] = false; }
            bt.last_toks = rows.iter().map(|r| r.tok).collect();
            bt.pre_hist = bt.hist.clone();
            bt.last_verify = verify;
        }
        let vf = verify as i32;
        let lrows: Vec<i32> = rows.iter().enumerate().filter(|(_, r)| r.logits).map(|(i, _)| i as i32).collect();
        let mut meta: Vec<i32> = Vec::with_capacity(3 * m + lrows.len() + seg.len());
        meta.extend(rows.iter().map(|r| r.tok as i32));
        meta.extend(rows.iter().map(|r| r.pos as i32));
        meta.extend(rows.iter().map(|r| r.slot as i32));
        meta.extend(&lrows);
        meta.extend(&seg);
        let ple_gpu = self.ple.gtab != 0;
        let mut emb = vec![0u16; if ple_gpu { 0 } else { m * D }];
        let mut pids: Vec<i32> = Vec::with_capacity(if ple_gpu { m * 16 } else { 0 });
        {
            let bt = self.bat.as_mut().unwrap();
            for (i, r) in rows.iter().enumerate() {
                if r.pos >= 2052 { bt.long_rows += 1; }
                if ple_gpu { pids.extend_from_slice(&Self::ple_ids(&self.ple, &mut bt.hist[r.slot], r.tok)); }
                else { Self::ple_row(&self.ple, &self.view, &mut bt.hist[r.slot], r.tok, &mut emb[i * D..(i + 1) * D]); }
            }
        }
        let max_seg_len = (0..nseg).map(|i| (seg[3 * i + 1] - seg[3 * i]) as usize).max().unwrap_or(0);
        let use_wy = max_seg_len >= self.bat.as_ref().unwrap().gdn_wy_min;
        let can_lazy_gdn = {
            let bt = self.bat.as_ref().unwrap();
            bt.lazy_gdn && !use_wy && m >= bt.gdn_scan_min && env_bool("FERRITE_GDN_K4", true)
        };
        let mut use_lazy_gdn = false;
        if !can_lazy_gdn {
            self.flush_pend_gdn(None)?;
        } else if self.bat.as_ref().unwrap().pend_gdn.iter().any(|x| x.1 > 0) {
            let nslot = self.bat.as_ref().unwrap().nslot;
            let mut in_seg = vec![false; nslot];
            for i in 0..nseg { in_seg[seg[3 * i + 2] as usize] = true; }
            self.flush_pend_gdn(Some(&in_seg))?;
            let bt = self.bat.as_mut().unwrap();
            if bt.pend_gdn.iter().any(|x| x.1 > 0) {
                let mut pm = Vec::with_capacity(nslot * 2);
                for sl in 0..nslot {
                    let (r0, n) = bt.pend_gdn[sl];
                    pm.push(r0); pm.push(n);
                    if in_seg[sl] { bt.pend_gdn[sl] = (0, 0); }
                }
                unsafe {
                    std::ptr::copy_nonoverlapping(pm.as_ptr() as *const u8, bt.h_pend_gdn.ptr, pm.len() * 4);
                    cuda::htod_async(bt.b.pend_gdn.ptr, bt.h_pend_gdn.ptr, pm.len() * 4, &self.s)?;
                }
                use_lazy_gdn = true;
            }
        }
        {
            let bt = self.bat.as_mut().unwrap();
            bt.gbuf_cur = if use_lazy_gdn { bt.pend_gdn_buf ^ 1 } else { 0 };
        }
        let bt = self.bat.as_ref().unwrap();
        let b = &bt.b;
        let cur_gbuf = bt.gbuf_cur;
        let pend_gbuf = bt.pend_gdn_buf;
        let (gbuf_base, dbuf_base, kbuf_base) = if cur_gbuf == 0 {
            (b.gbuf.ptr, b.dbuf.ptr, b.kbuf.ptr)
        } else {
            (b.gbuf2.ptr, b.dbuf2.ptr, b.kbuf2.ptr)
        };
        let (pgbuf_base, pdbuf_base, pkbuf_base) = if pend_gbuf == 0 {
            (b.gbuf.ptr, b.dbuf.ptr, b.kbuf.ptr)
        } else {
            (b.gbuf2.ptr, b.dbuf2.ptr, b.kbuf2.ptr)
        };
        unsafe {
            std::ptr::copy_nonoverlapping(meta.as_ptr() as *const u8, bt.h_meta.ptr, meta.len() * 4);
            cuda::htod_async(b.meta.ptr, bt.h_meta.ptr, meta.len() * 4, &self.s)?;
            if ple_gpu {
                std::ptr::copy_nonoverlapping(pids.as_ptr() as *const u8, bt.h_pids.ptr, pids.len() * 4);
                cuda::htod_async(b.pids.ptr, bt.h_pids.ptr, pids.len() * 4, &self.s)?;
            } else {
                b.emb.upload(&emb)?;
                self._d.sync()?;
            }
        }
        let mp = b.meta.ptr;
        let (p_ids, p_pos, p_slot, p_lr, p_seg) = (
            mp, mp + 4 * m as u64, mp + 8 * m as u64, mp + 12 * m as u64, mp + 12 * m as u64 + 4 * lrows.len() as u64
        );
        let mut wy_nch = 0usize;
        let mut p_wy_ch = 0u64;
        let mut p_wy_sc = 0u64;
        let wy_wave = env_usize("FERRITE_WY_WAVE", 6).max(1);
        // FP16 GDN state rounding interval of the single-segment prefill WY path, in 64-row chunks from the pass start (the old
        // code rounded at every wave boundary, so the output depended on FERRITE_WY_WAVE; 6 = the old default-wave numerics).
        let wy_rnd = env_usize("FERRITE_WY_RND", 6) as i32;
        // FERRITE_GDN_FAST bit mask (prefill only): 1 parallel logf, 2 vector glue in prep, 4 interleaved mma in prep, 8 recur glue, 16 gdn_pre fused into prep, 32 interleaved inversion chains, 64 4-wide conv,
        // 128 recurrence of wave w overlapped with prep of wave w+1 (two alternating wave buffer sets)
        let gfast = if verify { 0 } else { gdn_fast() };
        // FERRITE_MEMX bit mask (kernels at the end of fwdb.cu / gemmx.cu / tcg.cu): 1 normed is never stored (safe for verify too!)
        let mx_ = memx();
        let rinv_ok = mx_ & 1 != 0 && self.bat.as_ref().unwrap().hc_perm && self.bat.as_ref().unwrap().tc.as_ref().map(|t| t.hc_rinv_ok(m)).unwrap_or(false);
        let wy_f = gfast & (63 | 256);
        let mut wy_waves: Vec<(usize, usize, u64)> = Vec::new();
        if use_wy {
            let mut chs: Vec<i32> = Vec::new();
            let mut sch: Vec<i32> = Vec::with_capacity(3 * nseg);
            for si in 0..nseg {
                let (r0, r1, sl) = (seg[3 * si], seg[3 * si + 1], seg[3 * si + 2]);
                let cb = (chs.len() / 4) as i32;
                let mut cur = r0;
                while cur < r1 {
                    let cn = (r1 - cur).min(64);
                    chs.extend_from_slice(&[cur, cn, sl, wy_f as i32]);
                    cur += cn;
                }
                let ce = (chs.len() / 4) as i32;
                sch.extend_from_slice(&[cb, ce, sl]);
            }
            wy_nch = chs.len() / 4;
            assert!(wy_nch <= b.wy_max_ch);
            let mut wm = chs;
            let sc_off = wm.len();
            wm.extend_from_slice(&sch);
            // For !verify single-segment prefill, sub-batch WY into wy_wave-chunk waves (~13.5 MiB -> 100% L2-resident!)
            if !verify && nseg == 1 && wy_nch > wy_wave {
                let sl0 = seg[2];
                let mut c_off = 0usize;
                while c_off < wy_nch {
                    let cn_w = (wy_nch - c_off).min(wy_wave);
                    let w_sc_off = wm.len();
                    wm.extend_from_slice(&[0, cn_w as i32, sl0]);
                    wy_waves.push((c_off, cn_w, b.wy_meta.ptr + (w_sc_off * 4) as u64));
                    c_off += cn_w;
                }
            }
            unsafe {
                std::ptr::copy_nonoverlapping(wm.as_ptr() as *const u8, bt.h_wy_meta.ptr, wm.len() * 4);
                cuda::htod_async(b.wy_meta.ptr, bt.h_wy_meta.ptr, wm.len() * 4, &self.s)?;
            }
            p_wy_ch = b.wy_meta.ptr;
            p_wy_sc = b.wy_meta.ptr + (sc_off * 4) as u64;
        }
        // W-class stages stay on the streaming kernels only in single-slot passes (the shapes of greedy speculative decoding);
        // multi-slot passes keep the old selection by row count (their speed at 9..31 rows matters more than shape invariance)
        if self.bat.as_ref().unwrap().chunk_async { self.bat.as_ref().unwrap().meta_ev.record(&self.s)?; }
        let wcls: u8 = if nseg == 1 { 1 } else { 0 };
        let s = &self.s; let kb = &bt.k; let mm = m as u32; let ns = nseg as u32;
        let maxpos = bt.maxpos as i32;
        let any_long = rows.iter().any(|r| r.pos + 1 > 2051);
        let (e, h) = (self.embed, b.h.ptr);
        if let Some(p) = &bt.prof { p.borrow_mut().2 += 1; }
        self.mark("host")?;
        let nl = lrows.len();
        if verify && m > bt.vcap { return Err(format!("verify pass of {m} rows > vcap {}", bt.vcap).into()); }
        if nl > bt.vcap { return Err(format!("logits requested for {nl} rows > vcap {}", bt.vcap).into()); }
        // FP4 lm_head for the screen: the drafter's copy (same requant) or the model's own.
        let h4 = match (&self.lm_head_q2, &self.lm_head_fp4, &self.dflash) {
            (Some(l), _, _) => Some((l.fmt, l.w, l.sc, l.ws2)),
            (None, Some(l), _) => Some((l.fmt, l.w, l.sc, l.ws2)),
            (None, None, Some(df)) => df.head_fp4(),
            _ => None,
        };
        // FERRITE_HEAD2_SELF (default = FERRITE_ROWINV): without an FP4 head copy (FERRITE_SPEC=off) the exact head itself is the
        // screen, so the emitted logits still come from h2_rescore: the same arithmetic as in a speculative server. (The full
        // head GEMM and the re-score kernel add in different orders; after the bf16 rounding of logits that flips near-ties.)
        let h4 = if h4.is_none() && bt.h2_self && self.lm_head.fmt == crate::tc::MX8 { Some((self.lm_head.fmt, self.lm_head.w, self.lm_head.sc, self.lm_head.ws2)) } else { h4 };
        let head2 = bt.head2 && h4.is_some() && nl > 0 && nl <= bt.h2_maxnl && self.lm_head.fmt == crate::tc::MX8
            && bt.tc.as_ref().map(|t| nl <= t.small_m_max()).unwrap_or(false);
        let want_tk = !head2 && bt.want_tk.get() && nl > 0 && self.lm_head_fp4.is_none();
        let use_lg_bf16 = !head2 && !want_tk && nl >= 4;
        let seg_le8 = (0..nseg).all(|i| seg[3 * i + 1] - seg[3 * i] <= 8);
        let gkey = (m, nl, nseg | ((want_tk as usize) << 16) | ((head2 as usize) << 17) | ((seg_le8 as usize) << 18) | ((cur_gbuf & 1) << 19) | ((use_lazy_gdn as usize) << 20) | ((use_lg_bf16 as usize) << 21), any_long, verify);
        let (mut capturing, mut replayed) = (false, false);
        let cal_dir = std::env::var("FERRITE_CAL_DUMP").ok().filter(|v| !v.is_empty());
        let tapping = taps_row().is_some();
        // path choices below that depend on "being captured" must be the graphed ones while tapping
        let tap_cap = tapping && bt.graphs.is_some() && m <= bt.graph_max && !use_wy;
        if let Some(gs) = &bt.graphs {
            if m <= bt.graph_max && !use_wy && !tapping && cal_dir.is_none() {
                if let Some(g) = gs.borrow().get(&gkey) { s.launch_graph(g)?; replayed = true; }
                if !replayed && gs.borrow().len() < 512 { s.begin_capture()?; capturing = true; }
            }
        }
        if !replayed {
            launch2(&kb.embed, ((SD / 256) as u32, mm), 256, 0, s, &mut args![e, p_ids, h])?;
            if ple_gpu {
                let (gt, pi, g, em) = (self.ple.gtab, b.pids.ptr, self.ple.g, b.emb.ptr);
                launch2(&kb.pleg, (16, mm), PLE_HD as u32, 0, s, &mut args![gt, pi, g, em])?;
            }
            self.mark("embed")?;
            if tapping { self.tap(0, "00 embed.h", h, SD * 2, SD * 2, 0)?; }
            let mut pending = false;
            let mut pending_acc: i32 = 0;
            let hc_strip = env_usize("FERRITE_HC_STRIP", 1024);
            // FERRITE_PF_TAIL: no logits row and no reader of the final hidden state (MTP stash, taps, calibration dumps, loops)
            let tail_ok = pf_tail() & 1 != 0 && nl == 0 && !verify && !tapping && cal_dir.is_none() && self.mtp.is_none() && self.loop_marks.is_empty() && !self.keep_final && !(bt.graphs.is_some() && m <= bt.graph_max);
            let mut tail_done = false;
            for vi in 0..self.vl.len() {
                let tail_l = tail_ok && vi + 1 == self.vl.len();
                let wl = self.vl[vi];
                let l = &self.layers[wl]; let lsl = &bt.ls[vi];
                // Looped core with a damped update: materialize h at the pass boundaries and blend the extra pass in.
                if !self.loop_marks.is_empty() {
                    let (starts, ends) = (self.loop_marks.iter().any(|x| x.0 == vi), self.loop_marks.iter().find(|x| x.1 == vi).map(|x| x.2));
                    if (starts || ends.is_some()) && pending { self.wb_moe_b(m, true, pending_acc)?; pending = false; pending_acc = 0; }
                    if let Some(al) = ends {
                        let hp = b.h.ptr;
                        let svp = bt.loop_save.as_ref().ok_or("loop save buffer missing")?.ptr;
                        launch2(&kb.lerp, ((SD / 256) as u32, mm), 256, 0, s, &mut args![hp, svp, al])?;
                    }
                    if starts {
                        let svp = bt.loop_save.as_ref().ok_or("loop save buffer missing")?.ptr;
                        cuda::copy_d2d(svp, b.h.ptr, m * SD * 2, s)?;
                    }
                }
                let li = vi;
                let mut skip_ahc_norm = false;
                if wl == 1 {
                    if pending { self.wb_moe_b(m, true, pending_acc)?; pending = false; pending_acc = 0; }
                    self.kcls(wcls);
                    self.gmulti(crate::tc::BF16, &[(self.ple.key, 0, 1.0, SD, b.keys.ptr, SD), (self.ple.val, 0, 1.0, D, b.vals.ptr, D)], b.emb.ptr, D, D, m)?;
                    self.kcls(0);
                    let (k, v, nk, nq, nc, cw, tl, nrb) = (b.keys.ptr, b.vals.ptr, self.ple.nk, self.ple.nq, self.ple.nc, self.ple.cw, bt.tails.ptr, b.nrb.ptr);
                    if hcx() & 2 != 0 && !verify && nseg == 1 && m >= 64 {
                        // FERRITE_HCX bit 2: rows in parallel (kernels/hcx.cu); inj_a is free here and holds the per-row gate
                        let (sgb, tl_slot, mi) = (b.inj_a.ptr, tl + (seg[2] as u64) * (9 * SD * 2) as u64, m as i32);
                        launch2(&kb.ple_nr_x, (4, mm), 1024, 0, s, &mut args![h, k, v, nk, nq, nc, nrb, sgb])?;
                        launch2(&kb.ple_conv_x, ((SD / 256) as u32, mm), 256, 0, s, &mut args![h, v, cw, tl_slot, nrb, sgb])?;
                        launch(&kb.ple_tail_x, (SD / 256) as u32, 256, 0, s, &mut args![tl_slot, nrb, mi])?;
                    } else {
                    launch2(&kb.ple, (4, ns), 1024, (9 * D * 2) as u32, s, &mut args![h, k, v, nk, nq, nc, cw, tl, p_seg, nrb, vf])?;
                    }
                    self.mark("ple")?;
                }
                let ahc_rinv = pending && rinv_ok && l.ahc.mx.is_some();
                if ahc_rinv && hc_strip > 0 && m > hc_strip {
                    self.wb_hc_read_stripped(true, pending_acc, b.inj_m.ptr, &l.ahc, b.inj_a.ptr, m, hc_strip)?;
                    self.mark("hc_strip")?;
                } else {
                    let mut skip_ahc_inj = false;
                    if pending {
                        skip_ahc_inj = self.wb_moe_norm_b(m, true, pending_acc, l.ahc.norm, l.ahc.inject, b.inj_a.ptr, ahc_rinv)?;
                        skip_ahc_norm = true;
                    }
                    self.mark("wb")?;
                    if tapping { self.tap(vi, "01 wbA.h", h, SD * 2, SD * 2, 0)?; self.tap(vi, "02 wbA.normed", b.normed.ptr, SD * 2, SD * 2, 0)?; }
                    self.kcls(2);
                    self.hc_read_b(&l.ahc, b.inj_a.ptr, m, skip_ahc_norm, skip_ahc_inj, ahc_rinv)?;
                    self.kcls(0);
                    self.mark("hc_read")?;
                    if tapping { self.tap(vi, "03 hcA.dn", b.dn.ptr, HC_DN * 4, HC_DN * 4, 1)?; self.tap(vi, "04 hcA.act", b.act256.ptr, HC_R * 2, HC_R * 2, 0)?; self.tap(vi, "05 hcA.mixed", b.mixed.ptr, D * 2, D * 2, 0)?; }
                }
                if let Some(df) = &self.dflash {
                    cuda::set_pdl_paused(true);
                    df.record_tap(wl, b.mixed.ptr, m, s)?;
                    cuda::set_pdl_paused(false);
                }
                let mhc_rinv = rinv_ok && l.mhc.mx.is_some();
                let mhc_mix_wb = mhc_rinv && m >= 128 && env_bool("FERRITE_MIX_WB", true) && bt.tc.as_ref().map(|t| t.gx.on(crate::tc::GX_MX8, m)).unwrap_or(false);
                let mut mix_out_deferred: Option<(&Lin, u64, usize)> = None;
                let mut prepacked: Option<(u64, u64)> = None;
                match &l.mix {
                    Mix::Gdn { qkv, z, b: wb, a: wa, conv, a_log, dt_bias, norm, out } => {
                        // pf-gdn FERRITE_GDN_ZP: z GEMM moved after the recurrence with the gated-norm + MXFP8-pack epilogue
                        let zp_on = gdn_zp() && !verify && !tapping && use_wy && m >= 128 && hcf() & 20 == 20 && mhc_mix_wb
                            && out.n == D && out.fmt == crate::tc::MX8 && out.k == GDN_VDIM && z.fmt == crate::tc::MX8 && z.n == GDN_VDIM
                            && qkv.fmt == crate::tc::MX8 && bt.tc.as_ref().map(|t| t.gx.on(crate::tc::GX_MX8, m) && t.gx.d_geo == (4, 2, 8, 2)).unwrap_or(false);
                        let mut zpk: Option<(u64, u64)> = None;
                        if zp_on {
                            let tcx = bt.tc.as_ref().unwrap();
                            let (xq8, xs8) = tcx.gx.pack_mx8(b.mixed.ptr, D, D, m, 8, s)?;
                            tcx.gx.dense(3, &[(qkv.w, qkv.sc, qkv.ws2, qkv.n, b.p_qkv.ptr, SD | crate::tc::BF16_OUT)], xq8, xs8, D, m, s)?;
                            zpk = Some((xq8, xs8));
                            let (wbp, wap, mxp, bap, mi) = (*wb, *wa, b.mixed.ptr, b.ba.ptr, m as i32 | pipe_fix());
                            launch(&kb.gdn_ba_mma, ((m + 31) / 32) as u32, 128, 0, s, &mut args![wbp, wap, mxp, bap, mi])?;
                        } else if m >= 64 {
                            self.gmulti_mix(&[
                                (qkv.fmt, qkv.w, qkv.sc, qkv.ws2, qkv.n, b.p_qkv.ptr, SD | crate::tc::BF16_OUT),
                                (z.fmt, z.w, z.sc, z.ws2, z.n, b.z.ptr, GDN_VDIM | crate::tc::BF16_OUT),
                            ], b.mixed.ptr, D, D, m)?;
                            let (wbp, wap, mxp, bap, mi) = (*wb, *wa, b.mixed.ptr, b.ba.ptr, m as i32 | pipe_fix());
                            launch(&kb.gdn_ba_mma, ((m + 31) / 32) as u32, 128, 0, s, &mut args![wbp, wap, mxp, bap, mi])?;
                        } else {
                            self.kcls(wcls);
                            self.gmulti_mix(&[
                                (qkv.fmt, qkv.w, qkv.sc, qkv.ws2, qkv.n, b.p_qkv.ptr, SD | crate::tc::BF16_OUT),
                                (z.fmt, z.w, z.sc, z.ws2, z.n, b.z.ptr, GDN_VDIM | crate::tc::BF16_OUT),
                                (crate::tc::BF16, *wb, 0, 1.0, GDN_NV, b.ba.ptr, GDN_BA),
                                (crate::tc::BF16, *wa, 0, 1.0, GDN_NV, b.ba.ptr + (GDN_NV * 4) as u64, GDN_BA),
                            ], b.mixed.ptr, D, D, m)?;
                            self.kcls(0);
                        }
                        self.mark("gdn_proj")?;
                        if tapping { self.tap(vi, "10 gdn.qkv", b.p_qkv.ptr, SD * 2, SD * 2, 0)?; self.tap(vi, "11 gdn.z", b.z.ptr, GDN_VDIM * 2, GDN_VDIM * 2, 0)?; self.tap(vi, "12 gdn.ba", b.ba.ptr, GDN_BA * 4, GDN_BA * 4, 1)?; }
                        let (pq, cs, cwp, ga) = (b.p_qkv.ptr, lsl.conv.as_ref().unwrap().ptr, *conv, b.gact.ptr);
                        let vcap_u = bt.vcap as u64;
                        let curb = if verify { b.curb.ptr + (li as u64) * vcap_u * (SD as u64) * 2 } else { 0u64 };
                        // pf-gdn FERRITE_GDN_CF & 1: conv fused into the WY prep on the single-segment combo wave path
                        let cf_base = gdn_cf() != 0 && !verify && !tapping && nseg == 1 && use_wy && bt.st_bytes == 2
                            && gfast & (16 | 64 | 128 | 256) == (16 | 64 | 128 | 256) && wy_waves.len() >= 2 && 2 * wy_wave <= b.wy_max_ch;
                        // FERRITE_GDN_CF & 4 (wins over 1): conv of waves 0-1 standalone, of wave w+2 as extra blocks of combo launch w
                        let cx_on = cf_base && gdn_cf() & 4 != 0;
                        // FERRITE_GDN_CF & 8 (after 4): conv kernel for the q/k channels only, v convolved inside the prep
                        let cv_on = cf_base && gdn_cf() & 8 != 0 && !cx_on;
                        // FERRITE_GDN_CF & 16 (with 8): conv kernel for the k channels only, q and v convolved inside the prep
                        let cq_on = cv_on && gdn_cf() & 16 != 0;
                        let cf_on = cf_base && gdn_cf() & 1 != 0 && !cx_on && !cv_on;
                        if cq_on {
                            let nseg_i = nseg as i32;
                            let o = 2048u64 * 2;
                            let (pq_k, cs_k, cw_k, ga_k) = (pq + o, cs + o, cwp + 4 * o, ga + o);
                            launch2(&kb.gdn_conv_par_f, ((2048 / 1024) as u32, mm), 256, 0, s, &mut args![pq_k, cs_k, cw_k, ga_k, p_seg, nseg_i, curb, vf])?;
                        } else if cv_on {
                            let nseg_i = nseg as i32;
                            launch2(&kb.gdn_conv_par_f, ((4096 / 1024) as u32, mm), 256, 0, s, &mut args![pq, cs, cwp, ga, p_seg, nseg_i, curb, vf])?;
                        } else if cx_on {
                            let (c1, n1, _) = wy_waves[1];
                            let rows01 = (seg[0] as usize + (c1 + n1) * 64).min(seg[1] as usize);
                            let nseg_i = nseg as i32;
                            launch2(&kb.gdn_conv_par_f, ((SD / 1024) as u32, rows01 as u32), 256, 0, s, &mut args![pq, cs, cwp, ga, p_seg, nseg_i, curb, vf])?;
                        } else if cf_on {
                        } else if max_seg_len >= 16 {
                            let nseg_i = nseg as i32;
                            if gfast & 64 != 0 {
                                launch2(&kb.gdn_conv_par_f, ((SD / 1024) as u32, mm), 256, 0, s, &mut args![pq, cs, cwp, ga, p_seg, nseg_i, curb, vf])?;
                            } else {
                                launch2(&kb.gdn_conv_par, ((SD / 256) as u32, mm), 256, 0, s, &mut args![pq, cs, cwp, ga, p_seg, nseg_i, curb, vf])?;
                            }
                        } else {
                            if gdn_pf() & 2 != 0 {
                                launch2(&kb.gdn_conv_pf, ((SD / 256) as u32, ns), 64, 0, s, &mut args![pq, cs, cwp, ga, p_seg, curb, vf])?;
                            } else {
                                launch2(&kb.gdn_conv, ((SD / 1024) as u32, ns), 256, 0, s, &mut args![pq, cs, cwp, ga, p_seg, curb, vf])?;
                            }
                        }
                        let gsub = bt.prof.is_some() && std::env::var("FERRITE_GDN_SUBPROF").is_ok();
                        if gsub { self.mark("g_conv")?; }
                        let (zp, bap, al, dtb, nw, st, go) = (b.z.ptr, b.ba.ptr, *a_log, *dt_bias, *norm, lsl.st.as_ref().unwrap().ptr, b.gout.ptr);
                        // opt-pre3 FERRITE_HCF bit 16 (with 4): gdn_post writes the MXFP8 operand of the deferred mix_out GEMM directly
                        let mut gpp3 = false;
                        let gpp: Option<(u64, u64)> = if hcf() & 20 == 20 && !tapping && mhc_mix_wb && out.n == D && out.fmt == crate::tc::MX8 && out.k % 128 == 0 && out.k == GDN_VDIM {
                            let tcx = bt.tc.as_ref().unwrap();
                            // pf-dense FERRITE_GX3: the GDN post writes the stage-blocked operand of the bulk-copy mix_out GEMM
                            if self.mix3_ok(out, hc_strip) {
                                gpp3 = true;
                                Some((tcx.gx.scratch(9, crate::tc::Gx::blk_bytes(m, GDN_VDIM), s)?, 0))
                            } else {
                                Some((tcx.gx.scratch(0, m * GDN_VDIM, s)?, tcx.gx.scratch(1, m * GDN_VDIM / 32, s)?))
                            }
                        } else { None };
                        prepacked = gpp;
                        let (gb, db, kbp) = if verify {
                            (
                                gbuf_base + li as u64 * vcap_u * (GDN_NV as u64) * 4,
                                dbuf_base + li as u64 * vcap_u * (GDN_VDIM as u64) * 4,
                                kbuf_base + li as u64 * vcap_u * 2048 * 4,
                            )
                        } else {
                            (b.gbuf_p.ptr, 0u64, b.kbuf_p.ptr)
                        };
                        let mut gpp_from = 0usize;
                        if use_wy {
                            let (gq, gbe, gy) = (b.gq.ptr, b.gbeta.ptr, b.gy.ptr);
                            let (ww, wu, wa_, wk, wq, wg) = (b.wy_w.ptr, b.wy_u.ptr, b.wy_a.ptr, b.wy_kdec.ptr, b.wy_qs.ptr, b.wy_gs.ptr);
                            let kprep = if wy_f != 0 { &kb.gwy_prep_f } else { &kb.gwy_prep };
                            let krecur = if wy_f & 8 != 0 { &kb.gwy_recur_f } else { &kb.gwy_recur };
                            // With the fused path, conv -> gdn_pre_gb_f -> prep under programmatic dependent launch let prep read
                            // stale inputs on the all-chunks-in-one-launch path (logits changed; FERRITE_PDL=0 cured it). These two
                            // launches are therefore plain stream-ordered launches: they start only after all earlier work is done.
                            let plain_first = wy_f & 16 != 0;
                            if plain_first {
                                let mi = m as i32;
                                cuda::set_pdl_paused(true);
                                launch2(&kb.gpre_gb_f, (((m + 3) / 4) as u32, 1), 128, 0, s, &mut args![bap, al, dtb, gb, gbe, mi])?;
                            } else {
                                launch2(&kb.gpre, (4, mm), 128, 0, s, &mut args![ga, bap, al, dtb, gq, kbp, gb, gbe])?;
                            }
                            if gsub { self.mark("g_pre")?; }
                            if gfast & 128 != 0 && wy_waves.len() >= 2 && 2 * wy_wave <= b.wy_max_ch {
                                // buffer set (i & 1) holds wave i; prep(i+1) fills the other set while recur(i) reads this one
                                let set = |i: usize| {
                                    let o = ((i & 1) * wy_wave * GDN_NV) as u64;
                                    (ww + o * 64 * 128 * 2, wu + o * 64 * 128 * 2, wa_ + o * 64 * 64 * 2, wk + o * 64 * 128 * 2, wq + o * 64 * 128 * 2, wg + o * 4)
                                };
                                let (c_off0, cn0, _) = wy_waves[0];
                                let p_ch0 = p_wy_ch + (c_off0 * 16) as u64;
                                let (w0, u0, a0, k0, q0, g0) = set(0);
                                let (cst, sr0, sr1) = (cs + (seg[2] as u64) * (3 * SD * 2) as u64, seg[0], seg[1]);
                                if cq_on {
                                    launch2(&kb.gwy_prep_cq, (GDN_NV as u32, cn0 as u32), 128, 47104, s, &mut args![ga, gb, gbe, p_ch0, w0, u0, a0, k0, q0, g0, cst, cwp, sr0, pq])?;
                                } else if cv_on {
                                    launch2(&kb.gwy_prep_cv, (GDN_NV as u32, cn0 as u32), 128, 47104, s, &mut args![ga, gb, gbe, p_ch0, w0, u0, a0, k0, q0, g0, cst, cwp, sr0, pq])?;
                                } else if cf_on {
                                    launch2(&kb.gwy_prep_cf, (GDN_NV as u32, cn0 as u32), 128, 47104, s, &mut args![pq, gb, gbe, p_ch0, w0, u0, a0, k0, q0, g0, cst, cwp, sr0])?;
                                } else {
                                launch2(&kb.gwy_prep_f, (GDN_NV as u32, cn0 as u32), 128, 47104, s, &mut args![ga, gq, kbp, gb, gbe, p_ch0, w0, u0, a0, k0, q0, g0])?;
                                }
                                cuda::set_pdl_paused(false);
                                if gsub { self.mark("g_prep")?; }
                                let carry = b.wy_carry.ptr;
                                // FERRITE_GDN_CF & 2: the post of wave i - 1 rides in combo launch i; the rest runs after the loop
                                let cfp = (cf_on || cx_on) && gdn_cf() & 2 != 0 && gpp.is_some() && !tail_l && !zp_on;
                                let mut post_from = 0usize;
                                for i in 0..wy_waves.len() {
                                    let (c_off, _cn_w, p_sc_w) = wy_waves[i];
                                    let p_ch_r = p_wy_ch + (c_off * 16) as u64;
                                    let (rw, ru, ra, rk, rq, rg) = set(i);
                                    let (cbase, last) = (c_off as i32, (i + 1 == wy_waves.len()) as i32);
                                    if i + 1 < wy_waves.len() {
                                        let (c_off_n, cn_n, _) = wy_waves[i + 1];
                                        let p_ch_p = p_wy_ch + (c_off_n * 16) as u64;
                                        let (pw, pu, pa, pk, pq_, pg) = set(i + 1);
                                        let nry = 2i32;
                                        if cq_on {
                                            launch2(&kb.gwy_combo_cq, (GDN_NV as u32, 2 + cn_n as u32), 128, 47104, s,
                                                &mut args![ga, gb, gbe, p_ch_p, pw, pu, pa, pk, pq_, pg, rw, ru, ra, rk, rq, rg, p_ch_r, p_sc_w, st, gy, nry, carry, cbase, wy_rnd, last, cst, cwp, sr0, pq])?;
                                        } else if cv_on {
                                            launch2(&kb.gwy_combo_cv, (GDN_NV as u32, 2 + cn_n as u32), 128, 47104, s,
                                                &mut args![ga, gb, gbe, p_ch_p, pw, pu, pa, pk, pq_, pg, rw, ru, ra, rk, rq, rg, p_ch_r, p_sc_w, st, gy, nry, carry, cbase, wy_rnd, last, cst, cwp, sr0, pq])?;
                                        } else if cx_on {
                                            let (mut prn, mut pr0_i) = (0i32, 0i32);
                                            let (xq_, xs_) = gpp.unwrap_or((0, 0));
                                            if cfp && i >= 1 {
                                                let (pc0, pcn, _) = wy_waves[i - 1];
                                                let pr0 = seg[0] as usize + pc0 * 64;
                                                let pr1 = (seg[0] as usize + (pc0 + pcn) * 64).min(seg[1] as usize);
                                                prn = (pr1 - pr0) as i32; pr0_i = pr0 as i32;
                                                post_from = pr1;
                                            }
                                            let (mut crn, mut cr0) = (0i32, 0i32);
                                            if i + 2 < wy_waves.len() {
                                                let (cc0, ccn, _) = wy_waves[i + 2];
                                                let c0 = seg[0] as usize + cc0 * 64;
                                                let c1 = (seg[0] as usize + (cc0 + ccn) * 64).min(seg[1] as usize);
                                                crn = (c1 - c0) as i32; cr0 = c0 as i32;
                                            }
                                            let ncy = ((crn as usize * 16 + 127) / 128) as u32;
                                            let npy = ((prn as usize + 31) / 32) as u32;
                                            let (ncp, ncy_i) = (cn_n as i32, ncy as i32);
                                            launch2(&kb.gwy_combo_cx, (GDN_NV as u32, 2 + cn_n as u32 + ncy + npy), 128, 47104, s,
                                                &mut args![ga, gb, gbe, p_ch_p, pw, pu, pa, pk, pq_, pg, rw, ru, ra, rk, rq, rg, p_ch_r, p_sc_w, st, gy, nry, carry, cbase, wy_rnd, last,
                                                    ncp, pq, cwp, ga, ncy_i, cr0, crn, zp, nw, xq_, xs_, pr0_i, prn])?;
                                        } else if cfp && i >= 1 {
                                            let (pc0, pcn, _) = wy_waves[i - 1];
                                            let pr0 = seg[0] as usize + pc0 * 64;
                                            let pr1 = (seg[0] as usize + (pc0 + pcn) * 64).min(seg[1] as usize);
                                            debug_assert!(pr0 == post_from);
                                            let (prn, ncp) = ((pr1 - pr0) as i32, cn_n as i32);
                                            let npy = ((pr1 - pr0 + 31) / 32) as u32;
                                            let (pr0_i, (xq_, xs_)) = (pr0 as i32, gpp.unwrap());
                                            launch2(&kb.gwy_combo_cfp, (GDN_NV as u32, 2 + cn_n as u32 + npy), 128, 47104, s,
                                                &mut args![pq, gb, gbe, p_ch_p, pw, pu, pa, pk, pq_, pg, rw, ru, ra, rk, rq, rg, p_ch_r, p_sc_w, st, gy, nry, carry, cbase, wy_rnd, last, cst, cwp, sr0,
                                                    ncp, zp, nw, xq_, xs_, pr0_i, prn])?;
                                            post_from = pr1;
                                        } else if cf_on {
                                            launch2(&kb.gwy_combo_cf, (GDN_NV as u32, 2 + cn_n as u32), 128, 47104, s,
                                                &mut args![pq, gb, gbe, p_ch_p, pw, pu, pa, pk, pq_, pg, rw, ru, ra, rk, rq, rg, p_ch_r, p_sc_w, st, gy, nry, carry, cbase, wy_rnd, last, cst, cwp, sr0])?;
                                        } else {
                                        launch2(&kb.gwy_combo_f, (GDN_NV as u32, 2 + cn_n as u32), 128, 47104, s,
                                            &mut args![ga, gq, kbp, gb, gbe, p_ch_p, pw, pu, pa, pk, pq_, pg, rw, ru, ra, rk, rq, rg, p_ch_r, p_sc_w, st, db, gy, vf, nry, carry, cbase, wy_rnd, last])?;
                                        }
                                    } else {
                                        launch2(&kb.gwy_recur_f, (GDN_NV as u32, 2), 128, 45056, s, &mut args![rw, ru, ra, rk, rq, rg, p_ch_r, p_sc_w, st, db, gy, vf, carry, cbase, wy_rnd, last])?;
                                    }
                                }
                                if cf_on || cv_on {
                                    launch2(&kb.gconv_st_cf, ((SD / 1024) as u32, 1), 256, 0, s, &mut args![pq, cst, sr0, sr1])?;
                                }
                                gpp_from = post_from;
                                if gsub { self.mark("g_combo")?; }
                            } else if !wy_waves.is_empty() {
                                let carry = b.wy_carry.ptr;
                                for (i, &(c_off, cn_w, p_sc_w)) in wy_waves.iter().enumerate() {
                                    let p_ch_w = p_wy_ch + (c_off * 16) as u64;
                                    let (cbase, last) = (c_off as i32, (i + 1 == wy_waves.len()) as i32);
                                    launch2(kprep, (GDN_NV as u32, cn_w as u32), 128, 47104, s, &mut args![ga, gq, kbp, gb, gbe, p_ch_w, ww, wu, wa_, wk, wq, wg])?;
                                    cuda::set_pdl_paused(false);
                                    if gsub { self.mark("g_prep")?; }
                                    launch2(krecur, (GDN_NV as u32, 2), 128, 45056, s, &mut args![ww, wu, wa_, wk, wq, wg, p_ch_w, p_sc_w, st, db, gy, vf, carry, cbase, wy_rnd, last])?;
                                    if gsub { self.mark("g_recur")?; }
                                }
                            } else {
                                launch2(kprep, (GDN_NV as u32, wy_nch as u32), 128, 47104, s, &mut args![ga, gq, kbp, gb, gbe, p_wy_ch, ww, wu, wa_, wk, wq, wg])?;
                                cuda::set_pdl_paused(false);
                                // one launch for all chunks: rounding points inside it only for single-segment prefill (as with waves)
                                let carry = if !verify && nseg == 1 { b.wy_carry.ptr } else { 0u64 };
                                let (cbase, last) = (0i32, 1i32);
                                launch2(krecur, (GDN_NV as u32, 2 * ns), 128, 45056, s, &mut args![ww, wu, wa_, wk, wq, wg, p_wy_ch, p_wy_sc, st, db, gy, vf, carry, cbase, wy_rnd, last])?;
                            }
                            if gsub { self.mark("g_wy")?; }
                            if tail_l {} else if let (Some((pq_, ps_)), Some((xq8, xs8))) = (gpp, zpk) {
                                let tcx = bt.tc.as_ref().unwrap();
                                if !tcx.gx.dense_zpost(z.w, z.sc, z.ws2, GDN_VDIM, xq8, xs8, D, m, gy, nw, pq_, ps_, s)? { return Err("zpost: unsupported geometry".into()); }
                                if gsub { self.mark("g_zpost")?; }
                            } else if let (Some((xb_, _)), true, 0) = (gpp, gpp3, gpp_from) { bt.tc.as_ref().unwrap().gx.gpost_pack_x3(gy, zp, nw, xb_, m, s)?;
                            } else if let Some((pq_, ps_)) = gpp {
                                let nul = 0u64;
                                // rows [0, gpp_from) were packed inside the combo launches (FERRITE_GDN_CF & 2)
                                let o = gpp_from as u64;
                                let (gy_o, zp_o, pq_o, ps_o) = (gy + o * (GDN_VDIM as u64) * 2, zp + o * (GDN_VDIM as u64) * 2, pq_ + o * GDN_VDIM as u64, ps_ + o * (GDN_VDIM as u64 / 32));
                                launch2(&kb.hcf_gpp, (8, (m - gpp_from) as u32), 128, 0, s, &mut args![gy_o, zp_o, nw, nul, pq_o, ps_o])?;
                            } else { launch2(&kb.gpost, (8, mm), 128, 0, s, &mut args![gy, zp, nw, go])?; }
                        } else if m >= bt.gdn_scan_min {
                            let (gq, gbe, gy) = (b.gq.ptr, b.gbeta.ptr, b.gy.ptr);
                            launch2(&kb.gpre, (4, mm), 128, 0, s, &mut args![ga, bap, al, dtb, gq, kbp, gb, gbe])?;
                            // bit 1: FP16 state rounded after every token (only the h16 kernels read it; the FP32 kernels need no rounding)
                            let vf_g: i32 = (if bt.st_bytes == 2 { vf | ((bt.gdn_rowround as i32) << 1) } else { vf }) | ((bt.gdn_racefix as i32) << 2);
                            let gscan_ny = if bt.st_bytes == 2 { 2 * ns } else { 4 * ns };
                            let gscan_blk = if bt.st_bytes == 2 { 256 } else { 128 };
                            if use_lazy_gdn {
                                let pgb = pgbuf_base + li as u64 * vcap_u * (GDN_NV as u64) * 4;
                                let pdb = pdbuf_base + li as u64 * vcap_u * (GDN_VDIM as u64) * 4;
                                let pkb = pkbuf_base + li as u64 * vcap_u * 2048 * 4;
                                let pend_p = b.pend_gdn.ptr;
                                launch2(&kb.gscan_lazy_k4, (GDN_NV as u32, gscan_ny), gscan_blk, 0, s, &mut args![ga, gq, kbp, gb, gbe, st, p_seg, db, gy, vf_g, pgb, pdb, pkb, pend_p])?;
                            } else if env_bool("FERRITE_GDN_K4", true) {
                                launch2(&kb.gscan_k4, (GDN_NV as u32, gscan_ny), gscan_blk, 0, s, &mut args![ga, gq, kbp, gb, gbe, st, p_seg, db, gy, vf_g])?;
                            } else if ns <= 2 {
                                launch2(&kb.gscan_w32, (GDN_NV as u32, 4 * ns), 32, 0, s, &mut args![ga, gq, kbp, gb, gbe, st, p_seg, db, gy, vf])?;
                            } else {
                                launch2(&kb.gscan, (GDN_NV as u32, ns), 128, 0, s, &mut args![ga, gq, kbp, gb, gbe, st, p_seg, db, gy, vf])?;
                            }
                            if tail_l {} else if let (Some((xb_, _)), true) = (gpp, gpp3) { bt.tc.as_ref().unwrap().gx.gpost_pack_x3(gy, zp, nw, xb_, m, s)?; } else if let Some((pq_, ps_)) = gpp { let nul = 0u64; launch2(&kb.hcf_gpp, (8, mm), 128, 0, s, &mut args![gy, zp, nw, nul, pq_, ps_])?; } else { launch2(&kb.gpost, (8, mm), 128, 0, s, &mut args![gy, zp, nw, go])?; }
                        } else {
                            launch2(&kb.gdn_head, (GDN_NV as u32, ns), 128, 128 * 128 * 4, s, &mut args![ga, zp, bap, al, dtb, nw, st, go, p_seg, gb, db, kbp, vf])?;
                        }
                        self.mark("gdn_core")?;
                        if tapping { self.tap(vi, "13 gdn.gact", b.gact.ptr, SD * 2, SD * 2, 0)?; self.tap(vi, "14 gdn.gout", b.gout.ptr, GDN_VDIM * 2, GDN_VDIM * 2, 0)?; }
                        let can_mix_wb = mhc_mix_wb && out.n == D && ((out.fmt == crate::tc::MX8 && out.k % 128 == 0)
                            || (out.fmt == crate::tc::FP4 && out.k % 256 == 0 && bt.tc.as_ref().map(|t| t.gx.on(crate::tc::GX_A4, m)).unwrap_or(false)));
                        if tail_l {
                        } else if can_mix_wb {
                            mix_out_deferred = Some((out, b.gout.ptr, GDN_VDIM));
                        } else {
                            self.kcls(2);
                            self.glin(out, b.gout.ptr, GDN_VDIM, b.branch.ptr, D | crate::tc::BF16_OUT, m)?;
                            self.kcls(0);
                            self.mark("mix_out")?;
                        }
                    }
                    Mix::Attn { q, k, v, qn, kn, o, idx, iqn, ikn } => {
                        self.kcls(wcls);
                        if bt.qsa {
                            self.gmulti_mix(&[
                                (q.fmt, q.w, q.sc, q.ws2, q.n, b.qg.ptr, ATTN_QG | crate::tc::BF16_OUT),
                                (k.fmt, k.w, k.sc, k.ws2, k.n, b.kf.ptr, 512),
                                (v.fmt, v.w, v.sc, v.ws2, v.n, b.vf.ptr, 512),
                                (crate::tc::BF16, *idx, 0, 1.0, 640, b.iqk.ptr, 640),
                            ], b.mixed.ptr, D, D, m)?;
                        } else {
                            self.gmulti(q.fmt, &[
                                (q.w, q.sc, q.ws2, q.n, b.qg.ptr, ATTN_QG | crate::tc::BF16_OUT),
                                (k.w, k.sc, k.ws2, k.n, b.kf.ptr, 512),
                                (v.w, v.sc, v.ws2, v.n, b.vf.ptr, 512),
                            ], b.mixed.ptr, D, D, m)?;
                        }
                        self.kcls(0);
                        let (qg, kf, vf_p, qnp, knp, ifr, qo, kcp, vcp) = (
                            b.qg.ptr, b.kf.ptr, b.vf.ptr, *qn, *kn, self.inv_freq.ptr, b.qout.ptr,
                            lsl.kc.as_ref().unwrap().ptr, lsl.vc.as_ref().unwrap().ptr,
                        );
                        launch2(&kb.attn_prep, ((ATTN_NQ + 2) as u32, mm), 256, 0, s, &mut args![qg, kf, vf_p, qnp, knp, ifr, p_pos, p_slot, maxpos, qo, kcp, vcp])?;
                        self.mark("attn_proj")?;
                        if tapping { self.tap(vi, "10 attn.qg", b.qg.ptr, ATTN_QG * 2, ATTN_QG * 2, 0)?; self.tap(vi, "11 attn.kf", b.kf.ptr, 512 * 4, 512 * 4, 1)?; self.tap(vi, "12 attn.vf", b.vf.ptr, 512 * 4, 512 * 4, 1)?; self.tap(vi, "13 attn.qout", b.qout.ptr, ATTN_QOUT * 2, ATTN_QOUT * 2, 0)?; }
                        let (mut selp, mut ncp) = (0u64, 0u64);
                        if bt.qsa {
                            let (iqk, iqp, ikc, pooled) = (b.iqk.ptr, b.iq.ptr, lsl.ikc.as_ref().unwrap().ptr, lsl.pooled.as_ref().unwrap().ptr);
                            let (iqn_, ikn_) = (*iqn, *ikn);
                            launch2(&kb.qprep, (5, mm), 128, 0, s, &mut args![iqk, iqn_, ifr, p_pos, p_slot, maxpos, iqp, ikc])?;
                            launch(&kb.qpool, mm, 128, 0, s, &mut args![ikc, ikn_, ifr, p_pos, p_slot, maxpos, pooled])?;
                            if any_long && !tail_l {
                                let (qk, sp, np) = (b.qkeys.ptr, b.sel.ptr, b.ncomp.ptr);
                                if m >= 2 && !capturing && !tap_cap {
                                    for si in 0..nseg {
                                        let (sb0, sb1, sl0) = (seg[3 * si] as usize, seg[3 * si + 1] as usize, seg[3 * si + 2]);
                                        let mut r_off = sb0;
                                        while r_off < sb1 {
                                            let mut sub_m = (sb1 - r_off).min(bt.qsa_b);
                                            // FERRITE_QSA_KEYS_MIB (opt-pre, default 0 = off): shrink the sub-batch so its FP16 key matrix
                                            // (sub_m x max_comp x 2 B) stays L2-resident between the scorer and the selector (rows are independent)
                                            let kmib = qsa_keys_mib();
                                            if kmib > 0 {
                                                let mc = (rows[r_off + sub_m - 1].pos + 1) >> 2;
                                                let cap = ((kmib << 20) / (2 * mc.max(1)) / 64 * 64).max(64);
                                                sub_m = sub_m.min(cap);
                                            }
                                            let max_comp = (rows[r_off + sub_m - 1].pos + 1) >> 2;
                                            let (ro_i, sm_i) = (r_off as i32, sub_m as i32);
                                            if max_comp > 512 {
                                                if env_bool("FERRITE_QSA_TC_X", true) {
                                                    let gy = ((sub_m + 63) / 64) as u32;
                                                    let gx = (((max_comp + 63) / 64) as u32).min(qsa_tcx_gx());
                                                    let kx = if env_bool("FERRITE_QSA_XR", false) { &kb.qscore_tc_xr } else if env_bool("FERRITE_QSA_XU", false) { &kb.qscore_tc_xu } else { &kb.qscore_tc_x };
                                                    launch2(kx, (gx, gy), 128, 49152, s, &mut args![pooled, iqp, p_pos, sl0, maxpos, ro_i, sm_i, qk])?;
                                                } else {
                                                    launch2(&kb.qscore_tc, (((max_comp + 31) / 32) as u32, ((sub_m + 127) / 128) as u32), 128, 0, s, &mut args![pooled, iqp, p_pos, sl0, maxpos, ro_i, sm_i, qk])?;
                                                }
                                            }
                                            self.smark("q_score")?;
                                            if env_bool("FERRITE_QSA_TOPK256", true) {
                                                launch(&kb.qtopk256, sub_m as u32, 256, 0, s, &mut args![p_pos, maxpos, ro_i, qk, sp, np])?;
                                            } else {
                                                launch(&kb.qtopk, sub_m as u32, 1024, 0, s, &mut args![p_pos, maxpos, ro_i, qk, sp, np])?;
                                            }
                                            self.smark("q_topk")?;
                                            r_off += sub_m;
                                        }
                                    }
                                } else if nseg == 1 && m <= qsa_graph_max() {
                                    // Fixed-grid scorer in sub-batches of 16 rows (its tile), then one selector launch over all rows:
                                    // every row gets the same FP8 scores it gets alone, so the selection does not depend on the pass shape.
                                    let ro0 = 0i32;
                                    let kstride = (bt.maxpos / 4) as u64 * 2;
                                    cuda::set_pdl_paused(true);
                                    let mut ro = 0usize;
                                    while ro < m {
                                        let sm_i = (m - ro).min(16) as i32;
                                        let (iq_o, pos_o, qk_o) = (iqp + ro as u64 * 512 * 2, p_pos + ro as u64 * 4, qk + ro as u64 * kstride);
                                        launch(&kb.qscore_graph, qsa_grid(), 128, 0, s, &mut args![pooled, iq_o, pos_o, p_slot, maxpos, sm_i, qk_o])?;
                                        ro += 16;
                                    }
                                    if env_bool("FERRITE_QSA_TOPK256", true) {
                                        launch(&kb.qtopk256, mm, 256, 0, s, &mut args![p_pos, maxpos, ro0, qk, sp, np])?;
                                    } else {
                                        launch(&kb.qtopk, mm, 1024, 0, s, &mut args![p_pos, maxpos, ro0, qk, sp, np])?;
                                    }
                                    cuda::set_pdl_paused(false);
                                } else {
                                    launch(&kb.qsel, mm, 1024, 0, s, &mut args![pooled, iqp, p_pos, p_slot, maxpos, qk, sp, np])?;
                                }
                                selp = sp; ncp = np;
                            }
                        }
                        self.mark("qsa")?;
                        let gt = b.gated.ptr;
                        if tail_l {
                            // FERRITE_PF_TAIL: KV + indexer caches are written above; the attention output has no reader
                        } else if bt.attn_tc && !any_long && seg_le8 && nseg >= env_usize("FERRITE_ATTN_SEG_MIN", 24) && attn_abl() == 0 && attnx() & 2 != 0 {
                            launch2(&kb.attn_tc_fa8_seg, (2, ns), 256, 40 * 1024, s, &mut args![qo, kcp, vcp, qg, p_pos, p_slot, maxpos, gt, p_seg])?;
                        } else if bt.attn_tc && m >= 64 && !capturing && !tap_cap && attn_abl() == 0 && attnx() & 2 != 0 {
                            for si in 0..nseg {
                                let (sb0, sb1) = (seg[3 * si] as usize, seg[3 * si + 1] as usize);
                                // Split segment at the exact QSA threshold (pos + 1 > 2051 -> comp > 0)
                                let qsa_split = if selp != 0 {
                                    (sb0..sb1).find(|&ri| rows[ri].pos + 1 > 2051).unwrap_or(sb1)
                                } else { sb1 };
                                if qsa_split > sb0 {
                                    let (rs, re) = (sb0 as i32, qsa_split as i32);
                                    let nb = ((qsa_split - sb0 + 7) / 8) as u32;
                                    launch2(&kb.attn_tc_fa8, (2, nb), 256, 40 * 1024, s, &mut args![qo, kcp, vcp, qg, p_pos, p_slot, maxpos, gt, rs, re])?;
                                }
                                if sb1 > qsa_split {
                                    let (rs, re) = (qsa_split as i32, sb1 as i32);
                                    let max_seg_pos = rows[sb1 - 1].pos;
                                    if attnx() & 4 != 0 {
                                        let nb = ((sb1 - qsa_split + 3) / 4) as u32;
                                        launch2(&kb.attn_tc_qsa_union4, (2, nb), 128, 44 * 1024, s, &mut args![qo, kcp, vcp, qg, p_pos, p_slot, maxpos, selp, ncp, gt, rs, re])?;
                                    } else if max_seg_pos < 262144 && env_bool("FERRITE_QSA_U16", false) {
                                        let nb = ((sb1 - qsa_split + 15) / 16) as u32;
                                        launch2(&kb.attn_tc_qsa_union16, (nb, 2), 512, 80 * 1024, s, &mut args![qo, kcp, vcp, qg, p_pos, p_slot, maxpos, selp, ncp, gt, rs, re])?;
                                    } else {
                                        let nb = ((sb1 - qsa_split + 7) / 8) as u32;
                                        let udet = env_bool("FERRITE_ATTN_UNION_DET", true);
                                        let re_f = re | if udet { 1 << 30 } else { 0 };
                                        if env_bool("FERRITE_QSA_U8P", false) {
                                            launch2(&kb.attn_tc_qsa_union8p, (nb, 2), 256, 88 * 1024, s, &mut args![qo, kcp, vcp, qg, p_pos, p_slot, maxpos, selp, ncp, gt, rs, re_f])?;
                                        } else {
                                            launch2(&kb.attn_tc_qsa_union8, (nb, 2), 256, 56 * 1024, s, &mut args![qo, kcp, vcp, qg, p_pos, p_slot, maxpos, selp, ncp, gt, rs, re_f])?;
                                        }
                                    }
                                }
                            }
                        } else {
                            self.attn_rows(qo, kcp, vcp, qg, p_pos, p_slot, maxpos, gt, selp, ncp, mm)?;
                        }
                        self.mark("attn")?;
                        if tapping { self.tap(vi, "14 attn.gated", b.gated.ptr, ATTN_QOUT * 2, ATTN_QOUT * 2, 0)?; }
                        let can_mix_wb = mhc_mix_wb && o.n == D && ((o.fmt == crate::tc::MX8 && o.k % 128 == 0)
                            || (o.fmt == crate::tc::FP4 && o.k % 256 == 0 && bt.tc.as_ref().map(|t| t.gx.on(crate::tc::GX_A4, m)).unwrap_or(false)));
                        if tail_l {
                        } else if can_mix_wb {
                            mix_out_deferred = Some((o, b.gated.ptr, ATTN_QOUT));
                        } else {
                            self.kcls(2);
                            self.glin(o, b.gated.ptr, ATTN_QOUT, b.branch.ptr, D | crate::tc::BF16_OUT, m)?;
                            self.kcls(0);
                            self.mark("mix_out")?;
                        }
                    }
                }
                if tail_l {
                    // FERRITE_PF_TAIL: the state/caches of the last layer are written; nothing reads its branch, MoE or the final HC
                    pending = false; tail_done = true;
                    self.mark("tail_skip")?;
                    break;
                }
                if let Some((mo, x_ptr, k_dim)) = mix_out_deferred {
                    self.mix_wb_hc_read_stripped(mo, x_ptr, k_dim, b.inj_a.ptr, &l.mhc, b.inj_m.ptr, m, hc_strip, prepacked)?;
                    self.mark("mix_wb_hc")?;
                } else if mhc_rinv && hc_strip > 0 && m > hc_strip {
                    self.wb_hc_read_stripped(false, 0, b.inj_a.ptr, &l.mhc, b.inj_m.ptr, m, hc_strip)?;
                    self.mark("hc_strip")?;
                } else {
                    if tapping { self.tap(vi, "20 mix.branch", b.branch.ptr, D * 2, D * 2, 0)?; }
                    let skip_mhc_inj = self.wb_branch_norm_b(m, b.inj_a.ptr, l.mhc.norm, l.mhc.inject, b.inj_m.ptr, mhc_rinv)?;
                    self.mark("wb")?;
                    if tapping { self.tap(vi, "21 wbM.h", h, SD * 2, SD * 2, 0)?; self.tap(vi, "22 wbM.normed", b.normed.ptr, SD * 2, SD * 2, 0)?; }
                    self.kcls(2);
                    self.hc_read_b(&l.mhc, b.inj_m.ptr, m, true, skip_mhc_inj, mhc_rinv)?;
                    self.kcls(0);
                    self.mark("hc_read")?;
                    if tapping { self.tap(vi, "23 hcM.dn", b.dn.ptr, HC_DN * 4, HC_DN * 4, 1)?; self.tap(vi, "24 hcM.act", b.act256.ptr, HC_R * 2, HC_R * 2, 0)?; self.tap(vi, "25 hcM.mixed", b.mixed.ptr, D * 2, D * 2, 0)?; }
                }
                if m >= 64 {
                    self.gmulti_mix(&[
                        (l.sg.fmt, l.sg.w, l.sg.sc, l.sg.ws2, MOE_I, b.sgo.ptr, MOE_I),
                        (l.su.fmt, l.su.w, l.su.sc, l.su.ws2, MOE_I, b.suo.ptr, MOE_I),
                    ], b.mixed.ptr, D, D, m)?;
                    self.smark("r_shared")?;
                    let (wg, ws, mx, rl, sl, mi) = (l.gate, l.sgate, b.mixed.ptr, b.rlog.ptr, b.slog.ptr, m as i32 | pipe_fix());
                    launch(&kb.router_gate_mma, ((m + 31) / 32) as u32, 256, 74240, s, &mut args![wg, ws, mx, rl, sl, mi])?;
                    self.smark("r_gate")?;
                } else {
                    self.kcls(wcls);
                    self.gmulti_mix(&[
                        (crate::tc::BF16, l.gate, 0, 1.0, MOE_NE, b.rlog.ptr, MOE_NE),
                        (crate::tc::BF16, l.sgate, 0, 1.0, 1, b.slog.ptr, 1),
                        (l.sg.fmt, l.sg.w, l.sg.sc, l.sg.ws2, MOE_I, b.sgo.ptr, MOE_I),
                        (l.su.fmt, l.su.w, l.su.sc, l.su.ws2, MOE_I, b.suo.ptr, MOE_I),
                    ], b.mixed.ptr, D, D, m)?;
                    self.kcls(0);
                }
                let (rl, sl, ep, mx, mxh, guo, ea, dno, gtab, dtab, wt, ids) = (
                    b.rlog.ptr, b.slog.ptr, l.experts.ptr, b.mixed.ptr, b.mixed_h16.ptr, b.gu_out.ptr, b.eact.ptr, b.dn_out.ptr,
                    0u64, 0u64, b.wts.ptr, b.ids.ptr,
                );
                if l.gu_h32 {
                    launch(&kb.topk_h32, mm, MOE_NE as u32, 0, s, &mut args![rl, sl, ep, mx, mxh, guo, ea, dno, gtab, dtab, wt, ids])?;
                } else if l.gu_h16 {
                    launch(&kb.topk_h16, mm, MOE_NE as u32, 0, s, &mut args![rl, sl, ep, mx, mxh, guo, ea, dno, gtab, dtab, wt, ids])?;
                } else {
                    launch(&kb.topk, mm, MOE_NE as u32, 0, s, &mut args![rl, sl, ep, mx, guo, ea, dno, gtab, dtab, wt, ids])?;
                }
                self.mark("router")?;
                if tapping {
                    self.tap(vi, "30 moe.rlog", b.rlog.ptr, MOE_NE * 4, MOE_NE * 4, 1)?; self.tap(vi, "31 moe.slog", b.slog.ptr, 4, 4, 1)?;
                    self.tap(vi, "32 moe.sgo", b.sgo.ptr, MOE_I * 4, MOE_I * 4, 1)?; self.tap(vi, "33 moe.suo", b.suo.ptr, MOE_I * 4, MOE_I * 4, 1)?;
                    self.tap(vi, "34 moe.ids", b.ids.ptr, MOE_TOPK * 4, MOE_TOPK * 4, 2)?; self.tap(vi, "35 moe.wts", b.wts.ptr, MOE_NSLOTS * 4, MOE_NSLOTS * 4, 1)?;
                }
                let tc = bt.tc.as_ref().ok_or("Qwen4 routed MoE requires FERRITE_TC=1")?;
                let sf4d_l = (l.gu_fmt == crate::tc::SF4D64 || l.gu_fmt == crate::tc::SF4D32) && (l.dn_fmt == crate::tc::SF4D64 || l.dn_fmt == crate::tc::SF4D32);
                tc.moe_group_f(b.ids.ptr, m * MOE_TOPK, sf4d_l, bt.ent.ptr, bt.nexp.ptr, bt.prs.ptr, s)?;
                if bt.prof.is_some() && env_bool("FERRITE_NEXP_STATS", false) {
                    self.s.sync()?;
                    let mut ne = 0i32;
                    unsafe { cuda::dtoh_raw(&mut ne as *mut i32 as *mut u8, bt.nexp.ptr, 4)?; }
                    eprintln!("nexp m={m} {ne}");
                    if let Ok(dir) = std::env::var("FERRITE_IDS_DUMP") {
                        use std::io::Write;
                        let mut buf = vec![0u8; m * MOE_TOPK * 4];
                        unsafe { cuda::dtoh_raw(buf.as_mut_ptr(), b.ids.ptr, buf.len())?; }
                        std::fs::OpenOptions::new().create(true).append(true).open(format!("{dir}/ids_m{m}.bin"))?.write_all(&buf)?;
                    }
                }
                let mx_moe = if l.gu_h32 || l.gu_h16 { mxh } else { mx };
                let (sgo, suo, sact) = (b.sgo.ptr, b.suo.ptr, b.sact.ptr);
                let mut nv4_act: Option<(u64, u64)> = None;
                let mut fused_gu = false;
                let mut sfk_used = false;
                let mut sff_used = false;
                // pf-exp FERRITE_PFX_NV4 (track B, NOT exact): prefill passes with m >= FERRITE_PFX_NV4_MIN run the resident NVFP4
                // expert copy (unrotated input `mixed`, W4A4 gx kernels) instead of the SF4D64 experts
                let nv4_ep = match &l.experts_nv4 {
                    Some(t) if !tapping && cal_dir.is_none() && m >= env_usize("FERRITE_PFX_NV4_MIN", 1024) && tc.can_gx_moe_sw(crate::tc::FP4, m) => Some(t.ptr),
                    _ => None,
                };
                let ep_dn = nv4_ep.unwrap_or(ep);
                if let Some(ep4) = nv4_ep {
                    nv4_act = Some(tc.moe_gu_sw_nv4(ep4, bt.ent.ptr, bt.nexp.ptr, bt.prs.ptr, mx, m, s)?);
                    self.mark("exp_gu")?;
                    launch2(&kb.shared_swiglu, (2, mm), 256, 0, s, &mut args![sgo, suo, sact])?;
                    self.mark("swiglu")?;
                } else if !tapping && cal_dir.is_none() && !l.gu_h16 && !l.dn_h16 && !l.gu_h32 && !l.dn_h32 && tc.can_gx_moe_sw(l.gu_fmt, m) {
                    nv4_act = Some(tc.moe_gu_sw_nv4(ep, bt.ent.ptr, bt.nexp.ptr, bt.prs.ptr, mx_moe, m, s)?);
                    self.mark("exp_gu")?;
                    launch2(&kb.shared_swiglu, (2, mm), 256, 0, s, &mut args![sgo, suo, sact])?;
                    self.mark("swiglu")?;
                } else if !l.gu_h16 && !l.dn_h16 && (!l.dn_h32 || m <= tc.warp_moe_maxm()) && tc.can_moe_swiglu(l.gu_fmt, m) {
                    if tc.sfk_ok(l.gu_fmt, l.dn_fmt, m) && tc.sff && tc.sfp && tc.sfp_mask == 3 && !tapping && cal_dir.is_none() {
                        // opt-dec FERRITE_SFF: shared SwiGLU first (independent), then routed gu+dn in one launch
                        launch2(&kb.shared_swiglu, (2, mm), 256, 0, s, &mut args![sgo, suo, sact])?;
                        tc.sff(ep, bt.ent.ptr, bt.nexp.ptr, bt.prs.ptr, mx_moe, ea, dno, m, s)?;
                        sff_used = true;
                    } else if tc.sfk_ok(l.gu_fmt, l.dn_fmt, m) {
                        if tc.sfp && tc.sfp_mask & 1 != 0 { tc.sfp_gu(ep, bt.ent.ptr, bt.nexp.ptr, bt.prs.ptr, mx_moe, ea, m, s)?; }
                        else { tc.sfk_gu(ep, bt.ent.ptr, bt.nexp.ptr, bt.prs.ptr, mx_moe, ea, m, s)?; }
                        sfk_used = true;
                    } else {
                        tc.moe_gu_swiglu(l.gu_fmt, ep, bt.ent.ptr, bt.nexp.ptr, bt.prs.ptr, mx_moe, ea, m, s)?;
                    }
                    fused_gu = true;
                    self.mark("exp_gu")?;
                    if !sff_used { launch2(&kb.shared_swiglu, (2, mm), 256, 0, s, &mut args![sgo, suo, sact])?; }
                    self.mark("swiglu")?;
                } else if !tapping && cal_dir.is_none() && tc.pmq_ok(l.gu_fmt, l.dn_fmt, l.dn_h32) {
                    tc.pmq_gu_sw(ep, bt.ent.ptr, bt.nexp.ptr, bt.prs.ptr, mx_moe, ea, m, s)?;
                    self.mark("exp_gu")?;
                    launch2(&kb.shared_swiglu, (2, mm), 256, 0, s, &mut args![sgo, suo, sact])?;
                    self.mark("swiglu")?;
                } else {
                    tc.moe_f(l.gu_fmt, true, ep, bt.ent.ptr, bt.nexp.ptr, bt.prs.ptr, mx_moe, guo, m, s)?;
                    self.mark("exp_gu")?;
                    let gbf: i32 = tc.bf16out as i32;
                    let sw_fn = if l.dn_h32 { &kb.swiglu_h32 } else if l.dn_h16 { &kb.swiglu_h16 } else { &kb.swiglu };
                    launch2(sw_fn, (((MOE_SWIGLU_TOT + 255) / 256) as u32, mm), 256, 0, s, &mut args![guo, ea, sgo, suo, sact, gbf])?;
                    self.mark("swiglu")?;
                }
                if let Some(ref cdir) = cal_dir {
                    use std::io::Write;
                    self.s.sync()?;
                    let mut buf_mx = vec![0u8; m * D * 2];
                    let mut buf_id = vec![0u8; m * MOE_TOPK * 4];
                    let mut buf_ea = vec![0u8; m * MOE_ACT_TOT * 2];
                    unsafe {
                        cuda::dtoh_raw(buf_mx.as_mut_ptr(), mx, buf_mx.len())?;
                        cuda::dtoh_raw(buf_id.as_mut_ptr(), ids, buf_id.len())?;
                        cuda::dtoh_raw(buf_ea.as_mut_ptr(), ea, buf_ea.len())?;
                    }
                    std::fs::OpenOptions::new().create(true).append(true).open(format!("{cdir}/L{wl:02}_mixed.bin"))?.write_all(&buf_mx)?;
                    std::fs::OpenOptions::new().create(true).append(true).open(format!("{cdir}/L{wl:02}_ids.bin"))?.write_all(&buf_id)?;
                    std::fs::OpenOptions::new().create(true).append(true).open(format!("{cdir}/L{wl:02}_eact.bin"))?.write_all(&buf_ea)?;
                }
                if let Some((xq_dn, xs_dn)) = nv4_act {
                    pending_acc = tc.moe_dn_from_nv4(ep_dn, bt.ent.ptr, bt.nexp.ptr, bt.prs.ptr, xq_dn, xs_dn, dno, m, s)?;
                } else if sff_used {
                    pending_acc = 0;
                } else if sfk_used {
                    if tc.sfp && tc.sfp_mask & 2 != 0 { tc.sfp_dn(ep, bt.ent.ptr, bt.nexp.ptr, bt.prs.ptr, ea, dno, m, s)?; } else { tc.sfk_dn(ep, bt.ent.ptr, bt.nexp.ptr, bt.prs.ptr, ea, dno, m, s)?; }
                    pending_acc = 0;
                } else if l.dn_h32 {
                    tc.moe_dn_sf4d(l.dn_fmt, fused_gu, ep, bt.ent.ptr, bt.nexp.ptr, bt.prs.ptr, ea, dno, m, s)?;
                    pending_acc = 0;
                } else if !l.dn_h16 && tc.can_moe_dn_acc(l.dn_fmt, m) {
                    tc.moe_dn_acc(ep, bt.ent.ptr, bt.nexp.ptr, bt.prs.ptr, ea, wt, dno, m, s)?;
                    pending_acc = -1;
                } else {
                    tc.moe_f(l.dn_fmt, false, ep, bt.ent.ptr, bt.nexp.ptr, bt.prs.ptr, ea, dno, m, s)?;
                    pending_acc = 0;
                }
                self.mark("exp_dn")?;
                self.kcls(2);
                self.glin(&l.sd, b.sact.ptr, MOE_I, b.sd_out.ptr, D | crate::tc::BF16_OUT, m)?;
                self.kcls(0);
                self.mark("shared")?;
                if tapping {
                    self.tap(vi, "36 moe.eact", b.eact.ptr, MOE_ACT_TOT * 2, MOE_ACT_TOT * 2, 0)?; self.tap(vi, "37 moe.sact", b.sact.ptr, MOE_I * 2, MOE_I * 2, 0)?;
                    if tc.bf16out && tc.dn_bf != 0 && pending_acc == 0 { self.tap(vi, "38 moe.dn", tc.dn_bf, MOE_TOPK * D * 2, MOE_TOPK * D * 2, 0)?; }
                    else { self.tap(vi, "38 moe.dn", b.dn_out.ptr, MOE_NSLOTS * D * 4, MOE_NSLOTS * D * 4, 1)?; }
                    self.tap(vi, "39 moe.sd", b.sd_out.ptr, D * 2, D * 2, 0)?;
                }
                pending = true;
            }
            let fin_rinv = pending && rinv_ok && self.fin.mx.is_some();
            if tail_done {
            } else if fin_rinv && hc_strip > 0 && m > hc_strip {
                self.wb_hc_read_stripped(true, pending_acc, b.inj_m.ptr, &self.fin, 0, m, hc_strip)?;
                self.mark("hc_strip")?;
            } else {
                let mut skip_fin_norm = false;
                if pending {
                    self.wb_moe_norm_b(m, true, pending_acc, self.fin.norm, 0, 0, fin_rinv)?;
                    skip_fin_norm = true;
                }
                self.mark("wb")?;
                if tapping { self.tap(99, "01 wbF.h", h, SD * 2, SD * 2, 0)?; self.tap(99, "02 wbF.normed", b.normed.ptr, SD * 2, SD * 2, 0)?; }
                self.kcls(2);
                self.hc_read_b(&self.fin, 0, m, skip_fin_norm, true, fin_rinv)?;
                self.kcls(0);
                self.mark("hc_read")?;
                if tapping { self.tap(99, "05 fin.mixed", b.mixed.ptr, D * 2, D * 2, 0)?; }
            }
            let use_head_fp4 = !head2 && nl > 0 && nl <= 12 && self.lm_head_fp4.is_some();
            if head2 {
                let (src, dst) = (b.mixed.ptr, b.lmx.ptr);
                launch2(&kb.gather, ((D / 256) as u32, nl as u32), 256, 0, s, &mut args![src, p_lr, dst])?;
                let (f4, w4, s4, g4) = h4.unwrap();
                let l4 = Lin { fmt: f4, n: VOCAB, k: D, w: w4, sc: s4, ws2: g4, _own: vec![] };
                self.glin(&l4, b.lmx.ptr, D, b.logits.ptr, VOCAB | crate::tc::BF16_OUT, nl)?;
                let (lg, v_, am, nul, kk) = (b.logits.ptr, VOCAB as i32, b.amax.ptr, 0u64, H2_K as i32);
                launch(&kb.argmax_bf16, nl as u32, 1024, 0, s, &mut args![lg, v_, am, nul])?;
                let (hi, cn, cv, ci, oi, ov) = (b.tk_hist.ptr, b.tk_cnt.ptr, b.tk_cv.ptr, b.tk_ci.ptr, b.tkp.ptr, b.tkp.ptr + (nl * H2_K * 4) as u64);
                launch2(&kb.tk_hist_bf16, (32, nl as u32), 256, 0, s, &mut args![lg, v_, am, hi])?;
                launch2(&kb.tk_collect_bf16, (32, nl as u32), 256, 0, s, &mut args![lg, v_, am, hi, cn, cv, ci, kk])?;
                launch(&kb.tk_rank, nl as u32, 1024, 0, s, &mut args![cn, cv, ci, hi, oi, ov, kk])?;
                // Re-score each row's H2_K candidates in-place against exact MXFP8 lm_head (zero gather copies, 8x less compute!)
                let (hw, hs, lx, hy) = (self.lm_head.w, self.lm_head.sc, b.lmx.ptr, b.h2_y.ptr);
                launch2(&kb.h2_rescore, ((H2_K / 4) as u32, nl as u32), 128, 0, s, &mut args![hw, hs, lx, oi, hy, kk])?;
            } else if nl > 0 {
                let (src, dst) = (b.mixed.ptr, b.lmx.ptr);
                launch2(&kb.gather, ((D / 256) as u32, nl as u32), 256, 0, s, &mut args![src, p_lr, dst])?;
                let (head_lin, mg_p) = if use_head_fp4 {
                    (self.lm_head_fp4.as_ref().unwrap(), b.margin.ptr)
                } else {
                    (&self.lm_head, 0u64)
                };
                if use_lg_bf16 {
                    self.glin(head_lin, b.lmx.ptr, D, b.logits.ptr, VOCAB | crate::tc::BF16_OUT, nl)?;
                    let (lg, v_, am) = (b.logits.ptr, VOCAB as i32, b.amax.ptr);
                    launch(&kb.argmax_bf16, nl as u32, 1024, 0, s, &mut args![lg, v_, am, mg_p])?;
                } else {
                    self.glin(head_lin, b.lmx.ptr, D, b.logits.ptr, VOCAB, nl)?;
                    let (lg, v_, am) = (b.logits.ptr, VOCAB as i32, b.amax.ptr);
                    launch(&kb.argmax, nl as u32, 1024, 0, s, &mut args![lg, v_, am, mg_p])?;
                    if want_tk {
                        let (oi, ov) = (b.tkp.ptr, b.tkp.ptr + (nl * 256) as u64);
                        let (hi, cn, cv, ci) = (b.tk_hist.ptr, b.tk_cnt.ptr, b.tk_cv.ptr, b.tk_ci.ptr);
                        launch2(&kb.tk_hist, (32, nl as u32), 256, 0, s, &mut args![lg, v_, am, hi])?;
                        let kk = 64i32;
                        launch2(&kb.tk_collect, (32, nl as u32), 256, 0, s, &mut args![lg, v_, am, hi, cn, cv, ci, kk])?;
                        launch(&kb.tk_rank, nl as u32, 1024, 0, s, &mut args![cn, cv, ci, hi, oi, ov, kk])?;
                    }
                }
            }
        }
        if capturing {
            let g = s.end_capture()?;
            s.launch_graph(&g)?;
            bt.graphs.as_ref().unwrap().borrow_mut().insert(gkey, g);
        }
        let mut out = Vec::with_capacity(nl);
        let used_fp4 = !head2 && nl > 0 && nl <= 12 && self.lm_head_fp4.is_some();
        if head2 {
            unsafe {
                cuda::dtoh_async(bt.h_tkp.ptr, b.tkp.ptr, nl * H2_K * 8, s)?;
                cuda::dtoh_async(bt.h_h2y.ptr, b.h2_y.ptr, nl * H2_K * 4, s)?;
            }
        } else if nl > 0 {
            unsafe {
                cuda::dtoh_async(bt.h_amax.ptr, b.amax.ptr, nl * 4, s)?;
                if used_fp4 { cuda::dtoh_async(bt.h_margin.ptr, b.margin.ptr, nl * 4, s)?; }
                if want_tk {
                    cuda::dtoh_async(bt.h_tkp.ptr, b.tkp.ptr, nl * 512, s)?;
                }
            }
        }
        let t_enq = t_host0.elapsed().as_secs_f64();
        if bt.chunk_async && nl == 0 && !head2 && !capturing && bt.prof.is_none() && taps_row().is_none() {
            // nothing to read back: leave the pass running (meta_ev was recorded after its uploads)
            bt.in_flight.set(true);
            bt.tk_rows.set(0); bt.last_nl.set(0); bt.logits_fp4.set(false); bt.logits_bf16.set(use_lg_bf16); bt.h2_rows.set(0);
            if host_timing() { eprintln!("hostt m={m} nseg={nseg} async enqueue {:.3} ms", t_enq * 1e3); }
            return Ok(vec![]);
        }
        s.sync()?;
        if host_timing() {
            let t_all = t_host0.elapsed().as_secs_f64();
            eprintln!("hostt m={m} nseg={nseg} graphed={} enqueue {:.3} ms total {:.3} ms", replayed || capturing, t_enq * 1e3, t_all * 1e3);
        }
        bt.tk_rows.set(if want_tk { nl } else { 0 });
        bt.last_nl.set(nl);
        bt.logits_fp4.set(used_fp4);
        bt.logits_bf16.set(use_lg_bf16);
        bt.h2_rows.set(0);
        if head2 {
            // Host side of the screen: exact (bf16-rounded, like argmax_b) logits of the candidates, ordered (value desc, id asc).
            // A token outside the FP4 top-K has exact logit <= fK + err, so the exact top-n is certain once e_n - fK clears the margin.
            let ids = unsafe { std::slice::from_raw_parts(bt.h_tkp.ptr as *const i32, nl * H2_K) };
            let fv = unsafe { std::slice::from_raw_parts((bt.h_tkp.ptr as *const f32).add(nl * H2_K), nl * H2_K) };
            let y = unsafe { std::slice::from_raw_parts(bt.h_h2y.ptr as *const f32, nl * H2_K) };
            let am = unsafe { std::slice::from_raw_parts_mut(bt.h_amax.ptr as *mut i32, bt.vcap) };
            let mg = unsafe { std::slice::from_raw_parts_mut(bt.h_margin.ptr as *mut f32, bt.vcap) };
            let mut top = bt.h2_top.borrow_mut();
            top.clear();
            let mut ok = true;
            for r in 0..nl {
                if ids[r * H2_K] < 0 { ok = false; break; }
                let mut c: Vec<(u32, f32)> = (0..H2_K).map(|j| {
                    (ids[r * H2_K + j] as u32, crate::fp::bf16_to_f32(f32_to_bf16(y[r * H2_K + j])))
                }).collect();
                let ord = |a: &(u32, f32), b: &(u32, f32)| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal).then(a.0.cmp(&b.0));
                c.select_nth_unstable_by(63, ord);
                c.truncate(64);
                c.sort_unstable_by(ord);
                let fk = fv[r * H2_K + H2_K - 1];
                if !(c[0].1 - fk >= bt.h2_margin_g) { ok = false; break; }
                am[r] = c[0].0 as i32; mg[r] = f32::INFINITY;
                top.push((c, fk));
            }
            drop(top);
            let (calls, fb_g, fb_s) = bt.h2_stats.get();
            if ok {
                // The logits buffer holds FP4 logits: mark it inexact so full-logit readers recompute the MXFP8 head first.
                bt.logits_fp4.set(true);
                bt.h2_rows.set(nl);
                bt.h2_stats.set((calls + 1, fb_g, fb_s));
            } else {
                bt.h2_stats.set((calls + 1, fb_g + 1, fb_s));
                bt.logits_fp4.set(true);
                let _ = self.exact_head_range(0, nl)?;
            }
        }
        if used_fp4 { bt.head_calls.set(bt.head_calls.get() + 1); }
        self.mark("head")?;
        if nl > 0 {
            let am = unsafe { std::slice::from_raw_parts(bt.h_amax.ptr as *const i32, nl) };
            for (i, &r) in lrows.iter().enumerate() { out.push((r as usize, am[i] as u32)); }
            if used_fp4 && nl == 1 && self.head_margin(0) < self.head_margin {
                out[0].1 = self.exact_head_range(0, 1)?[0];
                bt.logits_fp4.set(false);
            }
        }
        Ok(out)
    }

    /// debug (test-rowseq FERRITE_RS_GDNHASH=1): per GDN layer FNV hashes of [slot-0 state, g rows, delta rows, k rows] of the last pass
    pub fn dbg_gdn_hash(&self, rows: usize) -> R<Vec<[u64; 4]>> {
        self.s.sync()?;
        let bt = self.bat.as_ref().ok_or("batch not enabled")?;
        let b = &bt.b;
        let (gbuf, dbuf, kbuf) = if bt.gbuf_cur == 0 { (&b.gbuf, &b.dbuf, &b.kbuf) } else { (&b.gbuf2, &b.dbuf2, &b.kbuf2) };
        let fnv = |v: &[u8]| -> u64 { let mut h = 0xcbf29ce484222325u64; for c in v.chunks(8) { let mut w = [0u8; 8]; w[..c.len()].copy_from_slice(c); h ^= u64::from_le_bytes(w); h = h.wrapping_mul(0x100000001b3); } h };
        let mut out = vec![];
        for (li, l) in bt.ls.iter().enumerate() {
            let Some(st) = &l.st else { continue };
            let sv: Vec<u8> = st.download(GDN_NV * 128 * 128 * bt.st_bytes)?;
            let gv: Vec<u8> = gbuf.download_at(li * bt.vcap * GDN_NV * 4, rows * GDN_NV * 4)?;
            let dv: Vec<u8> = dbuf.download_at(li * bt.vcap * GDN_VDIM * 4, rows * GDN_VDIM * 4)?;
            let kv: Vec<u8> = kbuf.download_at(li * bt.vcap * 2048 * 4, rows * 2048 * 4)?;
            out.push([fnv(&sv), fnv(&gv), fnv(&dv), fnv(&kv)]);
        }
        Ok(out)
    }

    /// debug: FNV hashes of the per-pass buffers a commit reads, and of the slot state
    pub fn dbg_buf_hashes(&self) -> R<Vec<(&'static str, u64)>> {
        self.s.sync()?;
        let bt = self.bat.as_ref().ok_or("batch not enabled")?;
        let b = &bt.b;
        let fnv = |d: &DBuf| -> R<u64> { let v: Vec<u8> = d.download(d.bytes.min(256 << 20))?; let mut h = 0xcbf29ce484222325u64; for c in v.chunks(8) { let mut w = [0u8; 8]; w[..c.len()].copy_from_slice(c); h ^= u64::from_le_bytes(w); h = h.wrapping_mul(0x100000001b3); } Ok(h) };
        let mut out = vec![("curb", fnv(&b.curb)?), ("nrb", fnv(&b.nrb)?), ("gbuf", fnv(&b.gbuf)?), ("dbuf", fnv(&b.dbuf)?), ("kbuf", fnv(&b.kbuf)?), ("gbuf2", fnv(&b.gbuf2)?), ("dbuf2", fnv(&b.dbuf2)?), ("kbuf2", fnv(&b.kbuf2)?),
            ("cseg", fnv(&b.cseg)?), ("meta", fnv(&b.meta)?), ("tails", fnv(&bt.tails)?), ("p_qkv", fnv(&b.p_qkv)?), ("gact", fnv(&b.gact)?), ("h", fnv(&b.h)?), ("mixed", fnv(&b.mixed)?)];
        for l in &bt.ls { if let Some(c) = &l.conv { out.push(("conv", fnv(c)?)); } if let Some(st) = &l.st { out.push(("state", fnv(st)?)); } }
        Ok(out)
    }

    pub fn head_margin_thresh(&self) -> f32 { self.head_margin }

    pub fn head_margin(&self, row: usize) -> f32 {
        let bt = self.bat.as_ref().unwrap();
        if !bt.logits_fp4.get() { return f32::INFINITY; }
        unsafe { *std::slice::from_raw_parts(bt.h_margin.ptr as *const f32, bt.vcap).get(row).unwrap_or(&f32::INFINITY) }
    }

    pub fn head_amax(&self, row: usize) -> u32 {
        let bt = self.bat.as_ref().unwrap();
        unsafe { *std::slice::from_raw_parts(bt.h_amax.ptr as *const i32, bt.vcap).get(row).unwrap_or(&0) as u32 }
    }

    /// Recompute exact MXFP8 lm_head + argmax for logit rows [start..start+count] (margin fallback).
    pub fn exact_head_range(&self, start: usize, count: usize) -> R<Vec<u32>> {
        let bt = self.bat.as_ref().ok_or("batch not enabled")?;
        if count == 0 { return Ok(vec![]); }
        if !bt.logits_fp4.get() {
            let am = unsafe { std::slice::from_raw_parts(bt.h_amax.ptr as *const i32, bt.vcap) };
            return Ok((start..start + count).map(|i| am[i] as u32).collect());
        }
        let b = &bt.b;
        let nl = bt.last_nl.get();
        let up_count = nl.saturating_sub(start).max(count);
        let lmx_p = b.lmx.ptr + (start * D * 2) as u64;
        let lg_p = b.logits.ptr + (start * VOCAB * 4) as u64;
        let am_p = b.amax.ptr + (start * 4) as u64;
        self.kcls(2);
        self.glin(&self.lm_head, lmx_p, D, lg_p, VOCAB, up_count)?;
        self.kcls(0);
        let (v_, nul) = (VOCAB as i32, 0u64);
        launch(&bt.k.argmax, up_count as u32, 1024, 0, &self.s, &mut args![lg_p, v_, am_p, nul])?;
        unsafe {
            cuda::dtoh_async(bt.h_amax.ptr.add(start * 4), am_p, up_count * 4, &self.s)?;
        }
        self.s.sync()?;
        bt.head_fallbacks.set(bt.head_fallbacks.get() + 1);
        if start == 0 && up_count >= nl { bt.logits_fp4.set(false); bt.logits_bf16.set(false); }
        let mg = unsafe { std::slice::from_raw_parts_mut(bt.h_margin.ptr as *mut f32, bt.vcap) };
        for i in start..start + up_count { mg[i] = f32::INFINITY; }
        let am = unsafe { std::slice::from_raw_parts(bt.h_amax.ptr as *const i32, bt.vcap) };
        Ok((start..start + count).map(|i| am[i] as u32).collect())
    }

    /// Ensure all logit rows of the last pass contain exact MXFP8 logits (for temperature > 0 sampling / oracle logprobs).
    pub fn ensure_exact_logits(&self) -> R<()> {
        let bt = self.bat.as_ref().ok_or("batch not enabled")?;
        let nl = bt.last_nl.get();
        if bt.logits_fp4.get() && nl > 0 {
            let _ = self.exact_head_range(0, nl)?;
            bt.logits_fp4.set(false);
        }
        Ok(())
    }

    /// Exact GPU top-64 (id, logit) for a logit row (2,000x less D2H than logits_of!).
    pub fn set_want_topk(&self, v: bool) { if let Some(bt) = &self.bat { bt.want_tk.set(v); } }

    pub fn head2_stats(&self) -> Option<(u64, u64, u64)> { self.bat.as_ref().filter(|b| b.head2).map(|b| b.h2_stats.get()) }

    /// Exact top-64 (id, logit) of a logit row, sorted; `need_k` is how many leading entries the caller will actually use.
    pub fn topk64_of_nuc(&self, row: usize, need_k: usize, temp: f32, top_p: f32) -> R<Vec<(u32, f32)>> {
        let bt = self.bat.as_ref().ok_or("batch not enabled")?;
        if row < bt.h2_rows.get() {
            let top = bt.h2_top.borrow();
            let (c, fk) = &top[row];
            let k = if need_k == 0 { 64 } else { need_k.min(64) };
            let u_max = *fk + bt.h2_margin_s;
            if c[k - 1].1 >= u_max { return Ok(c.clone()); }
            if top_p < 0.9999 && temp > 1e-5 && need_k > 0 {
                let m = c[..k].iter().take_while(|x| x.1 >= u_max).count();
                if m >= 1 {
                    let mx = c[0].1 as f64;
                    let t = temp as f64;
                    let w: Vec<f64> = c[..k].iter().map(|&(_, v)| ((v as f64 - mx) / t).exp()).collect();
                    let z_lo: f64 = w.iter().sum();
                    let p_cert: f64 = w[..m].iter().sum();
                    let rem_max = (k - m) as f64 * ((u_max as f64 - mx) / t).exp();
                    let z_hi = p_cert + rem_max;
                    let tp = top_p as f64;
                    let cut_of = |z: f64| -> usize {
                        let mut acc = 0.0;
                        for (j, &x) in w[..m].iter().enumerate() { acc += x / z; if acc >= tp { return j + 1; } }
                        m + 1
                    };
                    let c_lo = cut_of(z_lo);
                    let c_hi = cut_of(z_hi);
                    if c_hi <= m && c_lo == c_hi { return Ok(c.clone()); }
                }
            }
            drop(top);
        }
        self.topk64_of(row, need_k)
    }

    pub fn topk64_of(&self, row: usize, need_k: usize) -> R<Vec<(u32, f32)>> {
        let bt = self.bat.as_ref().ok_or("batch not enabled")?;
        if row < bt.h2_rows.get() {
            let top = bt.h2_top.borrow();
            let (c, fk) = &top[row];
            let k = if need_k == 0 { 64 } else { need_k.min(64) };
            if c[k - 1].1 - *fk >= bt.h2_margin_s { return Ok(c.clone()); }
            drop(top);
            let st = bt.h2_stats.get();
            bt.h2_stats.set((st.0, st.1, st.2 + 1));
            bt.h2_rows.set(0);
        }
        if row < bt.tk_rows.get() {
            let nl = bt.tk_rows.get();
            let ids = unsafe { std::slice::from_raw_parts((bt.h_tkp.ptr as *const i32).add(row * 64), 64) };
            let vals = unsafe { std::slice::from_raw_parts((bt.h_tkp.ptr as *const f32).add((nl + row) * 64), 64) };
            if ids[0] >= 0 { return Ok((0..64).map(|i| (ids[i] as u32, vals[i])).collect()); }
            if std::env::var("FERRITE_TK_DEBUG").is_ok() { eprintln!("tk fallback row {row} nl {nl} n {}", ids[1]); }
        }
        // 2-stage fallback: candidate overflow, FP4 head, or a pass that did not ask for top-k.
        self.ensure_exact_logits()?;
        if bt.logits_bf16.get() {
            let lg = self.logits_of(row)?;
            let mut v: Vec<(u32, f32)> = lg.into_iter().enumerate().map(|(i, x)| (i as u32, x)).collect();
            let ord = |a: &(u32, f32), b: &(u32, f32)| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal).then(a.0.cmp(&b.0));
            v.select_nth_unstable_by(63, ord);
            v.truncate(64);
            v.sort_unstable_by(ord);
            return Ok(v);
        }
        let b = &bt.b;
        let lg_p = b.logits.ptr + (row * VOCAB * 4) as u64;
        let (v_i, ti, tv, oi, ov) = (VOCAB as i32, b.tk_tmp_i.ptr, b.tk_tmp_v.ptr, b.tk_out_i.ptr, b.tk_out_v.ptr);
        launch2(&bt.k.tk64_p1, (64, 1), 512, 0, &self.s, &mut args![lg_p, v_i, ti, tv])?;
        launch(&bt.k.tk64_p2, 1, 512, 0, &self.s, &mut args![ti, tv, oi, ov])?;
        unsafe {
            cuda::dtoh_async(bt.h_tk_i.ptr, oi, 64 * 4, &self.s)?;
            cuda::dtoh_async(bt.h_tk_v.ptr, ov, 64 * 4, &self.s)?;
        }
        self.s.sync()?;
        let ids = unsafe { std::slice::from_raw_parts(bt.h_tk_i.ptr as *const i32, 64) };
        let vals = unsafe { std::slice::from_raw_parts(bt.h_tk_v.ptr as *const f32, 64) };
        Ok((0..64).map(|i| (ids[i] as u32, vals[i])).collect())
    }

    pub fn commit(&mut self, keep: &[(usize, usize)]) -> R<()> {
        let parts: Vec<(usize, usize, usize)> = keep.iter().map(|&(s, n)| (s, 0, n)).collect();
        if let Some(bt) = &self.bat {
            for &(_, _, slot) in &bt.last_seg {
                if !keep.iter().any(|k| k.0 == slot) { return Err("slot of the last pass missing in commit".into()); }
            }
        }
        self.commit_rows(&parts)?;
        self.bat.as_mut().unwrap().last_verify = false;
        Ok(())
    }
    pub fn finish_commit(&mut self) { if let Some(b) = self.bat.as_mut() { b.last_verify = false; } }

    pub fn commit_rows(&mut self, parts: &[(usize, usize, usize)]) -> R<()> {
        let bt = self.bat.as_mut().ok_or("batch not enabled")?;
        if !bt.last_verify { return Err("commit without a verify pass".into()); }
        let mut cseg: Vec<i32> = vec![];
        for &(slot, skip, n) in parts {
            let &(b0, len, _) = bt.last_seg.iter().find(|x| x.2 == slot).ok_or("commit: slot not in the last pass")?;
            if skip + n > len { return Err("commit keeps more rows than the pass had".into()); }
            cseg.extend_from_slice(&[(b0 + skip) as i32, n as i32, slot as i32]);
            let mut h = if skip == 0 { bt.pre_hist[slot] } else { bt.hist[slot] };
            for r in b0 + skip..b0 + skip + n { h = [h[1], bt.last_toks[r] as i64]; }
            bt.hist[slot] = h;
        }
        if cseg.is_empty() { return Ok(()); }
        let defer_gdn = {
            let bt = self.bat.as_ref().unwrap();
            bt.lazy_gdn && bt.b.n_gdn > 0
        };
        if defer_gdn && self.bat.as_ref().unwrap().pend_gdn.iter().any(|x| x.1 > 0) {
            self.flush_pend_gdn(None)?;
        }
        let bt = self.bat.as_ref().unwrap();
        let b = &bt.b;
        unsafe {
            // The copy is asynchronous: it reads the pinned buffer when the stream gets to it. Two commits (or a commit and a
            // pending-GDN flush) with queued work ahead of them used to share one staging buffer, so the first commit could run
            // with the second one's segments (seen after a drafter absorb: the prompt was committed with the wrong rows).
            // FERRITE_CSEG_RING staging slots (default 8, 1 = old) are used in turn; every pass ends with a stream sync.
            let hp = bt.h_cseg.ptr.add((bt.cseg_ix.get() % bt.cseg_ring) * (bt.vcap * 12 + 64));
            bt.cseg_ix.set(bt.cseg_ix.get() + 1);
            std::ptr::copy_nonoverlapping(cseg.as_ptr() as *const u8, hp, cseg.len() * 4);
            cuda::htod_async(b.cseg.ptr, hp, cseg.len() * 4, &self.s)?;
        }
        let ns = (cseg.len() / 3) as u32;
        let (cs, mmx_i) = (b.cseg.ptr, bt.vcap as i32);
        if b.n_gdn > 0 {
            let (ents_p, ng_i) = (b.gdn_ents.ptr, b.n_gdn as i32);
            let curb_p = b.curb.ptr;
            launch2(&bt.k.ccommit_all, ((SD / 256) as u32, (b.n_gdn as u32) * ns), 256, 0, &self.s, &mut args![ents_p, ng_i, curb_p, mmx_i, cs])?;
            if !defer_gdn {
                let (gb_p, db_p, kb_p) = if bt.gbuf_cur == 0 {
                    (b.gbuf.ptr, b.dbuf.ptr, b.kbuf.ptr)
                } else {
                    (b.gbuf2.ptr, b.dbuf2.ptr, b.kbuf2.ptr)
                };
                let rr_i = bt.gdn_rowround as i32;
                launch2(&bt.k.gcommit_all, (GDN_NV as u32, 4 * (b.n_gdn as u32) * ns), 128, 0, &self.s, &mut args![ents_p, ng_i, gb_p, db_p, kb_p, mmx_i, cs, rr_i])?;
            }
        }
        let (tl, nrb) = (bt.tails.ptr, b.nrb.ptr);
        launch2(&bt.k.ple_commit, ((SD / 256) as u32, ns), 256, 0, &self.s, &mut args![tl, nrb, cs])?;
        if defer_gdn {
            let bt = self.bat.as_mut().unwrap();
            for chunk in cseg.chunks_exact(3) {
                bt.pend_gdn[chunk[2] as usize] = (chunk[0], chunk[1]);
            }
            bt.pend_gdn_buf = bt.gbuf_cur;
        }
        Ok(())
    }

    pub fn has_mtp(&self) -> bool { self.mtp.is_some() }
    pub fn has_dflash(&self) -> bool { self.dflash.is_some() }
    pub fn dflash_block_size(&self) -> usize { self.dflash.as_ref().map(|d| d.block_size).unwrap_or(0) }
    pub fn dflash_absorb(&mut self, items: &[(i32, i32, i32)]) -> R<()> {
        let df = self.dflash.as_mut().ok_or("dflash not loaded")?;
        let bt = self.bat.as_ref().ok_or("batch not enabled")?;
        let tc = bt.tc.as_ref().ok_or("dflash requires FERRITE_TC=1")?;
        cuda::set_pdl_paused(true);
        let r = df.absorb_ctx(items, tc, bt.b.skp.ptr, &self.s);
        cuda::set_pdl_paused(false);
        r
    }
    pub fn dflash_sub_hi(&self) -> u32 { self.dflash.as_ref().map(|d| d.sub_vocab_hi).unwrap_or(0) }
    pub fn dflash_draft(&mut self, reqs: &[(usize, usize, u32, f32, bool, f32)], uniforms: &[f32], bsz_req: usize, use_sub: bool) -> R<Vec<(Vec<u32>, Vec<[u32; crate::dflash::DF_TOPK]>, Vec<[f32; crate::dflash::DF_TOPK]>)>> {
        let df = self.dflash.as_mut().ok_or("dflash not loaded")?;
        let bt = self.bat.as_ref().ok_or("batch not enabled")?;
        let tc = bt.tc.as_ref().ok_or("dflash requires FERRITE_TC=1")?;
        let lm_use = self.lm_head_fp4.as_ref().unwrap_or(&self.lm_head);
        let lm = (lm_use.fmt, lm_use.w, lm_use.sc, lm_use.ws2);
        cuda::set_pdl_paused(true);
        let r = df.draft_blocks(reqs, uniforms, bsz_req, use_sub, self.embed, lm, tc, bt.b.skp.ptr, &self.s);
        cuda::set_pdl_paused(false);
        r
    }
    pub fn dflash_draft_tree(&mut self, reqs: &[(usize, usize, u32, f32, bool, f32)], bsz_req: usize, tree_b: usize, use_sub: bool) -> R<Vec<crate::dflash::DraftTree>> {
        let df = self.dflash.as_mut().ok_or("dflash not loaded")?;
        let bt = self.bat.as_ref().ok_or("batch not enabled")?;
        let tc = bt.tc.as_ref().ok_or("dflash requires FERRITE_TC=1")?;
        let lm_use = self.lm_head_fp4.as_ref().unwrap_or(&self.lm_head);
        let lm = (lm_use.fmt, lm_use.w, lm_use.sc, lm_use.ws2);
        cuda::set_pdl_paused(true);
        let r = df.draft_tree(reqs, bsz_req, tree_b, use_sub, self.embed, lm, tc, bt.b.skp.ptr, &self.s);
        cuda::set_pdl_paused(false);
        r
    }

    /// 100% CUDA-graphed bit-exact speculative tree verification pass (TreeWY GDN + exact ancestor-masked GQA + PLE tree).
    /// Does NOT mutate recurrent/conv/PLE state; call `commit_tree` with the accepted path afterward.
    fn drain_in_flight(&self) -> R<()> {
        if let Some(bt) = &self.bat { if bt.in_flight.get() { bt.meta_ev.sync()?; bt.in_flight.set(false); } }
        Ok(())
    }
    pub fn forward_tree(&mut self, slot: usize, pos0: usize, tree: &crate::dflash::DraftTree) -> R<Vec<u32>> {
        self.drain_in_flight()?;
        self.flush_pend_gdn(None)?;
        if let Some(bt) = self.bat.as_mut() { if slot < bt.nslot { bt.slot_clean[slot] = false; } }
        let m = tree.n;
        {
            let bt = self.bat.as_ref().ok_or("batch not enabled")?;
            if m < 2 || m > crate::dflash::TREE_MAX || m > bt.vcap {
                return Err(format!("forward_tree: invalid m={m}").into());
            }
            if slot >= bt.nslot || pos0 + m > bt.maxpos {
                return Err(format!("forward_tree: slot {slot} pos0 {pos0} m {m} out of range").into());
            }
        }
        let mut meta: Vec<i32> = Vec::with_capacity(4 * m);
        for u in 0..m { meta.push(tree.toks[u] as i32); }
        for u in 0..m { meta.push((pos0 + tree.dep[u] as usize) as i32); }
        for _ in 0..m { meta.push(slot as i32); }
        for u in 0..m { meta.push(u as i32); }

        let mut tm = [0i32; 130];
        tm[0] = slot as i32;
        tm[1] = pos0 as i32;
        for u in 0..m {
            tm[2 + u] = tree.par[u];
            tm[34 + u] = tree.msk[u] as i32;
            tm[66 + u] = (pos0 + m - 1) as i32;
            tm[98 + u] = ((pos0 & !3).saturating_sub(1)) as i32;
        }

        let ple_gpu = self.ple.gtab != 0;
        let mut emb = vec![0u16; if ple_gpu { 0 } else { m * D }];
        let mut pids: Vec<i32> = Vec::with_capacity(if ple_gpu { m * 16 } else { 0 });
        {
            let bt = self.bat.as_mut().unwrap();
            let pre = bt.hist[slot];
            for u in 0..m {
                if pos0 + tree.dep[u] as usize >= 2052 { bt.long_rows += 1; }
                let p1 = tree.par[u];
                let p2 = if p1 >= 0 { tree.par[p1 as usize] } else { -1 };
                let mut hu = if p1 < 0 {
                    pre
                } else if p2 < 0 {
                    [pre[1], tree.toks[p1 as usize] as i64]
                } else {
                    [tree.toks[p2 as usize] as i64, tree.toks[p1 as usize] as i64]
                };
                if ple_gpu { pids.extend_from_slice(&Self::ple_ids(&self.ple, &mut hu, tree.toks[u])); }
                else { Self::ple_row(&self.ple, &self.view, &mut hu, tree.toks[u], &mut emb[u * D..(u + 1) * D]); }
            }
        }
        let bt = self.bat.as_ref().unwrap();
        let b = &bt.b;
        unsafe {
            std::ptr::copy_nonoverlapping(meta.as_ptr() as *const u8, bt.h_meta.ptr, meta.len() * 4);
            cuda::htod_async(b.meta.ptr, bt.h_meta.ptr, meta.len() * 4, &self.s)?;
            std::ptr::copy_nonoverlapping(tm.as_ptr() as *const u8, bt.h_tree_meta.ptr, 130 * 4);
            cuda::htod_async(b.tree_meta.ptr, bt.h_tree_meta.ptr, 130 * 4, &self.s)?;
            if ple_gpu {
                std::ptr::copy_nonoverlapping(pids.as_ptr() as *const u8, bt.h_pids.ptr, pids.len() * 4);
                cuda::htod_async(b.pids.ptr, bt.h_pids.ptr, pids.len() * 4, &self.s)?;
            } else {
                b.emb.upload(&emb)?;
                self._d.sync()?;
            }
        }
        let mp = b.meta.ptr;
        let (p_ids, p_pos, p_slot, p_lr) = (mp, mp + 4 * m as u64, mp + 8 * m as u64, mp + 12 * m as u64);
        let tp = b.tree_meta.ptr;
        let (p_hdr, p_par, p_msk, p_tpos_end, p_qsa_pos) = (tp, tp + 8, tp + 136, tp + 264, tp + 392);
        let s = &self.s; let kb = &bt.k; let mm = m as u32; let mi = m as i32;
        let maxpos = bt.maxpos as i32;
        let any_long = (pos0 >> 2) > 512;
        let (e, h) = (self.embed, b.h.ptr);
        if let Some(p) = &bt.prof { p.borrow_mut().2 += 1; }
        let nl = m;
        let h4 = match (&self.lm_head_q2, &self.lm_head_fp4, &self.dflash) {
            (Some(l), _, _) => Some((l.fmt, l.w, l.sc, l.ws2)),
            (None, Some(l), _) => Some((l.fmt, l.w, l.sc, l.ws2)),
            (None, None, Some(df)) => df.head_fp4(),
            _ => None,
        };
        let head2 = bt.head2 && h4.is_some() && nl <= bt.h2_maxnl && self.lm_head.fmt == crate::tc::MX8;
        let want_tk = !head2 && bt.want_tk.get() && self.lm_head_fp4.is_none();
        let use_lg_bf16 = !head2 && !want_tk && nl >= 4;
        let gkey = (m, any_long, head2, want_tk);
        let (mut capturing, mut replayed) = (false, false);
        if let Some(gs) = &bt.tgraphs {
            if let Some(g) = gs.borrow().get(&gkey) { s.launch_graph(g)?; replayed = true; }
            if !replayed && gs.borrow().len() < 128 { s.begin_capture()?; capturing = true; }
        }
        if !replayed {
            launch2(&kb.embed, ((SD / 256) as u32, mm), 256, 0, s, &mut args![e, p_ids, h])?;
            if ple_gpu {
                let (gt, pi, g, em) = (self.ple.gtab, b.pids.ptr, self.ple.g, b.emb.ptr);
                launch2(&kb.pleg, (16, mm), PLE_HD as u32, 0, s, &mut args![gt, pi, g, em])?;
            }
            let mut pending = false;
            for vi in 0..self.vl.len() {
                let wl = self.vl[vi];
                let l = &self.layers[wl]; let lsl = &bt.ls[vi];
                if !self.loop_marks.is_empty() {
                    let (starts, ends) = (self.loop_marks.iter().any(|x| x.0 == vi), self.loop_marks.iter().find(|x| x.1 == vi).map(|x| x.2));
                    if (starts || ends.is_some()) && pending { self.wb_moe_b(m, true, 0)?; pending = false; }
                    if let Some(al) = ends {
                        let hp = b.h.ptr;
                        let svp = bt.loop_save.as_ref().ok_or("loop save buffer missing")?.ptr;
                        launch2(&kb.lerp, ((SD / 256) as u32, mm), 256, 0, s, &mut args![hp, svp, al])?;
                    }
                    if starts {
                        let svp = bt.loop_save.as_ref().ok_or("loop save buffer missing")?.ptr;
                        cuda::copy_d2d(svp, b.h.ptr, m * SD * 2, s)?;
                    }
                }
                let li = vi;
                let mut skip_ahc_norm = false;
                if wl == 1 {
                    if pending { self.wb_moe_b(m, true, 0)?; pending = false; }
                    self.gmulti(crate::tc::BF16, &[(self.ple.key, 0, 1.0, SD, b.keys.ptr, SD), (self.ple.val, 0, 1.0, D, b.vals.ptr, D)], b.emb.ptr, D, D, m)?;
                    let (k, v, nk, nq, nc, cw, tl, nrb) = (b.keys.ptr, b.vals.ptr, self.ple.nk, self.ple.nq, self.ple.nc, self.ple.cw, bt.tails.ptr, b.nrb.ptr);
                    launch2(&kb.ple_apply_tree, (4, 1), 1024, (9 * D * 2) as u32, s, &mut args![h, k, v, nk, nq, nc, cw, tl, p_hdr, p_par, mi, nrb])?;
                }
                let mut skip_ahc_inj = false;
                if pending {
                    skip_ahc_inj = self.wb_moe_norm_b(m, true, 0, l.ahc.norm, l.ahc.inject, b.inj_a.ptr, false)?;
                    skip_ahc_norm = true;
                }
                self.hc_read_b(&l.ahc, b.inj_a.ptr, m, skip_ahc_norm, skip_ahc_inj, false)?;
                if let Some(df) = &self.dflash {
                    cuda::set_pdl_paused(true);
                    df.record_tap(wl, b.mixed.ptr, m, s)?;
                    cuda::set_pdl_paused(false);
                }
                match &l.mix {
                    Mix::Gdn { qkv, z, b: wb, a: wa, conv, a_log, dt_bias, norm, out } => {
                        self.gmulti_mix(&[
                            (qkv.fmt, qkv.w, qkv.sc, qkv.ws2, qkv.n, b.p_qkv.ptr, SD | crate::tc::BF16_OUT),
                            (z.fmt, z.w, z.sc, z.ws2, z.n, b.z.ptr, GDN_VDIM | crate::tc::BF16_OUT),
                            (crate::tc::BF16, *wb, 0, 1.0, GDN_NV, b.ba.ptr, GDN_BA),
                            (crate::tc::BF16, *wa, 0, 1.0, GDN_NV, b.ba.ptr + (GDN_NV * 4) as u64, GDN_BA),
                        ], b.mixed.ptr, D, D, m)?;
                        let (pq, cs, cwp, ga) = (b.p_qkv.ptr, lsl.conv.as_ref().unwrap().ptr, *conv, b.gact.ptr);
                        let vcap_u = bt.vcap as u64;
                        let curb = b.curb.ptr + (li as u64) * vcap_u * (SD as u64) * 2;
                        launch2(&kb.gdn_conv_tree, ((SD / 256) as u32, 1), 256, 0, s, &mut args![pq, cs, cwp, ga, curb, p_hdr, p_par, mi])?;
                        let (zp, bap, al, dtb, nw, st, go) = (b.z.ptr, b.ba.ptr, *a_log, *dt_bias, *norm, lsl.st.as_ref().unwrap().ptr, b.gout.ptr);
                        let (gb, db, kbp) = (
                            b.gbuf.ptr + li as u64 * vcap_u * (GDN_NV as u64) * 4,
                            b.dbuf.ptr + li as u64 * vcap_u * (GDN_VDIM as u64) * 4,
                            b.kbuf.ptr + li as u64 * vcap_u * 2048 * 4,
                        );
                        let (gq, gbe, gy) = (b.gq.ptr, b.gbeta.ptr, b.gy.ptr);
                        launch2(&kb.gpre, (4, mm), 128, 0, s, &mut args![ga, bap, al, dtb, gq, kbp, gb, gbe])?;
                        launch2(&kb.gdn_treewy, (GDN_NV as u32, 4), 128, 0, s, &mut args![ga, gq, kbp, gb, gbe, st, p_hdr, p_par, mi, db, gy])?;
                        launch2(&kb.gpost, (8, mm), 128, 0, s, &mut args![gy, zp, nw, go])?;
                        self.glin(out, b.gout.ptr, GDN_VDIM, b.branch.ptr, D | crate::tc::BF16_OUT, m)?;
                    }
                    Mix::Attn { q, k, v, qn, kn, o, idx, iqn, ikn } => {
                        if bt.qsa {
                            self.gmulti_mix(&[
                                (q.fmt, q.w, q.sc, q.ws2, q.n, b.qg.ptr, ATTN_QG | crate::tc::BF16_OUT),
                                (k.fmt, k.w, k.sc, k.ws2, k.n, b.kf.ptr, 512),
                                (v.fmt, v.w, v.sc, v.ws2, v.n, b.vf.ptr, 512),
                                (crate::tc::BF16, *idx, 0, 1.0, 640, b.iqk.ptr, 640),
                            ], b.mixed.ptr, D, D, m)?;
                        } else {
                            self.gmulti(q.fmt, &[
                                (q.w, q.sc, q.ws2, q.n, b.qg.ptr, ATTN_QG | crate::tc::BF16_OUT),
                                (k.w, k.sc, k.ws2, k.n, b.kf.ptr, 512),
                                (v.w, v.sc, v.ws2, v.n, b.vf.ptr, 512),
                            ], b.mixed.ptr, D, D, m)?;
                        }
                        let (qg, kf, vf_p, qnp, knp, ifr, qo, kcp, vcp) = (
                            b.qg.ptr, b.kf.ptr, b.vf.ptr, *qn, *kn, self.inv_freq.ptr, b.qout.ptr,
                            lsl.kc.as_ref().unwrap().ptr, lsl.vc.as_ref().unwrap().ptr,
                        );
                        launch2(&kb.attn_prep_tree, ((ATTN_NQ + 2) as u32, mm), 256, 0, s, &mut args![qg, kf, vf_p, qnp, knp, ifr, p_pos, p_hdr, maxpos, qo, kcp, vcp])?;
                        let (mut selp, mut ncp) = (0u64, 0u64);
                        if bt.qsa {
                            let (iqk, iqp, ikc, pooled) = (b.iqk.ptr, b.iq.ptr, lsl.ikc.as_ref().unwrap().ptr, lsl.pooled.as_ref().unwrap().ptr);
                            let (iqn_, _ikn_) = (*iqn, *ikn);
                            if any_long { cuda::set_pdl_paused(true); }
                            launch2(&kb.qsa_prep_tree, (5, mm), 128, 0, s, &mut args![iqk, iqn_, ifr, p_pos, p_hdr, maxpos, iqp, ikc])?;
                            if any_long {
                                let (qk, sp, np, ro0) = (b.qkeys.ptr, b.sel.ptr, b.ncomp.ptr, 0i32);
                                let kstride = (bt.maxpos / 4) as u64 * 2;
                                for r0 in (0..m).step_by(16) {
                                    let sm_i = (m - r0).min(16) as i32;
                                    let iq_o = iqp + (r0 * 512 * 2) as u64;
                                    let pos_o = p_qsa_pos + (r0 * 4) as u64;
                                    let qk_o = qk + (r0 as u64) * kstride;
                                    launch(&kb.qscore_graph, qsa_grid(), 128, 0, s, &mut args![pooled, iq_o, pos_o, p_slot, maxpos, sm_i, qk_o])?;
                                }
                                if env_bool("FERRITE_QSA_TOPK256", true) {
                                    launch(&kb.qtopk256, mm, 256, 0, s, &mut args![p_qsa_pos, maxpos, ro0, qk, sp, np])?;
                                } else {
                                    launch(&kb.qtopk, mm, 1024, 0, s, &mut args![p_qsa_pos, maxpos, ro0, qk, sp, np])?;
                                }
                                selp = sp; ncp = np;
                            }
                        }
                        let (pa, ml, gt) = (b.apart.ptr, b.aml.ptr, b.gated.ptr);
                        unsafe { kb.attn_tc_tree.launch((16, 2, mm), (128, 1, 1), 0, s.s, &mut args![qo, kcp, vcp, p_hdr, maxpos, mi, p_msk, selp, ncp, pa, ml])?; }
                        if bt.qsa && any_long { cuda::set_pdl_paused(false); }
                        launch2(&kb.attn_comb, (ATTN_NQ as u32, mm), 256, 0, s, &mut args![pa, ml, qg, p_tpos_end, ncp, gt])?;
                        self.glin(o, b.gated.ptr, ATTN_QOUT, b.branch.ptr, D | crate::tc::BF16_OUT, m)?;
                    }
                }
                let skip_mhc_inj = self.wb_branch_norm_b(m, b.inj_a.ptr, l.mhc.norm, l.mhc.inject, b.inj_m.ptr, false)?;
                self.hc_read_b(&l.mhc, b.inj_m.ptr, m, true, skip_mhc_inj, false)?;
                if m >= 64 {
                    self.gmulti_mix(&[
                        (l.sg.fmt, l.sg.w, l.sg.sc, l.sg.ws2, MOE_I, b.sgo.ptr, MOE_I),
                        (l.su.fmt, l.su.w, l.su.sc, l.su.ws2, MOE_I, b.suo.ptr, MOE_I),
                    ], b.mixed.ptr, D, D, m)?;
                    let (wg, ws, mx, rl, sl, mi) = (l.gate, l.sgate, b.mixed.ptr, b.rlog.ptr, b.slog.ptr, m as i32 | pipe_fix());
                    launch(&kb.router_gate_mma, ((m + 31) / 32) as u32, 256, 74240, s, &mut args![wg, ws, mx, rl, sl, mi])?;
                } else {
                    self.gmulti_mix(&[
                        (crate::tc::BF16, l.gate, 0, 1.0, MOE_NE, b.rlog.ptr, MOE_NE),
                        (crate::tc::BF16, l.sgate, 0, 1.0, 1, b.slog.ptr, 1),
                        (l.sg.fmt, l.sg.w, l.sg.sc, l.sg.ws2, MOE_I, b.sgo.ptr, MOE_I),
                        (l.su.fmt, l.su.w, l.su.sc, l.su.ws2, MOE_I, b.suo.ptr, MOE_I),
                    ], b.mixed.ptr, D, D, m)?;
                }
                let (rl, sl, ep, mx, mxh, guo, ea, dno, gtab, dtab, wt, ids) = (
                    b.rlog.ptr, b.slog.ptr, l.experts.ptr, b.mixed.ptr, b.mixed_h16.ptr, b.gu_out.ptr, b.eact.ptr, b.dn_out.ptr,
                    0u64, 0u64, b.wts.ptr, b.ids.ptr,
                );
                if l.gu_h32 {
                    launch(&kb.topk_h32, mm, MOE_NE as u32, 0, s, &mut args![rl, sl, ep, mx, mxh, guo, ea, dno, gtab, dtab, wt, ids])?;
                } else if l.gu_h16 {
                    launch(&kb.topk_h16, mm, MOE_NE as u32, 0, s, &mut args![rl, sl, ep, mx, mxh, guo, ea, dno, gtab, dtab, wt, ids])?;
                } else {
                    launch(&kb.topk, mm, MOE_NE as u32, 0, s, &mut args![rl, sl, ep, mx, guo, ea, dno, gtab, dtab, wt, ids])?;
                }
                let tc = bt.tc.as_ref().ok_or("Qwen4 routed MoE requires FERRITE_TC=1")?;
                let sf4d_l = (l.gu_fmt == crate::tc::SF4D64 || l.gu_fmt == crate::tc::SF4D32) && (l.dn_fmt == crate::tc::SF4D64 || l.dn_fmt == crate::tc::SF4D32);
                tc.moe_group_f(b.ids.ptr, m * MOE_TOPK, sf4d_l, bt.ent.ptr, bt.nexp.ptr, bt.prs.ptr, s)?;
                let mx_moe = if l.gu_h32 || l.gu_h16 { mxh } else { mx };
                let (sgo, suo, sact) = (b.sgo.ptr, b.suo.ptr, b.sact.ptr);
                let mut fused_gu = false;
                let mut sfk_used = false;
                if !l.gu_h16 && !l.dn_h16 && (!l.dn_h32 || m <= tc.warp_moe_maxm()) && tc.can_moe_swiglu(l.gu_fmt, m) {
                    if tc.sfk_ok(l.gu_fmt, l.dn_fmt, m) {
                        if tc.sfp && tc.sfp_mask & 1 != 0 { tc.sfp_gu(ep, bt.ent.ptr, bt.nexp.ptr, bt.prs.ptr, mx_moe, ea, m, s)?; }
                        else { tc.sfk_gu(ep, bt.ent.ptr, bt.nexp.ptr, bt.prs.ptr, mx_moe, ea, m, s)?; }
                        sfk_used = true;
                    } else {
                        tc.moe_gu_swiglu(l.gu_fmt, ep, bt.ent.ptr, bt.nexp.ptr, bt.prs.ptr, mx_moe, ea, m, s)?;
                    }
                    fused_gu = true;
                    launch2(&kb.shared_swiglu, (2, mm), 256, 0, s, &mut args![sgo, suo, sact])?;
                } else if tc.pmq_ok(l.gu_fmt, l.dn_fmt, l.dn_h32) {
                    tc.pmq_gu_sw(ep, bt.ent.ptr, bt.nexp.ptr, bt.prs.ptr, mx_moe, ea, m, s)?;
                    launch2(&kb.shared_swiglu, (2, mm), 256, 0, s, &mut args![sgo, suo, sact])?;
                } else {
                    tc.moe_f(l.gu_fmt, true, ep, bt.ent.ptr, bt.nexp.ptr, bt.prs.ptr, mx_moe, guo, m, s)?;
                    let gbf: i32 = tc.bf16out as i32;
                    let sw_fn = if l.dn_h32 { &kb.swiglu_h32 } else if l.dn_h16 { &kb.swiglu_h16 } else { &kb.swiglu };
                    launch2(sw_fn, (((MOE_SWIGLU_TOT + 255) / 256) as u32, mm), 256, 0, s, &mut args![guo, ea, sgo, suo, sact, gbf])?;
                }
                if sfk_used {
                    if tc.sfp && tc.sfp_mask & 2 != 0 { tc.sfp_dn(ep, bt.ent.ptr, bt.nexp.ptr, bt.prs.ptr, ea, dno, m, s)?; } else { tc.sfk_dn(ep, bt.ent.ptr, bt.nexp.ptr, bt.prs.ptr, ea, dno, m, s)?; }
                } else if l.dn_h32 {
                    tc.moe_dn_sf4d(l.dn_fmt, fused_gu, ep, bt.ent.ptr, bt.nexp.ptr, bt.prs.ptr, ea, dno, m, s)?;
                } else {
                    tc.moe_f(l.dn_fmt, false, ep, bt.ent.ptr, bt.nexp.ptr, bt.prs.ptr, ea, dno, m, s)?;
                }
                self.glin(&l.sd, b.sact.ptr, MOE_I, b.sd_out.ptr, D | crate::tc::BF16_OUT, m)?;
                pending = true;
            }
            let mut skip_fin_norm = false;
            if pending {
                self.wb_moe_norm_b(m, true, 0, self.fin.norm, 0, 0, false)?;
                skip_fin_norm = true;
            }
            self.hc_read_b(&self.fin, 0, m, skip_fin_norm, true, false)?;
            let use_head_fp4 = !head2 && nl <= 12 && self.lm_head_fp4.is_some();
            if head2 {
                let (src, dst) = (b.mixed.ptr, b.lmx.ptr);
                launch2(&kb.gather, ((D / 256) as u32, nl as u32), 256, 0, s, &mut args![src, p_lr, dst])?;
                let (f4, w4, s4, g4) = h4.unwrap();
                let l4 = Lin { fmt: f4, n: VOCAB, k: D, w: w4, sc: s4, ws2: g4, _own: vec![] };
                self.glin(&l4, b.lmx.ptr, D, b.logits.ptr, VOCAB | crate::tc::BF16_OUT, nl)?;
                let (lg, v_, am, nul, kk) = (b.logits.ptr, VOCAB as i32, b.amax.ptr, 0u64, H2_K as i32);
                launch(&kb.argmax_bf16, nl as u32, 1024, 0, s, &mut args![lg, v_, am, nul])?;
                let (hi, cn, cv, ci, oi, ov) = (b.tk_hist.ptr, b.tk_cnt.ptr, b.tk_cv.ptr, b.tk_ci.ptr, b.tkp.ptr, b.tkp.ptr + (nl * H2_K * 4) as u64);
                launch2(&kb.tk_hist_bf16, (32, nl as u32), 256, 0, s, &mut args![lg, v_, am, hi])?;
                launch2(&kb.tk_collect_bf16, (32, nl as u32), 256, 0, s, &mut args![lg, v_, am, hi, cn, cv, ci, kk])?;
                launch(&kb.tk_rank, nl as u32, 1024, 0, s, &mut args![cn, cv, ci, hi, oi, ov, kk])?;
                let (hw, hs, lx, hy) = (self.lm_head.w, self.lm_head.sc, b.lmx.ptr, b.h2_y.ptr);
                launch2(&kb.h2_rescore, ((H2_K / 4) as u32, nl as u32), 128, 0, s, &mut args![hw, hs, lx, oi, hy, kk])?;
            } else {
                let (src, dst) = (b.mixed.ptr, b.lmx.ptr);
                launch2(&kb.gather, ((D / 256) as u32, nl as u32), 256, 0, s, &mut args![src, p_lr, dst])?;
                let (head_lin, mg_p) = if use_head_fp4 {
                    (self.lm_head_fp4.as_ref().unwrap(), b.margin.ptr)
                } else {
                    (&self.lm_head, 0u64)
                };
                if use_lg_bf16 {
                    self.glin(head_lin, b.lmx.ptr, D, b.logits.ptr, VOCAB | crate::tc::BF16_OUT, nl)?;
                    let (lg, v_, am) = (b.logits.ptr, VOCAB as i32, b.amax.ptr);
                    launch(&kb.argmax_bf16, nl as u32, 1024, 0, s, &mut args![lg, v_, am, mg_p])?;
                } else {
                    self.glin(head_lin, b.lmx.ptr, D, b.logits.ptr, VOCAB, nl)?;
                    let (lg, v_, am) = (b.logits.ptr, VOCAB as i32, b.amax.ptr);
                    launch(&kb.argmax, nl as u32, 1024, 0, s, &mut args![lg, v_, am, mg_p])?;
                    if want_tk {
                        let (oi, ov) = (b.tkp.ptr, b.tkp.ptr + (nl * 256) as u64);
                        let (hi, cn, cv, ci) = (b.tk_hist.ptr, b.tk_cnt.ptr, b.tk_cv.ptr, b.tk_ci.ptr);
                        launch2(&kb.tk_hist, (32, nl as u32), 256, 0, s, &mut args![lg, v_, am, hi])?;
                        let kk = 64i32;
                        launch2(&kb.tk_collect, (32, nl as u32), 256, 0, s, &mut args![lg, v_, am, hi, cn, cv, ci, kk])?;
                        launch(&kb.tk_rank, nl as u32, 1024, 0, s, &mut args![cn, cv, ci, hi, oi, ov, kk])?;
                    }
                }
            }
        }
        if capturing {
            let g = s.end_capture()?;
            s.launch_graph(&g)?;
            bt.tgraphs.as_ref().unwrap().borrow_mut().insert(gkey, g);
        }
        let used_fp4 = !head2 && nl <= 12 && self.lm_head_fp4.is_some();
        if head2 {
            unsafe {
                cuda::dtoh_async(bt.h_tkp.ptr, b.tkp.ptr, nl * H2_K * 8, s)?;
                cuda::dtoh_async(bt.h_h2y.ptr, b.h2_y.ptr, nl * H2_K * 4, s)?;
            }
        } else {
            unsafe {
                cuda::dtoh_async(bt.h_amax.ptr, b.amax.ptr, nl * 4, s)?;
                if used_fp4 { cuda::dtoh_async(bt.h_margin.ptr, b.margin.ptr, nl * 4, s)?; }
                if want_tk { cuda::dtoh_async(bt.h_tkp.ptr, b.tkp.ptr, nl * 512, s)?; }
            }
        }
        s.sync()?;
        bt.tk_rows.set(if want_tk { nl } else { 0 });
        bt.last_nl.set(nl);
        bt.logits_fp4.set(used_fp4);
        bt.logits_bf16.set(use_lg_bf16);
        bt.h2_rows.set(0);
        if head2 {
            let ids = unsafe { std::slice::from_raw_parts(bt.h_tkp.ptr as *const i32, nl * H2_K) };
            let fv = unsafe { std::slice::from_raw_parts((bt.h_tkp.ptr as *const f32).add(nl * H2_K), nl * H2_K) };
            let y = unsafe { std::slice::from_raw_parts(bt.h_h2y.ptr as *const f32, nl * H2_K) };
            let am = unsafe { std::slice::from_raw_parts_mut(bt.h_amax.ptr as *mut i32, bt.vcap) };
            let mg = unsafe { std::slice::from_raw_parts_mut(bt.h_margin.ptr as *mut f32, bt.vcap) };
            let mut top = bt.h2_top.borrow_mut();
            top.clear();
            let mut ok = true;
            for r in 0..nl {
                if ids[r * H2_K] < 0 { ok = false; break; }
                let mut c: Vec<(u32, f32)> = (0..H2_K).map(|j| {
                    (ids[r * H2_K + j] as u32, crate::fp::bf16_to_f32(f32_to_bf16(y[r * H2_K + j])))
                }).collect();
                let ord = |a: &(u32, f32), b: &(u32, f32)| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal).then(a.0.cmp(&b.0));
                c.select_nth_unstable_by(63, ord);
                c.truncate(64);
                c.sort_unstable_by(ord);
                let fk = fv[r * H2_K + H2_K - 1];
                if !(c[0].1 - fk >= bt.h2_margin_g) { ok = false; break; }
                am[r] = c[0].0 as i32; mg[r] = f32::INFINITY;
                top.push((c, fk));
            }
            drop(top);
            let (calls, fb_g, fb_s) = bt.h2_stats.get();
            if ok {
                bt.logits_fp4.set(true);
                bt.h2_rows.set(nl);
                bt.h2_stats.set((calls + 1, fb_g, fb_s));
            } else {
                bt.h2_stats.set((calls + 1, fb_g + 1, fb_s));
                bt.logits_fp4.set(true);
                let _ = self.exact_head_range(0, nl)?;
            }
        }
        let am = unsafe { std::slice::from_raw_parts(bt.h_amax.ptr as *const i32, nl) };
        Ok((0..nl).map(|i| am[i] as u32).collect())
    }

    /// Commit winning tree path `path[0..n]` (indices into tree nodes, ascending with path[0]==0) into GDN, PLE, and KV caches.
    pub fn commit_tree(&mut self, slot: usize, pos0: usize, path: &[usize], toks: &[u32]) -> R<()> {
        let n = path.len();
        if n == 0 { return Ok(()); }
        {
            let bt = self.bat.as_mut().ok_or("batch not enabled")?;
            let mut h = bt.hist[slot];
            for &u in path { h = [h[1], toks[u] as i64]; }
            bt.hist[slot] = h;
        }
        let bt = self.bat.as_ref().unwrap();
        let b = &bt.b;
        let path_i: Vec<i32> = path.iter().map(|&u| u as i32).collect();
        let p_path = b.tree_meta.ptr + 520;
        unsafe {
            std::ptr::copy_nonoverlapping(path_i.as_ptr() as *const u8, bt.h_tree_meta.ptr.add(520), n * 4);
            cuda::htod_async(p_path, bt.h_tree_meta.ptr.add(520), n * 4, &self.s)?;
        }
        let (sl_i, p0_i, n_i, mmx_i, maxpos) = (slot as i32, pos0 as i32, n as i32, bt.vcap as i32, bt.maxpos as i32);
        if b.n_gdn > 0 {
            let (ents_p, ng_i) = (b.gdn_ents.ptr, b.n_gdn as i32);
            let (curb_p, gb_p, db_p, kb_p) = (b.curb.ptr, b.gbuf.ptr, b.dbuf.ptr, b.kbuf.ptr);
            launch2(&bt.k.gdn_conv_commit_tree_all, ((SD / 256) as u32, b.n_gdn as u32), 256, 0, &self.s, &mut args![ents_p, ng_i, curb_p, mmx_i, sl_i, p_path, n_i])?;
            launch2(&bt.k.gdn_commit_tree_all, (GDN_NV as u32, 4 * b.n_gdn as u32), 128, 0, &self.s, &mut args![ents_p, ng_i, gb_p, db_p, kb_p, mmx_i, sl_i, p_path, n_i])?;
        }
        let (tl, nrb) = (bt.tails.ptr, b.nrb.ptr);
        launch(&bt.k.ple_commit_tree, (SD / 256) as u32, 256, 0, &self.s, &mut args![tl, nrb, sl_i, p_path, n_i])?;
        if b.n_attn > 0 {
            let aents_p = b.attn_ents.ptr;
            launch(&bt.k.attn_kv_compact_tree, b.n_attn as u32, 256, 0, &self.s, &mut args![aents_p, sl_i, p0_i, maxpos, p_path, n_i])?;
            if bt.qsa && (0..n).any(|j| ((pos0 + j) & 3) == 3) {
                let mut pm = [0i32; 64];
                for j in 0..n { pm[j] = (pos0 + j) as i32; pm[32 + j] = sl_i; }
                let p_qpos = b.tree_meta.ptr + 648;
                let p_qslt = b.tree_meta.ptr + 776;
                unsafe {
                    std::ptr::copy_nonoverlapping(pm.as_ptr() as *const u8, bt.h_tree_meta.ptr.add(648), 64 * 4);
                    cuda::htod_async(p_qpos, bt.h_tree_meta.ptr.add(648), 64 * 4, &self.s)?;
                }
                let ifr = self.inv_freq.ptr;
                for (vi, &wl) in self.vl.iter().enumerate() {
                    if let Mix::Attn { ikn, .. } = &self.layers[wl].mix {
                        let lsl = &bt.ls[vi];
                        let (ikc, ikn_, pooled) = (lsl.ikc.as_ref().unwrap().ptr, *ikn, lsl.pooled.as_ref().unwrap().ptr);
                        launch(&bt.k.qpool, n as u32, 128, 0, &self.s, &mut args![ikc, ikn_, ifr, p_qpos, p_qslt, maxpos, pooled])?;
                    }
                }
            }
        }
        Ok(())
    }

    pub fn stash_streams(&self, idx: &[i32]) -> R<()> {
        if idx.is_empty() { return Ok(()); }
        let bt = self.bat.as_ref().unwrap(); let b = &bt.b;
        b.gidx.upload(idx)?;
        self._d.sync()?;
        let (src, ip, dst, tmp) = (b.h.ptr, b.gidx.ptr, b.mhs.ptr, b.p_qkv.ptr);
        launch2(&bt.k.gsd, ((SD / 256) as u32, idx.len() as u32), 256, 0, &self.s, &mut args![src, ip, tmp])?;
        cuda::copy_d2d(dst, tmp, idx.len() * SD * 2, &self.s)?;
        self.s.sync()?;
        Ok(())
    }

    pub fn mtp_forward(&mut self, rows: &[Row]) -> R<Vec<(usize, u32, f32)>> {
        self.drain_in_flight()?;
        let m = rows.len();
        let mt = self.mtp.as_ref().ok_or("no MTP head loaded")?;
        let bt = self.bat.as_ref().unwrap();
        if m == 0 || m > bt.mmax { return Err("mtp pass size".into()); }
        let mut seg: Vec<i32> = vec![];
        for (i, r) in rows.iter().enumerate() {
            if i == 0 || rows[i - 1].slot != r.slot {
                if i > 0 { let l = seg.len(); seg[l - 2] = i as i32; }
                seg.extend_from_slice(&[i as i32, 0, r.slot as i32]);
            } else if rows[i - 1].pos + 1 != r.pos { return Err("mtp: positions within a slot must be consecutive".into()); }
            if r.pos >= bt.maxpos { return Err("mtp: position beyond maxpos".into()); }
        }
        { let l = seg.len(); seg[l - 2] = m as i32; }
        let lrows: Vec<i32> = rows.iter().enumerate().filter(|(_, r)| r.logits).map(|(i, _)| i as i32).collect();
        let mut meta: Vec<i32> = vec![];
        meta.extend(rows.iter().map(|r| r.tok as i32));
        meta.extend(rows.iter().map(|r| r.pos as i32));
        meta.extend(rows.iter().map(|r| r.slot as i32));
        meta.extend(&lrows);
        meta.extend(&seg);
        let nl0 = lrows.len();
        let compact = bt.tc.is_some() && nl0 < m && env_bool("FERRITE_MTP_COMPACT", true);
        let moff = meta.len();
        if compact {
            meta.extend(lrows.iter().map(|&r| rows[r as usize].pos as i32));
            meta.extend(lrows.iter().map(|&r| rows[r as usize].slot as i32));
            meta.extend(0..nl0 as i32);
        }
        let b = &bt.b; let kb = &bt.k; let s = &self.s; let mm = m as u32;
        b.meta.upload(&meta)?;
        self._d.sync()?;
        let mp = b.meta.ptr;
        let (p_ids, p_pos, p_slot, p_lr) = (mp, mp + 4 * m as u64, mp + 8 * m as u64, mp + 12 * m as u64);
        let (m2, pp2, ps2, plr2) = if compact { (nl0, mp + 4 * moff as u64, mp + 4 * (moff + nl0) as u64, mp + 4 * (moff + 2 * nl0) as u64) } else { (m, p_pos, p_slot, p_lr) };
        let mm2 = m2 as u32;
        let maxpos = bt.maxpos as i32;
        let any_long = rows.iter().any(|r| r.pos + 1 > 2051);
        let al2 = lrows.iter().any(|&r| rows[r as usize].pos + 1 > 2051);
        let gkey = (m, lrows.len(), (seg.len() / 3) * 4 + 2 * (al2 as usize) + (compact as usize), any_long);
        let (mut capturing, mut replayed) = (false, false);
        if let Some(gs) = &bt.mgraphs {
            if m <= bt.graph_max {
                if let Some(g) = gs.borrow().get(&gkey) { s.launch_graph(g)?; replayed = true; }
                if !replayed && gs.borrow().len() < 256 { s.begin_capture()?; capturing = true; }
            }
        }
        if !replayed {
            let (e, h) = (self.embed, b.h.ptr);
            { let (ep, ids, out) = (e, p_ids, b.lmx.ptr); launch2(&kb.gather, ((D / 256) as u32, mm), 256, 0, s, &mut args![ep, ids, out])?; }
            let (g_d, g_sd) = (D as i32, SD as i32);
            { let (x, w, o) = (b.lmx.ptr, mt.norm_e, b.men.ptr); launch(&kb.rms, mm, 1024, 0, s, &mut args![x, g_d, w, o])?; }
            self.glin(&mt.fc_e, b.men.ptr, D, b.meo.ptr, D, m)?;
            { let (x, w, o) = (b.mhs.ptr, mt.norm_h, b.mhn.ptr); launch(&kb.rms, mm, 1024, 0, s, &mut args![x, g_sd, w, o])?; }
            self.glin(&mt.fc_h, b.mhn.ptr, D, b.mhsp.ptr, D, 4 * m)?;
            { let (eo, hsp) = (b.meo.ptr, b.mhsp.ptr); launch2(&kb.addst, ((D / 256) as u32, mm), 256, 0, s, &mut args![eo, hsp, h])?; }
            let l = &mt.layer; let lsl = bt.mls.as_ref().unwrap();
            self.hc_read_b(&l.ahc, b.inj_a.ptr, m, false, false, false)?;
            if let Mix::Attn { q, k, v, qn, kn, o, idx, iqn, ikn } = &l.mix {
                self.gmulti(crate::tc::BF16, &[
                    (q.w, 0, 1.0, q.n, b.qg.ptr, ATTN_QG | crate::tc::BF16_OUT),
                    (k.w, 0, 1.0, k.n, b.kf.ptr, 512),
                    (v.w, 0, 1.0, v.n, b.vf.ptr, 512),
                    (*idx, 0, 1.0, 640, b.iqk.ptr, 640),
                ], b.mixed.ptr, D, D, m)?;
                let (qg, kf, vf_p, qnp, knp, ifr, qo, kcp, vcp) = (
                    b.qg.ptr, b.kf.ptr, b.vf.ptr, *qn, *kn, self.inv_freq.ptr, b.qout.ptr,
                    lsl.kc.as_ref().unwrap().ptr, lsl.vc.as_ref().unwrap().ptr,
                );
                launch2(&kb.attn_prep, ((ATTN_NQ + 2) as u32, mm), 256, 0, s, &mut args![qg, kf, vf_p, qnp, knp, ifr, p_pos, p_slot, maxpos, qo, kcp, vcp])?;
                let (iqk, iqp, ikc, pooled) = (b.iqk.ptr, b.iq.ptr, lsl.ikc.as_ref().unwrap().ptr, lsl.pooled.as_ref().unwrap().ptr);
                let (iqn_, ikn_) = (*iqn, *ikn);
                launch2(&kb.qprep, (5, mm), 128, 0, s, &mut args![iqk, iqn_, ifr, p_pos, p_slot, maxpos, iqp, ikc])?;
                launch(&kb.qpool, mm, 128, 0, s, &mut args![ikc, ikn_, ifr, p_pos, p_slot, maxpos, pooled])?;
                if compact && m2 > 0 {
                    let tc = bt.tc.as_ref().unwrap(); let tmp = b.gu_out.ptr;
                    for (buf, rb) in [(b.qout.ptr, ATTN_QOUT * 2), (b.qg.ptr, ATTN_QG * 2), (b.iq.ptr, 512 * 2), (b.h.ptr, SD * 2), (b.inj_a.ptr, 16)] {
                        tc.gather(buf, p_lr, m2, rb, tmp, s)?;
                        cuda::copy_d2d(buf, tmp, m2 * rb, s)?;
                    }
                }
                if m2 > 0 {
                    let (mut selp, mut ncp) = (0u64, 0u64);
                    let any_long2 = if compact { al2 } else { any_long };
                    if any_long2 {
                        let (qk, sp, np) = (b.qkeys.ptr, b.sel.ptr, b.ncomp.ptr);
                        launch(&kb.qsel, mm2, 1024, 0, s, &mut args![pooled, iqp, pp2, ps2, maxpos, qk, sp, np])?;
                        selp = sp; ncp = np;
                    }
                    let gt = b.gated.ptr;
                    self.attn_rows(qo, kcp, vcp, qg, pp2, ps2, maxpos, gt, selp, ncp, mm2)?;
                    self.glin(o, b.gated.ptr, ATTN_QOUT, b.branch.ptr, D | crate::tc::BF16_OUT, m2)?;
                }
            }
            let (m, mm, p_lr) = (m2, mm2, plr2);
            if m > 0 {
                let skip_mhc_inj = self.wb_branch_norm_b(m, b.inj_a.ptr, l.mhc.norm, l.mhc.inject, b.inj_m.ptr, false)?;
                self.hc_read_b(&l.mhc, b.inj_m.ptr, m, true, skip_mhc_inj, false)?;
                self.gmulti(crate::tc::BF16, &[
                    (l.gate, 0, 1.0, MOE_NE, b.rlog.ptr, MOE_NE),
                    (l.sgate, 0, 1.0, 1, b.slog.ptr, 1),
                    (l.sg.w, 0, 1.0, MOE_I, b.sgo.ptr, MOE_I),
                    (l.su.w, 0, 1.0, MOE_I, b.suo.ptr, MOE_I),
                ], b.mixed.ptr, D, D, m)?;
                let (rl, sl, ep, mx, guo, ea, dno, gtab, dtab, wt, ids) = (
                    b.rlog.ptr, b.slog.ptr, l.experts.ptr, b.mixed.ptr, b.gu_out.ptr, b.eact.ptr, b.dn_out.ptr,
                    b.gu_tab.ptr, b.dn_tab.ptr, b.wts.ptr, b.ids.ptr,
                );
                launch(&kb.topk, mm, MOE_NE as u32, 0, s, &mut args![rl, sl, ep, mx, guo, ea, dno, gtab, dtab, wt, ids])?;
                let tc = bt.tc.as_ref().ok_or("MTP requires FERRITE_TC=1")?;
                let (fmt, ep_use) = match &mt.ep4 { Some(e4) => (crate::tc::FP4, e4.0.ptr), None => (crate::tc::BF16, ep) };
                tc.moe_group(b.ids.ptr, m * MOE_TOPK, bt.ent.ptr, bt.nexp.ptr, bt.prs.ptr, s)?;
                tc.moe_f(fmt, true, ep_use, bt.ent.ptr, bt.nexp.ptr, bt.prs.ptr, mx, guo, m, s)?;
                let (sgo, suo, sact) = (b.sgo.ptr, b.suo.ptr, b.sact.ptr);
                let gbf: i32 = tc.bf16out as i32;
                launch2(&kb.swiglu, (((MOE_SWIGLU_TOT + 255) / 256) as u32, mm), 256, 0, s, &mut args![guo, ea, sgo, suo, sact, gbf])?;
                tc.moe_f(fmt, false, ep_use, bt.ent.ptr, bt.nexp.ptr, bt.prs.ptr, ea, dno, m, s)?;
                self.glin(&l.sd, b.sact.ptr, MOE_I, b.sd_out.ptr, D | crate::tc::BF16_OUT, m)?;
                self.wb_moe_b(m, true, 0)?;
                let nl = lrows.len();
                if nl > 0 {
                    self.hc_read_b(&mt.mixer, 0, m, false, true, false)?;
                    let (src, dst) = (b.mixed.ptr, b.lmx.ptr);
                    launch2(&kb.gather, ((D / 256) as u32, nl as u32), 256, 0, s, &mut args![src, p_lr, dst])?;
                    self.glin(&self.lm_head, b.lmx.ptr, D, b.logits.ptr, VOCAB, nl)?;
                    let (lg, v_, am, pm) = (b.logits.ptr, VOCAB as i32, b.amax.ptr, b.pmax.ptr);
                    launch(&kb.amaxp, nl as u32, 1024, 0, s, &mut args![lg, v_, am, pm])?;
                }
                if compact {
                    let tmp = b.gu_out.ptr;
                    cuda::copy_d2d(tmp, b.h.ptr, m * SD * 2, s)?;
                    tc.scatter(tmp, mp + 12 * rows.len() as u64, m, SD * 2, b.h.ptr, s)?;
                }
            }
        }
        if capturing {
            let g = s.end_capture()?;
            s.launch_graph(&g)?;
            bt.mgraphs.as_ref().unwrap().borrow_mut().insert(gkey, g);
        }
        let nl = lrows.len();
        let mut out = Vec::with_capacity(nl);
        s.sync()?;
        if nl > 0 {
            let am: Vec<i32> = b.amax.download(nl)?;
            let pm: Vec<f32> = b.pmax.download(nl)?;
            for (i, &r) in lrows.iter().enumerate() { out.push((r as usize, am[i] as u32, pm[i])); }
        }
        Ok(out)
    }

    /// Score the final hidden rows [row0, row0 + targets.len()) of the last forward pass with the full-precision head:
    /// row i gets log-softmax(logits)[targets[i]] (targets[i] < 0: no target, lp = NaN), its argmax and the log-sum-exp.
    /// Works in chunks of `vcap` rows; the f32 logits of the last chunk stay readable through `score_logits(i)`.
    pub fn score_rows(&mut self, row0: usize, targets: &[i32]) -> R<Vec<RowScore>> {
        let (vcap, mmax) = { let bt = self.bat.as_ref().ok_or("batch not enabled")?; (bt.vcap, bt.mmax) };
        if row0 + targets.len() > mmax { return Err(format!("score_rows: rows {row0}+{} > mmax {mmax}", targets.len()).into()); }
        if self.score.is_none() {
            let m = Module::load(cuda::cubin("score"))?;
            let lse = m.func("row_lse_f32")?;
            let head = Lin::bf16(&self._w, "lm_head")?;
            if head.n != VOCAB || head.k != D { return Err(format!("lm_head shape {}x{} (want {VOCAB}x{D})", head.n, head.k).into()); }
            self.score = Some(ScoreK { _m: m, lse, head, tgt: DBuf::new(vcap * 4)?, out: DBuf::new(vcap * 16)? });
        }
        let sk = self.score.as_ref().unwrap();
        let bt = self.bat.as_ref().unwrap();
        let mut res = Vec::with_capacity(targets.len());
        for c0 in (0..targets.len()).step_by(vcap) {
            let n = (targets.len() - c0).min(vcap);
            self.s.sync()?;
            sk.tgt.upload(&targets[c0..c0 + n])?;
            let x = bt.b.mixed.ptr + ((row0 + c0) * D * 2) as u64;
            self.kcls(2);
            self.glin(&sk.head, x, D, bt.b.logits.ptr, VOCAB, n)?;
            self.kcls(0);
            let (lg, v_, tp, op) = (bt.b.logits.ptr, VOCAB as i32, sk.tgt.ptr, sk.out.ptr);
            launch(&sk.lse, n as u32, 1024, 0, &self.s, &mut args![lg, v_, tp, op])?;
            self.s.sync()?;
            let o: Vec<f32> = sk.out.download(n * 4)?;
            for i in 0..n {
                let (lse, tl, mx, am) = (o[4 * i], o[4 * i + 1], o[4 * i + 2], o[4 * i + 3].to_bits());
                let t = targets[c0 + i];
                res.push(RowScore { lp: if t >= 0 { tl - lse } else { f32::NAN }, top: am, top_lp: mx - lse, lse });
            }
        }
        // The logits buffer now holds f32 head output of the scoring rows, not the last pass's logits.
        bt.last_nl.set(0); bt.logits_fp4.set(false); bt.logits_bf16.set(false); bt.h2_rows.set(0); bt.tk_rows.set(0);
        Ok(res)
    }
    /// f32 logits of row `i` of the last `score_rows` chunk (for sampling a scored row).
    pub fn score_logits(&self, i: usize) -> R<Vec<f32>> {
        let bt = self.bat.as_ref().ok_or("batch not enabled")?;
        Ok(bt.b.logits.download_at(i * VOCAB, VOCAB)?)
    }

    pub fn logits_of(&self, i: usize) -> R<Vec<f32>> {
        self.ensure_exact_logits()?;
        let bt = self.bat.as_ref().unwrap();
        if bt.logits_bf16.get() {
            let raw: Vec<u16> = bt.b.logits.download_at(i * VOCAB, VOCAB)?;
            return Ok(raw.into_iter().map(crate::fp::bf16_to_f32).collect());
        }
        Ok(bt.b.logits.download_at(i * VOCAB, VOCAB)?)
    }
}

fn argmax(v: &[f32]) -> usize {
    let (mut bi, mut bv) = (0, f32::NEG_INFINITY);
    for (i, &x) in v.iter().enumerate() { if x > bv { bv = x; bi = i; } }
    bi
}
fn log_softmax_of(v: &[f32], id: usize) -> f64 {
    let mx = v.iter().cloned().fold(f32::NEG_INFINITY, f32::max) as f64;
    let z: f64 = v.iter().map(|&x| (x as f64 - mx).exp()).sum();
    (v[id] as f64 - mx) - z.ln()
}

/// CPU-only check: verifies chat::encode_segments + tok.encode_segment matches sglang_oracle.json prompt_token_ids 100%.
pub fn q4_chat_check(view: &str, path: &str) -> R<()> {
    let cases = Json::parse(&std::fs::read_to_string(path)?)?;
    let tok = crate::tok::Tokenizer::load_from_dir(view)?;
    let mut bad = 0usize;
    for c in cases.as_arr().ok_or("expected JSON array")? {
        let name = c.get("name").and_then(|x| x.as_str()).unwrap_or("?");
        let prompt = c.get("prompt").and_then(|x| x.as_str()).ok_or("missing prompt")?;
        let effort = c.get("effort").and_then(|x| x.as_str()).unwrap_or("off");
        let want: Vec<u32> = c.get("prompt_token_ids").and_then(|x| x.as_arr()).ok_or("missing prompt_token_ids")?
            .iter().map(|x| x.as_i64().unwrap() as u32).collect();
        let msgs = vec![Json::Obj(vec![("role".into(), Json::Str("user".into())), ("content".into(), Json::Str(prompt.into()))])];
        let opts = crate::chat::ChatOpts {
            enable_thinking: Some(effort != "off"),
            reasoning_effort: Some(effort.into()),
            preserve_thinking: None,
            add_generation_prompt: true,
        };
        let norm = crate::chat::normalize(&msgs)?;
        let (segs, _) = crate::chat::encode_segments(&norm, None, &opts)?;
        let mut got = Vec::new();
        for seg in segs { tok.encode_segment(&seg.text, seg.allow_special, &mut got); }
        if got == want {
            println!("chat-check {name:<12} effort={effort:<4} PASS ({} tokens, 100% exact)", got.len());
        } else {
            bad += 1;
            let first = got.iter().zip(&want).position(|(a, b)| a != b).unwrap_or(got.len().min(want.len()));
            println!("chat-check {name:<12} effort={effort:<4} FAIL (got {} vs want {}, first diff at idx {first})", got.len(), want.len());
            println!("  got  slice: {:?}", &got[first.saturating_sub(3)..(first + 8).min(got.len())]);
            println!("  want slice: {:?}", &want[first.saturating_sub(3)..(first + 8).min(want.len())]);
        }
    }
    if bad > 0 { return Err(format!("q4-chat-check FAILED ({bad} cases)").into()); }
    println!("Q4 CHAT CHECK: ALL PASS");
    Ok(())
}

/// GPU oracle parity + boot benchmark against bench/sglang_oracle.json.
/// FERRITE_HCX bit mask (prefill, rows >= 64), read once: 1 HC up + gate + mix with the normed tile prefetched
/// (tc_mxf8_upmix_x1, used in tc.rs), 2 PLE apply with rows in parallel (kernels/hcx.cu). Default tc::HCX_DEFAULT.
/// FERRITE_HOSTT=1: print per pass the host enqueue time and the total pass time (C: launch-overhead evidence)
fn host_timing() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| env_bool("FERRITE_HOSTT", false))
}
/// opt-pre3 FERRITE_HCF (default 0) bit mask: 1 = row-tile HC down + fused act (kernels/hcf.cu), 2 = row-tile HC up + mix,
/// 4 = mix_out GEMM and its HC write-back epilogue split (epilogue per 1024-row strip so h stays L2-resident; bit-identical),
/// 8 (with 4) = the mix_out GEMM per strip as well, 16 (with 4) = GDN gdn_post writes the MXFP8 mix_out operand (no bf16 gout).
/// FERRITE_HCF_DW (default 2): down variant: 2 = 8 warps x 2 fragments, 1 = 8 x 1 (2 CTAs/token tile), 16 = 16 warps x 1,
/// 3 = warp-specialised (8 mma warps + 4 quantiser warps, named-barrier ring).
/// FERRITE_HCF_US (default 0): up variant for bit 2: 0 = weight-stationary hcf_up_wst (FERRITE_HCF_UG CTAs, default 96),
/// 2|4|8 = row-tile hcf_up_s* with that many column splits (slower). All bit-identical to gx_dense_xqh2 / upmix_x3.
fn hcf() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| env_usize("FERRITE_HCF", 0))
}
/// pf-hc FERRITE_HCG (default 0) bit mask, all bit-identical (kernels/hcg.cu); both need FERRITE_HCF (fragment-permuted HC
/// weights, strip path): 1 = stream-grouped HC up + gate + mix (hcg_up16, FERRITE_HCG_UG persistent CTAs, default 96; the up
/// fragments are permuted by hcg_perm_up at load instead of hcf_perm), 2 = mixer HC write-back epilogue + rinv/inj fin fused per
/// row (hcg_mixwb_fin, with FERRITE_HCF bit 4). Production value: FERRITE_HCG=3.
fn hcg() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| env_usize("FERRITE_HCG", 0))
}
// pf-gdn FERRITE_PF_TAIL (default 0): 1 = on passes with no logits row, the last layer only writes its KV/indexer caches or
// GDN state; its attention/post/mix-out/MoE and the final HC are skipped (their outputs are read by nothing).
fn pf_tail() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| env_usize("FERRITE_PF_TAIL", 0))
}
// pf-gdn FERRITE_GDN_CF (default 0, prefill WY wave path only): 1 = the depthwise conv runs inside the WY prep (act never stored);
// 2 = with 1, the gated norm + MXFP8 pack of wave w-1 runs inside the combo launch of wave w (needs FERRITE_HCF bit 16 path)
fn gdn_zp() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| env_bool("FERRITE_GDN_ZP", false))
}
fn gdn_cf() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| env_usize("FERRITE_GDN_CF", 0))
}
fn hcf_dw() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| match env_usize("FERRITE_HCF_DW", 2) { 1 => 1, 3 => 3, 16 => 16, _ => 2 })
}
fn hcf_us() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| match env_usize("FERRITE_HCF_US", 0) { 2 => 2, 4 => 4, 8 => 8, _ => 0 })
}
fn hcx() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| { env_usize("FERRITE_HCX", HCX_DEFAULT) })
}
use crate::tc::HCX_DEFAULT;
/// FERRITE_ATTNX bit mask (prefill attention, rows >= 64): 1 QSA selection staged in a shared-memory ring (attn_tc_direct_x2).
fn attnx() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| { env_usize("FERRITE_ATTNX", ATTNX_DEFAULT) })
}
const ATTNX_DEFAULT: usize = 3;
/// sK 16384 + sV 16384 + sP 512 + sMax 128 + sSum 128 + sSel 128
const ATTN_X2_SMEM: u32 = 33664;
/// FERRITE_ATTN_ABL: measurement only (wrong outputs), parts of the prefill attention kernel switched off.
fn attn_abl() -> i32 {
    static V: std::sync::OnceLock<i32> = std::sync::OnceLock::new();
    *V.get_or_init(|| { env_usize("FERRITE_ATTN_ABL", 0) as i32 })
}
/// FERRITE_MEMX bit mask (prefill only), read once: 1 the write-back stores rinv [M][4] instead of normed and the HC GEMMs
/// rebuild normed from h (hc_wb_rinv_b, gx_dense_xqh, tc_mxf8_upmix_x2).
fn memx() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| { env_usize("FERRITE_MEMX", MEMX_DEFAULT) })
}
const MEMX_DEFAULT: usize = 1;
/// FERRITE_HC_OVL bit mask (default 0): 1 MoE write-back strips, 2 mix_wb strips (needs FERRITE_MIX_WB_STRIP=1):
/// the HC read chain of strip i runs on a side stream while strip i+1 is written back
fn hc_ovl() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| { env_usize("FERRITE_HC_OVL", 0) })
}
fn qsa_keys_mib() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| { env_usize("FERRITE_QSA_KEYS_MIB", 0) })
}
fn subprof() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| { env_bool("FERRITE_SUBPROF", false) })
}
/// FERRITE_GDN_FAST bit mask, read once.
fn attn_x() -> (usize, i32, usize) {
    static V: std::sync::OnceLock<(usize, i32, usize)> = std::sync::OnceLock::new();
    *V.get_or_init(|| (env_usize("FERRITE_ATTN_X", 0), env_usize("FERRITE_ATTN_L2PF", 0).min(255) as i32, env_usize("FERRITE_ATTN_L2PF_MAXM", 8)))
}
fn gdn_fast() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| { env_usize("FERRITE_GDN_FAST", GDN_FAST_DEFAULT) })
}
const GDN_FAST_DEFAULT: usize = 255;
fn fnv_f32(h: &mut u64, v: &[f32]) { for x in v { for b in x.to_bits().to_le_bytes() { *h ^= b as u64; *h = h.wrapping_mul(0x100000001b3); } } }

pub fn q4_oracle(view: &str, path: &str) -> R<()> {
    let t_boot = Instant::now();
    let cases = Json::parse(&std::fs::read_to_string(path)?)?;
    let tok = crate::tok::Tokenizer::load_from_dir(view)?;
    let mut m = Model::load(view)?;
    let mmax = env_usize("FERRITE_MMAX", 512);
    m.enable_batch(2, 16384, mmax)?;
    let boot_s = t_boot.elapsed().as_secs_f64();
    println!("BOOT: {:.2} s (vs SGLang 320.0 s = {:.1}x faster)", boot_s, 320.0 / boot_s);
    let (mut agree, mut total, mut lp_sum, mut lp_max, mut lp_n) = (0usize, 0usize, 0.0f64, 0.0f64, 0usize);
    for c in cases.as_arr().ok_or("expected JSON array")? {
        let name = c.get("name").and_then(|x| x.as_str()).unwrap_or("?");
        let ids: Vec<u32> = c.get("prompt_token_ids").and_then(|x| x.as_arr()).ok_or("prompt_token_ids")?
            .iter().map(|x| x.as_i64().unwrap() as u32).collect();
        let gen: Vec<u32> = c.get("response_token_ids").and_then(|x| x.as_arr()).ok_or("response_token_ids")?
            .iter().map(|x| x.as_i64().unwrap() as u32).collect();
        let lph = c.get("logprobs_head").and_then(|x| x.as_arr()).unwrap_or(&[]);
        m.reset_slot(0)?;
        let tp = Instant::now();
        let mut last_am = 0u32;
        // FERRITE_ORACLE_DUP=1: prefill the same prompt into slots 0 and 1 in one pass (two segments per forward), then decode slot 0.
        let dup = std::env::var("FERRITE_ORACLE_DUP").is_ok();
        if dup { m.reset_slot(1)?; }
        let step = if dup { mmax / 2 } else { mmax };
        for c0 in (0..ids.len()).step_by(step) {
            let c1 = (c0 + step).min(ids.len());
            let mut rows: Vec<Row> = (c0..c1).map(|p| Row { slot: 0, tok: ids[p], pos: p, logits: p + 1 == ids.len() }).collect();
            if dup { rows.extend((c0..c1).map(|p| Row { slot: 1, tok: ids[p], pos: p, logits: false })); }
            let r = m.forward(&rows)?;
            if let Some(x) = r.last() { last_am = x.1; }
        }
        let tpre = tp.elapsed().as_secs_f64();
        let td = Instant::now();
        let mut cagree = 0usize;
        let mut head_eq = 0usize;
        let mut first_diff = None;
        let mut clp_sum = 0.0f64;
        let mut clp_max = 0.0f64;
        let mut clp_n = 0usize;
        let (mut h0, mut hall) = (0xcbf29ce484222325u64, 0xcbf29ce484222325u64);
        // FERRITE_ORACLE_K=k: teacher-forced decode in k-row verify passes with commits (what the server does: k = 1 is
        // FERRITE_SPEC=off, larger k is a fully accepted speculative round), instead of one-row non-verify passes.
        let okk = env_usize("FERRITE_ORACLE_K", 0);
        let mut pre: Vec<(u32, f64)> = vec![];
        if okk > 0 {
            let score = |lg: &[f32], gi: usize| -> (u32, f64) { (argmax(lg) as u32, if gi < lph.len() { log_softmax_of(lg, gen[gi] as usize) } else { 0.0 }) };
            let lg = m.logits_of(0)?;
            fnv_f32(&mut h0, &lg); fnv_f32(&mut hall, &lg);
            pre.push(score(&lg, 0));
            let mut c0 = 0usize;
            while c0 + 1 < gen.len() {
                let kk = okk.min(gen.len() - 1 - c0);
                let rows: Vec<Row> = (0..kk).map(|j| Row { slot: 0, tok: gen[c0 + j], pos: ids.len() + c0 + j, logits: true }).collect();
                m.forward_v(&rows, true)?;
                for j in 0..kk { let lg = m.logits_of(j)?; fnv_f32(&mut hall, &lg); pre.push(score(&lg, c0 + j + 1)); }
                m.commit_rows(&[(0, 0, kk)])?; m.finish_commit();
                c0 += kk;
            }
        }
        for gi in 0..gen.len() {
            let lg = if okk > 0 { vec![] } else { m.logits_of(0)? };
            if okk == 0 { if gi == 0 { fnv_f32(&mut h0, &lg); } fnv_f32(&mut hall, &lg); }
            let am = if okk > 0 { pre[gi].0 } else { argmax(&lg) as u32 };
            if last_am == am { head_eq += 1; }
            if am == gen[gi] { agree += 1; cagree += 1; } else if first_diff.is_none() { first_diff = Some((gi, am, gen[gi])); }
            total += 1;
            if gi < lph.len() {
                if let Some(olp) = lph[gi].get("logprob").and_then(|x| x.as_f64()) {
                    let lp = if okk > 0 { pre[gi].1 } else { log_softmax_of(&lg, gen[gi] as usize) };
                    let d = (lp - olp).abs();
                    clp_sum += d; clp_max = clp_max.max(d); clp_n += 1;
                    lp_sum += d; lp_max = lp_max.max(d); lp_n += 1;
                }
            }
            if gi + 1 < gen.len() && okk == 0 {
                let r = m.forward(&[Row { slot: 0, tok: gen[gi], pos: ids.len() + gi, logits: true }])?;
                if let Some(x) = r.last() { last_am = x.1; }
            }
        }
        let tdec = td.elapsed().as_secs_f64();
        println!("oracle {name:<12} prompt={:<5} prefill={:.0} tok/s | dec={:.1} tok/s | top1={cagree}/{} head_eq={head_eq}/{} first_diff={:?} | mean|dlp|={:.4} max={:.3} | hash0={h0:016x} hashall={hall:016x}",
                 ids.len(), ids.len() as f64 / tpre, (gen.len().saturating_sub(1)) as f64 / tdec.max(1e-9),
                 gen.len(), gen.len(), first_diff, clp_sum / clp_n.max(1) as f64, clp_max);
    }
    println!("Q4 ORACLE SUMMARY: top-1 agree {agree}/{total} = {:.4}, mean |dlogprob| {:.4}, max {:.3} (n={lp_n})",
             agree as f64 / total.max(1) as f64, lp_sum / lp_n.max(1) as f64, lp_max);
    // Quick free-running greedy sanity on first case (short_math -> "410")
    if let Some(c0) = cases.as_arr().and_then(|a| a.first()) {
        let ids: Vec<u32> = c0.get("prompt_token_ids").unwrap().as_arr().unwrap().iter().map(|x| x.as_i64().unwrap() as u32).collect();
        m.reset_slot(0)?;
        let rows: Vec<Row> = ids.iter().enumerate().map(|(p, &t)| Row { slot: 0, tok: t, pos: p, logits: p + 1 == ids.len() }).collect();
        let mut next = m.forward(&rows)?[0].1;
        let mut out = vec![];
        for step in 0..16 {
            if next == 248046 || next == 248044 { break; }
            out.push(next);
            next = m.forward(&[Row { slot: 0, tok: next, pos: ids.len() + step, logits: true }])?[0].1;
        }
        println!("free-run short_math -> {:?}", tok.decode(&out));
    }
    Ok(())
}

/// prefill-hash: exactness check for large-M prefill paths. Prefills FERRITE_PH_TOK (default 2 * mmax + 1161) pseudo-random
/// tokens into slot 0 in mmax chunks (FERRITE_PH_DUP=1: the same rows into slot 1 in the same passes, mmax / 2 per slot),
/// with logits on the last row of every chunk, then 4 single-row steps; prints one FNV hash per logits vector and a total.
pub fn prefill_hash(view: &str) -> R<()> {
    let mut m = Model::load(view)?;
    let mmax = env_usize("FERRITE_MMAX", 4096);
    let ntok = env_usize("FERRITE_PH_TOK", 2 * mmax + 1161);
    let dup = env_usize("FERRITE_PH_DUP", 0) != 0;
    let pos0 = env_usize("FERRITE_PH_POS", 0);
    let maxpos = ((pos0 + ntok + 64 + 4095) / 4096) * 4096;
    m.enable_batch(2, maxpos, mmax)?;
    m.reset_slot(0)?;
    if dup { m.reset_slot(1)?; }
    let mut x = 0x9e3779b97f4a7c15u64;
    let ids: Vec<u32> = (0..ntok + 4).map(|_| { x ^= x << 13; x ^= x >> 7; x ^= x << 17; 1000 + (x % 150000) as u32 }).collect();
    let step = if dup { mmax / 2 } else { mmax };
    let mut tot = 0xcbf29ce484222325u64;
    let mut line = String::new();
    let t = Instant::now();
    for c0 in (0..ntok).step_by(step) {
        let c1 = (c0 + step).min(ntok);
        let mut rows: Vec<Row> = (c0..c1).map(|p| Row { slot: 0, tok: ids[p], pos: pos0 + p, logits: p + 1 == c1 }).collect();
        if dup { rows.extend((c0..c1).map(|p| Row { slot: 1, tok: ids[p], pos: pos0 + p, logits: false })); }
        m.forward(&rows)?;
        let lg = m.logits_of(0)?;
        let mut h = 0xcbf29ce484222325u64;
        fnv_f32(&mut h, &lg); fnv_f32(&mut tot, &lg);
        line += &format!(" {:08x}", (h >> 32) as u32);
    }
    let dt = t.elapsed().as_secs_f64();
    for i in 0..4 {
        m.forward(&[Row { slot: 0, tok: ids[ntok + i], pos: pos0 + ntok + i, logits: true }])?;
        let lg = m.logits_of(0)?;
        let mut h = 0xcbf29ce484222325u64;
        fnv_f32(&mut h, &lg); fnv_f32(&mut tot, &lg);
        line += &format!(" {:08x}", (h >> 32) as u32);
    }
    println!("prefill-hash tok={ntok} mmax={mmax} dup={} pos0={pos0} {:.0} tok/s: total={tot:016x} per-chunk{line}", dup as i32, ntok as f64 / dt);
    Ok(())
}

/// bench-pass: decode M=1,4,6,8,16 + prefill 64/mmax timing and optional stage profile (FERRITE_PROF=1).
/// Set FERRITE_BENCH_POS=256000 to profile long-context M=6 single-slot verify + M=mmax prefill at that pos!
/// Largest single-segment pass whose QSA scoring stays on the fixed-grid FP8 scorer while a CUDA graph is captured
/// (FERRITE_QSA_GRAPH_MAX, default 64; 16 = the old limit, larger passes then take the per-row FP32 selector).
/// FERRITE_QSA_GRID: blocks of the decode-shape QSA scorer (grid-stride over compressed keys; any value gives the same scores)
/// opt-dec2 FERRITE_GDN_PF bit mask (default 0): 1 = latency-trimmed lazy FP16 scan, 2 = latency-trimmed conv (both bit-identical)
fn gdn_pf() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| env_usize("FERRITE_GDN_PF", 0))
}
fn qsa_grid() -> u32 {
    static V: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *V.get_or_init(|| env_usize("FERRITE_QSA_GRID", 48).clamp(1, 4096) as u32)
}
/// FERRITE_QSA_TCX_GX: cap on the key-block grid of the prefill QSA scorer (default 48; grid-stride, results identical)
fn qsa_tcx_gx() -> u32 {
    static V: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *V.get_or_init(|| env_usize("FERRITE_QSA_TCX_GX", 48).clamp(1, 4096) as u32)
}
fn qsa_graph_max() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| env_usize("FERRITE_QSA_GRAPH_MAX", 64).min(64))
}
impl Model {
    /// opt-dec2 FERRITE_SFF_TRACE: one extra traced pass of the bench shape; prints per-stage CTA-time stats of tc_sff
    fn sff_trace(&mut self, ms: usize, one: bool, sps: usize, bpos: usize, pos: usize) -> R<()> {
        let buf = DBuf::new(64 * 64 * 8 * 8)?; buf.zero()?;
        { let bt = self.bat.as_ref().unwrap(); bt.tc.as_ref().unwrap().sff_trace_arm(buf.ptr)?; }
        let rows: Vec<Row> = if one { (0..ms).map(|j| Row { slot: 0, tok: 1000 + (99 * 7 + j) as u32, pos: pos + j, logits: true }).collect() }
            else { (0..ms).map(|i| Row { slot: i / sps, tok: 1000 + (i * 7 + 99) as u32, pos: bpos + 99 + i % sps, logits: true }).collect() };
        self.forward_v(&rows, true)?;
        crate::cuda::ctx_sync()?;
        { let bt = self.bat.as_ref().unwrap(); bt.tc.as_ref().unwrap().sff_trace_arm(0)?; }
        let v: Vec<u64> = buf.download(64 * 64 * 8)?;
        let nl = (0..64).take_while(|&l| v[(l * 64) * 8 + 5] != 0).count();
        let mut acc = [0f64; 8]; let mut accmax = [0f64; 8]; let mut n = 0f64;
        for l in 0..nl {
            let rec = |c: usize, k: usize| v[(l * 64 + c) * 8 + k] as f64;
            let t0 = (0..48).map(|c| rec(c, 1)).fold(f64::MAX, f64::min); // first CTA past PDL wait
            let tend = (0..48).map(|c| rec(c, 5)).fold(0.0, f64::max);
            let mut row = [0f64; 8]; let mut rmax = [0f64; 8];
            for c in 0..48 { for k in [1, 2, 3, 4, 5, 6] { let x = (rec(c, k) - t0) / 1e3; row[k] += x / 48.0; rmax[k] = rmax[k].max(x); } }
            row[7] = (tend - t0) / 1e3;
            for k in 0..8 { acc[k] += row[k]; accmax[k] += rmax[k]; } n += 1.0;
        }
        println!("sfftrace M={ms} launches={nl} (us after first PDL release; mean / max over CTAs): pdl {:.2}/{:.2} gu_first {:.2}/{:.2} gu_end {:.2}/{:.2} dn_dep {:.2}/{:.2} dn_first {:.2}/{:.2} end {:.2}/{:.2} span {:.2}",
            acc[1] / n, accmax[1] / n, acc[2] / n, accmax[2] / n, acc[3] / n, accmax[3] / n, acc[6] / n, accmax[6] / n, acc[4] / n, accmax[4] / n, acc[5] / n, accmax[5] / n, acc[7] / n);
        Ok(())
    }
}
pub fn bench_pass(view: &str) -> R<()> {
    let mut m = Model::load(view)?;
    let mmax = env_usize("FERRITE_MMAX", 2048);
    let bpos = env_usize("FERRITE_BENCH_POS", 0);
    if env_bool("FERRITE_BENCH_CONC", false) {
        m.enable_batch(64, 4096, 512)?;
        for &(ns, bsz) in &[(1usize, 10usize), (8, 6), (64, 6)] {
            for s in 0..ns { m.reset_slot(s)?; }
            for step in 0..10usize {
                let mut rows = Vec::with_capacity(ns * bsz);
                let mut parts = Vec::with_capacity(ns);
                for s in 0..ns {
                    for j in 0..bsz { rows.push(Row { slot: s, tok: 1000 + (s * 13 + step * 7 + j) as u32, pos: step * bsz + j, logits: true }); }
                    parts.push((s, 0, bsz));
                }
                let t = Instant::now();
                m.forward_v(&rows, true)?;
                m.commit_rows(&parts)?;
                m.finish_commit();
                if step == 2 { m.prof_report(); }
                if step == 9 {
                    let dt = t.elapsed().as_secs_f64();
                    println!("conc C={ns:<2} B={bsz:<2} (M={:<3}): {:.2} ms/pass", ns * bsz, dt * 1e3);
                }
            }
            if let Some(r) = m.prof_report() { println!("  C={ns} B={bsz}: {r}"); }
        }
        return Ok(());
    }
    // FERRITE_BENCH_PRE=N1,N2,..: cold prompts of N tokens in MMAX-row chunks (the prefill lane without the server), 2 reps each
    if let Ok(v) = std::env::var("FERRITE_BENCH_PRE") {
        let ns: Vec<usize> = v.split(',').filter_map(|x| x.parse().ok()).collect();
        let mx = ns.iter().copied().max().unwrap_or(8192);
        m.enable_batch(1, ((mx + 8191) / 4096) * 4096, mmax)?;
        for &n in &ns {
            for rep in 0..env_usize("FERRITE_BENCH_PRE_REPS", 2) {
                m.reset_slot(0)?;
                let t = Instant::now();
                let mut chunks = vec![];
                let mut p0 = 0usize;
                while p0 < n {
                    let c = (n - p0).min(mmax);
                    let rows: Vec<Row> = (0..c).map(|j| Row { slot: 0, tok: 2000 + ((p0 + j) * 7919 % 150000) as u32, pos: p0 + j, logits: p0 + j + 1 == n }).collect();
                    let tc = Instant::now();
                    m.forward(&rows)?;
                    chunks.push(tc.elapsed().as_secs_f64() * 1e3);
                    p0 += c;
                }
                let dt = t.elapsed().as_secs_f64();
                let cs: Vec<String> = chunks.iter().map(|x| format!("{x:.0}")).collect();
                println!("pre N={n} rep {rep}: {:.1} ms ({:.0} tok/s) chunks [{}]", dt * 1e3, n as f64 / dt, cs.join(" "));
            }
            if let Some(r) = m.prof_report() { println!("  pre N={n}: {r}"); }
        }
        return Ok(());
    }
    // FERRITE_BENCH_DEC=1,6,..: averaged graphed decode passes (opt-dec bench; default off). FERRITE_BENCH_1SLOT=1: one slot,
    // M consecutive verify rows at FERRITE_BENCH_POS (the shape of speculative decoding); else M slots of 1 row (bench-pass shape).
    if let Ok(v) = std::env::var("FERRITE_BENCH_DEC") {
        let ms_list: Vec<usize> = v.split(',').filter_map(|x| x.parse().ok()).collect();
        let reps = env_usize("FERRITE_BENCH_REPS", 50);
        let one = env_bool("FERRITE_BENCH_1SLOT", false);
        let maxpos = ((bpos + 64 * (reps + 16) + 4095) / 4096) * 4096;
        // FERRITE_BENCH_SPS=k (multi-slot mode): k consecutive verify rows per slot (C4-like 4 streams x ~8 rows when k=8)
        let sps = env_usize("FERRITE_BENCH_SPS", 1).max(1);
        m.enable_batch(64, maxpos.max(4096), mmax)?;
        for &ms in &ms_list {
            for s in 0..64 { m.reset_slot(s)?; }
            let mut pos = bpos;
            if one && bpos > 0 {
                // fill the slot's context up to bpos with prefill chunks
                let mut p0 = 0usize;
                while p0 < bpos { let c = (bpos - p0).min(mmax); let rows: Vec<Row> = (0..c).map(|j| Row { slot: 0, tok: 2000 + ((p0 + j) * 7919 % 150000) as u32, pos: p0 + j, logits: false }).collect(); m.forward(&rows)?; p0 += c; }
            }
            let mut tsum = 0.0f64; let mut tv: Vec<f64> = vec![];
            for step in 0..(reps + 8) {
                let t;
                if one {
                    let rows: Vec<Row> = (0..ms).map(|j| Row { slot: 0, tok: 1000 + (step * 7 + j) as u32, pos: pos + j, logits: true }).collect();
                    t = Instant::now();
                    m.forward_v(&rows, true)?;
                    m.commit_rows(&[(0, 0, 1)])?;
                    m.finish_commit();
                    pos += 1;
                } else if sps > 1 {
                    let rows: Vec<Row> = (0..ms).map(|i| Row { slot: i / sps, tok: 1000 + (i * 7 + step) as u32, pos: bpos + step + i % sps, logits: true }).collect();
                    let parts: Vec<(usize, usize, usize)> = (0..(ms + sps - 1) / sps).map(|s| (s, 0, 1)).collect();
                    t = Instant::now();
                    m.forward_v(&rows, true)?;
                    m.commit_rows(&parts)?;
                    m.finish_commit();
                } else {
                    let rows: Vec<Row> = (0..ms).map(|s| Row { slot: s, tok: 1000 + (s * 7 + step) as u32, pos: bpos + step, logits: true }).collect();
                    t = Instant::now();
                    m.forward(&rows)?;
                }
                if step == 3 { m.prof_report(); }
                if step >= 8 { let d = t.elapsed().as_secs_f64(); tsum += d; tv.push(d); }
                if step == 9 && env_bool("FERRITE_SFF_TRACE", false) { m.sff_trace(ms, one, sps, bpos, pos)?; }
            }
            tv.sort_by(|a, b| a.partial_cmp(b).unwrap());
            println!("dec{} M={ms:<2} pos={bpos}: {:.3} ms/pass (avg of {reps}) min {:.3} med {:.3}", if one { "1slot" } else { "" }, tsum * 1e3 / reps as f64, tv[0] * 1e3, tv[tv.len() / 2] * 1e3);
            if let Some(r) = m.prof_report() { println!("  M={ms}: {r}"); }
        }
        return Ok(());
    }
    if bpos > 0 {
        let maxpos = ((bpos + 4 * mmax + 4095) / 4096) * 4096;
        m.enable_batch(1, maxpos, mmax)?;
        m.reset_slot(0)?;
        // Profile single-slot M=6 verify (exact DFlash2 B=6 decode pass at pos=bpos, CUDA-graphed!)
        for step in 0..24usize {
            let p0 = bpos + step * 6;
            let rows: Vec<Row> = (0..6).map(|j| Row { slot: 0, tok: 1000 + (step * 7 + j) as u32, pos: p0 + j, logits: true }).collect();
            let t = Instant::now();
            m.forward_v(&rows, true)?;
            m.commit_rows(&[(0, 0, 6)])?;
            m.finish_commit();
            if step == 3 { m.prof_report(); }
            if step == 23 {
                let dt = t.elapsed().as_secs_f64();
                println!("long-decode M=6 @ pos={bpos}: {:.2} ms/pass ({:.1} rounds/s)", dt * 1e3, 1.0 / dt);
            }
        }
        if let Some(r) = m.prof_report() { println!("  long M=6 @ {bpos}: {r}"); }
        // Profile single-slot M=mmax prefill at pos=bpos
        for c in 0..3usize {
            let p0 = bpos + c * mmax;
            let rows: Vec<Row> = (0..mmax).map(|p| Row { slot: 0, tok: 2000 + p as u32, pos: p0 + p, logits: p + 1 == mmax }).collect();
            let t = Instant::now();
            m.forward(&rows)?;
            if c == 0 { m.prof_report(); }
            if c == 2 {
                let dt = t.elapsed().as_secs_f64();
                println!("long-prefill M={mmax} @ pos={bpos}: {:.2} ms/pass ({:.0} tok/s)", dt * 1e3, mmax as f64 / dt);
            }
        }
        if let Some(r) = m.prof_report() { println!("  long prefill M={mmax} @ {bpos}: {r}"); }
        return Ok(());
    }
    m.enable_batch(16, (4 * mmax).max(4096), mmax)?;
    for &ms in &[1usize, 4, 6, 8, 16] {
        for s in 0..ms { m.reset_slot(s)?; }
        for step in 0..24usize {
            let rows: Vec<Row> = (0..ms).map(|s| Row { slot: s, tok: 1000 + (s * 7 + step) as u32, pos: step, logits: true }).collect();
            let t = Instant::now();
            m.forward(&rows)?;
            if step == 3 { m.prof_report(); }
            if step == 23 {
                let dt = t.elapsed().as_secs_f64();
                println!("decode M={ms:<2}: {:.2} ms/pass ({:.1} agg tok/s, {:.1} tok/s/req)", dt * 1e3, ms as f64 / dt, 1.0 / dt);
            }
        }
        if let Some(r) = m.prof_report() { println!("  M={ms}: {r}"); }
    }
    for &pm in &[64usize, mmax] {
        m.reset_slot(0)?;
        for c in 0..4usize {
            let rows: Vec<Row> = (0..pm).map(|p| Row { slot: 0, tok: 2000 + p as u32, pos: c * pm + p, logits: p + 1 == pm }).collect();
            let t = Instant::now();
            m.forward(&rows)?;
            if c == 0 { m.prof_report(); }
            if c == 3 {
                let dt = t.elapsed().as_secs_f64();
                println!("prefill M={pm:<3}: {:.2} ms/pass ({:.0} tok/s)", dt * 1e3, pm as f64 / dt);
            }
        }
        if let Some(r) = m.prof_report() { println!("  prefill M={pm}: {r}"); }
    }
    Ok(())
}

/// head-err: FP4-vs-MX8 lm_head logit error and candidate-screen gaps on teacher-forced oracle rows (needs FERRITE_HEAD_FP4=1).
pub fn head_err(view: &str, path: &str) -> R<()> {
    let cases = Json::parse(&std::fs::read_to_string(path)?)?;
    let mut m = Model::load(view)?;
    m.enable_batch(1, 16384, 512)?;
    let fp4 = m.lm_head_fp4.as_ref().ok_or("set FERRITE_HEAD_FP4=1")?.fmt;
    let _ = fp4;
    let (mut n, mut emax, mut esum) = (0usize, 0f32, 0f64);
    let mut gaps: Vec<[f32; 6]> = vec![];
    let mut miss = [0usize; 4];
    for c in cases.as_arr().ok_or("array")? {
        let ids: Vec<u32> = c.get("prompt_token_ids").unwrap().as_arr().unwrap().iter().map(|x| x.as_i64().unwrap() as u32).collect();
        let gen: Vec<u32> = c.get("response_token_ids").unwrap().as_arr().unwrap().iter().map(|x| x.as_i64().unwrap() as u32).collect();
        if ids.len() > 512 { continue; }
        m.reset_slot(0)?;
        let rows: Vec<Row> = ids.iter().enumerate().map(|(p, &t)| Row { slot: 0, tok: t, pos: p, logits: p + 1 == ids.len() }).collect();
        m.forward(&rows)?;
        for gi in 0..gen.len().min(96) {
            m.ensure_exact_logits()?;
            let ex: Vec<f32> = m.bat.as_ref().unwrap().b.logits.download_at(0, VOCAB)?;
            {
                let bt = m.bat.as_ref().unwrap(); let b = &bt.b;
                m.glin(m.lm_head_fp4.as_ref().unwrap(), b.lmx.ptr, D, b.logits.ptr, VOCAB, 1)?;
                m.s.sync()?;
            }
            let f4: Vec<f32> = m.bat.as_ref().unwrap().b.logits.download_at(0, VOCAB)?;
            let mut e = 0f32;
            for i in 0..VOCAB { let d = (ex[i] - f4[i]).abs(); if d > e { e = d; } esum += d as f64; }
            emax = emax.max(e); n += 1;
            let mut xi: Vec<usize> = (0..VOCAB).collect(); xi.sort_by(|&a, &b| ex[b].partial_cmp(&ex[a]).unwrap());
            let mut fi: Vec<usize> = (0..VOCAB).collect(); fi.sort_by(|&a, &b| f4[b].partial_cmp(&f4[a]).unwrap());
            // guards: exact k-th minus fp4 K-th (k=1/20, K=64/256); misses: exact top-k not inside fp4 top-K
            gaps.push([e, ex[xi[0]] - f4[fi[63]], ex[xi[19]] - f4[fi[63]], ex[xi[0]] - f4[fi[255]], ex[xi[19]] - f4[fi[255]], ex[xi[0]] - ex[xi[1]]]);
            for (j, (k, kk)) in [(1usize, 64usize), (20, 64), (1, 256), (20, 256)].iter().enumerate() {
                if xi[..*k].iter().any(|t| !fi[..*kk].contains(t)) { miss[j] += 1; }
            }
            if gi + 1 < gen.len() { m.forward(&[Row { slot: 0, tok: gen[gi], pos: ids.len() + gi, logits: true }])?; }
        }
    }
    println!("rows {n}: max |fp4 - mx8| logit error {emax:.3}, mean {:.4}", esum / (n * VOCAB) as f64);
    for (j, name) in ["row max err", "e1 - f64", "e20 - f64", "e1 - f256", "e20 - f256", "e1 - e2"].iter().enumerate() {
        let mut v: Vec<f32> = gaps.iter().map(|g| g[j]).collect(); v.sort_by(|a, b| a.partial_cmp(b).unwrap());
        println!("  {name:<12} min {:.3}  p1 {:.3}  p10 {:.3}  p50 {:.3}  max {:.3}", v[0], v[v.len() / 100], v[v.len() / 10], v[v.len() / 2], v[v.len() - 1]);
    }
    println!("  exact top-k outside fp4 top-K: (1,64) {} (20,64) {} (1,256) {} (20,256) {}", miss[0], miss[1], miss[2], miss[3]);
    Ok(())
}

/// test-tk: in-pass exact top-64 (target_tk_hist / collect / rank) against a CPU sort, direct and CUDA-graphed, incl. heavy ties.
pub fn test_tk() -> R<()> {
    let _d = Device::open(0)?;
    let m = Module::load(cuda::cubin("fwdb"))?;
    let (fa, fh, fc, fr) = (m.func("argmax_b")?, m.func("target_tk_hist")?, m.func("target_tk_collect")?, m.func("target_tk_rank")?);
    let s = Stream::new()?;
    let nl = 5usize;
    let mut rng = 0x1234_5678_9abc_def1u64;
    let mut rnd = move || { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; (rng >> 11) as f64 / (1u64 << 53) as f64 };
    let z = |n: usize| -> R<DBuf> { let b = DBuf::new(n)?; b.zero()?; Ok(b) };
    let (lg, am, hist, cnt, cv, ci, out) = (z(nl * VOCAB * 4)?, z(nl * 4)?, z(nl * 256 * 4)?, z(nl * 4)?, z(nl * 1024 * 4)?, z(nl * 1024 * 4)?, z(nl * 512)?);
    let mut fails = 0;
    for case in 0..6 {
        let mut h = vec![0f32; nl * VOCAB];
        for (i, v) in h.iter_mut().enumerate() {
            let r = i / VOCAB;
            // rows: gaussian-ish, peaked, coarse (many ties), flat (overflow -> marker)
            let g = (rnd() + rnd() + rnd() + rnd() - 2.0) as f32 * 6.0;
            *v = match (r + case) % 5 { 0 => g, 1 => g * 0.3 + if rnd() < 1e-4 { 25.0 } else { 0.0 }, 2 => (g * 2.0).round() / 2.0, 3 => 1.0, _ => g * 3.0 };
        }
        lg.upload(&h)?;
        let (lp, v_, ap, nul, hp, cp, cvp, cip, oi, ov) = (lg.ptr, VOCAB as i32, am.ptr, 0u64, hist.ptr, cnt.ptr, cv.ptr, ci.ptr, out.ptr, out.ptr + (nl * 256) as u64);
        let graphed = case % 2 == 1;
        if graphed { s.begin_capture()?; }
        launch(&fa, nl as u32, 1024, 0, &s, &mut args![lp, v_, ap, nul])?;
        launch2(&fh, (32, nl as u32), 256, 0, &s, &mut args![lp, v_, ap, hp])?;
        let kk = 64i32;
        launch2(&fc, (32, nl as u32), 256, 0, &s, &mut args![lp, v_, ap, hp, cp, cvp, cip, kk])?;
        launch(&fr, nl as u32, 1024, 0, &s, &mut args![cp, cvp, cip, hp, oi, ov, kk])?;
        if graphed { let g = s.end_capture()?; s.launch_graph(&g)?; s.sync()?; s.launch_graph(&g)?; }
        s.sync()?;
        let hb: Vec<f32> = lg.download(nl * VOCAB)?;   // argmax_b rounds logits to bf16 in place
        let ids: Vec<i32> = out.download(nl * 64)?;
        let vals: Vec<f32> = out.download_at(nl * 64, nl * 64)?;
        for r in 0..nl {
            let row = &hb[r * VOCAB..(r + 1) * VOCAB];
            let mut idx: Vec<usize> = (0..VOCAB).collect();
            idx.sort_by(|&a, &b| row[b].partial_cmp(&row[a]).unwrap().then(a.cmp(&b)));
            let flat = (r + case) % 5 == 3;
            let ok = if flat { ids[r * 64] == -1 } else { (0..64).all(|k| ids[r * 64 + k] as usize == idx[k] && vals[r * 64 + k] == row[idx[k]]) };
            if !ok { fails += 1; println!("case {case} row {r} (graphed={graphed}): MISMATCH got {:?} want {:?}", &ids[r * 64..r * 64 + 4], &idx[..4]); }
        }
    }
    println!("TK TOP-64 TEST: {}", if fails == 0 { "PASS" } else { "FAIL" });
    if fails > 0 { return Err("test-tk failed".into()); }
    Ok(())
}

pub fn test_qsa() -> R<()> {
    let _d = Device::open(0)?;
    let m = Module::load(cuda::cubin("fwdb"))?;
    let f = m.func("qsa_select_b")?;
    let s = Stream::new()?;
    let (maxpos, nslot) = (16384usize, 2usize);
    let mut rng = 12345u64;
    let mut rnd = || { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; ((rng >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0) as f32 };
    let mut fails = 0;
    for (case, &(pos, ties)) in [(2051usize, false), (2052, false), (5000, false), (9000, true)].iter().enumerate() {
        let nb = maxpos / 4;
        let mut pooled = vec![0u8; nslot * nb * 128];
        for v in pooled.iter_mut() {
            let x = rnd();
            let u = ((x + 1.0) * 63.0) as usize;
            *v = if ties { [0x00, 0x30, 0x38, 0x40, 0xb0, 0xb8, 0xc0][u % 7] } else { (u as u8) & 0x7f };
        }
        let iq: Vec<u16> = (0..512).map(|_| { let x = rnd(); f32_to_bf16(if ties { (x * 2.0).round() } else { x }) }).collect();
        let slot = case % 2;
        let pd = DBuf::from_slice(&pooled)?; let iqd = DBuf::from_slice(&iq)?;
        let rp = DBuf::from_slice(&[pos as i32])?; let rs = DBuf::from_slice(&[slot as i32])?;
        let keys = DBuf::new(nb * 2)?; let sel = DBuf::new(512 * 4)?; let nc = DBuf::new(4)?;
        let (pp, ip, rpp, rsp, mp, kp, sp, np) = (pd.ptr, iqd.ptr, rp.ptr, rs.ptr, maxpos as i32, keys.ptr, sel.ptr, nc.ptr);
        unsafe { f.launch((1, 1, 1), (1024, 1, 1), 0, s.s, &mut args![pp, ip, rpp, rsp, mp, kp, sp, np])?; }
        s.sync()?;
        let complete = (pos + 1) / 4;
        let ncv: Vec<i32> = nc.download(1)?;
        if complete <= 512 { if ncv[0] != 0 { fails += 1; } continue; }
        let k: Vec<u16> = keys.download(complete)?;
        let got: Vec<i32> = sel.download(512)?;
        let mut idx: Vec<usize> = (0..complete).collect();
        idx.sort_by(|&a, &b| k[b].cmp(&k[a]).then(a.cmp(&b)));
        let mut want: Vec<i32> = idx[..512].iter().map(|&x| x as i32).collect();
        want.sort();
        if got != want || ncv[0] != complete as i32 { fails += 1; }
    }
    println!("QSA SELECT TEST: {}", if fails == 0 { "PASS" } else { "FAIL" });
    if fails > 0 { return Err("test-qsa failed".into()); }
    Ok(())
}

/// test-dflash: end-to-end greedy DFlash2 verification & speed benchmark on coding_256 and prose_256.
pub fn test_dflash(view: &str, oracle_path: &str) -> R<()> {
    std::env::set_var("FERRITE_SPEC", "dflash2");
    let cases = Json::parse(&std::fs::read_to_string(oracle_path)?)?;
    let mut m = Model::load(view)?;
    let mmax = env_usize("FERRITE_MMAX", 512);
    m.enable_batch(2, 16384, mmax)?;
    let bsz = m.dflash_block_size();
    for c in cases.as_arr().ok_or("array")? {
        let name = c.get("name").and_then(|x| x.as_str()).unwrap_or("?");
        if name != "coding_256" && name != "prose_256" { continue; }
        let ids: Vec<u32> = c.get("prompt_token_ids").unwrap().as_arr().unwrap().iter().map(|x| x.as_i64().unwrap() as u32).collect();
        let max_gen = 256usize;
        // 1) Non-speculative reference greedy run (first 64 tokens for exact parity check)
        m.reset_slot(0)?;
        for c0 in (0..ids.len()).step_by(mmax) {
            let c1 = (c0 + mmax).min(ids.len());
            let rows: Vec<Row> = (c0..c1).map(|p| Row { slot: 0, tok: ids[p], pos: p, logits: p + 1 == ids.len() }).collect();
            m.forward(&rows)?;
        }
        let mut ref_toks = vec![argmax(&m.logits_of(0)?) as u32];
        let mut ref_margins = vec![0.0f32];
        for step in 0..63 {
            let prev = *ref_toks.last().unwrap();
            if prev == 248046 || prev == 248044 { break; }
            let r = m.forward(&[Row { slot: 0, tok: prev, pos: ids.len() + step, logits: true }])?;
            let tk = m.topk64_of(0, 4)?;
            ref_margins.push(tk[0].1 - tk[1].1);
            ref_toks.push(r[0].1);
        }
        // 2) Speculative DFlash2 greedy run (full 256 tokens)
        m.reset_slot(0)?;
        let mut last_tok = 0u32;
        for c0 in (0..ids.len()).step_by(mmax) {
            let c1 = (c0 + mmax).min(ids.len());
            let rows: Vec<Row> = (c0..c1).map(|p| Row { slot: 0, tok: ids[p], pos: p, logits: p + 1 == ids.len() }).collect();
            let res = m.forward(&rows)?;
            let items: Vec<(i32, i32, i32)> = (0..rows.len()).map(|i| (i as i32, (c0 + i) as i32, 0)).collect();
            m.dflash_absorb(&items)?;
            if let Some(&(_, t)) = res.first() { last_tok = t; }
        }
        let mut gen = vec![last_tok];
        let mut pos = ids.len();
        let (mut rounds, mut drafted, mut accepted) = (0u64, 0u64, 0u64);
        let (mut t_draft, mut t_ver, mut t_com, mut t_abs) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
        let t_all = Instant::now();
        let chain_max = env_usize("FERRITE_DF_CHAIN", 0);
        let chain_tau: f32 = std::env::var("FERRITE_DF_CHAIN_TAU").ok().and_then(|x| x.parse().ok()).unwrap_or(0.20);
        let mut n_chains = 0u64;
        while gen.len() < max_gen && last_tok != 248046 && last_tok != 248044 {
            let td = Instant::now();
            let df_out = m.dflash_draft(&[(0, pos, last_tok, 0.0, true, 1.0)], &[], m.dflash_block_size(), true)?;
            let mut drafts = df_out[0].0.clone();
            let mut surv: f32 = df_out[0].2.iter().map(|a| a[0]).product();
            for _step in 0..chain_max {
                if surv < chain_tau || drafts.len() + bsz > 31 || gen.len() + 1 + drafts.len() >= max_gen { break; }
                let anc2 = *drafts.last().unwrap();
                let pos2 = pos + drafts.len();
                let df2 = m.dflash_draft(&[(0, pos2, anc2, 0.0, true, 1.0)], &[], m.dflash_block_size(), true)?;
                let s2: f32 = df2[0].2.iter().map(|a| a[0]).product();
                drafts.extend_from_slice(&df2[0].0);
                surv *= s2;
                n_chains += 1;
            }
            t_draft += td.elapsed().as_secs_f64();
            let room = max_gen.saturating_sub(gen.len() + 1);
            drafts.truncate(room);
            let mut rows = Vec::with_capacity(1 + drafts.len());
            rows.push(Row { slot: 0, tok: last_tok, pos, logits: true });
            for (i, &dt) in drafts.iter().enumerate() {
                rows.push(Row { slot: 0, tok: dt, pos: pos + 1 + i, logits: true });
            }
            let tv = Instant::now();
            let res = m.forward_v(&rows, true)?;
            t_ver += tv.elapsed().as_secs_f64();
            let mut n_acc = 0usize;
            while n_acc < drafts.len() && res[n_acc].1 == drafts[n_acc] { n_acc += 1; }
            let n_emit = 1 + n_acc;
            drafted += drafts.len() as u64;
            accepted += n_acc as u64;
            rounds += 1;
            let tc0 = Instant::now();
            m.commit(&[(0, n_emit)])?;
            t_com += tc0.elapsed().as_secs_f64();
            let ta0 = Instant::now();
            let items: Vec<(i32, i32, i32)> = (0..n_emit).map(|i| (i as i32, (pos + i) as i32, 0)).collect();
            m.dflash_absorb(&items)?;
            t_abs += ta0.elapsed().as_secs_f64();
            for i in 0..n_emit {
                let t = res[i].1;
                gen.push(t);
                last_tok = t;
                pos += 1;
                if t == 248046 || t == 248044 || gen.len() >= max_gen { break; }
            }
        }
        let wall = t_all.elapsed().as_secs_f64();
        let n_check = ref_toks.len().min(gen.len());
        let match_n = (0..n_check).filter(|&i| ref_toks[i] == gen[i]).count();
        println!(
            "dflash2(B={bsz},ch={chain_max}) {name:<10}: {} tok in {:.2} s = {:.1} tok/s | rounds={rounds} chains={n_chains} tok/rnd={:.2} acc={accepted}/{drafted} ({:.1}%) | ver={:.1}ms drf={:.1}ms com={:.1}ms abs={:.1}ms | greedy_parity={match_n}/{n_check}",
            gen.len(), wall, gen.len() as f64 / wall, gen.len() as f64 / rounds.max(1) as f64,
            100.0 * accepted as f64 / drafted.max(1) as f64,
            t_ver * 1e3 / rounds.max(1) as f64, t_draft * 1e3 / rounds.max(1) as f64,
            t_com * 1e3 / rounds.max(1) as f64, t_abs * 1e3 / rounds.max(1) as f64,
        );
    }
    Ok(())
}

/// test-rowdep: does a row's output depend on how many rows share its verify pass? Teacher-forced: greedy reference with
/// one-row verify passes (what FERRITE_SPEC=off does), then the same tokens fed again in passes of K rows from the same
/// prefill state. Reports argmax flips and the distortion of the reference top-4 margins per K (0 = shape-invariant).
pub fn test_rowdep(view: &str, oracle_path: &str) -> R<()> {
    let cases = Json::parse(&std::fs::read_to_string(oracle_path)?)?;
    let mut m = Model::load(view)?;
    let mmax = env_usize("FERRITE_MMAX", 512);
    m.enable_batch(1, 16384, mmax)?;
    let ngen = env_usize("FERRITE_ROWDEP_N", 96);
    let ks: Vec<usize> = std::env::var("FERRITE_ROWDEP_KS").ok().map(|v| v.split(',').filter_map(|x| x.parse().ok()).collect()).unwrap_or(vec![1, 2, 4, 6, 8, 12, 16, 24, 40]);
    for c in cases.as_arr().ok_or("array")? {
        let name = c.get("name").and_then(|x| x.as_str()).unwrap_or("?");
        if name != "coding_256" && name != "prose_256" { continue; }
        let ids: Vec<u32> = c.get("prompt_token_ids").unwrap().as_arr().unwrap().iter().map(|x| x.as_i64().unwrap() as u32).collect();
        let prefill = |m: &mut Model| -> R<u32> {
            m.reset_slot(0)?;
            let mut t = 0u32;
            for c0 in (0..ids.len()).step_by(mmax) {
                let c1 = (c0 + mmax).min(ids.len());
                let rows: Vec<Row> = (c0..c1).map(|p| Row { slot: 0, tok: ids[p], pos: p, logits: p + 1 == ids.len() }).collect();
                let r = m.forward_v(&rows, true)?;
                m.commit_rows(&[(0, 0, c1 - c0)])?; m.finish_commit();
                if let Some(x) = r.first() { t = x.1; }
            }
            Ok(t)
        };
        let t0 = prefill(&mut m)?;
        let mut rt = vec![t0];
        let mut rtop: Vec<Vec<(u32, f32)>> = vec![];
        for step in 0..ngen {
            let prev = *rt.last().unwrap();
            let r = m.forward_v(&[Row { slot: 0, tok: prev, pos: ids.len() + step, logits: true }], true)?;
            rtop.push(m.topk64_of(0, 8)?);
            m.commit_rows(&[(0, 0, 1)])?; m.finish_commit();
            rt.push(r[0].1);
        }
        let min_mg = rtop.iter().map(|t| t[0].1 - t[1].1).fold(f32::INFINITY, f32::min);
        println!("{name}: prompt {} tokens, {ngen} reference tokens, smallest reference top-1 margin {min_mg:.3}", ids.len());
        if env_bool("FERRITE_ROWDEP_SPLIT", true) {
            // Same committed state for both shapes: at every step, a K-row pass [t_s, t_s+1, filler..] is run from a snapshot of the
            // one-row state. Row 0 isolates the kernels chosen by pass size; row 1 adds the in-pass (uncommitted) state hand-over.
            let dist = |tk: &[(u32, f32)], rf: &[(u32, f32)]| -> (bool, f32) {
                let mut mx = 0.0f32;
                if let Some(b0) = tk.iter().find(|x| x.0 == rf[0].0).map(|x| x.1) {
                    for q in 1..4 { if let Some(x) = tk.iter().find(|x| x.0 == rf[q].0) { mx = mx.max(((x.1 - b0) - (rf[q].1 - rf[0].1)).abs()); } }
                }
                (tk[0].0 != rf[0].0, mx)
            };
            for &k in ks.iter().filter(|&&k| k >= 2) {
                let t1 = prefill(&mut m)?;
                if t1 != t0 { println!("  split K={k}: prefill argmax changed"); }
                let mut st = [(0usize, 0.0f64, 0.0f32); 2];
                let nn = ngen.min(48);
                for step in 0..nn - 1 {
                    m.snapshot_slot(0, true)?;
                    let rows: Vec<Row> = (0..k).map(|j| Row { slot: 0, tok: if j < 2 { rt[step + j] } else { 1000 + j as u32 }, pos: ids.len() + step + j, logits: true }).collect();
                    m.forward_v(&rows, true)?;
                    for j in 0..2 {
                        let (f, d) = dist(&m.topk64_of(j, 8)?, &rtop[step + j]);
                        st[j].0 += f as usize; st[j].1 += d as f64; st[j].2 = st[j].2.max(d);
                    }
                    m.commit_rows(&[(0, 0, 1)])?; m.finish_commit();
                    m.snapshot_slot(0, false)?;
                    m.forward_v(&[Row { slot: 0, tok: rt[step], pos: ids.len() + step, logits: true }], true)?;
                    m.commit_rows(&[(0, 0, 1)])?; m.finish_commit();
                }
                let n = (nn - 1) as f64;
                println!("  split K={k:<3}: row 0 (same state, other pass size): flips {} worst-margin distortion mean {:.4} max {:.3} | row 1 (in-pass state): flips {} mean {:.4} max {:.3}",
                    st[0].0, st[0].1 / n, st[0].2, st[1].0, st[1].1 / n, st[1].2);
            }
            if env_bool("FERRITE_ROWDEP_SPLIT_ONLY", false) { continue; }
        }
        for &k in &ks {
            let t1 = prefill(&mut m)?;
            if t1 != t0 { println!("  K={k}: prefill argmax changed"); }
            let (mut flips, mut n, mut sum, mut mx, mut flip_mg) = (0usize, 0usize, 0.0f64, 0.0f32, vec![]);
            let _ = m.prof_report();
            let mut step = 0usize;
            let (mut tsum, mut tn, mut np) = (0.0f64, 0usize, 0usize);
            while step < ngen {
                let kk = k.min(ngen - step);
                let rows: Vec<Row> = (0..kk).map(|j| Row { slot: 0, tok: rt[step + j], pos: ids.len() + step + j, logits: true }).collect();
                let tp = Instant::now();
                let r = m.forward_v(&rows, true)?;
                np += 1;
                if np > 2 && kk == k { tsum += tp.elapsed().as_secs_f64(); tn += 1; }
                for j in 0..kk {
                    let tk = m.topk64_of(j, 8)?;
                    let rf = &rtop[step + j];
                    let am = r[j].1;
                    if am != rf[0].0 { flips += 1; flip_mg.push(rf[0].1 - rf[1].1); }
                    let base = tk.iter().find(|x| x.0 == rf[0].0).map(|x| x.1);
                    if let Some(b0) = base {
                        for q in 1..4 {
                            if let Some(x) = tk.iter().find(|x| x.0 == rf[q].0) {
                                let d = ((x.1 - b0) - (rf[q].1 - rf[0].1)).abs();
                                sum += d as f64; n += 1; if d > mx { mx = d; }
                            }
                        }
                    }
                }
                m.commit_rows(&[(0, 0, kk)])?; m.finish_commit();
                step += kk;
            }
            flip_mg.sort_by(|a, b| a.partial_cmp(b).unwrap());
            if let Some(p) = m.prof_report() { println!("  K={k} {p}"); }
            println!("  K={k:<3}: argmax flips {flips}/{ngen} (reference margins at the flips {:?}), margin distortion mean {:.4} max {:.3}, pass {:.2} ms", flip_mg, sum / n.max(1) as f64, mx, tsum * 1e3 / tn.max(1) as f64);
        }
    }
    Ok(())
}

/// test-rowbisect: same committed state, same input token, row 0 of a K-row verify pass against the 1-row pass, every
/// intermediate tensor compared (FERRITE_RB_KS, FERRITE_RB_STEPS, FERRITE_RB_CASES, FERRITE_RB_VERBOSE).
pub fn test_rowbisect(view: &str, oracle_path: &str) -> R<()> {
    let cases = Json::parse(&std::fs::read_to_string(oracle_path)?)?;
    let mut m = Model::load(view)?;
    let mmax = env_usize("FERRITE_MMAX", 512);
    m.enable_batch(1, 16384, mmax)?;
    let nsteps = env_usize("FERRITE_RB_STEPS", 6);
    let verbose = env_usize("FERRITE_RB_VERBOSE", 0);
    let ks: Vec<usize> = std::env::var("FERRITE_RB_KS").ok().map(|v| v.split(',').filter_map(|x| x.parse().ok()).collect()).unwrap_or(vec![2, 6, 8]);
    let want = std::env::var("FERRITE_RB_CASES").unwrap_or("prose_256,coding_256".into());
    let dec = |kind: u8, v: &[u8]| -> Vec<f32> {
        match kind {
            0 => v.chunks_exact(2).map(|c| crate::fp::bf16_to_f32(u16::from_le_bytes([c[0], c[1]]))).collect(),
            1 => v.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect(),
            _ => v.chunks_exact(4).map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]) as f32).collect(),
        }
    };
    for c in cases.as_arr().ok_or("array")? {
        let name = c.get("name").and_then(|x| x.as_str()).unwrap_or("?");
        if !want.split(',').any(|w| w == name) { continue; }
        let ids: Vec<u32> = c.get("prompt_token_ids").unwrap().as_arr().unwrap().iter().map(|x| x.as_i64().unwrap() as u32).collect();
        m.reset_slot(0)?;
        let mut t = 0u32;
        for c0 in (0..ids.len()).step_by(mmax) {
            let c1 = (c0 + mmax).min(ids.len());
            let rows: Vec<Row> = (c0..c1).map(|p| Row { slot: 0, tok: ids[p], pos: p, logits: p + 1 == ids.len() }).collect();
            let r = m.forward_v(&rows, true)?;
            m.commit_rows(&[(0, 0, c1 - c0)])?; m.finish_commit();
            if let Some(x) = r.first() { t = x.1; }
        }
        // per K: tap name -> (max rel diff, mean rel diff sum, n, bit-identical count)
        let mut agg: Vec<Vec<(String, f64, f64, usize, usize)>> = vec![vec![]; ks.len()];
        let mut lg: Vec<(f64, f32, usize, usize)> = vec![(0.0, 0.0, 0, 0); ks.len()];
        for step in 0..nsteps {
            m.snapshot_slot(0, true)?;
            let pos = ids.len() + step;
            taps_begin(0);
            let r1 = m.forward_v(&[Row { slot: 0, tok: t, pos, logits: true }], true)?;
            let a = taps_end();
            let top1 = m.topk64_of(0, 8)?;
            m.snapshot_slot(0, false)?;
            for (ki, &k) in ks.iter().enumerate() {
                let rows: Vec<Row> = (0..k).map(|j| Row { slot: 0, tok: if j == 0 { t } else { 1000 + j as u32 }, pos: pos + j, logits: true }).collect();
                taps_begin(0);
                let rk = m.forward_v(&rows, true)?;
                let b = taps_end();
                let topk = m.topk64_of(0, 8)?;
                m.snapshot_slot(0, false)?;
                if a.len() != b.len() { return Err(format!("tap count {} vs {}", a.len(), b.len()).into()); }
                for (i, (x, y)) in a.iter().zip(b.iter()).enumerate() {
                    let (fa, fb) = (dec(x.1, &x.2), dec(y.1, &y.2));
                    let rms = (fa.iter().map(|v| (*v as f64) * (*v as f64)).sum::<f64>() / fa.len() as f64).sqrt().max(1e-30);
                    let mx = fa.iter().zip(fb.iter()).map(|(p, q)| (p - q).abs() as f64).fold(0.0, f64::max);
                    let rel = (fa.iter().zip(fb.iter()).map(|(p, q)| ((p - q) as f64).powi(2)).sum::<f64>() / fa.len() as f64).sqrt() / rms;
                    let _ = mx;
                    let same = x.2 == y.2 || x.0 == "L00 02 wbA.normed";
                    if agg[ki].len() <= i { agg[ki].push((x.0.clone(), 0.0, 0.0, 0, 0)); }
                    let e = &mut agg[ki][i];
                    if rel > e.1 { e.1 = rel; }
                    e.2 += rel; e.3 += 1; e.4 += same as usize;
                }
                let mut d = 0.0f32;
                if let Some(b0) = topk.iter().find(|x| x.0 == top1[0].0).map(|x| x.1) {
                    for q in 1..4 { if let Some(x) = topk.iter().find(|x| x.0 == top1[q].0) { d = d.max(((x.1 - b0) - (top1[q].1 - top1[0].1)).abs()); } }
                }
                lg[ki].0 += d as f64; lg[ki].1 = lg[ki].1.max(d); lg[ki].2 += 1; lg[ki].3 += (rk[0].1 != r1[0].1) as usize;
            }
            let r = m.forward_v(&[Row { slot: 0, tok: t, pos, logits: true }], true)?;
            m.commit_rows(&[(0, 0, 1)])?; m.finish_commit();
            t = r[0].1;
        }
        for (ki, &k) in ks.iter().enumerate() {
            println!("{name} K={k}: {} steps, top-4 margin distortion mean {:.4} max {:.3}, argmax flips {}", lg[ki].2, lg[ki].0 / lg[ki].2.max(1) as f64, lg[ki].1, lg[ki].3);
            let mut shown = 0;
            let mut first = true;
            for e in &agg[ki] {
                let ident = e.4 == e.3;
                if ident && verbose < 2 { continue; }
                if first { println!("  FIRST DIVERGENCE: {}", e.0); first = false; }
                if verbose >= 1 || shown < 40 { println!("  {:<22} rms-rel max {:.3e} mean {:.3e} identical {}/{}", e.0, e.1, e.2 / e.3.max(1) as f64, e.4, e.3); shown += 1; }
            }
            if first { println!("  all {} taps bit-identical", agg[ki].len()); }
        }
    }
    Ok(())
}

/// test-rowseq: the invariant speculative decoding needs. Reference = one-row verify passes with a commit after every token
/// (FERRITE_SPEC=off). Then the same tokens in K-row verify passes with partial commits (accept pattern cycles K, 1, K-1, 2, ..):
/// every row's top-8 (bf16-rounded exact logits) must equal the reference bit for bit. FERRITE_RS_KS, FERRITE_RS_N, FERRITE_RS_CASES,
/// FERRITE_RS_TAPROW=j (compare every intermediate tensor of row j of the first K-row pass against the reference pass).
pub fn test_rowseq(view: &str, oracle_path: &str) -> R<()> {
    let cases = Json::parse(&std::fs::read_to_string(oracle_path)?)?;
    let mut m = Model::load(view)?;
    let mmax = env_usize("FERRITE_MMAX", 512);
    let rep = env_usize("FERRITE_RS_REPEAT", 1);
    m.enable_batch(1, env_usize("FERRITE_RS_MAXPOS", 16384), mmax)?;
    let ngen = env_usize("FERRITE_RS_N", 96);
    let ks: Vec<usize> = std::env::var("FERRITE_RS_KS").ok().map(|v| v.split(',').filter_map(|x| x.parse().ok()).collect()).unwrap_or(vec![2, 3, 6, 8, 12, 16, 24, 31]);
    let want = std::env::var("FERRITE_RS_CASES").unwrap_or("prose_256,coding_256".into());
    let wrong = env_bool("FERRITE_RS_WRONG", false);
    let drafter = env_bool("FERRITE_RS_DRAFT", false) && m.has_dflash();
    let taprow: Option<usize> = std::env::var("FERRITE_RS_TAPROW").ok().and_then(|x| x.parse().ok());
    let mut all_ok = true;
    for c in cases.as_arr().ok_or("array")? {
        let name = c.get("name").and_then(|x| x.as_str()).unwrap_or("?");
        if !want.split(',').any(|w| w == name) { continue; }
        let ids1: Vec<u32> = c.get("prompt_token_ids").unwrap().as_arr().unwrap().iter().map(|x| x.as_i64().unwrap() as u32).collect();
        let mut ids: Vec<u32> = vec![];
        for _ in 0..rep { ids.extend_from_slice(&ids1); }
        ids.truncate(env_usize("FERRITE_RS_TOK", usize::MAX));
        let engpre = env_bool("FERRITE_RS_ENGPRE", false);
        let pre_draft = std::cell::Cell::new(false);
        let dmode = env_usize("FERRITE_RS_DMODE", 3);
        let prefill = |m: &mut Model| -> R<u32> {
            m.reset_slot(0)?;
            let mut t = 0u32;
            if engpre {
                // what the server does with a prompt: one verify pass, commit all but the last row, snapshot, commit the last row
                let n = ids.len();
                let rows: Vec<Row> = (0..n).map(|p| Row { slot: 0, tok: ids[p], pos: p, logits: p + 1 == n }).collect();
                let r = m.forward_v(&rows, true)?;
                if pre_draft.get() && dmode & 1 != 0 {
                    let items: Vec<(i32, i32, i32)> = (0..n).map(|j| (j as i32, j as i32, 0)).collect();
                    let hb = if env_bool("FERRITE_RS_DBGABS", false) { Some(m.dbg_buf_hashes()?) } else { None };
                    m.dflash_absorb(&items)?;
                    if let Some(hb) = hb {
                        let ha = m.dbg_buf_hashes()?;
                        for (x, y) in hb.iter().zip(ha.iter()) { if x.1 != y.1 { println!("    absorb changed buffer {}", x.0); } }
                    }
                }
                m.commit_rows(&[(0, 0, n - 1)])?;
                m.snapshot_slot(0, true)?;
                m.commit_rows(&[(0, n - 1, 1)])?;
                m.finish_commit();
                if pre_draft.get() && dmode & 4 != 0 {
                    let items: Vec<(i32, i32, i32)> = (0..n).map(|j| (j as i32, j as i32, 0)).collect();
                    m.dflash_absorb(&items)?;
                }
                if pre_draft.get() && dmode & 2 != 0 {
                    let bsz = m.dflash_block_size();
                    let _ = m.dflash_draft(&[(0, n, r[0].1, 0.0, true, 1.0)], &[], bsz, false)?;
                }
                return Ok(r[0].1);
            }
            for c0 in (0..ids.len()).step_by(mmax) {
                let c1 = (c0 + mmax).min(ids.len());
                let rows: Vec<Row> = (c0..c1).map(|p| Row { slot: 0, tok: ids[p], pos: p, logits: p + 1 == ids.len() }).collect();
                let r = m.forward(&rows)?;
                if let Some(x) = r.first() { t = x.1; }
            }
            Ok(t)
        };
        let t0 = prefill(&mut m)?;
        let mut rt = vec![t0];
        let mut rtop: Vec<Vec<(u32, f32)>> = vec![];
        let mut rtaps = vec![];
        let gdnhash = env_bool("FERRITE_RS_GDNHASH", false);
        let mut rhash: Vec<Vec<[u64; 4]>> = vec![];
        for step in 0..ngen {
            let prev = *rt.last().unwrap();
            let tapping = taprow.map(|j| j == step).unwrap_or(false);
            if tapping { taps_begin(0); }
            let r = m.forward_v(&[Row { slot: 0, tok: prev, pos: ids.len() + step, logits: true }], true)?;
            if tapping { rtaps = taps_end(); }
            if gdnhash { rhash.push(m.dbg_gdn_hash(1)?); }
            let mut t = m.topk64_of(0, 8)?; t.truncate(8);
            rtop.push(t);
            m.commit_rows(&[(0, 0, 1)])?; m.finish_commit();
            rt.push(r[0].1);
        }
        println!("{name}: prompt {} tokens, {ngen} reference tokens (one-row passes)", ids.len());
        println!("  first token {t0}; reference top-2 of the first steps: {:?}", rtop.iter().take(5).map(|t| (t[0], t[1])).collect::<Vec<_>>());
        for &k in &ks {
            pre_draft.set(drafter);
            prefill(&mut m)?;
            // [row 0, rows > 0]: rows, identical, argmax flips, distortion sum, distortion max
            let mut st = [(0usize, 0usize, 0usize, 0.0f64, 0.0f32); 2];
            let (mut step, mut np) = (0usize, 0usize);
            let mut first_bad: Option<(usize, usize)> = None;
            let mut hash_bad = false;
            while step < ngen {
                let kk = k.min(ngen - step);
                // FERRITE_RS_WRONG=1: rows after the accepted ones carry wrong tokens, as rejected drafts do in the server
                let a_now = { let i = np / 2 + 1; if np % 2 == 0 { (kk + 1).saturating_sub(i % kk.max(1) + 0).clamp(1, kk) } else { (i % kk.max(1)).clamp(1, kk) } };
                let ncmp = if wrong { a_now } else { kk };
                let rows: Vec<Row> = (0..kk).map(|j| Row { slot: 0, tok: if j < ncmp { rt[step + j] } else { rt[step + j].wrapping_add(7 + j as u32) % 200000 }, pos: ids.len() + step + j, logits: true }).collect();
                let tapping = np == 0 && taprow.map(|j| j < kk).unwrap_or(false);
                if tapping { taps_begin(taprow.unwrap()); }
                m.forward_v(&rows, true)?;
                if gdnhash && k == 1 && !hash_bad {
                    let hh = m.dbg_gdn_hash(1)?;
                    for (gi, (a, b)) in rhash[step].iter().zip(hh.iter()).enumerate() {
                        if a != b {
                            println!("    gdnhash K=1 pass {np}: GDN layer #{gi} differs: state {} g {} delta {} k {}", a[0] != b[0], a[1] != b[1], a[2] != b[2], a[3] != b[3]);
                            hash_bad = true;
                        }
                    }
                }
                if tapping {
                    let b = taps_end();
                    let mut first = true;
                    for (x, y) in rtaps.iter().zip(b.iter()) {
                        if x.2 != y.2 && x.0 != "L00 02 wbA.normed" {
                            if first { println!("  K={k} row {}: FIRST DIVERGENCE vs one-row reference: {}", taprow.unwrap(), x.0); first = false; }
                        }
                    }
                    if first { println!("  K={k} row {}: all {} taps bit-identical to the one-row reference", taprow.unwrap(), b.len()); }
                }
                for j in 0..ncmp {
                    let mut tk = m.topk64_of(j, 8)?; tk.truncate(8);
                    let rf = &rtop[step + j];
                    let e = &mut st[(j > 0) as usize];
                    e.0 += 1;
                    let same = tk.iter().zip(rf.iter()).all(|(a, b)| a.0 == b.0 && a.1.to_bits() == b.1.to_bits());
                    e.1 += same as usize;
                    if !same && first_bad.is_none() { first_bad = Some((np, j)); }
                    if tk[0].0 != rf[0].0 { e.2 += 1; }
                    if let Some(b0) = tk.iter().find(|x| x.0 == rf[0].0).map(|x| x.1) {
                        let mut d = 0.0f32;
                        for q in 1..4 { if let Some(x) = tk.iter().find(|x| x.0 == rf[q].0) { d = d.max(((x.1 - b0) - (rf[q].1 - rf[0].1)).abs()); } }
                        e.3 += d as f64; e.4 = e.4.max(d);
                    }
                }
                // accept pattern: K, 1, K-1, 2, K-2, ...
                let a = { let i = np / 2 + 1; if np % 2 == 0 { (kk + 1).saturating_sub(i % kk.max(1) + 0).clamp(1, kk) } else { (i % kk.max(1)).clamp(1, kk) } };
                if drafter {
                    // what the server does around a round: absorb the committed rows into the drafter, then draft the next block
                    let items: Vec<(i32, i32, i32)> = (0..a).map(|j| (j as i32, (ids.len() + step + j) as i32, 0)).collect();
                    m.dflash_absorb(&items)?;
                }
                m.commit_rows(&[(0, 0, a)])?; m.finish_commit();
                step += a; np += 1;
                if drafter && step < ngen {
                    let bsz = m.dflash_block_size();
                    let _ = m.dflash_draft(&[(0, ids.len() + step, rt[step], 0.0, true, 1.0)], &[], bsz, false)?;
                }
            }
            let ok = st[0].1 == st[0].0 && st[1].1 == st[1].0;
            all_ok &= ok;
            if let (Some((bp, bj)), true) = (first_bad, env_bool("FERRITE_RS_AUTOTAP", false)) {
                // replay both sides up to the first mismatching row with taps on that row
                let acc = |np: usize, kk: usize| -> usize { let i = np / 2 + 1; if np % 2 == 0 { (kk + 1).saturating_sub(i % kk.max(1)).clamp(1, kk) } else { (i % kk.max(1)).clamp(1, kk) } };
                prefill(&mut m)?;
                let (mut step, mut np) = (0usize, 0usize);
                let mut bt_ = vec![];
                loop {
                    let kk = k.min(ngen - step);
                    let rows: Vec<Row> = (0..kk).map(|j| Row { slot: 0, tok: rt[step + j], pos: ids.len() + step + j, logits: true }).collect();
                    if np == bp { taps_begin(bj); }
                    m.forward_v(&rows, true)?;
                    if np == bp { bt_ = taps_end(); break; }
                    let a = acc(np, kk);
                    m.commit_rows(&[(0, 0, a)])?; m.finish_commit();
                    step += a; np += 1;
                }
                let bad_step = step + bj;
                prefill(&mut m)?;
                let mut at_ = vec![];
                for st_ in 0..=bad_step {
                    if st_ == bad_step { taps_begin(0); }
                    m.forward_v(&[Row { slot: 0, tok: rt[st_], pos: ids.len() + st_, logits: true }], true)?;
                    if st_ == bad_step { at_ = taps_end(); }
                    m.commit_rows(&[(0, 0, 1)])?; m.finish_commit();
                }
                let mut shown = 0;
                for (x, y) in at_.iter().zip(bt_.iter()) {
                    if x.2 != y.2 && x.0 != "L00 02 wbA.normed" {
                        let nd = x.2.iter().zip(y.2.iter()).filter(|(a, b)| a != b).count();
                        if shown < 6 { println!("    autotap K={k} pass {bp} row {bj} (token step {bad_step}): differs at {} ({nd} of {} bytes)", x.0, x.2.len()); }
                        shown += 1;
                    }
                }
                if shown == 0 { println!("    autotap K={k} pass {bp} row {bj}: all taps identical (head-only difference)"); }
            }
            println!("  K={k:<3} {np} passes | row 0: identical {}/{} flips {} distortion mean {:.4} max {:.3} | rows>0: identical {}/{} flips {} distortion mean {:.4} max {:.3} | first mismatch (pass,row) {:?}{}",
                st[0].1, st[0].0, st[0].2, st[0].3 / st[0].0.max(1) as f64, st[0].4,
                st[1].1, st[1].0, st[1].2, st[1].3 / st[1].0.max(1) as f64, st[1].4, first_bad, if ok { "  OK" } else { "" });
        }
    }
    if let Some((calls, fb_g, fb_s)) = m.head2_stats() { println!("head screen: {calls} passes, {fb_g} fell back to the full exact head, {fb_s} top-k fallbacks"); }
    println!("ROWSEQ {}", if all_ok { "PASS: every row of every pass shape equals the one-row reference" } else { "FAIL" });
    Ok(())
}

/// test-gdnrace: run-to-run determinism of [pass, commit, pass, commit, pass] from one restored snapshot (FERRITE_GR_ITERS).
/// Reports the first iteration whose GDN state / g / delta / k hashes differ from iteration 0, per GDN layer.
/// FERRITE_GR_SYNC bit 1: stream sync after every commit; bit 2: 1 ms host sleep before every commit.
pub fn test_gdnrace(view: &str, oracle_path: &str) -> R<()> {
    let cases = Json::parse(&std::fs::read_to_string(oracle_path)?)?;
    let mut m = Model::load(view)?;
    let mmax = env_usize("FERRITE_MMAX", 512);
    m.enable_batch(1, env_usize("FERRITE_GR_MAXPOS", 16384), mmax)?;
    let want = std::env::var("FERRITE_GR_CASE").unwrap_or("coding_256".into());
    let nrep = env_usize("FERRITE_GR_REPEAT", 1);
    let iters = env_usize("FERRITE_GR_ITERS", 2000);
    let sy = env_usize("FERRITE_GR_SYNC", 0);
    let np = env_usize("FERRITE_GR_PASSES", 3);
    let c = cases.as_arr().ok_or("array")?.iter().find(|c| c.get("name").and_then(|x| x.as_str()) == Some(want.as_str())).ok_or("case")?;
    let ids1: Vec<u32> = c.get("prompt_token_ids").unwrap().as_arr().unwrap().iter().map(|x| x.as_i64().unwrap() as u32).collect();
    let mut ids: Vec<u32> = vec![];
    for _ in 0..nrep { ids.extend_from_slice(&ids1); }
    let gen: Vec<u32> = c.get("response_token_ids").unwrap().as_arr().unwrap().iter().map(|x| x.as_i64().unwrap() as u32).collect();
    m.reset_slot(0)?;
    for c0 in (0..ids.len()).step_by(mmax) {
        let c1 = (c0 + mmax).min(ids.len());
        let rows: Vec<Row> = (c0..c1).map(|p| Row { slot: 0, tok: ids[p], pos: p, logits: p + 1 == ids.len() }).collect();
        m.forward(&rows)?;
    }
    for i in 0..8 { m.forward_v(&[Row { slot: 0, tok: gen[i], pos: ids.len() + i, logits: true }], true)?; m.commit_rows(&[(0, 0, 1)])?; m.finish_commit(); }
    m.snapshot_slot(0, true)?;
    let mut h0: Vec<[u64; 4]> = vec![];
    let (mut bad, mut first) = (0usize, None);
    let mut by_kind = [0usize; 4];
    for it in 0..iters {
        m.snapshot_slot(0, false)?;
        for j in 0..np {
            m.forward_v(&[Row { slot: 0, tok: gen[8 + j], pos: ids.len() + 8 + j, logits: true }], true)?;
            if sy & 4 != 0 { let _ = m.topk64_of(0, 8)?; }
            if j + 1 < np {
                if sy & 2 != 0 { std::thread::sleep(std::time::Duration::from_millis(1)); }
                m.commit_rows(&[(0, 0, 1)])?; m.finish_commit();
                if sy & 1 != 0 { m.s.sync()?; }
            }
        }
        let h = m.dbg_gdn_hash(1)?;
        if it == 0 { h0 = h; continue; }
        let mut any = false;
        for (gi, (a, b)) in h0.iter().zip(h.iter()).enumerate() {
            if a != b {
                any = true;
                for q in 0..4 { by_kind[q] += (a[q] != b[q]) as usize; }
                let _ = gi;
            }
        }
        if any {
            bad += 1; if first.is_none() { first = Some(it); }
            let fl = h0.iter().zip(h.iter()).position(|(a, b)| a != b).unwrap();
            println!("  iter {it}: first differing GDN layer #{fl} (state {} g {} delta {} k {})", h0[fl][0] != h[fl][0], h0[fl][1] != h[fl][1], h0[fl][2] != h[fl][2], h0[fl][3] != h[fl][3]);
        }
    }
    println!("GDNRACE: {bad} of {} iterations differ from iteration 0 (first {:?}); layer-level diffs by kind [state, g, delta, k] = {:?}", iters - 1, first, by_kind);
    Ok(())
}

/// test-prefilldet: is a prefill reproducible inside one process? Prefills one oracle prompt FERRITE_PD_REPS times from a reset
/// slot (FERRITE_PD_CASE, chunks of FERRITE_MMAX, FERRITE_PD_VERIFY=1: verify passes + commit as the server does) and compares
/// the GDN state hashes and the last-row top-8 with the first run.
pub fn test_prefilldet(view: &str, oracle_path: &str) -> R<()> {
    let cases = Json::parse(&std::fs::read_to_string(oracle_path)?)?;
    let mut m = Model::load(view)?;
    let mmax = env_usize("FERRITE_MMAX", 512);
    m.enable_batch(1, 16384, mmax)?;
    let reps = env_usize("FERRITE_PD_REPS", 6);
    let verify = env_bool("FERRITE_PD_VERIFY", false);
    let want = std::env::var("FERRITE_PD_CASE").unwrap_or("long_qsa".into());
    let ntok = env_usize("FERRITE_PD_TOK", usize::MAX);
    let c = cases.as_arr().ok_or("array")?.iter().find(|c| c.get("name").and_then(|x| x.as_str()) == Some(want.as_str())).ok_or("case")?;
    let mut ids: Vec<u32> = c.get("prompt_token_ids").unwrap().as_arr().unwrap().iter().map(|x| x.as_i64().unwrap() as u32).collect();
    ids.truncate(ntok);
    let step = if verify { mmax.min(m.bat.as_ref().unwrap().vcap) } else { mmax };
    let mut h0: Vec<[u64; 4]> = vec![];
    let mut t0: Vec<(u32, f32)> = vec![];
    let mut hp: Vec<[u64; 4]> = vec![];
    let tap = env_bool("FERRITE_PD_TAP", false);
    let taprow = env_usize("FERRITE_PD_TAPROW", usize::MAX);
    let mut taps0 = vec![];
    let allrows = env_bool("FERRITE_PD_ALLROWS", false);
    for rep in 0..reps {
        m.reset_slot(0)?;
        for c0 in (0..ids.len()).step_by(step) {
            let c1 = (c0 + step).min(ids.len());
            let rows: Vec<Row> = (c0..c1).map(|p| Row { slot: 0, tok: ids[p], pos: p, logits: p + 1 == ids.len() }).collect();
            if tap { taps_begin(if allrows { usize::MAX - 1 } else { taprow.min(c1 - c0 - 1) }); }
            if verify { m.forward_v(&rows, true)?; m.commit_rows(&[(0, 0, c1 - c0)])?; m.finish_commit(); } else { m.forward(&rows)?; }
            if tap {
                let t = taps_end();
                if rep == 0 { taps0 = t; } else {
                    let mut shown = 0;
                    for (x, y) in taps0.iter().zip(t.iter()) {
                        if x.2 != y.2 && x.0 != "L00 02 wbA.normed" {
                            if shown < 6 && allrows {
                                let bad: Vec<usize> = x.2.chunks(8).zip(y.2.chunks(8)).enumerate().filter(|(_, (a, b))| a != b).map(|(i, _)| i).collect();
                                println!("    all-rows tap: differs at {} in {} of {} rows (first rows {:?})", x.0, bad.len(), x.2.len() / 8, &bad[..bad.len().min(8)]);
                            } else if shown < 4 { println!("    tap row {taprow}: differs at {} ({} of {} bytes)", x.0, x.2.iter().zip(y.2.iter()).filter(|(a, b)| a != b).count(), x.2.len()); }
                            shown += 1;
                        }
                    }
                    println!("    tap row {taprow}: {shown} of {} taps differ", t.len());
                }
            }
        }
        let mut tk = m.topk64_of(0, 8)?; tk.truncate(8);
        if verify { m.snapshot_slot(0, true)?; }   // flushes the pending GDN commit so the state is complete
        let h = m.dbg_gdn_hash(1)?;
        if rep == 0 { println!("rep 0 digest {:016x} layer0 {:016x} top {:?}", h.iter().fold(0u64, |a, x| a.rotate_left(7) ^ x[0]), h[0][0], &tk[..2]); h0 = h.clone(); hp = h; t0 = tk; println!("{want}: {} tokens, chunk {step}, verify {verify}", ids.len()); continue; }
        let badp = hp.iter().zip(h.iter()).filter(|(a, b)| a[0] != b[0]).count();
        hp = h.clone();
        print!("  [vs previous rep: {badp} layers differ]");
        if env_bool("FERRITE_PD_DIGEST", false) { println!(" digest {:016x}", h.iter().fold(0u64, |a, x| a.rotate_left(7) ^ x[0])); }
        let bad: Vec<usize> = h0.iter().zip(h.iter()).enumerate().filter(|(_, (a, b))| a[0] != b[0]).map(|(i, _)| i).collect();
        let same_top = tk.iter().zip(t0.iter()).all(|(a, b)| a.0 == b.0 && a.1.to_bits() == b.1.to_bits());
        println!("  rep {rep}: GDN layers with a different final state: {} (first {:?}); last-row top-8 identical: {same_top}", bad.len(), bad.first());
    }
    Ok(())
}

/// test-tree: end-to-end greedy DDTree + TreeWY verification, exact parity check & speed benchmark on coding_256, prose_256, long_qsa.
pub fn test_tree(view: &str, oracle_path: &str) -> R<()> {
    std::env::set_var("FERRITE_SPEC", "dflash2");
    let cases = Json::parse(&std::fs::read_to_string(oracle_path)?)?;
    let mut m = Model::load(view)?;
    let mmax = env_usize("FERRITE_MMAX", 512);
    m.enable_batch(2, 16384, mmax)?;
    let bsz = m.dflash_block_size();
    let tree_b = env_usize("FERRITE_TREE_B", 12).clamp(2, crate::dflash::TREE_MAX);
    for c in cases.as_arr().ok_or("array")? {
        let name = c.get("name").and_then(|x| x.as_str()).unwrap_or("?");
        if name != "coding_256" && name != "prose_256" && name != "long_qsa" { continue; }
        let ids: Vec<u32> = c.get("prompt_token_ids").unwrap().as_arr().unwrap().iter().map(|x| x.as_i64().unwrap() as u32).collect();
        let max_gen = if name == "long_qsa" { 64usize } else { 256usize };
        // 1) Non-speculative reference greedy run (first 64 tokens for exact parity check)
        m.reset_slot(0)?;
        for c0 in (0..ids.len()).step_by(mmax) {
            let c1 = (c0 + mmax).min(ids.len());
            let rows: Vec<Row> = (c0..c1).map(|p| Row { slot: 0, tok: ids[p], pos: p, logits: p + 1 == ids.len() }).collect();
            m.forward(&rows)?;
        }
        let mut ref_toks = vec![argmax(&m.logits_of(0)?) as u32];
        let mut ref_margins = vec![0.0f32];
        for step in 0..63 {
            let prev = *ref_toks.last().unwrap();
            if prev == 248046 || prev == 248044 { break; }
            let r = m.forward(&[Row { slot: 0, tok: prev, pos: ids.len() + step, logits: true }])?;
            let tk = m.topk64_of(0, 4)?;
            ref_margins.push(tk[0].1 - tk[1].1);
            ref_toks.push(r[0].1);
        }
        // 2) DDTree + TreeWY speculative greedy run
        m.reset_slot(0)?;
        let mut last_tok = 0u32;
        for c0 in (0..ids.len()).step_by(mmax) {
            let c1 = (c0 + mmax).min(ids.len());
            let rows: Vec<Row> = (c0..c1).map(|p| Row { slot: 0, tok: ids[p], pos: p, logits: p + 1 == ids.len() }).collect();
            let res = m.forward(&rows)?;
            let min_pos = ids.len().saturating_sub(2048);
            let items: Vec<(i32, i32, i32)> = (0..rows.len())
                .filter(|&i| c0 + i >= min_pos)
                .map(|i| (i as i32, (c0 + i) as i32, 0)).collect();
            if !items.is_empty() { m.dflash_absorb(&items)?; }
            if let Some(&(_, t)) = res.first() { last_tok = t; }
        }
        let mut gen = vec![last_tok];
        let mut pos = ids.len();
        let (mut rounds, mut tot_emit, mut tot_branch_hits) = (0u64, 0u64, 0u64);
        let (mut t_draft, mut t_ver, mut t_com, mut t_abs) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
        let t_all = Instant::now();
        while gen.len() < max_gen && last_tok != 248046 && last_tok != 248044 {
            let td = Instant::now();
            let trees = m.dflash_draft_tree(&[(0, pos, last_tok, 0.0, true, 1.0)], bsz, tree_b, true)?;
            t_draft += td.elapsed().as_secs_f64();
            let tr = &trees[0];
            let tv = Instant::now();
            let am = m.forward_tree(0, pos, tr)?;
            t_ver += tv.elapsed().as_secs_f64();
            // Greedy tree walk: start at root u = 0; while some child v of u matches am[u], advance u = v!
            let mut path = vec![0usize];
            let mut emit = vec![];
            let mut u = 0usize;
            loop {
                let target_tok = am[u];
                emit.push(target_tok);
                if gen.len() + emit.len() >= max_gen || target_tok == 248046 || target_tok == 248044 { break; }
                // Find child v of u with toks[v] == target_tok
                if let Some(v) = ((u + 1)..tr.n).find(|&c| tr.par[c] == u as i32 && tr.toks[c] == target_tok) {
                    // Check if v was a non-first child (branch rescue!)
                    if ((u + 1)..v).any(|c| tr.par[c] == u as i32) { tot_branch_hits += 1; }
                    path.push(v);
                    u = v;
                } else {
                    break;
                }
            }
            let n_emit = emit.len();
            tot_emit += n_emit as u64;
            rounds += 1;
            let tc0 = Instant::now();
            m.commit_tree(0, pos, &path, &tr.toks)?;
            t_com += tc0.elapsed().as_secs_f64();
            let ta0 = Instant::now();
            let items: Vec<(i32, i32, i32)> = path.iter().enumerate().map(|(j, &node)| (node as i32, (pos + j) as i32, 0)).collect();
            m.dflash_absorb(&items)?;
            t_abs += ta0.elapsed().as_secs_f64();
            for &t in &emit {
                gen.push(t);
                last_tok = t;
                pos += 1;
                if t == 248046 || t == 248044 || gen.len() >= max_gen { break; }
            }
        }
        let wall = t_all.elapsed().as_secs_f64();
        let n_check = ref_toks.len().min(gen.len());
        let match_n = (0..n_check).filter(|&i| ref_toks[i] == gen[i]).count();
        println!(
            "DDTree(B={bsz},T={tree_b}) {name:<10}: {} tok in {:.2} s = {:.1} tok/s | rounds={rounds} tok/rnd={:.2} branch_rescues={tot_branch_hits} | ver={:.1}ms drf={:.1}ms com={:.1}ms abs={:.1}ms | greedy_parity={match_n}/{n_check}",
            gen.len(), wall, gen.len() as f64 / wall, tot_emit as f64 / rounds.max(1) as f64,
            t_ver * 1e3 / rounds.max(1) as f64, t_draft * 1e3 / rounds.max(1) as f64,
            t_com * 1e3 / rounds.max(1) as f64, t_abs * 1e3 / rounds.max(1) as f64,
        );
        if match_n < n_check {
            let first = (0..n_check).find(|&i| ref_toks[i] != gen[i]).unwrap();
            println!("  FIRST DIFF at {first}: ref={} got={} (ref_margin={:.4})", ref_toks[first], gen[first], ref_margins.get(first).copied().unwrap_or(-1.0));
        }
    }
    Ok(())
}

/// dump-moe-cal <tokens.u32> <out_dir>: runs calibration sequences (seq_len=2048) and dumps per-layer MoE inputs/ids/eact.
pub fn dump_moe_cal(view: &str, tok_path: &str, out_dir: &str) -> R<()> {
    let raw = std::fs::read(tok_path)?;
    if raw.len() % 4 != 0 { return Err("tokens.u32 length not multiple of 4".into()); }
    let toks: Vec<u32> = raw.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    std::fs::create_dir_all(out_dir)?;
    // Clean any old files in out_dir
    for li in 0..NL {
        let _ = std::fs::remove_file(format!("{out_dir}/L{li:02}_mixed.bin"));
        let _ = std::fs::remove_file(format!("{out_dir}/L{li:02}_ids.bin"));
        let _ = std::fs::remove_file(format!("{out_dir}/L{li:02}_eact.bin"));
    }
    std::env::set_var("FERRITE_CAL_DUMP", out_dir);
    let seq_len = env_usize("FERRITE_CAL_SEQ", 2048);
    let mut m = Model::load(view)?;
    m.enable_batch(1, ((seq_len + 64 + 4095) / 4096) * 4096, seq_len)?;
    let t0 = Instant::now();
    let mut nseq = 0usize;
    for chunk in toks.chunks(seq_len) {
        if chunk.len() < 128 { break; }
        m.reset_slot(0)?;
        let rows: Vec<Row> = chunk.iter().enumerate().map(|(p, &t)| Row { slot: 0, tok: t, pos: p, logits: p + 1 == chunk.len() }).collect();
        m.forward(&rows)?;
        nseq += 1;
        eprintln!("dump-moe-cal: finished seq {nseq} ({} tok) in {:.1}s", nseq * chunk.len(), t0.elapsed().as_secs_f64());
    }
    std::env::remove_var("FERRITE_CAL_DUMP");
    println!("dump-moe-cal DONE: {nseq} seqs -> {out_dir} in {:.1}s", t0.elapsed().as_secs_f64());
    Ok(())
}

/// score-check: exactness of the prompt-scoring path (/v1/completions logprobs). Scores a text (file argument, or a built-in
/// paragraph) with `score_rows`, then checks it against (1) a CPU f64 log-softmax of the same BF16-head f32 logits, (2) the
/// engine's MXFP8 decode head (`forward` with logit rows + `logits_of`), (3) a repeat of the same request.
pub fn score_check(view: &str, path: Option<&str>) -> R<()> {
    let text = match path { Some(p) => std::fs::read_to_string(p)?, None => "The quick brown fox jumps over the lazy dog. In 1905, Albert Einstein published four papers that changed physics: on the photoelectric effect, Brownian motion, special relativity, and the equivalence of mass and energy. The capital of France is Paris, and the capital of Japan is Tokyo. def add(a, b):\n    return a + b\n".to_string() };
    let tok = crate::tok::Tokenizer::load_from_dir(view)?;
    let mut ids = tok.encode(&text);
    let mut m = Model::load(view)?;
    m.enable_batch(env_usize("FERRITE_SC_SLOTS", 2), env_usize("FERRITE_SC_MAXPOS", 16384), env_usize("FERRITE_MMAX", 4096))?;
    let vcap = m.bat.as_ref().unwrap().vcap;
    ids.truncate(vcap);
    let n = ids.len();
    let tg: Vec<i32> = (0..n).map(|q| if q + 1 < n { ids[q + 1] as i32 } else { -1 }).collect();
    let run = |m: &mut Model| -> R<Vec<RowScore>> {
        m.reset_slot(0)?;
        let rows: Vec<Row> = (0..n).map(|p| Row { slot: 0, tok: ids[p], pos: p, logits: false }).collect();
        m.forward_v(&rows, false)?;
        m.score_rows(0, &tg)
    };
    let t0 = Instant::now();
    let a = run(&mut m)?;
    let ts = t0.elapsed().as_secs_f64();
    // (1) same logits, CPU f64 log-softmax
    let (mut d1, mut am_bad) = (0.0f64, 0usize);
    for i in 0..n - 1 {
        let lg = m.score_logits(i)?;
        let r = log_softmax_of(&lg, tg[i] as usize);
        d1 = d1.max((r - a[i].lp as f64).abs());
        if argmax(&lg) as u32 != a[i].top { am_bad += 1; }
    }
    // (3) repeat
    let b = run(&mut m)?;
    let same = a.iter().zip(&b).all(|(x, y)| x.lp.to_bits() == y.lp.to_bits() || (x.lp.is_nan() && y.lp.is_nan()));
    // (2) MXFP8 decode head
    m.reset_slot(0)?;
    let rows: Vec<Row> = (0..n).map(|p| Row { slot: 0, tok: ids[p], pos: p, logits: true }).collect();
    m.forward(&rows)?;
    let (mut d2s, mut d2m) = (0.0f64, 0.0f64);
    let mut top_eq = 0usize;
    for i in 0..n - 1 {
        let lg = m.logits_of(i)?;
        let r = log_softmax_of(&lg, tg[i] as usize);
        let d = (r - a[i].lp as f64).abs();
        d2s += d; d2m = d2m.max(d);
        if argmax(&lg) as u32 == a[i].top { top_eq += 1; }
    }
    let nll: f64 = a[..n - 1].iter().map(|x| -(x.lp as f64)).sum::<f64>() / (n - 1) as f64;
    let finite = a[..n - 1].iter().all(|x| x.lp.is_finite() && x.lp <= 1e-4);
    println!("score-check: {n} tokens, scored in {:.3} s; first lps {:?}", ts, a.iter().take(6).map(|x| x.lp).collect::<Vec<_>>());
    println!("  mean NLL {nll:.4}, all finite and <= 0: {finite}");
    println!("  (1) GPU kernel vs CPU f64 log-softmax of the same BF16-head logits: max |d| = {d1:.2e}, argmax mismatches {am_bad}");
    println!("  (2) BF16 head vs MXFP8 decode head (bf16 logits): mean |d| = {:.4}, max |d| = {d2m:.4}, top-1 agree {top_eq}/{}", d2s / (n - 1) as f64, n - 1);
    println!("  (3) repeat bit-identical: {same}");
    if d1 > 1e-3 || am_bad > 0 || !same || !finite { return Err("score-check FAILED".into()); }
    println!("SCORE CHECK: PASS");
    Ok(())
}
