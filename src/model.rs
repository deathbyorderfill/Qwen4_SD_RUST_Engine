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
    layers: Vec<Layer>,
    ple: Ple,
    embed: u64,
    fin: Hc,
    lm_head: Lin,
    lm_head_fp4: Option<Lin>,
    head_margin: f32,
    inv_freq: DBuf,
    pub bat: Option<Batch>,
    mtp: Option<Mtp>,
    dflash: Option<crate::dflash::DFlash2>,
}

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
    embed: Func, to_bf16: Func, hc_norm: Func, hc_inject: Func, hc_act: Func, hc_mix: Func, hc_mixp: Func, hc_wb: Func, hc_wb_norm: Func, hc_wb_norm_s4: Func,
    gdn_conv: Func, gdn_conv_par: Func, gdn_head: Func, conv_commit: Func, gdn_commit: Func,
    gpre: Func, gscan: Func, gscan_w32: Func, gpost: Func, gcommit2: Func, ccommit2: Func, gcommit_all: Func, ccommit_all: Func,
    gwy_prep: Func, gwy_recur: Func,
    attn_prep: Func, attn: Func, attn_tc: Func, attn_tc_direct: Func, attn_comb: Func,
    qprep: Func, qpool: Func, qsel: Func, qscore_tc: Func, qscore_graph: Func, qtopk: Func,
    topk: Func, topk_h16: Func, swiglu: Func, swiglu_h16: Func, ple: Func, ple_commit: Func, pleg: Func,
    gather: Func, argmax: Func, skred: Func, tk64_p1: Func, tk64_p2: Func,
    rms: Func, addst: Func, gsd: Func, btab: Func, amaxp: Func,
}
struct LayerSlots {
    conv: Option<DBuf>, st: Option<DBuf>,
    kc: Option<DBuf>, vc: Option<DBuf>, ikc: Option<DBuf>, pooled: Option<DBuf>,
    snap_conv: Option<DBuf>, snap_st: Option<DBuf>,
}
pub struct Bb {
    h: DBuf, normed: DBuf, dn: DBuf, act256: DBuf, inj_a: DBuf, inj_m: DBuf, up: DBuf, mixed: DBuf, mixed_h16: DBuf,
    p_qkv: DBuf, z: DBuf, ba: DBuf, gact: DBuf, gout: DBuf, branch: DBuf, sd_out: DBuf,
    qg: DBuf, kf: DBuf, vf: DBuf, qout: DBuf, gated: DBuf,
    rlog: DBuf, slog: DBuf, gu_out: DBuf, eact: DBuf, dn_out: DBuf, wts: DBuf, ids: DBuf, gu_tab: DBuf, dn_tab: DBuf,
    sgo: DBuf, suo: DBuf, sact: DBuf, emb: DBuf, keys: DBuf, vals: DBuf,
    lmx: DBuf, pub logits: DBuf, amax: DBuf, margin: DBuf, meta: DBuf,
    iqk: DBuf, iq: DBuf, qkeys: DBuf, sel: DBuf, ncomp: DBuf,
    gbuf: DBuf, dbuf: DBuf, kbuf: DBuf, curb: DBuf, gbuf_p: DBuf, kbuf_p: DBuf, nrb: DBuf, cseg: DBuf, skp: DBuf,
    mhs: DBuf, men: DBuf, meo: DBuf, mhn: DBuf, mhsp: DBuf, gidx: DBuf, pmax: DBuf, pids: DBuf,
    apart: DBuf, aml: DBuf, gq: DBuf, gbeta: DBuf, gy: DBuf,
    gdn_ents: DBuf, n_gdn: usize,
    tk_tmp_i: DBuf, tk_tmp_v: DBuf, tk_out_i: DBuf, tk_out_v: DBuf,
    wy_w: DBuf, wy_u: DBuf, wy_a: DBuf, wy_kdec: DBuf, wy_qs: DBuf, wy_gs: DBuf, wy_meta: DBuf, wy_max_ch: usize,
}
pub struct Batch {
    _m: Module,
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
    h_amax: Pinned,
    h_margin: Pinned,
    last_nl: std::cell::Cell<usize>,
    logits_fp4: std::cell::Cell<bool>,
    head_calls: std::cell::Cell<u64>,
    head_fallbacks: std::cell::Cell<u64>,
    h_tk_i: Pinned,
    h_tk_v: Pinned,
    h_wy_meta: Pinned,
    pub long_rows: u64,
    pub qsa: bool,
    attn_tc: bool,
    gdn_scan_min: usize,
    gdn_wy_min: usize,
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
    mgraphs: Option<std::cell::RefCell<std::collections::HashMap<(usize, usize, usize, bool), cuda::Graph>>>,
    mls: Option<LayerSlots>,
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
            if gu_wk == D / 4 && gu_sk == D / 16 { layer_lm20[li] = true; is_any_lm20 = true; }
        }
        let is_lm20 = is_any_lm20;
        let n_gu_fp2 = layer_gu_fmt.iter().filter(|&&f| f == crate::tc::FP2D8).count();
        let n_dn_fp2 = layer_dn_fmt.iter().filter(|&&f| f == crate::tc::FP2D8).count();
        let use_h16 = (n_gu_fp2 > 0 || n_dn_fp2 > 0) && allow_h16;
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
        };
        let mut layers = Vec::with_capacity(nl);
        let mut lm20_bufs: Vec<DBuf> = Vec::new();
        let lm20_mod = if is_lm20 { Some(Module::load(cuda::cubin("basic"))?) } else { None };
        let lm20_fn = if let Some(ref m) = lm20_mod { Some(m.func("lm20_to_nvfp4")?) } else { None };
        let t_lm20 = Instant::now();
        for li in 0..nl {
            let pre = format!("model.language_model.layers.{li}");
            let allow_fp4 = !fp4_edge_mx8 || (li >= 4 && li + 4 < nl);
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
        let lm_head = mk_lin("lm_head", head_mx8, false)?;
        let lm_head_fp4 = if head_fp4 { Some(mk_lin("lm_head", false, true)?) } else { None };
        s.sync()?;
        let embed = p("model.language_model.embed_tokens.weight");
        let freed_temp = w.drop_temp();
        let inv_freq = DBuf::from_slice(&(0..32).map(|i| (1e7f64).powf(-(i as f64) / 32.0) as f32).collect::<Vec<f32>>())?;
        if dense_mx8 || dense_fp4 || head_mx8 || head_fp4 || shared_fp4 || hc_mx8 || fp4_out || fp4_z || fp4_qkv || fp4_attn {
            eprintln!("ferrite: load-time quant dense_mx8={dense_mx8} fp4(out={fp4_out},z={fp4_z},qkv={fp4_qkv},attn={fp4_attn},sh={shared_fp4},edge_mx8={fp4_edge_mx8}) head(mx8={head_mx8},fp4={head_fp4},margin={head_margin}) hc_mx8={hc_mx8} hc_perm={hc_perm} (freed {:.2} GiB dead BF16)", freed_temp as f64 / 1073741824.0);
        }
        if is_lm20 {
            s.sync()?;
            eprintln!("ferrite: expanded NVFP2 lm20 experts -> bit-exact E2M1 ({nl} layers) in {:.2} s", t_lm20.elapsed().as_secs_f64());
        }
        eprintln!("ferrite: Model::load complete in {:.2} s (ple_gpu={ple_gpu}, mtp={want_mtp}, fp2d8_gu={n_gu_fp2}/{nl}, fp2d8_dn={n_dn_fp2}/{nl}, h16={use_h16}, lm20={is_lm20})", t_load.elapsed().as_secs_f64());
        Ok(Model { _d: d, view: v, _w: w, _lm20_bufs: lm20_bufs, use_h16, s, layers, ple, embed, fin, lm_head, lm_head_fp4, head_margin, inv_freq, bat: None, mtp, dflash: None })
    }

    pub fn enable_batch(&mut self, nslot: usize, maxpos: usize, mmax: usize) -> R<()> {
        let m = Module::load(cuda::cubin("fwdb"))?;
        let f = |n: &str| -> R<Func> {
            let f = m.func(n)?;
            if n.contains("gemm") || n == "gdn_head_b" || n == "ple_apply_b" {
                f.set_max_dyn_smem(if n.contains("gemm") { 96 * 1024 } else { 66 * 1024 })?;
            } else if n == "gdn_wy_prep_b" || n == "gdn_wy_recur_b" {
                f.set_max_dyn_smem(48 * 1024)?;
            }
            Ok(f)
        };
        let k = Kb {
            bf: vec![f("bf16_gemm_m1")?, f("bf16_gemm_m2")?, f("bf16_gemm_m4")?, f("bf16_gemm_m8")?, f("bf16_gemm_m16")?],
            fp4: vec![f("fp4_gemm_m1")?, f("fp4_gemm_m2")?, f("fp4_gemm_m4")?, f("fp4_gemm_m8")?, f("fp4_gemm_m16")?],
            embed: f("embed_b")?, to_bf16: f("to_bf16_b")?, hc_norm: f("hc_norm_b")?, hc_inject: f("hc_inject_b")?, hc_act: f("hc_act_b")?,
            hc_mix: f("hc_mix_b")?, hc_mixp: f("hc_mix_p")?, hc_wb: f("hc_writeback_b")?, hc_wb_norm: f("hc_wb_norm_b")?, hc_wb_norm_s4: f("hc_wb_norm_s4_b")?,
            gdn_conv: f("gdn_conv_b")?, gdn_conv_par: f("gdn_conv_par_b")?, gdn_head: f("gdn_head_b")?, conv_commit: f("gdn_conv_commit_b")?, gdn_commit: f("gdn_commit_b")?,
            gpre: f("gdn_pre_b")?, gscan: f("gdn_scan_b")?, gscan_w32: f("gdn_scan_w32_b")?, gpost: f("gdn_post_b")?, gcommit2: f("gdn_commit2_b")?, ccommit2: f("gdn_conv_commit2_b")?,
            gcommit_all: f("gdn_commit_all_b")?, ccommit_all: f("gdn_conv_commit_all_b")?,
            gwy_prep: f("gdn_wy_prep_b")?, gwy_recur: f("gdn_wy_recur_b")?,
            attn_prep: f("attn_prep_b")?, attn: f("attn_b")?, attn_tc: f("attn_tc_b")?, attn_tc_direct: f("attn_tc_direct_b")?, attn_comb: f("attn_tc_combine_b")?,
            qprep: f("qsa_prep_b")?, qpool: f("qsa_pool_b")?, qsel: f("qsa_select_b")?, qscore_tc: f("qsa_score_tc_b")?, qscore_graph: f("qsa_score_graph_b")?, qtopk: f("qsa_topk512_b")?,
            topk: f("moe_topk_b")?, topk_h16: f("moe_topk_h16_b")?, swiglu: f("moe_swiglu_b")?, swiglu_h16: f("moe_swiglu_h16_b")?, ple: f("ple_apply_b")?, ple_commit: f("ple_commit_b")?, pleg: f("ple_gather_b")?,
            gather: f("gather_rows")?, argmax: f("argmax_b")?, skred: f("splitk_reduce")?,
            tk64_p1: f("target_topk64_p1")?, tk64_p2: f("target_topk64_p2")?,
            rms: f("rmsnorm_rows")?, addst: f("mtp_add_streams")?, gsd: f("gather_sd")?, btab: f("bf16_tab_gemv")?, amaxp: f("argmax_p")?,
        };
        if maxpos % 4 != 0 { return Err("maxpos must be a multiple of 4".into()); }
        let z = |n: usize| -> R<DBuf> { let b = DBuf::new(n)?; b.zero()?; Ok(b) };
        let mut ls = Vec::with_capacity(self.layers.len());
        for l in &self.layers {
            ls.push(match &l.mix {
                Mix::Gdn { .. } => LayerSlots {
                    conv: Some(z(nslot * 3 * SD * 2)?),
                    st: Some(z(nslot * GDN_NV * 128 * 128 * 4)?),
                    kc: None, vc: None, ikc: None, pooled: None,
                    snap_conv: Some(z(nslot * 3 * SD * 2)?),
                    snap_st: Some(z(nslot * GDN_NV * 128 * 128 * 4)?),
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
        let vcap = env_usize("FERRITE_VCAP", 64).max(64).min(mm);
        let qsa_b = env_usize("FERRITE_QSA_B", 128).max(64).min(mm);
        let attn_tc = env_bool("FERRITE_ATTN_TC", true);
        let skp_bytes = if env_bool("FERRITE_TC_PLANFREE", false) { (48 << 10) * 4 * mm.max(64) } else if mm >= 1024 { 32 << 20 } else { 16 << 20 };
        #[repr(C)] #[derive(Clone, Copy)]
        struct GdnEnt { st: u64, conv: u64, li: i32, pad: i32 }
        let mut gents = Vec::new();
        for (li, lsl) in ls.iter().enumerate() {
            if let (Some(c), Some(st)) = (&lsl.conv, &lsl.st) {
                gents.push(GdnEnt { st: st.ptr, conv: c.ptr, li: li as i32, pad: 0 });
            }
        }
        let n_gdn = gents.len();
        let gdn_ents = if gents.is_empty() { z(32)? } else { DBuf::from_slice(&gents)? };
        let wy_max_ch = (mm + 63) / 64 + nslot;
        let has_mtp = self.mtp.is_some();
        let b = Bb {
            h: z(mm * SD * 2)?, normed: z(mm * SD * 2)?, dn: z(mm * HC_DN * 4)?, act256: z(mm * HC_R * 2)?,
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
            gbuf: z(NL * vcap * GDN_NV * 4)?, dbuf: z(NL * vcap * GDN_VDIM * 4)?, kbuf: z(NL * vcap * 2048 * 4)?,
            curb: z(NL * vcap * SD * 2)?, gbuf_p: z(mm * GDN_NV * 4)?, kbuf_p: z(mm * 2048 * 4)?,
            nrb: z(mm * SD * 2)?, cseg: z(vcap * 12 + 64)?, skp: z(skp_bytes)?,
            mhs: z(if has_mtp { mm * SD * 2 } else { 16 })?, men: z(if has_mtp { mm * D * 2 } else { 16 })?,
            meo: z(if has_mtp { mm * D * 4 } else { 16 })?, mhn: z(if has_mtp { mm * SD * 2 } else { 16 })?,
            mhsp: z(if has_mtp { mm * SD * 4 } else { 16 })?, gidx: z(if has_mtp { mm * 4 } else { 16 })?,
            pmax: z(if has_mtp { mm * 4 } else { 16 })?, pids: z(mm * 16 * 4)?,
            apart: if attn_tc { z(32.min(mm) * 2 * 16 * 16 * 256 * 4)? } else { z(16)? },
            aml: if attn_tc { z(32.min(mm) * 2 * 16 * 16 * 2 * 4)? } else { z(16)? },
            gq: z(mm * 2048 * 4)?, gbeta: z(mm * GDN_NV * 4)?, gy: z(mm * GDN_VDIM * 2)?,
            gdn_ents, n_gdn,
            tk_tmp_i: z(vcap * 64 * 64 * 4)?, tk_tmp_v: z(vcap * 64 * 64 * 4)?,
            tk_out_i: z(vcap * 64 * 4)?, tk_out_v: z(vcap * 64 * 4)?,
            wy_w: z(wy_max_ch * GDN_NV * 64 * 128 * 2)?,
            wy_u: z(wy_max_ch * GDN_NV * 64 * 128 * 2)?,
            wy_a: z(wy_max_ch * GDN_NV * 64 * 64 * 2)?,
            wy_kdec: z(wy_max_ch * GDN_NV * 64 * 128 * 2)?,
            wy_qs: z(wy_max_ch * GDN_NV * 64 * 128 * 2)?,
            wy_gs: z(wy_max_ch * GDN_NV * 4)?,
            wy_meta: z((wy_max_ch * 7 + nslot * 3 + 32) * 4)?,
            wy_max_ch,
        };
        if env_bool("FERRITE_L2_PIN", false) {
            let max_l2 = self._d.attr(cuda::attr::MAX_PERSISTING_L2).max(0) as usize;
            let pin_sz = b.h.bytes.min(max_l2).min(16 << 20);
            if pin_sz > 0 {
                let _ = cuda::set_persisting_l2_size(pin_sz);
                let _ = self.s.set_l2_window(b.h.ptr, pin_sz, 1.0);
            }
        }
        let qsa = env_bool("FERRITE_QSA", true);
        let tails = z(nslot * 9 * SD * 2)?;
        let snap_tails = z(nslot * 9 * SD * 2)?;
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
            Some(t)
        } else { None };
        self.bat = Some(Batch {
            _m: m, k, mmax, vcap, qsa_b, nslot, maxpos, ls, tails, hist: vec![[EOS, EOS]; nslot], b,
            h_meta: Pinned::new(mm * 7 * 4 + 64)?,
            h_pids: Pinned::new(mm * 16 * 4 + 64)?,
            h_cseg: Pinned::new(vcap * 12 + 64)?,
            h_amax: Pinned::new(vcap * 4 + 64)?,
            h_margin: Pinned::new(vcap * 4 + 64)?,
            last_nl: std::cell::Cell::new(0),
            logits_fp4: std::cell::Cell::new(false),
            head_calls: std::cell::Cell::new(0),
            head_fallbacks: std::cell::Cell::new(0),
            h_tk_i: Pinned::new(vcap * 64 * 4 + 64)?,
            h_tk_v: Pinned::new(vcap * 64 * 4 + 64)?,
            h_wy_meta: Pinned::new((wy_max_ch * 7 + nslot * 3 + 32) * 4)?,
            long_rows: 0, qsa, attn_tc,
            hc_perm: env_bool("FERRITE_HC_UPPERM", true),
            gdn_scan_min: if env_bool("FERRITE_GDN_SCAN", true) { env_usize("FERRITE_GDN_SCAN_MIN", 1) } else { usize::MAX },
            gdn_wy_min: if env_bool("FERRITE_GDN_WY", true) { env_usize("FERRITE_GDN_WY_MIN", 128) } else { usize::MAX },
            prof: std::env::var("FERRITE_PROF").ok().map(|_| std::cell::RefCell::new((Instant::now(), vec![], 0))),
            last_seg: vec![], last_toks: vec![], pre_hist: vec![], last_verify: false,
            snap_tails, snap_hist: vec![[EOS, EOS]; nslot], mls, tc,
            ent: z((MOE_NE + mm * MOE_TOPK / 32 + 1) * 12)?, nexp: z(16)?, prs: z(mm * MOE_TOPK * 4)?,
            graphs: if use_graph { Some(Default::default()) } else { None },
            mgraphs: if use_graph { Some(Default::default()) } else { None },
            graph_max: env_usize("FERRITE_GRAPH_MAX", 64),
        });
        let spec_env = std::env::var("FERRITE_SPEC").unwrap_or_else(|_| {
            if std::path::Path::new(&crate::dflash::default_dflash_dir()).exists() { "dflash2".into() } else { String::new() }
        });
        if spec_env == "dflash2" {
            let dir = std::env::var("FERRITE_DFLASH_DIR").unwrap_or_else(|_| crate::dflash::default_dflash_dir());
            let bsz = env_usize("FERRITE_DF_BLOCK", 8).clamp(2, 12);
            let lm_bf16 = self._w.ptr("lm_head.weight");
            self.dflash = Some(crate::dflash::DFlash2::load(&dir, nslot, maxpos, mmax, bsz, lm_bf16, &self.s)?);
        }
        Ok(())
    }

    pub fn reset_slot(&mut self, slot: usize) -> R<()> {
        self.s.sync()?;
        let bt = self.bat.as_mut().ok_or("batch not enabled")?;
        for l in &bt.ls {
            if let Some(c) = &l.conv { c.zero_range(slot * 3 * SD * 2, 3 * SD * 2)?; }
            if let Some(s) = &l.st { s.zero_range(slot * GDN_NV * 128 * 128 * 4, GDN_NV * 128 * 128 * 4)?; }
        }
        bt.tails.zero_range(slot * 9 * SD * 2, 9 * SD * 2)?;
        bt.hist[slot] = [EOS, EOS];
        self._d.sync()?;
        Ok(())
    }

    pub fn snapshot_slot(&mut self, slot: usize, save: bool) -> R<()> {
        let bt = self.bat.as_mut().ok_or("batch not enabled")?;
        let cp = |live: &DBuf, snap: &DBuf, off: usize, n: usize| -> R<()> {
            let (src, dst) = if save { (live.ptr, snap.ptr) } else { (snap.ptr, live.ptr) };
            Ok(cuda::copy_d2d(dst + off as u64, src + off as u64, n, &self.s)?)
        };
        for l in &bt.ls {
            if let (Some(c), Some(sc)) = (&l.conv, &l.snap_conv) { cp(c, sc, slot * 3 * SD * 2, 3 * SD * 2)?; }
            if let (Some(st), Some(ss)) = (&l.st, &l.snap_st) { cp(st, ss, slot * GDN_NV * 128 * 128 * 4, GDN_NV * 128 * 128 * 4)?; }
        }
        cp(&bt.tails, &bt.snap_tails, slot * 9 * SD * 2, 9 * SD * 2)?;
        if save { bt.snap_hist[slot] = bt.hist[slot]; } else { bt.hist[slot] = bt.snap_hist[slot]; }
        self.s.sync()?;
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

    fn mark(&self, name: &'static str) -> R<()> {
        let Some(p) = &self.bat.as_ref().unwrap().prof else { return Ok(()) };
        self.s.sync()?;
        let mut p = p.borrow_mut();
        let dt = p.0.elapsed().as_secs_f64();
        if let Some(e) = p.1.iter_mut().find(|e| e.0 == name) { e.1 += dt; e.2 += 1; } else { p.1.push((name, dt, 1)); }
        p.0 = Instant::now();
        Ok(())
    }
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

    fn hc_read_b(&self, hc: &Hc, inj: u64, m: usize, skip_norm: bool, skip_inject: bool) -> R<()> {
        let bt = self.bat.as_ref().unwrap(); let b = &bt.b; let mm = m as u32;
        let (h, nw, nr) = (b.h.ptr, hc.norm, b.normed.ptr);
        if !skip_norm {
            launch2(&bt.k.hc_norm, (4, mm), 1024, 0, &self.s, &mut args![h, nw, nr])?;
            self.mark("hcr_norm")?;
        }
        let mx = match (&bt.tc, &hc.mx) { (Some(tc), Some(x)) => Some((tc, x)), _ => None };
        let need_inj = hc.inject != 0 && !skip_inject;
        if let Some((tc, x)) = mx {
            if need_inj && m >= 64 {
                tc.dense(crate::tc::MX8, x.0.ptr, x.1.ptr, 1.0, nr, SD, b.dn.ptr, HC_DN, HC_R, SD, m, 4 * bt.mmax, b.skp.ptr, &self.s)?;
                let (iw, dn_p) = (hc.inject, b.dn.ptr);
                launch(&bt.k.hc_inject, mm, 256, 0, &self.s, &mut args![iw, nr, dn_p])?;
            } else if need_inj {
                tc.multi_mix(&[
                    (crate::tc::MX8, x.0.ptr, x.1.ptr, 1.0, HC_R, b.dn.ptr, HC_DN),
                    (crate::tc::BF16, hc.inject, 0, 1.0, 4, b.dn.ptr + (HC_R * 4) as u64, HC_DN),
                ], nr, SD, SD, m, 4 * bt.mmax, b.skp.ptr, &self.s)?;
            } else {
                tc.dense(crate::tc::MX8, x.0.ptr, x.1.ptr, 1.0, nr, SD, b.dn.ptr, HC_DN, HC_R, SD, m, 4 * bt.mmax, b.skp.ptr, &self.s)?;
            }
        } else if need_inj {
            self.gmulti(crate::tc::BF16, &[(hc.down, 0, 1.0, HC_R, b.dn.ptr, HC_DN), (hc.inject, 0, 1.0, 4, b.dn.ptr + (HC_R * 4) as u64, HC_DN)], nr, SD, SD, m)?;
        } else {
            self.gbf(hc.down, nr, SD, b.dn.ptr, HC_DN, HC_R, SD, m)?;
        }
        self.mark("hcr_down")?;
        let (dn, a256) = (b.dn.ptr, b.act256.ptr);
        let injp: u64 = if need_inj { inj } else { 0 };
        launch(&bt.k.hc_act, mm, HC_R as u32, 0, &self.s, &mut args![dn, a256, injp])?;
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

    fn wb_moe_b(&self, m: usize, bf: bool) -> R<()> {
        let bt = self.bat.as_ref().unwrap(); let b = &bt.b;
        let (h, nul, sl, wt, ns, inj, sd_bf) = (b.h.ptr, 0u64, b.dn_out.ptr, b.wts.ptr, MOE_NSLOTS as i32, b.inj_m.ptr, b.sd_out.ptr);
        let sbp: u64 = if bf { bt.tc.as_ref().map(|t| t.dn_bf).unwrap_or(0) } else { 0 };
        launch2(&bt.k.hc_wb, ((D / 256) as u32, m as u32), 256, 0, &self.s, &mut args![h, nul, sl, wt, ns, inj, sbp, sd_bf])
    }
    fn wb_moe_norm_b(&self, m: usize, bf: bool, next_nw: u64, next_inj_w: u64, next_inj_out: u64) -> R<bool> {
        let bt = self.bat.as_ref().unwrap(); let b = &bt.b;
        let (h, nul, sl, wt, ns, inj, sd_bf, nr) = (b.h.ptr, 0u64, b.dn_out.ptr, b.wts.ptr, MOE_NSLOTS as i32, b.inj_m.ptr, b.sd_out.ptr, b.normed.ptr);
        let sbp: u64 = if bf { bt.tc.as_ref().map(|t| t.dn_bf).unwrap_or(0) } else { 0 };
        if m < 64 {
            launch2(&bt.k.hc_wb_norm_s4, (4, m as u32), 512, 0, &self.s, &mut args![h, nul, sl, wt, ns, inj, sbp, sd_bf, next_nw, nr])?;
            Ok(false)
        } else {
            launch(&bt.k.hc_wb_norm, m as u32, 1024, 0, &self.s, &mut args![h, nul, sl, wt, ns, inj, sbp, sd_bf, next_nw, nr, next_inj_w, next_inj_out])?;
            Ok(next_inj_w != 0)
        }
    }
    fn wb_branch_norm_b(&self, m: usize, inj: u64, next_nw: u64, next_inj_w: u64, next_inj_out: u64) -> R<bool> {
        let bt = self.bat.as_ref().unwrap(); let b = &bt.b;
        let (h, br, nul, z0, nr) = (b.h.ptr, b.branch.ptr, 0u64, 0i32, b.normed.ptr);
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
            if mm >= 32 {
                launch2(&kb.attn_tc_direct, (2, mm), 128, 0, s, &mut args![qo, kcp, vcp, qg, pp, ps, maxpos, selp, ncp, gt])?;
            } else {
                let (pa, ml) = (bt.b.apart.ptr, bt.b.aml.ptr);
                unsafe { kb.attn_tc.launch((16, 2, mm), (128, 1, 1), 0, s.s, &mut args![qo, kcp, vcp, pp, ps, maxpos, selp, ncp, pa, ml])?; }
                launch2(&kb.attn_comb, (ATTN_NQ as u32, mm), 256, 0, s, &mut args![pa, ml, qg, pp, ncp, gt])?;
            }
        } else {
            launch2(&kb.attn, (ATTN_NQ as u32, mm), 256, 0, s, &mut args![qo, kcp, vcp, qg, pp, ps, maxpos, gt, selp, ncp])?;
        }
        Ok(())
    }

    pub fn forward(&mut self, rows: &[Row]) -> R<Vec<(usize, u32)>> { self.forward_v(rows, false) }

    pub fn forward_v(&mut self, rows: &[Row], verify: bool) -> R<Vec<(usize, u32)>> {
        let m = rows.len();
        {
            let bt = self.bat.as_ref().ok_or("batch not enabled")?;
            if m == 0 || m > bt.mmax { return Err(format!("pass of {m} rows (max {})", bt.mmax).into()); }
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
        let bt = self.bat.as_ref().unwrap();
        let b = &bt.b;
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
        let max_seg_len = (0..nseg).map(|i| (seg[3 * i + 1] - seg[3 * i]) as usize).max().unwrap_or(0);
        let use_wy = max_seg_len >= bt.gdn_wy_min;
        let mut wy_nch = 0usize;
        let mut p_wy_ch = 0u64;
        let mut p_wy_sc = 0u64;
        let wy_wave = env_usize("FERRITE_WY_WAVE", 6).max(1);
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
                    chs.extend_from_slice(&[cur, cn, sl, 0]);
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
        let s = &self.s; let kb = &bt.k; let mm = m as u32; let ns = nseg as u32;
        let maxpos = bt.maxpos as i32;
        let any_long = rows.iter().any(|r| r.pos + 1 > 2051);
        let (e, h) = (self.embed, b.h.ptr);
        if let Some(p) = &bt.prof { p.borrow_mut().2 += 1; }
        self.mark("host")?;
        let nl = lrows.len();
        if verify && m > bt.vcap { return Err(format!("verify pass of {m} rows > vcap {}", bt.vcap).into()); }
        if nl > bt.vcap { return Err(format!("logits requested for {nl} rows > vcap {}", bt.vcap).into()); }
        let gkey = (m, nl, nseg, any_long, verify);
        let (mut capturing, mut replayed) = (false, false);
        if let Some(gs) = &bt.graphs {
            if m <= bt.graph_max && !use_wy {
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
            let mut pending = false;
            for li in 0..self.layers.len() {
                let l = &self.layers[li]; let lsl = &bt.ls[li];
                let mut skip_ahc_norm = false;
                if li == 1 {
                    if pending { self.wb_moe_b(m, true)?; pending = false; }
                    self.gmulti(crate::tc::BF16, &[(self.ple.key, 0, 1.0, SD, b.keys.ptr, SD), (self.ple.val, 0, 1.0, D, b.vals.ptr, D)], b.emb.ptr, D, D, m)?;
                    let (k, v, nk, nq, nc, cw, tl, nrb) = (b.keys.ptr, b.vals.ptr, self.ple.nk, self.ple.nq, self.ple.nc, self.ple.cw, bt.tails.ptr, b.nrb.ptr);
                    launch2(&kb.ple, (4, ns), 1024, (9 * D * 2) as u32, s, &mut args![h, k, v, nk, nq, nc, cw, tl, p_seg, nrb, vf])?;
                    self.mark("ple")?;
                }
                let mut skip_ahc_inj = false;
                if pending {
                    skip_ahc_inj = self.wb_moe_norm_b(m, true, l.ahc.norm, l.ahc.inject, b.inj_a.ptr)?;
                    skip_ahc_norm = true;
                }
                self.mark("wb")?;
                self.hc_read_b(&l.ahc, b.inj_a.ptr, m, skip_ahc_norm, skip_ahc_inj)?;
                if let Some(df) = &self.dflash {
                    cuda::set_pdl_paused(true);
                    df.record_tap(li, b.mixed.ptr, m, s)?;
                    cuda::set_pdl_paused(false);
                }
                self.mark("hc_read")?;
                match &l.mix {
                    Mix::Gdn { qkv, z, b: wb, a: wa, conv, a_log, dt_bias, norm, out } => {
                        self.gmulti_mix(&[
                            (qkv.fmt, qkv.w, qkv.sc, qkv.ws2, qkv.n, b.p_qkv.ptr, SD | crate::tc::BF16_OUT),
                            (z.fmt, z.w, z.sc, z.ws2, z.n, b.z.ptr, GDN_VDIM | crate::tc::BF16_OUT),
                            (crate::tc::BF16, *wb, 0, 1.0, GDN_NV, b.ba.ptr, GDN_BA),
                            (crate::tc::BF16, *wa, 0, 1.0, GDN_NV, b.ba.ptr + (GDN_NV * 4) as u64, GDN_BA),
                        ], b.mixed.ptr, D, D, m)?;
                        self.mark("gdn_proj")?;
                        let (pq, cs, cwp, ga) = (b.p_qkv.ptr, lsl.conv.as_ref().unwrap().ptr, *conv, b.gact.ptr);
                        let vcap_u = bt.vcap as u64;
                        let curb = if verify { b.curb.ptr + (li as u64) * vcap_u * (SD as u64) * 2 } else { 0u64 };
                        if max_seg_len >= 16 {
                            let nseg_i = nseg as i32;
                            launch2(&kb.gdn_conv_par, ((SD / 256) as u32, mm), 256, 0, s, &mut args![pq, cs, cwp, ga, p_seg, nseg_i, curb, vf])?;
                        } else {
                            launch2(&kb.gdn_conv, ((SD / 256) as u32, ns), 256, 0, s, &mut args![pq, cs, cwp, ga, p_seg, curb, vf])?;
                        }
                        let (zp, bap, al, dtb, nw, st, go) = (b.z.ptr, b.ba.ptr, *a_log, *dt_bias, *norm, lsl.st.as_ref().unwrap().ptr, b.gout.ptr);
                        let (gb, db, kbp) = if verify {
                            (
                                b.gbuf.ptr + li as u64 * vcap_u * (GDN_NV as u64) * 4,
                                b.dbuf.ptr + li as u64 * vcap_u * (GDN_VDIM as u64) * 4,
                                b.kbuf.ptr + li as u64 * vcap_u * 2048 * 4,
                            )
                        } else {
                            (b.gbuf_p.ptr, 0u64, b.kbuf_p.ptr)
                        };
                        if use_wy {
                            let (gq, gbe, gy) = (b.gq.ptr, b.gbeta.ptr, b.gy.ptr);
                            let (ww, wu, wa_, wk, wq, wg) = (b.wy_w.ptr, b.wy_u.ptr, b.wy_a.ptr, b.wy_kdec.ptr, b.wy_qs.ptr, b.wy_gs.ptr);
                            launch2(&kb.gpre, (4, mm), 128, 0, s, &mut args![ga, bap, al, dtb, gq, kbp, gb, gbe])?;
                            if !wy_waves.is_empty() {
                                for &(c_off, cn_w, p_sc_w) in &wy_waves {
                                    let p_ch_w = p_wy_ch + (c_off * 16) as u64;
                                    launch2(&kb.gwy_prep, (GDN_NV as u32, cn_w as u32), 128, 47104, s, &mut args![ga, gq, kbp, gb, gbe, p_ch_w, ww, wu, wa_, wk, wq, wg])?;
                                    launch2(&kb.gwy_recur, (GDN_NV as u32, 2), 128, 45056, s, &mut args![ww, wu, wa_, wk, wq, wg, p_ch_w, p_sc_w, st, db, gy, vf])?;
                                }
                            } else {
                                launch2(&kb.gwy_prep, (GDN_NV as u32, wy_nch as u32), 128, 47104, s, &mut args![ga, gq, kbp, gb, gbe, p_wy_ch, ww, wu, wa_, wk, wq, wg])?;
                                launch2(&kb.gwy_recur, (GDN_NV as u32, 2 * ns), 128, 45056, s, &mut args![ww, wu, wa_, wk, wq, wg, p_wy_ch, p_wy_sc, st, db, gy, vf])?;
                            }
                            launch2(&kb.gpost, (8, mm), 128, 0, s, &mut args![gy, zp, nw, go])?;
                        } else if m >= bt.gdn_scan_min {
                            let (gq, gbe, gy) = (b.gq.ptr, b.gbeta.ptr, b.gy.ptr);
                            launch2(&kb.gpre, (4, mm), 128, 0, s, &mut args![ga, bap, al, dtb, gq, kbp, gb, gbe])?;
                            if ns <= 2 {
                                launch2(&kb.gscan_w32, (GDN_NV as u32, 4 * ns), 32, 0, s, &mut args![ga, gq, kbp, gb, gbe, st, p_seg, db, gy, vf])?;
                            } else {
                                launch2(&kb.gscan, (GDN_NV as u32, ns), 128, 0, s, &mut args![ga, gq, kbp, gb, gbe, st, p_seg, db, gy, vf])?;
                            }
                            launch2(&kb.gpost, (8, mm), 128, 0, s, &mut args![gy, zp, nw, go])?;
                        } else {
                            launch2(&kb.gdn_head, (GDN_NV as u32, ns), 128, 128 * 128 * 4, s, &mut args![ga, zp, bap, al, dtb, nw, st, go, p_seg, gb, db, kbp, vf])?;
                        }
                        self.mark("gdn_core")?;
                        self.glin(out, b.gout.ptr, GDN_VDIM, b.branch.ptr, D | crate::tc::BF16_OUT, m)?;
                        self.mark("mix_out")?;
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
                        launch2(&kb.attn_prep, ((ATTN_NQ + 2) as u32, mm), 256, 0, s, &mut args![qg, kf, vf_p, qnp, knp, ifr, p_pos, p_slot, maxpos, qo, kcp, vcp])?;
                        self.mark("attn_proj")?;
                        let (mut selp, mut ncp) = (0u64, 0u64);
                        if bt.qsa {
                            let (iqk, iqp, ikc, pooled) = (b.iqk.ptr, b.iq.ptr, lsl.ikc.as_ref().unwrap().ptr, lsl.pooled.as_ref().unwrap().ptr);
                            let (iqn_, ikn_) = (*iqn, *ikn);
                            launch2(&kb.qprep, (5, mm), 128, 0, s, &mut args![iqk, iqn_, ifr, p_pos, p_slot, maxpos, iqp, ikc])?;
                            launch(&kb.qpool, mm, 128, 0, s, &mut args![ikc, ikn_, ifr, p_pos, p_slot, maxpos, pooled])?;
                            if any_long {
                                let (qk, sp, np) = (b.qkeys.ptr, b.sel.ptr, b.ncomp.ptr);
                                if m >= 2 && !capturing {
                                    for si in 0..nseg {
                                        let (sb0, sb1, sl0) = (seg[3 * si] as usize, seg[3 * si + 1] as usize, seg[3 * si + 2]);
                                        let mut r_off = sb0;
                                        while r_off < sb1 {
                                            let sub_m = (sb1 - r_off).min(bt.qsa_b);
                                            let max_comp = (rows[r_off + sub_m - 1].pos + 1) >> 2;
                                            let (ro_i, sm_i) = (r_off as i32, sub_m as i32);
                                            if max_comp > 512 {
                                                launch2(&kb.qscore_tc, (((max_comp + 31) / 32) as u32, ((sub_m + 127) / 128) as u32), 128, 0, s, &mut args![pooled, iqp, p_pos, sl0, maxpos, ro_i, sm_i, qk])?;
                                            }
                                            launch(&kb.qtopk, sub_m as u32, 1024, 0, s, &mut args![p_pos, maxpos, ro_i, qk, sp, np])?;
                                            r_off += sub_m;
                                        }
                                    }
                                } else if nseg == 1 && m <= 16 {
                                    let (m_i, ro0) = (m as i32, 0i32);
                                    launch(&kb.qscore_graph, 48, 128, 0, s, &mut args![pooled, iqp, p_pos, p_slot, maxpos, m_i, qk])?;
                                    launch(&kb.qtopk, mm, 1024, 0, s, &mut args![p_pos, maxpos, ro0, qk, sp, np])?;
                                } else {
                                    launch(&kb.qsel, mm, 1024, 0, s, &mut args![pooled, iqp, p_pos, p_slot, maxpos, qk, sp, np])?;
                                }
                                selp = sp; ncp = np;
                            }
                        }
                        self.mark("qsa")?;
                        let gt = b.gated.ptr;
                        self.attn_rows(qo, kcp, vcp, qg, p_pos, p_slot, maxpos, gt, selp, ncp, mm)?;
                        self.mark("attn")?;
                        self.glin(o, b.gated.ptr, ATTN_QOUT, b.branch.ptr, D | crate::tc::BF16_OUT, m)?;
                        self.mark("mix_out")?;
                    }
                }
                let skip_mhc_inj = self.wb_branch_norm_b(m, b.inj_a.ptr, l.mhc.norm, l.mhc.inject, b.inj_m.ptr)?;
                self.mark("wb")?;
                self.hc_read_b(&l.mhc, b.inj_m.ptr, m, true, skip_mhc_inj)?;
                self.mark("hc_read")?;
                self.gmulti_mix(&[
                    (crate::tc::BF16, l.gate, 0, 1.0, MOE_NE, b.rlog.ptr, MOE_NE),
                    (crate::tc::BF16, l.sgate, 0, 1.0, 1, b.slog.ptr, 1),
                    (l.sg.fmt, l.sg.w, l.sg.sc, l.sg.ws2, MOE_I, b.sgo.ptr, MOE_I),
                    (l.su.fmt, l.su.w, l.su.sc, l.su.ws2, MOE_I, b.suo.ptr, MOE_I),
                ], b.mixed.ptr, D, D, m)?;
                let (rl, sl, ep, mx, mxh, guo, ea, dno, gtab, dtab, wt, ids) = (
                    b.rlog.ptr, b.slog.ptr, l.experts.ptr, b.mixed.ptr, b.mixed_h16.ptr, b.gu_out.ptr, b.eact.ptr, b.dn_out.ptr,
                    0u64, 0u64, b.wts.ptr, b.ids.ptr,
                );
                if l.gu_h16 {
                    launch(&kb.topk_h16, mm, MOE_NE as u32, 0, s, &mut args![rl, sl, ep, mx, mxh, guo, ea, dno, gtab, dtab, wt, ids])?;
                } else {
                    launch(&kb.topk, mm, MOE_NE as u32, 0, s, &mut args![rl, sl, ep, mx, guo, ea, dno, gtab, dtab, wt, ids])?;
                }
                self.mark("router")?;
                let tc = bt.tc.as_ref().ok_or("Qwen4 routed MoE requires FERRITE_TC=1")?;
                tc.moe_group(b.ids.ptr, m * MOE_TOPK, bt.ent.ptr, bt.nexp.ptr, bt.prs.ptr, s)?;
                let mx_moe = if l.gu_h16 { mxh } else { mx };
                tc.moe_f(l.gu_fmt, true, ep, bt.ent.ptr, bt.nexp.ptr, bt.prs.ptr, mx_moe, guo, m, s)?;
                self.mark("exp_gu")?;
                let (sgo, suo, sact) = (b.sgo.ptr, b.suo.ptr, b.sact.ptr);
                let gbf: i32 = tc.bf16out as i32;
                let sw_fn = if l.dn_h16 { &kb.swiglu_h16 } else { &kb.swiglu };
                launch2(sw_fn, (((MOE_SWIGLU_TOT + 255) / 256) as u32, mm), 256, 0, s, &mut args![guo, ea, sgo, suo, sact, gbf])?;
                self.mark("swiglu")?;
                tc.moe_f(l.dn_fmt, false, ep, bt.ent.ptr, bt.nexp.ptr, bt.prs.ptr, ea, dno, m, s)?;
                self.mark("exp_dn")?;
                self.glin(&l.sd, b.sact.ptr, MOE_I, b.sd_out.ptr, D | crate::tc::BF16_OUT, m)?;
                self.mark("shared")?;
                pending = true;
            }
            let mut skip_fin_norm = false;
            if pending {
                self.wb_moe_norm_b(m, true, self.fin.norm, 0, 0)?;
                skip_fin_norm = true;
            }
            self.mark("wb")?;
            self.hc_read_b(&self.fin, 0, m, skip_fin_norm, true)?;
            self.mark("hc_read")?;
            let use_head_fp4 = nl > 0 && nl <= 12 && self.lm_head_fp4.is_some();
            if nl > 0 {
                let (src, dst) = (b.mixed.ptr, b.lmx.ptr);
                launch2(&kb.gather, ((D / 256) as u32, nl as u32), 256, 0, s, &mut args![src, p_lr, dst])?;
                let (head_lin, mg_p) = if use_head_fp4 {
                    (self.lm_head_fp4.as_ref().unwrap(), b.margin.ptr)
                } else {
                    (&self.lm_head, 0u64)
                };
                self.glin(head_lin, b.lmx.ptr, D, b.logits.ptr, VOCAB, nl)?;
                let (lg, v_, am) = (b.logits.ptr, VOCAB as i32, b.amax.ptr);
                launch(&kb.argmax, nl as u32, 1024, 0, s, &mut args![lg, v_, am, mg_p])?;
            }
        }
        if capturing {
            let g = s.end_capture()?;
            s.launch_graph(&g)?;
            bt.graphs.as_ref().unwrap().borrow_mut().insert(gkey, g);
        }
        let mut out = Vec::with_capacity(nl);
        let used_fp4 = nl > 0 && nl <= 12 && self.lm_head_fp4.is_some();
        if nl > 0 {
            unsafe {
                cuda::dtoh_async(bt.h_amax.ptr, b.amax.ptr, nl * 4, s)?;
                if used_fp4 { cuda::dtoh_async(bt.h_margin.ptr, b.margin.ptr, nl * 4, s)?; }
            }
        }
        s.sync()?;
        bt.last_nl.set(nl);
        bt.logits_fp4.set(used_fp4);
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
        self.glin(&self.lm_head, lmx_p, D, lg_p, VOCAB, up_count)?;
        let (v_, nul) = (VOCAB as i32, 0u64);
        launch(&bt.k.argmax, up_count as u32, 1024, 0, &self.s, &mut args![lg_p, v_, am_p, nul])?;
        unsafe {
            cuda::dtoh_async(bt.h_amax.ptr.add(start * 4), am_p, up_count * 4, &self.s)?;
        }
        self.s.sync()?;
        bt.head_fallbacks.set(bt.head_fallbacks.get() + 1);
        if start == 0 && up_count >= nl { bt.logits_fp4.set(false); }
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
    pub fn topk64_of(&self, row: usize) -> R<Vec<(u32, f32)>> {
        self.ensure_exact_logits()?;
        let bt = self.bat.as_ref().ok_or("batch not enabled")?;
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
        let bt = self.bat.as_ref().unwrap();
        let b = &bt.b;
        unsafe {
            std::ptr::copy_nonoverlapping(cseg.as_ptr() as *const u8, bt.h_cseg.ptr, cseg.len() * 4);
            cuda::htod_async(b.cseg.ptr, bt.h_cseg.ptr, cseg.len() * 4, &self.s)?;
        }
        let ns = (cseg.len() / 3) as u32;
        let (cs, mmx_i) = (b.cseg.ptr, bt.vcap as i32);
        if b.n_gdn > 0 {
            let (ents_p, ng_i) = (b.gdn_ents.ptr, b.n_gdn as i32);
            let (curb_p, gb_p, db_p, kb_p) = (b.curb.ptr, b.gbuf.ptr, b.dbuf.ptr, b.kbuf.ptr);
            launch2(&bt.k.ccommit_all, ((SD / 256) as u32, (b.n_gdn as u32) * ns), 256, 0, &self.s, &mut args![ents_p, ng_i, curb_p, mmx_i, cs])?;
            launch2(&bt.k.gcommit_all, (GDN_NV as u32, (b.n_gdn as u32) * ns), 128, 0, &self.s, &mut args![ents_p, ng_i, gb_p, db_p, kb_p, mmx_i, cs])?;
        }
        let (tl, nrb) = (bt.tails.ptr, b.nrb.ptr);
        launch2(&bt.k.ple_commit, ((SD / 256) as u32, ns), 256, 0, &self.s, &mut args![tl, nrb, cs])?;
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
    pub fn dflash_draft(&mut self, reqs: &[(usize, usize, u32, f32, bool)], uniforms: &[f32], bsz_req: usize) -> R<Vec<(Vec<u32>, Vec<[u32; crate::dflash::DF_TOPK]>, Vec<[f32; crate::dflash::DF_TOPK]>)>> {
        let df = self.dflash.as_mut().ok_or("dflash not loaded")?;
        let bt = self.bat.as_ref().ok_or("batch not enabled")?;
        let tc = bt.tc.as_ref().ok_or("dflash requires FERRITE_TC=1")?;
        let lm_use = self.lm_head_fp4.as_ref().unwrap_or(&self.lm_head);
        let lm = (lm_use.fmt, lm_use.w, lm_use.sc, lm_use.ws2);
        cuda::set_pdl_paused(true);
        let r = df.draft_blocks(reqs, uniforms, bsz_req, self.embed, lm, tc, bt.b.skp.ptr, &self.s);
        cuda::set_pdl_paused(false);
        r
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
            self.hc_read_b(&l.ahc, b.inj_a.ptr, m, false, false)?;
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
                let skip_mhc_inj = self.wb_branch_norm_b(m, b.inj_a.ptr, l.mhc.norm, l.mhc.inject, b.inj_m.ptr)?;
                self.hc_read_b(&l.mhc, b.inj_m.ptr, m, true, skip_mhc_inj)?;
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
                self.wb_moe_b(m, true)?;
                let nl = lrows.len();
                if nl > 0 {
                    self.hc_read_b(&mt.mixer, 0, m, false, true)?;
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

    pub fn logits_of(&self, i: usize) -> R<Vec<f32>> {
        self.ensure_exact_logits()?;
        Ok(self.bat.as_ref().unwrap().b.logits.download_at(i * VOCAB, VOCAB)?)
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
        for c0 in (0..ids.len()).step_by(mmax) {
            let c1 = (c0 + mmax).min(ids.len());
            let rows: Vec<Row> = (c0..c1).map(|p| Row { slot: 0, tok: ids[p], pos: p, logits: p + 1 == ids.len() }).collect();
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
        for gi in 0..gen.len() {
            let lg = m.logits_of(0)?;
            let am = argmax(&lg) as u32;
            if last_am == am { head_eq += 1; }
            if am == gen[gi] { agree += 1; cagree += 1; } else if first_diff.is_none() { first_diff = Some((gi, am, gen[gi])); }
            total += 1;
            if gi < lph.len() {
                if let Some(olp) = lph[gi].get("logprob").and_then(|x| x.as_f64()) {
                    let lp = log_softmax_of(&lg, gen[gi] as usize);
                    let d = (lp - olp).abs();
                    clp_sum += d; clp_max = clp_max.max(d); clp_n += 1;
                    lp_sum += d; lp_max = lp_max.max(d); lp_n += 1;
                }
            }
            if gi + 1 < gen.len() {
                let r = m.forward(&[Row { slot: 0, tok: gen[gi], pos: ids.len() + gi, logits: true }])?;
                if let Some(x) = r.last() { last_am = x.1; }
            }
        }
        let tdec = td.elapsed().as_secs_f64();
        println!("oracle {name:<12} prompt={:<5} prefill={:.0} tok/s | dec={:.1} tok/s | top1={cagree}/{} head_eq={head_eq}/{} first_diff={:?} | mean|dlp|={:.4} max={:.3}",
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

/// bench-pass: decode M=1,4,6,8,16 + prefill 64/mmax timing and optional stage profile (FERRITE_PROF=1).
/// Set FERRITE_BENCH_POS=256000 to profile long-context M=6 single-slot verify + M=mmax prefill at that pos!
pub fn bench_pass(view: &str) -> R<()> {
    let mut m = Model::load(view)?;
    let mmax = env_usize("FERRITE_MMAX", 2048);
    let bpos = env_usize("FERRITE_BENCH_POS", 0);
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
        for step in 0..63 {
            let prev = *ref_toks.last().unwrap();
            if prev == 248046 || prev == 248044 { break; }
            let r = m.forward(&[Row { slot: 0, tok: prev, pos: ids.len() + step, logits: true }])?;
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
        while gen.len() < max_gen && last_tok != 248046 && last_tok != 248044 {
            let td = Instant::now();
            let df_out = m.dflash_draft(&[(0, pos, last_tok, 0.0, true)], &[], m.dflash_block_size())?;
            t_draft += td.elapsed().as_secs_f64();
            let mut drafts = df_out[0].0.clone();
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
            "dflash2(B={bsz}) {name:<10}: {} tok in {:.2} s = {:.1} tok/s | rounds={rounds} tok/rnd={:.2} acc={accepted}/{drafted} ({:.1}%) | ver={:.1}ms drf={:.1}ms com={:.1}ms abs={:.1}ms | greedy_parity={match_n}/{n_check}",
            gen.len(), wall, gen.len() as f64 / wall, gen.len() as f64 / rounds.max(1) as f64,
            100.0 * accepted as f64 / drafted.max(1) as f64,
            t_ver * 1e3 / rounds.max(1) as f64, t_draft * 1e3 / rounds.max(1) as f64,
            t_com * 1e3 / rounds.max(1) as f64, t_abs * 1e3 / rounds.max(1) as f64,
        );
    }
    Ok(())
}
