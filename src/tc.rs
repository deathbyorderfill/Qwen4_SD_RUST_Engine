//! Tensor-core multi-row GEMMs (kernels/tcg.cu): dense BF16 / NVFP4 / MXFP8 and grouped NVFP4 / BF16 routed experts.
use crate::args;
use crate::cuda::{self, DBuf, Device, Event, Func, Module, Stream};
use crate::fp::{bf16_to_f32, e4m3_to_f32, f32_to_bf16, E2M1};
use crate::safetensors::View;
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::OnceLock;
type R<T> = Result<T, Box<dyn std::error::Error>>;

pub const BF16: usize = 0;
pub const FP4: usize = 1;
pub const FP2D8: usize = 2;
pub const MX8: usize = 3;
pub const Q2G32: usize = 4;
pub const SF4D32: usize = 5;
pub const SF4D64: usize = 6;
/// Set bit 30 on `ldy` to request direct BF16 output (encoded as negative `ldy` in CUDA kernels).
pub const BF16_OUT: usize = 1 << 30;
#[inline] fn enc_ldy(ldy: usize) -> i32 {
    if ldy & BF16_OUT != 0 { -((ldy & !BF16_OUT) as i32) } else { ldy as i32 }
}

struct QuantKernels {
    _m: Module,
    q8_quant: Func,
    q4_amax: Func,
    q4_quant: Func,
    q2_quant: Func,
    gather_bytes: Func,
}
unsafe impl Send for QuantKernels {}
unsafe impl Sync for QuantKernels {}
static QK: OnceLock<QuantKernels> = OnceLock::new();
fn qk() -> R<&'static QuantKernels> {
    if let Some(q) = QK.get() { return Ok(q); }
    let m = Module::load(cuda::cubin("tcg"))?;
    let q = QuantKernels {
        q8_quant: m.func("q8_quant")?,
        q4_amax: m.func("q4_amax")?,
        q4_quant: m.func("q4_quant")?,
        q2_quant: m.func("q2_quant_g32")?,
        gather_bytes: m.func("gather_bytes")?,
        _m: m,
    };
    Ok(QK.get_or_init(|| q))
}

struct Rng(u64);
impl Rng {
    fn new(s: u64) -> Self { Self(s.max(1)) }
    fn next(&mut self) -> u64 { let mut x = self.0; x ^= x << 13; x ^= x >> 7; x ^= x << 17; self.0 = x; x }
    fn unif(&mut self) -> f32 { ((self.next() >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0 }
}

/// OCP MXFP8 requant of a bf16 [n][k] matrix on the device (async; caller must sync stream before reading)
pub fn requant8_async(w: u64, n: usize, k: usize, s: &Stream) -> R<(DBuf, DBuf)> {
    let f = &qk()?.q8_quant;
    let (c, sc) = (DBuf::new(n * k)?, DBuf::new(n * k / 32)?);
    let (k_, cp, sp) = (k as i32, c.ptr, sc.ptr);
    unsafe { f.launch((n as u32, 1, 1), ((k / 32) as u32, 1, 1), 0, s.s, &mut args![w, k_, cp, sp])?; }
    Ok((c, sc))
}

/// OCP MXFP8 requant of a bf16 [n][k] matrix on the device: (e4m3 codes [n][k], e8m0 scales [n][k/32])
pub fn requant8(w: u64, n: usize, k: usize, s: &Stream) -> R<(DBuf, DBuf)> {
    let out = requant8_async(w, n, k, s)?;
    s.sync()?;
    Ok(out)
}

/// = pfx_smem(nw) in kernels/pfx.cuh
const fn pfx_smem(nw: u32) -> u32 { 8192 + 256 + (if nw == 16 { 3 } else { 2 }) * 64 * 72 * 2 + 2 * (nw * 16) * (64 + 16 + 8) }
const SFP_GU_SMEM: u32 = 8192 + 2 * (64 * 656 + 2048) + 2 * 160 + 2 * 2 * 8; // = sfp_gu_smem(2) in tcg.cu
const SFP_DN_SMEM: u32 = 8192 + 3 * (128 * 160 + 1024 + 8 * 1040) + 3 * 160 + 2 * 3 * 8; // = sfp_dn_smem(3, 1)
pub struct Tc {
    _m: Module,
    f: HashMap<String, Func>,
    pub group: Func,
    pub group_c: Func,
    pub group2: Option<Func>,
    pipe: usize,
    tpipe: usize,
    pub bf16out: bool,
    pub dn_bf: u64,
    pub dn_bf_buf: Option<DBuf>,
    /// FERRITE_HCX bit mask (see model.rs hcx())
    pub hcx: usize,
    pub balance: bool,
    pub gath: Func,
    pub scat: Func,
    skred: Func,
    skred_hc_act: Func,
    _mb: Module,
    target_blocks: usize,
    min_it: usize,
    pub skp_bytes: usize,
    plan_free: bool,
    wt_gu: usize,
    wt_dn: usize,
    tiled_min: usize,
    tiled_nmin: usize,
    ksinline: bool,
    mx8_mma_min: usize,
    moe_nvf4_mma: bool,
    warp_maxm: usize,
    /// Row-shape-invariant decode (FERRITE_ROWINV): a network GEMM stage uses ONE kernel family for every pass of < 32 rows, so
    /// a row's result does not depend on how many rows share the pass. Class 1 stages (GDN / attention projections, router, PLE)
    /// stay on the streaming warp kernels up to warp_w_maxm rows; class 2 stages (HC down, mixer out, shared down, exact head)
    /// use the tensor-core kernels from 1 row (warp_t_maxm = 0). Class 0 (FP4 head screen, drafter) keeps warp_maxm.
    warp_w_maxm: usize,
    warp_t_maxm: usize,
    warp_sub: usize,
    pub cls: std::cell::Cell<u8>,
    warp_moe_maxm: usize,
    /// FERRITE_MOE_CHUNK: tokens per routed-expert entry on the SF4D prefill kernels (0 = chunk_m, i.e. 128)
    pub moe_chunk_ovr: usize,
    /// FERRITE_PMOE_PF: SF4D prefill expert kernels with the next K step's weight words loaded one step ahead (same math)
    pub pmoe_pf: bool,
    /// FERRITE_PMOE_T128: SF4D prefill expert kernels with 128-token tiles (one weight unpack feeds twice the tokens)
    pub pmoe_t128: bool,
    /// FERRITE_SF4D_K=1: tensor-core SF4D64 decode/verify expert kernels (tc_sfk_*), default off
    pub sfk: bool,
    /// FERRITE_SF4D_P=1: persistent streaming versions of the SFK kernels (tc_sfp_*; bit-identical outputs), default off.
    /// Implies the SFK path. sfp_grid = persistent CTAs (one per SM; FERRITE_SFP_GRID overrides).
    pub sfp: bool,
    sfp_grid: u32,
    /// FERRITE_SFP_MASK (debug): 1 = persistent gu, 2 = persistent dn, 3 = both (default)
    pub sfp_mask: usize,
    pub upmix4: std::cell::Cell<usize>,
    /// FERRITE_PMOE_P=1: pipelined SF4D64 prefill experts (tc_pmq_*; bit-identical to tc_pmoe_sf4d6) with gate/up fused with
    /// the routed SwiGLU + H_32 (pmq_gu_sw), default off
    pub pmoe_p: bool,
    /// pf-exp FERRITE_PFX bit mask (default 0 = off): 1 = gate/up (pmq_gu_sw), 2 = down (PMQ down, bf16 slots), 4 = 16-warp CTAs
    pub pfx: usize,
    warp_moe_dn_maxm: usize,
    csm_mx8_min: usize,
    csm_mx8_max: usize,
    csm_b64: bool,
    coal_dense: bool,
    /// opt-dec FERRITE_SFF: fused persistent gu+dn launch (tc_sff_nt*), per-entry counters in sff_done
    pub sff: bool,
    /// opt-dec2: FERRITE_SFF=2 selects tc_sff2_nt* (gate/up and down in one 2-slot ring, bit-identical)
    sff_mode: usize,
    sff_done: DBuf,
    pub gx: Gx,
}

/// "gx" prefill GEMMs (kernels/gemmx.cu): activations packed once into mma operand bytes, 128-token tiles.
/// FERRITE_GX bit mask (default 6), 0 = old kernels only:
///   1  routed-expert gate/up through gx_moe (exact; no gain: DRAM-bound on expert weights), +32 also the down projection
///   2  MXFP8 dense (GDN qkv, attention q/k/v): activation packed once, 128x128 tiles (exact)
///   4  MXFP8 dense with N <= 256 (HC down): one 256-row tile, activation read once, quantised in the CTA (exact)
///   16 NVFP4 dense (z, out_proj, o_proj, shared expert) as W4A4 on the native NVFP4 mma: NOT exact, default off
/// FERRITE_HCX default: 1 HC up + gate + mix with the normed tile prefetched, 2 PLE apply with rows in parallel (both exact)
pub const HCX_DEFAULT: usize = 3;
pub struct Gx {
    _m: Module,
    f: HashMap<String, Func>,
    pub mask: usize,
    pub min_m: usize,
    /// experts: (token groups, 8-token tiles per warp); dense: (row groups, token groups, tiles per warp)
    pub moe_geo: (usize, usize),
    pub d_geo: (usize, usize, usize, usize),
    pub xq_pd: usize,
    pub moe_pf: usize,
    pub abl: i32,
    /// FERRITE_GX_GM: token tiles per L2 group of the dense block order (0 = the old compile-time 8)
    pub gm: usize,
    /// FERRITE_GX_GM_MIB: if > 0, the group height is sized per launch so the group's activation slab fits this many MiB
    pub gm_mib: usize,
    /// FERRITE_GX_PDL_LATE: dense kernels request their static weight prologue before the PDL wait
    pub pdl_late: bool,
    pub xqh_v: std::cell::Cell<usize>,
    /// pf-dense FERRITE_GX2: 0 off, else 1 + index into GX2_CFG
    pub gx2: std::cell::Cell<usize>,
    bufs: std::cell::RefCell<Vec<Option<DBuf>>>,
    /// pf-dense FERRITE_GX3: 0 off, else 1 + index into GX3_CFG (stage-blocked operands + bulk-copy pipeline)
    pub gx3: std::cell::Cell<usize>,
    /// stage-blocked copies of MXFP8 weights, keyed by the original code pointer (built on first prefill use)
    wblk: std::cell::RefCell<HashMap<u64, u64>>,
    wblk_mem: std::cell::RefCell<Vec<DBuf>>,
    tlog: std::cell::RefCell<Vec<(String, (Event, Event, Event))>>,
}
pub const GX_MOE: usize = 1;
pub const GX_MX8: usize = 2;
pub const GX_XQ: usize = 4;
/// NOT exact: NVFP4 dense layers with NVFP4-quantised activations (W4A4 on the native NVFP4 mma)
pub const GX_A4: usize = 16;
/// with GX_MOE: also route the expert down projection through the gx kernel (measured slower: its output write dominates)
pub const GX_MOE_DN: usize = 32;
#[repr(C)] #[derive(Clone, Copy, Default)]
struct GxMat { w: u64, s: u64, y: u64, ws2: f32, n: i32, ldy: i32, b0: i32 }
#[repr(C)] #[derive(Clone, Copy)]
struct GxArgs { m: [GxMat; 4], nmat: i32, pad: i32 }
impl Gx {
    fn load() -> R<Gx> {
        let m = Module::load(cuda::cubin("gemmx"))?;
        let mut f = HashMap::new();
        let mut names: Vec<String> = vec!["gx_pack_mx8".into(), "gx_pack_nv4".into()];
        for fl in [0, 1, 3] { for ct in [8, 16] { names.push(format!("gx_roof_f{fl}_c{ct}")); } }
        for (fl, nr, nt, ct, wt) in [(3, 8, 2, 8, 1), (3, 4, 2, 8, 2), (3, 8, 1, 8, 1), (3, 8, 1, 8, 2), (1, 8, 2, 8, 1), (1, 4, 2, 8, 2)] { names.push(format!("gx_dense_f{fl}_r{nr}_t{nt}_c{ct}_w{wt}_s2")); }
        for gu in [0, 1] { for (nt, ct) in [(1, 4), (1, 8), (2, 8)] { names.push(format!("gx_moe_g{gu}_t{nt}_c{ct}_s2")); } }
        for (nt, ct) in [(1, 4), (1, 8), (2, 8)] {
            names.push(format!("gx_moe_gu_sw_nv4_t{nt}_c{ct}_s2"));
        }
        for pd in [0, 2, 4, 8] { names.push(format!("gx_dense_xq_r16_t1_c8_p{pd}")); }
        names.push("gx_dense_xqh_r16_t1_c8".into());
        names.push("gx_dense_xqh_r8_t1_c4".into());
        names.push("gx_dense_xqh_r4_t1_c2".into());
        for v in XQH2_CFG.iter() { names.push(format!("gx_dense_xqh2_r{}_c{}_w{}_s{}", v.0, v.1, v.2, v.3)); }
        for c in GX2_CFG.iter() { names.push(gx2_name(*c)); }
        names.push("gx_dense_mix_wb_f3".into());
        names.push("gx_dense_mix_wb_f1".into());
        names.push("gx_dense_mix_wb_f3_pf".into());
        names.push("gx_hc_fin_rinv".into());
        for n in ["gx_blk_w", "gx_pack_mx8_blk", "gx_gpost_pack_blk"] { names.push(n.into()); }
        for c in GX3_CFG.iter() { names.push(gx3_name(*c)); }
        names.push("gx_dense_zpost_f3_r4_t2_c8_w2_s2".into());
        for n in names {
            let fx = m.func(&n)?;
            if n.starts_with("gx_moe") { fx.set_max_dyn_smem(96 * 1024)?; }
            else if n.starts_with("gx_dense3") { fx.set_max_dyn_smem(101376 - 1024)?; }
            else if n != "gx_pack_mx8" && n != "gx_pack_nv4" && n != "gx_hc_fin_rinv" && !n.starts_with("gx_blk") && !n.contains("_blk") { fx.set_max_dyn_smem(101376)?; }
            f.insert(n, fx);
        }
        Ok(Gx {
            _m: m, f,
            mask: env_usize("FERRITE_GX", 22),
            min_m: env_usize("FERRITE_GX_MIN", 192),
            moe_geo: (env_usize("FERRITE_GX_MOE_T", 2), env_usize("FERRITE_GX_MOE_CT", 8)),
            d_geo: (env_usize("FERRITE_GX_DR", 4), env_usize("FERRITE_GX_DT", 2), env_usize("FERRITE_GX_DCT", 8), env_usize("FERRITE_GX_DW", 2)),
            xq_pd: env_usize("FERRITE_GX_PD", 0),
            moe_pf: env_usize("FERRITE_GX_MOE_PF", 0),
            abl: env_usize("FERRITE_GX_ABL", 0) as i32,
            gm: env_usize("FERRITE_GX_GM", 0).min(255),
            gm_mib: env_usize("FERRITE_GX_GM_MIB", 0),
            pdl_late: env_bool("FERRITE_GX_PDL_LATE", false),
            xqh_v: std::cell::Cell::new(env_usize("FERRITE_HCDN2", 0)),
            gx2: std::cell::Cell::new(env_usize("FERRITE_GX2", 0)),
            bufs: std::cell::RefCell::new(vec![
                Some(DBuf::new(32 << 20)?), Some(DBuf::new(2 << 20)?),
                None, None, Some(DBuf::new(1 << 20)?), None,
                Some(DBuf::new(16 << 20)?), Some(DBuf::new(2 << 20)?),
                None, None,
            ]),
            gx3: std::cell::Cell::new(env_usize("FERRITE_GX3", 0)),
            wblk: std::cell::RefCell::new(HashMap::new()),
            wblk_mem: std::cell::RefCell::new(Vec::new()),
            tlog: std::cell::RefCell::new(Vec::new()),
        })
    }
    pub fn on(&self, bit: usize, m: usize) -> bool { self.mask & bit != 0 && m >= self.min_m }
    /// pf-dense: the stage-blocked bulk-copy GEMM handles these MXFP8 matrices (K multiple of 128, every N a multiple of the tile)
    pub fn gx3_ok(&self, mats: &[(u64, u64, f32, usize, u64, usize)], k: usize) -> bool {
        let v = self.gx3.get();
        if v == 0 || k % 128 != 0 || mats.is_empty() || mats.len() > 4 { return false; }
        let tn = gx3_geo(GX3_CFG[(v - 1).min(GX3_CFG.len() - 1)]).0;
        mats.iter().all(|mm| mm.3 % tn == 0)
    }
    /// gx3_ok and every weight already has its blocked copy (built at model load): never allocate in the forward pass
    pub fn gx3_ready(&self, mats: &[(u64, u64, f32, usize, u64, usize)], k: usize) -> bool {
        self.gx3_ok(mats, k) && { let c = self.wblk.borrow(); mats.iter().all(|mm| c.contains_key(&mm.0)) }
    }
    /// bytes of a stage-blocked operand with `rows` rows (padded to 128) and K columns
    pub fn blk_bytes(rows: usize, k: usize) -> usize { (rows + 127) / 128 * (k / 64) * 8448 }
    /// bf16 [m][k] -> stage-blocked MXFP8 operand in scratch buffer `bi`
    pub fn pack_x3(&self, x: u64, ldx: usize, k: usize, m: usize, bi: usize, s: &Stream) -> R<u64> {
        let xb = self.buf(bi, Self::blk_bytes(m, k), s)?;
        let mp = (m + 127) / 128 * 128;
        let (ldx_, k_, m_) = (ldx as i32, k as i32, m as i32);
        unsafe { self.f["gx_pack_mx8_blk"].launch((((mp * k / 32 + 255) / 256) as u32, 1, 1), (256, 1, 1), 0, s.s, &mut args![x, ldx_, k_, m_, xb])?; }
        Ok(xb)
    }
    /// GDN post + pack into a stage-blocked mix_out operand (K = 4096) at xb (gx scratch 9)
    pub fn gpost_pack_x3(&self, gy: u64, z: u64, nw: u64, xb: u64, m: usize, s: &Stream) -> R<()> {
        let nul = 0u64;
        unsafe { self.f["gx_gpost_pack_blk"].launch((8, m as u32, 1), (128, 1, 1), 0, s.s, &mut args![gy, z, nw, nul, xb])?; }
        Ok(())
    }
    pub fn clear_wblk(&self) { self.wblk.borrow_mut().clear(); self.wblk_mem.borrow_mut().clear(); }
    fn blk_w_into(&self, w: u64, ws: u64, n: usize, k: usize, p: u64, s: &Stream) -> R<()> {
        let (n_, k_) = (n as i32, k as i32);
        unsafe { self.f["gx_blk_w"].launch((((n * (k / 64) + 255) / 256) as u32, 1, 1), (256, 1, 1), 0, s.s, &mut args![w, ws, n_, k_, p])?; }
        self.wblk.borrow_mut().insert(w, p);
        Ok(())
    }
    fn blk_w(&self, w: u64, ws: u64, n: usize, k: usize, s: &Stream) -> R<u64> {
        if let Some(&p) = self.wblk.borrow().get(&w) { return Ok(p); }
        let d = DBuf::new(Self::blk_bytes(n, k))?;
        let p = d.ptr;
        self.wblk_mem.borrow_mut().push(d);
        self.blk_w_into(w, ws, n, k, p, s)?;
        Ok(p)
    }
    /// build the stage-blocked copies of these weights (w, ws, n, k) now, in one allocation (model load)
    pub fn prebuild_w(&self, ws_: &[(u64, u64, usize, usize)], s: &Stream) -> R<usize> {
        let todo: Vec<_> = ws_.iter().copied().filter(|t| !self.wblk.borrow().contains_key(&t.0)).collect();
        let tot: usize = todo.iter().map(|t| Self::blk_bytes(t.2, t.3)).sum();
        if tot == 0 { return Ok(0); }
        let d = DBuf::new(tot)?;
        let mut off = 0u64;
        for &(w, ws, n, k) in &todo { self.blk_w_into(w, ws, n, k, d.ptr + off, s)?; off += Self::blk_bytes(n, k) as u64; }
        self.wblk_mem.borrow_mut().push(d);
        // warm-up: one 128-row GEMM per matrix (zero operand), so the first real prefill pays no first-use costs (~40 ms measured)
        let xb = self.buf(8, Self::blk_bytes(128, 4096), s)?;
        cuda::zero_async(xb, Self::blk_bytes(128, 4096), s)?;
        let nmax = todo.iter().map(|t| t.2).max().unwrap_or(0);
        let y = DBuf::new(128 * nmax * 2)?;
        for &(w, ws, n, k) in &todo {
            if self.gx3_ok(&[(w, ws, 1.0, n, y.ptr, n | BF16_OUT)], k) { self.dense3(&[(w, ws, 1.0, n, y.ptr, n | BF16_OUT)], xb, k, 128, s)?; }
        }
        s.sync()?;
        Ok(tot)
    }
    /// dense MXFP8 GEMM on a stage-blocked activation operand xb (rows padded to 128); mats as for `dense` (original weights)
    pub fn dense3(&self, mats: &[(u64, u64, f32, usize, u64, usize)], xb: u64, k: usize, m: usize, s: &Stream) -> R<()> {
        let c = GX3_CFG[(self.gx3.get().max(1) - 1).min(GX3_CFG.len() - 1)];
        let (tn, tm, nt, sm) = gx3_geo(c);
        let mut bm: Vec<(u64, u64, f32, usize, u64, usize)> = Vec::with_capacity(mats.len());
        for &(w, ws, ws2, n, y, ldy) in mats { bm.push((self.blk_w(w, ws, n, k, s)?, 0, ws2, n, y, ldy)); }
        let (a, b0) = Self::gx_args(&bm, tn);
        let f = &self.f[&gx3_name(c)];
        let mb = (m + tm - 1) / tm;
        let (k_, m_, abl) = (k as i32, m as i32, self.abl | ((self.group_m(3, k, tm, mb) as i32) << 8));
        unsafe { f.launch((mb as u32, b0 as u32, 1), (nt as u32, 1, 1), sm as u32, s.s, &mut args![a, xb, k_, m_, abl])?; }
        Ok(())
    }
    /// pack + dense for an MXFP8 GEMM from bf16 activations: the blocked path when FERRITE_GX3 handles it, else the gx path
    pub fn dense_from_bf16(&self, mats: &[(u64, u64, f32, usize, u64, usize)], x: u64, ldx: usize, k: usize, m: usize, s: &Stream) -> R<()> {
        let tmode = env_usize("FERRITE_GX3_TIME", 0);
        let tm = tmode == 1;
        let ev = if tmode > 0 { let e = (Event::new()?, Event::new()?, Event::new()?); e.0.record(s)?; Some(e) } else { None };
        let g3 = self.gx3_ready(mats, k);
        if g3 {
            let xb = self.pack_x3(x, ldx, k, m, 8, s)?;
            if let Some(e) = &ev { e.1.record(s)?; }
            self.dense3(mats, xb, k, m, s)?;
        } else {
            let (xq, xs) = self.pack_mx8(x, ldx, k, m, 0, s)?;
            if let Some(e) = &ev { e.1.record(s)?; }
            self.dense(3, mats, xq, xs, k, m, s)?;
        }
        if let (Some(e), 2) = (ev.as_ref(), tmode) {
            // in-flow timing: events kept, read after 400 calls (one sync then)
            e.2.record(s)?;
            let mut v = self.tlog.borrow_mut();
            v.push((format!("g3={g3} n={:?} k={k} m={m}", mats.iter().map(|x| x.3).collect::<Vec<_>>()), ev.unwrap()));
            if v.len() == 400 {
                s.sync()?;
                for (nm, e) in v.iter() { eprintln!("gx3 flow: {nm} pack {:.3} gemm {:.3} ms", e.1.elapsed_ms(&e.0)?, e.2.elapsed_ms(&e.1)?); }
            }
            return Ok(());
        }
        let _ = tm;
        if let Some(e) = &ev {
            e.2.record(s)?; e.2.sync()?;
            eprintln!("gx3 time: g3={g3} n={:?} k={k} m={m} pack {:.3} gemm {:.3} ms", mats.iter().map(|x| x.3).collect::<Vec<_>>(), e.1.elapsed_ms(&e.0)?, e.2.elapsed_ms(&e.1)?);
        }
        Ok(())
    }
    /// scratch buffer `idx` of at least `bytes` (grown on demand; the stream is drained before a buffer is replaced)
    /// opt-pre3: scratch buffer idx (grown with a stream sync; same pool as dense_mix_wb's ss_ia = idx 4)
    pub fn scratch(&self, idx: usize, bytes: usize, s: &Stream) -> R<u64> { self.buf(idx, bytes, s) }
    /// opt-pre3: gx_hc_fin_rinv over m rows of ss_ia [m][16][20] (deterministic tile order)
    pub fn hc_fin(&self, ss_ia: u64, m: usize, rinv_out: u64, inj_out: u64, s: &Stream) -> R<()> {
        let fin = &self.f["gx_hc_fin_rinv"];
        let m_ = m as i32 | (1 << 30);
        unsafe { fin.launch((((m + 31) / 32) as u32, 1, 1), (128, 1, 1), 0, s.s, &mut args![ss_ia, m_, rinv_out, inj_out])?; }
        Ok(())
    }
    fn buf(&self, idx: usize, bytes: usize, s: &Stream) -> R<u64> {
        let mut b = self.bufs.borrow_mut();
        if let Some(d) = &b[idx] { if d.bytes >= bytes { return Ok(d.ptr); } }
        s.sync()?;
        let d = DBuf::new(bytes.max(1 << 20))?;
        let p = d.ptr;
        b[idx] = Some(d);
        Ok(p)
    }
    /// bf16 [m][k] -> MXFP8 operand bytes (codes [m][k], scales [m][k/32])
    pub fn pack_mx8(&self, x: u64, ldx: usize, k: usize, m: usize, bi: usize, s: &Stream) -> R<(u64, u64)> {
        let (q, sc) = (self.buf(bi, m * k, s)?, self.buf(bi + 1, m * k / 32, s)?);
        let (ldx_, k_, m_) = (ldx as i32, k as i32, m as i32);
        unsafe { self.f["gx_pack_mx8"].launch((((m * k / 32 + 255) / 256) as u32, 1, 1), (256, 1, 1), 0, s.s, &mut args![x, ldx_, k_, m_, q, sc])?; }
        Ok((q, sc))
    }
    /// bf16 [m][k] -> NVFP4 operand bytes (codes [m][k/2], scales [m][k/16])
    pub fn pack_nv4(&self, x: u64, ldx: usize, k: usize, m: usize, bi: usize, s: &Stream) -> R<(u64, u64)> {
        let (q, sc) = (self.buf(bi, m * k / 2, s)?, self.buf(bi + 1, m * k / 16, s)?);
        let (ldx_, k_, m_) = (ldx as i32, k as i32, m as i32);
        unsafe { self.f["gx_pack_nv4"].launch((((m * k / 16 + 255) / 256) as u32, 1, 1), (256, 1, 1), 0, s.s, &mut args![x, ldx_, k_, m_, q, sc])?; }
        Ok((q, sc))
    }
    fn stage_bytes(fl: usize, tn: usize, tm: usize) -> usize { (tn + tm) * 144 + (tn + tm) * match fl { 3 => 4, 1 => 16, _ => 0 } }
    /// dense GEMM on prepacked operands (fl 3 MXFP8, 1 NVFP4, 0 BF16), no split-K. mats: (w, scales, ws2, n, y, ldy)
    pub fn dense(&self, fl: usize, mats: &[(u64, u64, f32, usize, u64, usize)], xq: u64, xs: u64, k: usize, m: usize, s: &Stream) -> R<()> {
        assert!(mats.len() <= 4);
        let v2 = self.gx2.get();
        if fl == 3 && v2 != 0 && k % 128 == 0 {
            let c = GX2_CFG[(v2 - 1).min(GX2_CFG.len() - 1)];
            let (tn, tm, nt, sm) = gx2_geo(c);
            if mats.iter().all(|mm| mm.3 % tn == 0) {
                let (a, b0) = Self::gx_args(mats, tn);
                let f = &self.f[&gx2_name(c)];
                let mb = (m + tm - 1) / tm;
                let (k_, m_, abl) = (k as i32, m as i32, self.abl | ((self.group_m(fl, k, tm, mb) as i32) << 8));
                unsafe { f.launch((mb as u32, b0 as u32, 1), (nt as u32, 1, 1), sm as u32, s.s, &mut args![a, xq, xs, k_, m_, abl])?; }
                return Ok(());
            }
        }
        let (nr, nt, ct, wt) = self.d_geo;
        let (tn, tm) = (16 * nr * wt, 8 * ct * nt);
        let (a, b0) = Self::gx_args(mats, tn);
        let f = self.f.get(&format!("gx_dense_f{fl}_r{nr}_t{nt}_c{ct}_w{wt}_s2")).ok_or("gx: no such dense tile config")?;
        let sm = (2 * Self::stage_bytes(fl, tn, tm)).max(tm * tn * 4);
        let mb = (m + tm - 1) / tm;
        let (k_, m_, abl) = (k as i32, m as i32, self.abl | ((self.group_m(fl, k, tm, mb) as i32) << 8) | if self.pdl_late { 64 } else { 0 });
        unsafe { f.launch((mb as u32, b0 as u32, 1), ((32 * nr * nt) as u32, 1, 1), sm as u32, s.s, &mut args![a, xq, xs, k_, m_, abl])?; }
        Ok(())
    }
    /// pf-gdn FERRITE_GDN_ZP: GDN z GEMM (MXFP8, default 128x128 tiles) whose epilogue is hcf_gpost_pack: y [m][4096] bf16,
    /// norm weights nw [128] -> MXFP8 operand (oq [m][4096], os [m][128]); z itself is never stored. None = geometry unsupported.
    pub fn dense_zpost(&self, w: u64, ws: u64, ws2: f32, n: usize, xq: u64, xs: u64, k: usize, m: usize, y: u64, nw: u64, oq: u64, os: u64, s: &Stream) -> R<bool> {
        if self.d_geo != (4, 2, 8, 2) || n % 128 != 0 { return Ok(false); }
        let (tn, tm) = (128usize, 128usize);
        let (a, b0) = Self::gx_args(&[(w, ws, ws2, n, 0, 0)], tn);
        let f = self.f.get("gx_dense_zpost_f3_r4_t2_c8_w2_s2").ok_or("gx: no zpost kernel")?;
        let sm = (2 * Self::stage_bytes(3, tn, tm)).max(tm * tn * 4);
        let mb = (m + tm - 1) / tm;
        let (k_, m_, abl) = (k as i32, m as i32, self.abl | ((self.group_m(3, k, tm, mb) as i32) << 8) | if self.pdl_late { 64 } else { 0 });
        unsafe { f.launch((mb as u32, b0 as u32, 1), (256, 1, 1), sm as u32, s.s, &mut args![a, xq, xs, k_, m_, abl, y, nw, oq, os])?; }
        Ok(true)
    }
    /// L2 group height (token tiles) for the dense block order; 0 = kernel default (8)
    fn group_m(&self, fl: usize, k: usize, tm: usize, mb: usize) -> usize {
        if self.gm_mib > 0 {
            let row = match fl { 3 => k + k / 32, 1 => k / 2 + k / 16, _ => 2 * k };
            return ((self.gm_mib << 20) / (tm * row)).clamp(1, mb.clamp(1, 255));
        }
        self.gm
    }
    fn gx_args(mats: &[(u64, u64, f32, usize, u64, usize)], tn: usize) -> (GxArgs, usize) {
        let mut a = GxArgs { m: [GxMat::default(); 4], nmat: mats.len() as i32, pad: 0 };
        let mut b0 = 0usize;
        for (i, &(w, ws, ws2, n, y, ldy)) in mats.iter().enumerate() {
            a.m[i] = GxMat { w, s: ws, y, ws2, n: n as i32, ldy: enc_ldy(ldy), b0: b0 as i32 };
            b0 += (n + tn - 1) / tn;
        }
        (a, b0)
    }
    /// MXFP8 weights, bf16 activations quantised in the CTA, 256-row x 64-token tiles (N <= 256: X is read once)
    pub fn dense_xq(&self, mats: &[(u64, u64, f32, usize, u64, usize)], x: u64, ldx: usize, k: usize, m: usize, s: &Stream) -> R<()> {
        let (tn, tm) = (256, 64);
        let (a, b0) = Self::gx_args(mats, tn);
        let f = self.f.get(&format!("gx_dense_xq_r16_t1_c8_p{}", self.xq_pd)).ok_or("gx: no such xq prefetch distance")?;
        let sm = (2 * Self::stage_bytes(3, tn, tm)).max(tm * tn * 4);
        let (ldx_, k_, m_, abl) = (ldx as i32, k as i32, m as i32, self.abl);
        unsafe { f.launch((((m + tm - 1) / tm) as u32, b0 as u32, 1), (512, 1, 1), sm as u32, s.s, &mut args![a, x, ldx_, k_, m_, abl])?; }
        Ok(())
    }
    /// FERRITE_MEMX bit 1: dense_xq whose activation is rebuilt from h [m][k] (bf16), rinv [m][4] and the norm weights nw [k]
    pub fn dense_xqh(&self, mats: &[(u64, u64, f32, usize, u64, usize)], h: u64, rinv: u64, nw: u64, k: usize, m: usize, s: &Stream) -> R<()> {
        // FERRITE_HCDN2 (default 0): register-prefetched variant gx_dense_xqh2 (bit-identical); value = 1 + index into XQH2_CFG
        let v2 = self.xqh_v.get();
        if v2 != 0 && m > 768 && m <= env_usize("FERRITE_HCDN2_MAXM", 1024) {
            let (nr, ct, wt, st) = XQH2_CFG[(v2 - 1).min(XQH2_CFG.len() - 1)];
            let (tn, tm, nt) = (16 * nr * wt, 8 * ct, 32 * nr);
            let (a, b0) = Self::gx_args(mats, tn);
            let f = &self.f[&format!("gx_dense_xqh2_r{nr}_c{ct}_w{wt}_s{st}")];
            let sm = (st * Self::stage_bytes(3, tn, tm)).max(tm * tn * 4) + tm * 16;
            let (k_, m_) = (k as i32, m as i32);
            unsafe { f.launch((((m + tm - 1) / tm) as u32, b0 as u32, 1), (nt as u32, 1, 1), sm as u32, s.s, &mut args![a, h, rinv, nw, k_, m_])?; }
            return Ok(());
        }
        if m <= 768 {
            let (tn, tm) = (64, 16);
            let (a, b0) = Self::gx_args(mats, tn);
            let f = &self.f["gx_dense_xqh_r4_t1_c2"];
            let sm = (2 * Self::stage_bytes(3, tn, tm)).max(tm * tn * 4) + 512 + tm * 16;
            let (k_, m_) = (k as i32, m as i32);
            unsafe { f.launch((((m + tm - 1) / tm) as u32, b0 as u32, 1), (128, 1, 1), sm as u32, s.s, &mut args![a, h, rinv, nw, k_, m_])?; }
            return Ok(());
        }
        if m <= 2048 || env_bool("FERRITE_HC_XQH8", true) {
            let (tn, tm) = (128, 32);
            let (a, b0) = Self::gx_args(mats, tn);
            let f = &self.f["gx_dense_xqh_r8_t1_c4"];
            let sm = (2 * Self::stage_bytes(3, tn, tm)).max(tm * tn * 4) + 512 + tm * 16;
            let (k_, m_) = (k as i32, m as i32);
            unsafe { f.launch((((m + tm - 1) / tm) as u32, b0 as u32, 1), (256, 1, 1), sm as u32, s.s, &mut args![a, h, rinv, nw, k_, m_])?; }
            return Ok(());
        }
        let (tn, tm) = (256, 64);
        let (a, b0) = Self::gx_args(mats, tn);
        let f = &self.f["gx_dense_xqh_r16_t1_c8"];
        let sm = (2 * Self::stage_bytes(3, tn, tm)).max(tm * tn * 4) + 512 + tm * 16;
        let (k_, m_) = (k as i32, m as i32);
        unsafe { f.launch((((m + tm - 1) / tm) as u32, b0 as u32, 1), (512, 1, 1), sm as u32, s.s, &mut args![a, h, rinv, nw, k_, m_])?; }
        Ok(())
    }
    /// Fused MXFP8 (fl=3) or NVFP4 (fl=1) mix_out GEMM + HC branch writeback + RMSNorm rinv & next_inj (zero branch DRAM traffic!)
    #[allow(clippy::too_many_arguments)]
    pub fn dense_mix_wb(&self, fl: usize, w: u64, ws: u64, ws2: f32, xq: u64, xs: u64, k: usize, m: usize,
                        h: u64, prev_inj: u64, nw: u64, inj_w: u64, rinv_out: u64, inj_out: u64, s: &Stream) -> R<()> {
        let det = env_bool("FERRITE_MIXWB_DET", true);
        let ss_ia = self.buf(4, m * 20 * 4 * if det { 16 } else { 1 }, s)?;
        if !det { cuda::zero_async(ss_ia, m * 20 * 4, s)?; }
        // FERRITE_MIXWB_PF=1 (default off): the MXFP8 kernel prefetches its h tile into L2 during the mainloop (bit-identical)
        let pf = env_bool("FERRITE_MIXWB_PF", false);
        let f = &self.f[if fl == 1 { "gx_dense_mix_wb_f1" } else if pf { "gx_dense_mix_wb_f3_pf" } else { "gx_dense_mix_wb_f3" }];
        let sm = (2 * Self::stage_bytes(fl, 128, 128)).max(128 * 128 * 4);
        let (k_, m_) = (k as i32, m as i32 | if det { 1 << 30 } else { 0 });
        unsafe { f.launch((((m + 127) / 128) as u32, (2048 / 128) as u32, 1), (256, 1, 1), sm as u32, s.s,
            &mut args![w, ws, ws2, xq, xs, k_, m_, h, prev_inj, nw, inj_w, ss_ia])?; }
        let fin = &self.f["gx_hc_fin_rinv"];
        unsafe { fin.launch((((m + 31) / 32) as u32, 1, 1), (128, 1, 1), 0, s.s, &mut args![ss_ia, m_, rinv_out, inj_out])?; }
        Ok(())
    }
    pub fn moe_chunk(&self) -> usize { 8 * self.moe_geo.0 * self.moe_geo.1 }
    pub fn moe(&self, gu: bool, ep: u64, ent: u64, nexp: u64, prs: u64, xq: u64, xs: u64, y: u64, bfo: i32, ny: u32, s: &Stream) -> R<()> {
        let (nt, ct) = self.moe_geo;
        let tm = 8 * nt * ct;
        let f = self.f.get(&format!("gx_moe_g{}_t{nt}_c{ct}_s2", gu as i32)).ok_or("gx: no such moe tile config")?;
        let sm = (2 * Self::stage_bytes(1, 128, tm)).max(tm * 128 * 4);
        let nb = (if gu { 1024 } else { 2048 } / 128) as u32;
        let pf = self.moe_pf as i32;
        unsafe { f.launch((nb, ny, 1), ((256 * nt) as u32, 1, 1), sm as u32, s.s, &mut args![ep, ent, nexp, prs, xq, xs, y, bfo, pf])?; }
        Ok(())
    }
    /// Fused Gate+Up+SiLU+NVFP4 MoE: writes prepacked NVFP4 Xq_out/Xs_out directly into bufs[4..5] (zero gu_out/eact/pack_nv4!)
    pub fn moe_gu_sw_nv4(&self, ep: u64, ent: u64, nexp: u64, prs: u64, xq: u64, xs: u64, m: usize, ny: u32, s: &Stream) -> R<(u64, u64)> {
        let (nt, ct) = self.moe_geo;
        let tm = 8 * nt * ct;
        let f = self.f.get(&format!("gx_moe_gu_sw_nv4_t{nt}_c{ct}_s2")).ok_or("gx: no such moe_gu_sw_nv4 tile config")?;
        let sm = (2 * Self::stage_bytes(1, 128, tm)).max(tm * 128 * 4);
        let xq_out = self.buf(4, m * 2048, s)?;
        let xs_out = self.buf(5, m * 256, s)?;
        let pf = self.moe_pf as i32;
        unsafe { f.launch((8, ny, 1), ((256 * nt) as u32, 1, 1), sm as u32, s.s, &mut args![ep, ent, nexp, prs, xq, xs, xq_out, xs_out, pf])?; }
        Ok((xq_out, xs_out))
    }

    pub fn roof(&self, fl: usize, ct: usize, blocks: u32, threads: u32, it: i32, mode: i32, stride: i32, out: u64, s: &Stream) -> R<()> {
        let f = &self.f[&format!("gx_roof_f{fl}_c{ct}")];
        let sm = ((threads as usize / 32) * 16 + 8 * ct) * stride as usize;
        unsafe { f.launch((blocks, 1, 1), (threads, 1, 1), sm as u32, s.s, &mut args![it, mode, stride, out])?; }
        Ok(())
    }
}

fn pt_stage(fmt: usize, r: usize) -> usize {
    let ki = 4 * r;
    let (wrb, srb) = match fmt { 0 => (2 * ki, 0), 1 => (ki / 2, ki / 16), _ => (ki, ki / 32) };
    128 * wrb + 128 * srb + 64 * (ki + 8) * 2
}
fn pt_stages(fmt: usize, r: usize, want: usize) -> usize {
    let mut st = want.min(3);
    while st > 2 && st * pt_stage(fmt, r) > 101376 { st -= 1; }
    st
}
fn mx8_pt_stage(r: usize) -> usize {
    let ki = 4 * r;
    128 * ki + 128 * 4 + 64 * (ki + 16) + 64 * 4
}
fn mx8_pt_stages(r: usize, want: usize) -> usize {
    let mut st = want.min(3);
    while st > 2 && st * mx8_pt_stage(r) > 101376 { st -= 1; }
    st
}
fn pmoe4_smem(st: usize) -> usize {
    // BR=128, R=32, KI=128, TOK=32, TS=40, XS=160 -> 8192 + 1024 + 10240 = 19456 B/stage
    st * (128 * 64 + 128 * 8 + 32 * 4 * (32 + 8) * 2)
}
fn pmoe2_smem(st: usize) -> usize {
    // BR=128, R=32, KI=128, TOK=32, TS=40, XS=160 -> 4096 + 2048 + 10240 = 16384 B/stage (-33% weight smem!)
    st * (128 * 32 + 128 * 16 + 32 * 4 * (32 + 8) * 2)
}
fn pmoe4_nv_smem(st: usize) -> usize {
    // BR=128, WRB=64, SRB=8, TOK=32, XQS=72 -> 8192 + 1024 + 2304 + 256 = 11776 B/stage
    st * (128 * 64 + 128 * 8 + 32 * 72 + 32 * 8)
}
/// FERRITE_ROWINV (default 1): row-shape-invariant decode numerics; 0 = the previous kernel selection by row count.
pub fn rowinv() -> bool { env_bool("FERRITE_ROWINV", true) }
/// opt-dec2 FERRITE_SMALLM32=1 (default off): passes of exactly 32 rows stay on the small-M kernel families (coalesced dense,
/// SFF experts, split attention, head screen) instead of switching to the tiled/prefill families at 32 rows. The single-slot
/// warp projections keep their 31-row limit (their 32-row variant is slower than the coalesced kernels).
pub fn smallm32() -> bool { static V: OnceLock<bool> = OnceLock::new(); *V.get_or_init(|| env_bool("FERRITE_SMALLM32", false)) }
/// first row count that uses the tiled/prefill kernel families (32, or 33 with FERRITE_SMALLM32)
pub fn tiled_from() -> usize { if smallm32() { 33 } else { 32 } }
fn warp_mb(m: usize) -> usize { if m <= 1 { 1 } else if m <= 4 { 4 } else if m <= 8 { 8 } else if m <= 12 { 12 } else if m <= 16 { 16 } else if m <= 24 { 24 } else { 32 } }
fn ct_of(m: usize) -> usize { if m <= 8 { 1 } else if m <= 16 { 2 } else if m <= 32 { 4 } else { 8 } }
/// shared memory of tc_mxf8_upmix_x4 (UX4_SMEM in tcg.cu)
pub const UX4_SMEM: u32 = (128 * 272 + 128 * 8 + 256 + 2 * (64 * 272 + 64 * 8) + 64 * 4 * 32 * 2 + 64 * 4 * 4 + 64 * 32 * 2) as u32;
/// gx_dense_xqh2 configs (warp row groups, token fragments, row fragments, stages)
/// pf-dense FERRITE_GX2 (default 0 = off): gx_dense2 configs (NWR, NWC, CT, WT, KB, stages, CTAs/SM, ldmatrix); value = 1 + index.
/// Used for every prefill MXFP8 GEMM that goes through Gx::dense (GDN qkv+z, attention q/k/v, mixer out, shared expert). Bit-identical.
pub const GX2_CFG: [(usize, usize, usize, usize, usize, usize, usize, usize); 10] = [
    (4, 2, 8, 2, 128, 2, 1, 0), (4, 2, 8, 2, 128, 2, 1, 1), (4, 2, 8, 2, 64, 2, 2, 0), (4, 2, 8, 2, 64, 2, 2, 1), (4, 2, 8, 2, 64, 3, 1, 1),
    (4, 2, 8, 2, 64, 4, 1, 1), (8, 2, 8, 2, 64, 3, 1, 0), (8, 2, 8, 2, 64, 3, 1, 1), (4, 4, 8, 2, 64, 3, 1, 1), (8, 1, 8, 2, 64, 3, 1, 1)];
fn gx2_name(c: (usize, usize, usize, usize, usize, usize, usize, usize)) -> String {
    format!("gx_dense2_r{}_t{}_c{}_w{}_k{}_s{}_b{}_l{}", c.0, c.1, c.2, c.3, c.4, c.5, c.6, c.7)
}
/// (tile rows, tile tokens, threads, dynamic smem bytes)
fn gx2_geo(c: (usize, usize, usize, usize, usize, usize, usize, usize)) -> (usize, usize, usize, usize) {
    let (nr, nc, ct, wt, kb, st) = (c.0, c.1, c.2, c.3, c.4, c.5);
    let (tn, tm) = (16 * nr * wt, 8 * ct * nc);
    let ring = st * ((tn + tm) * (kb + 16) + (tn + tm) * 4);
    (tn, tm, 32 * nr * nc, ring.max(tn * 8 * ct * 4))
}
/// pf-dense FERRITE_GX3 configs (NWR, NWC, CT, WT, stages, CTAs/SM); value = 1 + index. Tile rows 16*NWR*WT, tokens 128.
/// configs 11..13: the same with slot release by an "empty" mbarrier per stage (name suffix _e; minb + 100 marks them)
pub const GX3_CFG: [(usize, usize, usize, usize, usize, usize); 13] = [(4, 2, 8, 2, 4, 1), (4, 2, 8, 2, 5, 1), (4, 2, 8, 2, 2, 2), (8, 2, 8, 2, 3, 1), (4, 2, 8, 2, 3, 1), (8, 2, 8, 2, 2, 1),
    (2, 2, 8, 4, 2, 2), (4, 2, 8, 4, 3, 1), (4, 2, 8, 4, 2, 1), (2, 2, 8, 4, 3, 2), (4, 2, 8, 2, 2, 102), (4, 2, 8, 2, 4, 101), (2, 2, 8, 4, 2, 102)];
fn gx3_name(c: (usize, usize, usize, usize, usize, usize)) -> String { format!("gx_dense3_r{}_t{}_c{}_w{}_s{}_b{}{}", c.0, c.1, c.2, c.3, c.4, c.5 % 100, if c.5 >= 100 { "_e" } else { "" }) }
/// (tile rows, tile tokens, threads, dynamic smem)
fn gx3_geo(c: (usize, usize, usize, usize, usize, usize)) -> (usize, usize, usize, usize) {
    let (tn, tm) = (16 * c.0 * c.3, 8 * c.2 * c.1);
    let ring = c.4 * (tn / 128 + 1) * 8448;
    (tn, tm, 32 * c.0 * c.1, ring.max(tn * 8 * c.2 * 4))
}
pub const XQH2_CFG: [(usize, usize, usize, usize); 9] = [(8, 4, 1, 2), (8, 4, 1, 3), (4, 2, 1, 2), (4, 2, 1, 3), (8, 8, 1, 2), (4, 8, 2, 2), (16, 4, 1, 2), (8, 8, 2, 2), (4, 4, 2, 2)];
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

impl Tc {
    pub fn load() -> R<Tc> {
        let m = Module::load(cuda::cubin("tcg"))?;
        // opt-dec: FERRITE_PF bit mask (kernels/tcg.cu g_pf): L2 bulk prefetch of the GEMV weight slab before PDL_WAIT (default off)
        let pf = env_usize("FERRITE_PF", 0);
        if pf != 0 { m.set_global_i32("g_pf", pf as i32)?; }
        let mut f = HashMap::new();
        for fm in [0usize, 1, 3] {
            for r in [16usize, 32] {
                for ct in [1usize, 2, 4, 8] {
                    let n = format!("tc_dense_f{fm}_r{r}_c{ct}"); f.insert(n.clone(), m.func(&n)?);
                    let n = format!("tc_multi_f{fm}_r{r}_c{ct}"); f.insert(n.clone(), m.func(&n)?);
                }
                for k in ["tiled", "tmulti", "tki"] {
                    let n = format!("tc_{k}_f{fm}_r{r}"); f.insert(n.clone(), m.func(&n)?);
                }
            }
        }
        for (fm, r, st) in [(0, 16, 2), (0, 16, 3), (0, 32, 2), (1, 16, 2), (1, 16, 3), (1, 32, 2), (1, 32, 3), (3, 16, 2), (3, 16, 3), (3, 32, 2), (3, 32, 3)] {
            for k in ["ptiled", "ptki", "ptmulti"] {
                let n = format!("tc_{k}_f{fm}_r{r}_s{st}");
                let fx = m.func(&n)?;
                let by = st * pt_stage(fm, r);
                if by <= 101376 {
                    if by > 48 * 1024 { fx.set_max_dyn_smem(by as i32)?; }
                    f.insert(n, fx);
                }
            }
        }
        for r in [16usize, 32] {
            for ct in [1usize, 2, 4, 8] {
                for k in ["dense", "multi"] {
                    let n = format!("tc_mxf8_{k}_r{r}_c{ct}"); f.insert(n.clone(), m.func(&n)?);
                }
            }
            for st in [2usize, 3] {
                let by = st * mx8_pt_stage(r);
                if by <= 101376 {
                    for k in ["ptiled", "ptki", "ptmulti"] {
                        let n = format!("tc_mxf8_{k}_r{r}_s{st}");
                        let fx = m.func(&n)?;
                        if by > 48 * 1024 { fx.set_max_dyn_smem(by as i32)?; }
                        f.insert(n, fx);
                    }
                }
            }
        }
        for n in ["tc_upmix_f0_r16", "tc_upmix_f3_r16", "tc_mxf8_upmix_r16_s2", "tc_mxf8_upmix_x1", "tc_mxf8_upmix_x2", "tc_mxf8_upmix_x3", "tc_csm_upmix_mx8_c1", "tc_csm_upmix_mx8_c2", "tc_tmoe4_g1", "tc_tmoe4_g0", "tc_pmoe4_nv_sw_t64_s2", "tc_pmoe4_nv_sw_t128_s2", "tc_pmoe4_nv_g0_t64_s2", "tc_pmoe4_nv_g0_t128_s2", "tc_pmoe4_nv_dn_acc_t64_s2", "tc_warp_moe4_gu_sw_c1", "tc_warp_moe4_gu_sw_c8", "tc_warp_moe4_dn_c1", "tc_warp_moe4_dn_c8", "tc_warp_moe_sf4d5_gu_sw_c1", "tc_warp_moe_sf4d5_gu_sw_c8", "tc_warp_moe_sf4d6_gu_sw_c1", "tc_warp_moe_sf4d6_gu_sw_c8", "tc_warp_moe_sf4d5_dn_h32_c1", "tc_warp_moe_sf4d5_dn_h32_c8", "tc_warp_moe_sf4d6_dn_h32_c1", "tc_warp_moe_sf4d6_dn_h32_c8", "tc_warp_moe_sf4d5_dn_c1", "tc_warp_moe_sf4d5_dn_c8", "tc_warp_moe_sf4d6_dn_c1", "tc_warp_moe_sf4d6_dn_c8", "tc_moe_sf4d5_dn_h32", "tc_moe_sf4d6_dn_h32", "tc_moe_sf4d5_dn", "tc_moe_sf4d6_dn", "tc_pmoe_sf4d5_g1", "tc_pmoe_sf4d5_g0", "tc_pmoe_sf4d6_g1", "tc_pmoe_sf4d6_g0", "tc_sfk_gu_nt1", "tc_sfk_gu_nt2", "tc_sfk_gu_nt3", "tc_sfk_gu_nt4", "tc_sfk_dn_nt1", "tc_sfk_dn_nt2", "tc_sfk_dn_nt3", "tc_sfk_dn_nt4", "sfk_init_lut", "tc_sfp_gu_nt1", "tc_sfp_gu_nt2", "tc_sfp_gu_nt3", "tc_sfp_gu_nt4", "tc_sfp_dn_nt1", "tc_sfp_dn_nt2", "tc_sfp_dn_nt3", "tc_sfp_dn_nt4", "tc_sff_nt1", "tc_sff_nt2", "tc_sff_nt3", "tc_sff_nt4", "tc_sff2_nt1", "tc_sff2_nt2", "tc_sff2_nt3", "tc_sff2_nt4", "tc_sff3_nt1", "tc_sff3_nt2", "tc_sff3_nt3", "tc_sff3_nt4", "tc_pmq_sf4d6_g1", "tc_pmq_sf4d6_g0", "tc_pmq_sf4d6_g1_sw", "tc_pmq_dn_r4", "tc_csm_mx8_c1", "tc_csm_mx8_c2", "tc_csm_mx8_b64_c1", "tc_csm_mx8_b64_c2", "tc_csm_mx8_multi_c1", "tc_csm_mx8_multi_c2", "tc_csm_mx8_b64_multi_c1", "tc_csm_mx8_b64_multi_c2", "tc_csm_fp4_c1", "tc_csm_fp4_c2", "tc_csm_fp4_multi_c1", "tc_csm_fp4_multi_c2", "tc_pmoe_sf4d5_g1_pf", "tc_pmoe_sf4d5_g0_pf", "tc_pmoe_sf4d6_g1_pf", "tc_pmoe_sf4d6_g0_pf", "tc_pmoe_sf4d5_g1_t128", "tc_pmoe_sf4d5_g0_t128", "tc_pmoe_sf4d6_g1_t128", "tc_pmoe_sf4d6_g0_t128", "tc_pmoe_sf4d5_g1_pf_t128", "tc_pmoe_sf4d5_g0_pf_t128", "tc_pmoe_sf4d6_g1_pf_t128", "tc_pmoe_sf4d6_g0_pf_t128"] {
            f.insert(n.into(), m.func(n)?);
        }
        { let fx = m.func("tc_mxf8_upmix_x4")?; fx.set_max_dyn_smem(UX4_SMEM as i32)?; f.insert("tc_mxf8_upmix_x4".into(), fx); }
        for mm in [1usize, 4, 8, 12, 16, 24, 32] {
            let nm = format!("tc_warp_multi_mix_m{mm}"); f.insert(nm.clone(), m.func(&nm)?);
            for fm in [0usize, 1, 3] {
                let nd = format!("tc_warp_dense_f{fm}_m{mm}"); f.insert(nd.clone(), m.func(&nd)?);
            }
        }
        for ct in [1usize, 2, 4, 8] {
            let nm = format!("tc_multi_mix_r32_c{ct}"); f.insert(nm.clone(), m.func(&nm)?);
            for fm in [0usize, 3] {
                let nu = format!("tc_upmix_f{fm}_c{ct}"); f.insert(nu.clone(), m.func(&nu)?);
            }
        }
        // opt-dec2 FERRITE_COAL_XB=1 (default off): the 2-tile coalesced kernels (9-16 rows) issue every token tile's X loads before
        // their mma chain (bit-identical; kernels *_xb_* in tcg.cu); registered under the usual names so every caller uses them
        let xb = env_bool("FERRITE_COAL_XB", false);
        for ct in [1usize, 2, 4] {
            let x = if xb && ct == 2 { "_xb" } else { "" }; // 4-tile _xb variants measured slower (multi_mix_xb_c4 spills)
            let nm = format!("tc_coal_multi_mix_c{ct}"); f.insert(nm, m.func(&format!("tc_coal_multi_mix{x}_c{ct}"))?);
            let nu = format!("tc_coal_upmix_f3_c{ct}"); f.insert(nu, m.func(&format!("tc_coal_upmix{x}_f3_c{ct}"))?);
            for fm in [0usize, 1, 3, 4] {
                let nd = format!("tc_coal_dense_f{fm}_c{ct}"); f.insert(nd, m.func(&format!("tc_coal_dense{x}_f{fm}_c{ct}"))?);
            }
        }
        for gu in [0, 1] {
            for st in [2usize, 3] {
                let n = format!("tc_pmoe4_g{gu}_s{st}");
                let fx = m.func(&n)?;
                let by = pmoe4_smem(st);
                if by > 48 * 1024 { fx.set_max_dyn_smem(by as i32)?; }
                f.insert(n, fx);
                let nn = format!("tc_pmoe4_nv_g{gu}_s{st}");
                let fnv = m.func(&nn)?;
                let bynv = pmoe4_nv_smem(st);
                if bynv > 48 * 1024 { fnv.set_max_dyn_smem(bynv as i32)?; }
                f.insert(nn, fnv);
                if gu == 1 {
                    let nsw = format!("tc_pmoe4_nv_sw_s{st}");
                    let fsw = m.func(&nsw)?;
                    if bynv > 48 * 1024 { fsw.set_max_dyn_smem(bynv as i32)?; }
                    f.insert(nsw, fsw);
                }
                let n2 = format!("tc_pmoe2_g{gu}_s{st}");
                let f2 = m.func(&n2)?;
                let by2 = pmoe2_smem(st);
                if by2 >= 40 * 1024 { f2.set_max_dyn_smem(by2 as i32)?; }
                f.insert(n2, f2);
            }
            for ct in [1, 2, 4] {
                for wt in [1, 2] {
                    let n = format!("tc_moe4_g{gu}_c{ct}_w{wt}"); f.insert(n.clone(), m.func(&n)?);
                    let n2 = format!("tc_moe2_g{gu}_c{ct}_w{wt}"); f.insert(n2.clone(), m.func(&n2)?);
                }
                let n0 = format!("tc_moe0_g{gu}_c{ct}"); f.insert(n0.clone(), m.func(&n0)?);
            }
        }
        let group = m.func("moe_group")?; group.set_max_dyn_smem(64 * 1024)?;
        let group_c = m.func("moe_group_c")?; group_c.set_max_dyn_smem(64 * 1024)?;
        let group2 = if env_bool("FERRITE_MOE_GROUP2", true) { Some(m.func("moe_group2")?) } else { None };
        let (gath, scat) = (m.func("gather_bytes")?, m.func("scatter_bytes")?);
        let mb = Module::load(cuda::cubin("fwdb"))?;
        let skred = mb.func("splitk_reduce")?;
        let skred_hc_act = mb.func("splitk_reduce_hc_act")?;
        // SFP smem: LUT 8 KB + gu 2 x 43,008 B slots / dn 3 x 29,824 B slots (+ meta + mbarriers); see kernels/tcg.cu
        for nt in 1..=4 {
            f[&format!("tc_sfp_gu_nt{nt}")].set_max_dyn_smem(SFP_GU_SMEM as i32)?;
            f[&format!("tc_sfp_dn_nt{nt}")].set_max_dyn_smem(SFP_DN_SMEM as i32)?;
            f[&format!("tc_sff_nt{nt}")].set_max_dyn_smem(SFP_GU_SMEM.max(SFP_DN_SMEM) as i32)?;
            f[&format!("tc_sff2_nt{nt}")].set_max_dyn_smem(SFP_GU_SMEM as i32)?;
            f[&format!("tc_sff3_nt{nt}")].set_max_dyn_smem(SFP_GU_SMEM as i32)?;
        }
        // pf-exp FERRITE_PFX (kernels/pfx.cuh): exact SF4D64 prefill experts with half-stripe weight staging
        for nw in [8u32, 16] {
            for k in ["pfx_gu_sw_w", "pfx_dn_w"] {
                let n = format!("{k}{nw}"); let fx = m.func(&n)?; fx.set_max_dyn_smem(pfx_smem(nw) as i32)?; f.insert(n, fx);
            }
        }
        let sff_done = { let d = DBuf::new(4096)?; d.zero()?; d };
        let tc = Tc {
            _m: m, f, group, group_c, group2,
            pipe: env_usize("FERRITE_MOE_PIPE", 2),
            tpipe: env_usize("FERRITE_TC_PIPE", 2),
            bf16out: env_bool("FERRITE_MOE_BF16", true),
            dn_bf: 0, dn_bf_buf: None,
            hcx: env_usize("FERRITE_HCX", HCX_DEFAULT),
            balance: env_bool("FERRITE_MOE_BALANCE", true),
            gath, scat, skred, skred_hc_act, _mb: mb,
            target_blocks: env_usize("FERRITE_TC_BLOCKS", 192),
            min_it: env_usize("FERRITE_TC_MINIT", 1),
            skp_bytes: 16 << 20,
            plan_free: env_bool("FERRITE_TC_PLANFREE", false),
            wt_gu: env_usize("FERRITE_TC_WTGU", 1),
            wt_dn: env_usize("FERRITE_TC_WTDN", 1),
            tiled_min: if env_bool("FERRITE_TC_TILED", true) { env_usize("FERRITE_TC_TILED_MIN", tiled_from()) } else { usize::MAX },
            tiled_nmin: env_usize("FERRITE_TC_TILED_NMIN", 256),
            ksinline: env_bool("FERRITE_TC_KSINLINE", true),
            mx8_mma_min: if env_bool("FERRITE_MX8_MMA", true) { env_usize("FERRITE_MX8_MMA_MIN", tiled_from()) } else { usize::MAX },
            moe_nvf4_mma: env_bool("FERRITE_MOE_NVF4_MMA", true),
            warp_maxm: env_usize("FERRITE_WARP_MAXM", 6),
            warp_w_maxm: env_usize("FERRITE_WARP_W_MAXM", if rowinv() { 31 } else { env_usize("FERRITE_WARP_MAXM", 6) }).min(32),
            warp_t_maxm: env_usize("FERRITE_WARP_T_MAXM", if rowinv() { 0 } else { env_usize("FERRITE_WARP_MAXM", 6) }).min(32),
            warp_sub: env_usize("FERRITE_WARP_SUB", if rowinv() { 8 } else { 32 }).clamp(1, 32),
            cls: std::cell::Cell::new(0),
            warp_moe_maxm: env_usize("FERRITE_WARP_MOE_MAXM", if rowinv() { tiled_from() - 1 } else { 16 }),
            moe_chunk_ovr: { let c = env_usize("FERRITE_MOE_CHUNK", 0); if c == 0 { 0 } else { c.max(16) } },
            pmoe_pf: env_bool("FERRITE_PMOE_PF", false),
            pmoe_t128: env_bool("FERRITE_PMOE_T128", false),
            sfk: env_bool("FERRITE_SF4D_K", false) || env_bool("FERRITE_SF4D_P", false),
            sfp: env_bool("FERRITE_SF4D_P", false),
            sfp_mask: env_usize("FERRITE_SFP_MASK", 3),
            upmix4: std::cell::Cell::new(env_usize("FERRITE_UPMIX4", 0)),
            pmoe_p: env_bool("FERRITE_PMOE_P", false),
            pfx: env_usize("FERRITE_PFX", 0),
            sfp_grid: {
                let d = Device::open(0)?;
                env_usize("FERRITE_SFP_GRID", d.attr(crate::cuda::attr::SM_COUNT).max(1) as usize) as u32
            },
            warp_moe_dn_maxm: env_usize("FERRITE_WARP_MOE_DN_MAXM", if rowinv() { 0 } else { 1 }),
            // 17 = CSM kernels off: on GB10 the plain small-M path is 2-3 ms per pass faster for 7..16 rows (single-slot verify
            // 8 rows 25.2 -> 22.4 ms, 8 slots x 1 row 28.8 -> 26.6 ms; measured 2026-12-13). 7 restores them.
            csm_mx8_min: env_usize("FERRITE_CSM_MX8_MIN", 17),
            csm_mx8_max: env_usize("FERRITE_CSM_MX8_MAX", 16),
            csm_b64: env_bool("FERRITE_CSM_B64", false),
            coal_dense: env_bool("FERRITE_COAL_DENSE", true),
            sff: env_usize("FERRITE_SFF", 0) != 0, sff_mode: env_usize("FERRITE_SFF", 0), sff_done,
            gx: Gx::load()?,
        };
        tc.sfk_init()?;
        Ok(tc)
    }

    fn wmax(&self) -> usize { match self.cls.get() { 1 => self.warp_w_maxm, 2 => self.warp_t_maxm, _ => self.warp_maxm } }
    pub fn plan(&self, fmt: usize, n: usize, k: usize, cap_m: usize) -> (usize, usize) {
        self.plan_m(fmt, n, k, 1, cap_m, false)
    }
    pub fn plan_m(&self, fmt: usize, n: usize, k: usize, m: usize, cap_m: usize, tiled: bool) -> (usize, usize) {
        let r = if k % 128 == 0 { 32 } else { 16 };
        let _ = fmt;
        let it = 4 * r;
        let (nb, mb) = if tiled { ((n + 127) / 128, (m + 63) / 64) } else { let ct = ct_of(m); ((n + 63) / 64, (m + 8 * ct - 1) / (8 * ct)) };
        let base_blocks = nb * mb.max(1);
        let tgt = if tiled { 96 } else { self.target_blocks };
        if base_blocks >= tgt { return (r, 1); }
        let mut ks = 1;
        let _ = cap_m;
        let max_ks = if n <= 64 && m >= 256 { 4 } else if n <= 256 && k >= 4096 && m <= 32 { 32 } else { 16 };
        for c in 1..=(k / it).min(max_ks) {
            if k % (c * it) != 0 || (c > 1 && !self.plan_free && c * m * n * 4 > self.skp_bytes / 4) { continue; }
            if c > 1 && k / (c * it) < self.min_it { break; }
            ks = c;
            if base_blocks * c >= tgt { break; }
        }
        (r, ks)
    }

    pub fn dense(&self, fmt: usize, w: u64, ws: u64, ws2: f32, x: u64, ldx: usize, y: u64, ldy: usize, n: usize, k: usize, m: usize, cap_m: usize,
                 skp: u64, s: &Stream) -> R<()> {
        if m > self.warp_sub && m <= self.wmax() && n >= 384 && k % 512 == 0 && (fmt == MX8 || fmt == FP4 || fmt == BF16) {
            return self.multi_mix_warp(&[(fmt, w, ws, ws2, n, y, ldy)], x, ldx, k, m, skp, s);
        }
        if m <= self.wmax() && n >= 384 && k % 512 == 0 && (fmt == MX8 || fmt == FP4 || fmt == BF16) {
            let nb = (n + 7) / 8;
            let mb = warp_mb(m);
            let f = &self.f[&format!("tc_warp_dense_f{fmt}_m{mb}")];
            let (ldx_, ldy_, n_, k_, m_) = (ldx as i32, enc_ldy(ldy), n as i32, k as i32, m as i32);
            unsafe { f.launch((nb as u32, 1, 1), (256, 1, 1), 0, s.s, &mut args![w, ws, ws2, x, ldx_, y, ldy_, n_, k_, m_])?; }
            return Ok(());
        }
        if (fmt == MX8 || fmt == FP4) && n >= 384 && m >= self.csm_mx8_min && m <= self.csm_mx8_max && k % 128 == 0 {
            let b64 = fmt == MX8 && self.csm_b64 && n >= 512;
            let br = if b64 { 64 } else { 32 };
            let nb = (n + br - 1) / br;
            let mut ks = 1usize;
            if nb < 48 {
                let kchunks = k / 128;
                for c in [2usize, 4, 8, 16] {
                    if kchunks % c == 0 && c * m * n * 4 <= self.skp_bytes / 4 {
                        ks = c;
                        if nb * ks >= 64 { break; }
                    }
                }
            }
            let f = &self.f[if fmt == MX8 {
                if b64 { if m <= 8 { "tc_csm_mx8_b64_c1" } else { "tc_csm_mx8_b64_c2" } }
                else { if m <= 8 { "tc_csm_mx8_c1" } else { "tc_csm_mx8_c2" } }
            } else { if m <= 8 { "tc_csm_fp4_c1" } else { "tc_csm_fp4_c2" } }];
            let yy = if ks > 1 { skp } else { y };
            let (ldx_, ldy_, n_, k_, m_) = (ldx as i32, if ks > 1 { n as i32 } else { enc_ldy(ldy) }, n as i32, k as i32, m as i32);
            unsafe { f.launch((nb as u32, ks as u32, 1), (if b64 { 128 } else { 64 }, 1, 1), 0, s.s, &mut args![w, ws, ws2, x, ldx_, yy, ldy_, n_, k_, m_])?; }
            if ks > 1 {
                let (ks_, m_, n_, ldy_) = (ks as i32, m as i32, n as i32, enc_ldy(ldy));
                unsafe { self.skred.launch((((m * n + 255) / 256) as u32, 1, 1), (256, 1, 1), 0, s.s, &mut args![skp, ks_, m_, n_, y, ldy_, ws2])?; }
            }
            return Ok(());
        }
        let tiled = m >= self.tiled_min && n >= self.tiled_nmin;
        let (r, ks) = self.plan_m(fmt, n, k, m, cap_m, tiled);
        let use_mx8 = fmt == MX8 && m >= self.mx8_mma_min;
        if use_mx8 && tiled && ks == 1 && k % 128 == 0 && n <= 256 {
            if self.gx.on(GX_XQ, m) { return self.gx.dense_xq(&[(w, ws, ws2, n, y, ldy)], x, ldx, k, m, s); }
        } else if use_mx8 && tiled && ks == 1 && k % 128 == 0 && self.gx.on(GX_MX8, m) {
            return self.gx.dense_from_bf16(&[(w, ws, ws2, n, y, ldy)], x, ldx, k, m, s);
        }
        if fmt == FP4 && tiled && k % 256 == 0 && self.gx.on(GX_A4, m) && (ks == 1 || ((n + 127) / 128) * ((m + 127) / 128) >= 48) {
            let (xq, xs) = self.gx.pack_nv4(x, ldx, k, m, 6, s)?;
            return self.gx.dense(1, &[(w, ws, ws2, n, y, ldy)], xq, xs, k, m, s);
        }
        let tgrid_blocks = ((n + 127) / 128) * ((m + 63) / 64);
        if self.ksinline && ks > 1 && tiled && tgrid_blocks >= 48 {
            let (f, sm, swap_xy) = if use_mx8 && self.tpipe > 0 {
                let st = mx8_pt_stages(r, self.tpipe);
                (&self.f[&format!("tc_mxf8_ptki_r{r}_s{st}")], (st * mx8_pt_stage(r)).max(32768), true)
            } else if self.tpipe > 0 {
                let st = pt_stages(fmt, r, self.tpipe);
                (&self.f[&format!("tc_ptki_f{fmt}_r{r}_s{st}")], (st * pt_stage(fmt, r)).max(32768), true)
            } else { (&self.f[&format!("tc_tki_f{fmt}_r{r}")], 0, false) };
            let (ldx_, ldy_, n_, k_, m_, ks_) = (ldx as i32, enc_ldy(ldy), n as i32, k as i32, m as i32, ks as i32);
            let (nb, mb) = (((n + 127) / 128) as u32, ((m + 63) / 64) as u32);
            let g = if swap_xy { (mb, nb, 1) } else { (nb, mb, 1) };
            unsafe { f.launch(g, (256, 1, 1), sm as u32, s.s, &mut args![w, ws, ws2, x, ldx_, y, ldy_, n_, k_, m_, ks_])?; }
            return Ok(());
        }
        let ct = ct_of(m);
        let coal_bk = match fmt { Q2G32 => 512, FP4 => 256, MX8 => 128, _ => 64 };
        let use_coal = self.coal_dense && !tiled && !use_mx8 && ct <= 4 && (fmt == BF16 || fmt == FP4 || fmt == MX8 || fmt == Q2G32) && (k / ks) % coal_bk == 0;
        let (f, sm, swap_xy) = if tiled && use_mx8 && self.tpipe > 0 {
            let st = mx8_pt_stages(r, self.tpipe);
            (&self.f[&format!("tc_mxf8_ptiled_r{r}_s{st}")], (st * mx8_pt_stage(r)).max(32768), true)
        } else if tiled && self.tpipe > 0 {
            let st = pt_stages(fmt, r, self.tpipe);
            (&self.f[&format!("tc_ptiled_f{fmt}_r{r}_s{st}")], (st * pt_stage(fmt, r)).max(32768), true)
        } else if tiled {
            (&self.f[&format!("tc_tiled_f{fmt}_r{r}")], 0, false)
        } else if use_mx8 {
            (&self.f[&format!("tc_mxf8_dense_r{r}_c{ct}")], 0, false)
        } else if use_coal {
            (&self.f[&format!("tc_coal_dense_f{fmt}_c{ct}")], 0, false)
        } else {
            (&self.f[&format!("tc_dense_f{fmt}_r{r}_c{ct}")], 0, false)
        };
        if ks > 1 && ks * m * n * 4 > self.skp_bytes { return Err(format!("tc: split-K partials {} B > buffer {} B", ks * m * n * 4, self.skp_bytes).into()); }
        let yy = if ks > 1 { skp } else { y };
        let (ldx_, ldy_, n_, k_, m_) = (ldx as i32, enc_ldy(ldy), n as i32, k as i32, m as i32);
        let (grid, bs) = if tiled {
            let (nb, mb) = (((n + 127) / 128) as u32, ((m + 63) / 64) as u32);
            (if swap_xy { (mb, nb, ks as u32) } else { (nb, mb, ks as u32) }, 256)
        } else { ((((n + 63) / 64) as u32, ((m + 8 * ct - 1) / (8 * ct)) as u32, ks as u32), 128) };
        unsafe { f.launch(grid, (bs, 1, 1), sm as u32, s.s, &mut args![w, ws, ws2, x, ldx_, yy, ldy_, n_, k_, m_])?; }
        if ks > 1 {
            let (ks_, m_, n_, ldy_) = (ks as i32, m as i32, n as i32, enc_ldy(ldy));
            unsafe { self.skred.launch((((m * n + 255) / 256) as u32, 1, 1), (256, 1, 1), 0, s.s, &mut args![skp, ks_, m_, n_, y, ldy_, ws2])?; }
        }
        Ok(())
    }

    /// Small-M dense GEMM with no split-K: the exact kernel and summation order `dense` uses when N is large (e.g. lm_head),
    /// so re-scoring a gathered subset of rows reproduces the full pass bit for bit.
    pub fn dense_ks1(&self, fmt: usize, w: u64, ws: u64, ws2: f32, x: u64, ldx: usize, y: u64, ldy: usize, n: usize, k: usize, m: usize, s: &Stream) -> R<()> {
        if m >= self.tiled_min || (fmt == MX8 && m >= self.mx8_mma_min) { return Err("dense_ks1: small M only".into()); }
        let r = if k % 128 == 0 { 32 } else { 16 };
        let ct = ct_of(m);
        let f = &self.f[&format!("tc_dense_f{fmt}_r{r}_c{ct}")];
        let (ldx_, ldy_, n_, k_, m_) = (ldx as i32, enc_ldy(ldy), n as i32, k as i32, m as i32);
        unsafe { f.launch((((n + 63) / 64) as u32, ((m + 8 * ct - 1) / (8 * ct)) as u32, 1), (128, 1, 1), 0, s.s, &mut args![w, ws, ws2, x, ldx_, y, ldy_, n_, k_, m_])?; }
        Ok(())
    }
    pub fn small_m_max(&self) -> usize { self.tiled_min.min(self.mx8_mma_min).saturating_sub(1) }

    pub fn multi(&self, fmt: usize, mats: &[(u64, u64, f32, usize, u64, usize)], x: u64, ldx: usize, k: usize, m: usize, cap_m: usize, skp: u64, s: &Stream) -> R<()> {
        if mats.len() == 1 { let (w, ws, ws2, n, y, ldy) = mats[0]; return self.dense(fmt, w, ws, ws2, x, ldx, y, ldy, n, k, m, cap_m, skp, s); }
        if m <= self.wmax() && k % 512 == 0 && (fmt == MX8 || fmt == FP4 || fmt == BF16) && mats.len() <= 6 {
            let mm: Vec<(usize, u64, u64, f32, usize, u64, usize)> = mats.iter().map(|&(w, ws, ws2, n, y, ldy)| (fmt, w, ws, ws2, n, y, ldy)).collect();
            return self.multi_mix_warp(&mm, x, ldx, k, m, skp, s);
        }
        if (fmt == MX8 || fmt == FP4) && m >= self.csm_mx8_min && m <= self.csm_mx8_max && k % 128 == 0 && mats.len() <= 6 {
            #[repr(C)] #[derive(Clone, Copy, Default)]
            struct MM { w: u64, s: u64, y: u64, ws2: f32, n: i32, ldy: i32, ks: i32, b0: i32, pad: i32 }
            #[repr(C)] #[derive(Clone, Copy)]
            struct MA { m: [MM; 6], nmat: i32, pad: i32 }
            let mut a = MA { m: [MM::default(); 6], nmat: mats.len() as i32, pad: 0 };
            let b64 = fmt == MX8 && self.csm_b64;
            let br = if b64 { 64 } else { 32 };
            let tot_nb: usize = mats.iter().map(|mm| (mm.3 + br - 1) / br).sum();
            let (mut b0, mut off) = (0usize, 0u64);
            let mut red = vec![];
            for (i, &(w, ws, ws2, n, y, ldy)) in mats.iter().enumerate() {
                let nb = (n + br - 1) / br;
                let ks = if tot_nb < 48 && (k / 128) % 2 == 0 && 2 * m * n * 4 <= self.skp_bytes / 4 { 2 } else { 1 };
                let yy = if ks > 1 { let p = skp + off; off += (ks * m * n * 4) as u64; off = (off + 255) & !255; red.push((p, ks, n, y, ldy, ws2)); p } else { y };
                a.m[i] = MM { w, s: ws, y: yy, ws2, n: n as i32, ldy: if ks > 1 { n as i32 } else { enc_ldy(ldy) }, ks: ks as i32, b0: b0 as i32, pad: 0 };
                b0 += nb * ks;
            }
            let f = &self.f[if fmt == MX8 {
                if b64 { if m <= 8 { "tc_csm_mx8_b64_multi_c1" } else { "tc_csm_mx8_b64_multi_c2" } }
                else { if m <= 8 { "tc_csm_mx8_multi_c1" } else { "tc_csm_mx8_multi_c2" } }
            } else { if m <= 8 { "tc_csm_fp4_multi_c1" } else { "tc_csm_fp4_multi_c2" } }];
            let (ldx_, k_, m_) = (ldx as i32, k as i32, m as i32);
            unsafe { f.launch((b0 as u32, 1, 1), (if b64 { 128 } else { 64 }, 1, 1), 0, s.s, &mut args![a, x, ldx_, k_, m_])?; }
            for (p, ks, n, y, ldy, ws2) in red {
                let (ks_, m_, n_, ldy_) = (ks as i32, m as i32, n as i32, enc_ldy(ldy));
                unsafe { self.skred.launch((((m * n + 255) / 256) as u32, 1, 1), (256, 1, 1), 0, s.s, &mut args![p, ks_, m_, n_, y, ldy_, ws2])?; }
            }
            return Ok(());
        }
        if m >= self.tiled_min && mats.iter().any(|mm| mm.3 >= self.tiled_nmin) && mats.iter().any(|mm| mm.3 < self.tiled_nmin) {
            let hi: Vec<_> = mats.iter().copied().filter(|mm| mm.3 >= self.tiled_nmin).collect();
            let lo: Vec<_> = mats.iter().copied().filter(|mm| mm.3 < self.tiled_nmin).collect();
            self.multi(fmt, &hi, x, ldx, k, m, cap_m, skp, s)?;
            return self.multi(fmt, &lo, x, ldx, k, m, cap_m, skp, s);
        }
        assert!(mats.len() <= 6);
        #[repr(C)] #[derive(Clone, Copy, Default)]
        struct MM { w: u64, s: u64, y: u64, ws2: f32, n: i32, ldy: i32, ks: i32, b0: i32, pad: i32 }
        #[repr(C)] #[derive(Clone, Copy)]
        struct MA { m: [MM; 6], nmat: i32, pad: i32 }
        let mut a = MA { m: [MM::default(); 6], nmat: mats.len() as i32, pad: 0 };
        let (mut b0, mut off) = (0usize, 0u64);
        let mut red = vec![];
        let mut r0 = 0;
        let tiled = m >= self.tiled_min && mats.iter().all(|mm| mm.3 >= self.tiled_nmin);
        let use_mx8 = fmt == MX8 && m >= self.mx8_mma_min;
        if use_mx8 && tiled && k % 128 == 0 && mats.len() <= 4 && self.gx.on(GX_MX8, m) && mats.iter().all(|mm| self.plan_m(fmt, mm.3, k, m, cap_m, true).1 == 1) {
            return self.gx.dense_from_bf16(mats, x, ldx, k, m, s);
        }
        let gx_blocks_fp4: usize = mats.iter().map(|mm| (mm.3 + 127) / 128).sum::<usize>() * ((m + 127) / 128);
        if fmt == FP4 && tiled && k % 256 == 0 && mats.len() <= 4 && self.gx.on(GX_A4, m) && (gx_blocks_fp4 >= 48 || mats.iter().all(|mm| self.plan_m(fmt, mm.3, k, m, cap_m, true).1 == 1)) {
            let (xq, xs) = self.gx.pack_nv4(x, ldx, k, m, 6, s)?;
            return self.gx.dense(1, mats, xq, xs, k, m, s);
        }
        let coal_bk = match fmt { FP4 => 256, MX8 => 128, _ => 64 };
        let mut all_coal = self.coal_dense && !tiled && !use_mx8 && ct_of(m) <= 4 && (fmt == BF16 || fmt == FP4 || fmt == MX8);
        for (i, &(w, ws, ws2, n, y, ldy)) in mats.iter().enumerate() {
            let (r, ks) = self.plan_m(fmt, n, k, m, cap_m, tiled);
            if i == 0 { r0 = r; } else if r != r0 { return Err("multi: matrices need the same R".into()); }
            if (k / ks) % coal_bk != 0 { all_coal = false; }
            let yy = if ks > 1 { let p = skp + off; off += (ks * m * n * 4) as u64; off = (off + 255) & !255; red.push((p, ks, n, y, ldy, ws2)); p } else { y };
            a.m[i] = MM { w, s: ws, y: yy, ws2, n: n as i32, ldy: if ks > 1 { n as i32 } else { enc_ldy(ldy) }, ks: ks as i32, b0: b0 as i32, pad: fmt as i32 };
            b0 += ((n + if tiled { 127 } else { 63 }) / if tiled { 128 } else { 64 }) * ks;
        }
        if off as usize > self.skp_bytes { return Err("multi: split-K partials exceed the buffer".into()); }
        let ct = ct_of(m);
        let (f, sm, swap_xy) = if tiled && use_mx8 && self.tpipe > 0 {
            let st = mx8_pt_stages(r0, self.tpipe);
            (&self.f[&format!("tc_mxf8_ptmulti_r{r0}_s{st}")], (st * mx8_pt_stage(r0)).max(32768), true)
        } else if tiled && self.tpipe > 0 {
            let st = pt_stages(fmt, r0, self.tpipe);
            (&self.f[&format!("tc_ptmulti_f{fmt}_r{r0}_s{st}")], (st * pt_stage(fmt, r0)).max(32768), true)
        } else if tiled {
            (&self.f[&format!("tc_tmulti_f{fmt}_r{r0}")], 0, false)
        } else if use_mx8 {
            (&self.f[&format!("tc_mxf8_multi_r{r0}_c{ct}")], 0, false)
        } else if all_coal {
            (&self.f[&format!("tc_coal_multi_mix_c{ct}")], 0, false)
        } else {
            (&self.f[&format!("tc_multi_f{fmt}_r{r0}_c{ct}")], 0, false)
        };
        let (ldx_, k_, m_) = (ldx as i32, k as i32, m as i32);
        let grid = if tiled {
            let mb = ((m + 63) / 64) as u32;
            if swap_xy { (mb, b0 as u32, 1) } else { (b0 as u32, mb, 1) }
        } else { (b0 as u32, ((m + 8 * ct - 1) / (8 * ct)) as u32, 1) };
        unsafe { f.launch(grid, (if tiled { 256 } else { 128 }, 1, 1), sm as u32, s.s, &mut args![a, x, ldx_, k_, m_])?; }
        for (p, ks, n, y, ldy, ws2) in red {
            let (ks_, m_, n_, ldy_) = (ks as i32, m as i32, n as i32, enc_ldy(ldy));
            unsafe { self.skred.launch((((m * n + 255) / 256) as u32, 1, 1), (256, 1, 1), 0, s.s, &mut args![p, ks_, m_, n_, y, ldy_, ws2])?; }
        }
        Ok(())
    }

    /// Warp-streaming multi-matrix GEMM. Passes of more than warp_sub rows are run as consecutive launches of <= warp_sub rows:
    /// the kernel treats rows independently, so every row gets the bits it gets in a one-row pass, at the kernel size that is
    /// fastest on GB10 (the 12/16/24/32-row instances spill registers).
    fn multi_mix_warp(&self, mats: &[(usize, u64, u64, f32, usize, u64, usize)], x: u64, ldx: usize, k: usize, m: usize, skp: u64, s: &Stream) -> R<()> {
        if m <= self.warp_sub { return self.multi_mix_warp1(mats, x, ldx, k, m, skp, s); }
        let mut r0 = 0usize;
        while r0 < m {
            let mm = (m - r0).min(self.warp_sub);
            let sub: Vec<(usize, u64, u64, f32, usize, u64, usize)> = mats.iter().map(|&(fmt, w, ws, ws2, n, y, ldy)| {
                let stride = (ldy & !BF16_OUT) * if ldy & BF16_OUT != 0 { 2 } else { 4 };
                (fmt, w, ws, ws2, n, y + (r0 * stride) as u64, ldy)
            }).collect();
            self.multi_mix_warp1(&sub, x + (r0 * ldx * 2) as u64, ldx, k, mm, skp, s)?;
            r0 += mm;
        }
        Ok(())
    }
    fn multi_mix_warp1(&self, mats: &[(usize, u64, u64, f32, usize, u64, usize)], x: u64, ldx: usize, k: usize, m: usize, skp: u64, s: &Stream) -> R<()> {
        #[repr(C)] #[derive(Clone, Copy, Default)]
        struct MM { w: u64, s: u64, y: u64, ws2: f32, n: i32, ldy: i32, ks: i32, b0: i32, fmt: i32 }
        #[repr(C)] #[derive(Clone, Copy)]
        struct MA { m: [MM; 6], nmat: i32, pad: i32 }
        let mut a = MA { m: [MM::default(); 6], nmat: mats.len() as i32, pad: 0 };
        let tot_nb: usize = mats.iter().map(|mm| (mm.4 + 7) / 8).sum();
        let (mut b0, mut off) = (0usize, 0u64);
        let mut red = vec![];
        for (i, &(fmt, w, ws, ws2, n, y, ldy)) in mats.iter().enumerate() {
            let nb = (n + 7) / 8;
            let ks = if tot_nb < 48 && nb >= 8 && (k / 512) % 2 == 0 && 2 * m * n * 4 <= self.skp_bytes / 4 { 2 } else { 1 };
            let yy = if ks > 1 { let p = skp + off; off += (ks * m * n * 4) as u64; off = (off + 255) & !255; red.push((p, ks, n, y, ldy, ws2)); p } else { y };
            a.m[i] = MM { w, s: ws, y: yy, ws2, n: n as i32, ldy: if ks > 1 { n as i32 } else { enc_ldy(ldy) }, ks: ks as i32, b0: b0 as i32, fmt: fmt as i32 };
            b0 += nb * ks;
        }
        let mb = warp_mb(m);
        let f = &self.f[&format!("tc_warp_multi_mix_m{mb}")];
        let (ldx_, k_, m_) = (ldx as i32, k as i32, m as i32);
        unsafe { f.launch((b0 as u32, 1, 1), (256, 1, 1), 0, s.s, &mut args![a, x, ldx_, k_, m_])?; }
        for (p, ks, n, y, ldy, ws2) in red {
            let (ks_, m_, n_, ldy_) = (ks as i32, m as i32, n as i32, enc_ldy(ldy));
            unsafe { self.skred.launch((((m * n + 255) / 256) as u32, 1, 1), (256, 1, 1), 0, s.s, &mut args![p, ks_, m_, n_, y, ldy_, ws2])?; }
        }
        Ok(())
    }

    /// Decode fused HC-down (+ optional HC-inject) + splitk_reduce_hc_act via tc_coal_multi_mix:
    /// Eliminates all 81 hc_act_b launches AND all 80 hc.inject splitk_reduce launches (-161 launches/pass), 100% bit-exact!
    #[allow(clippy::too_many_arguments)]
    pub fn hc_down_act_decode(&self, w_dn: u64, ws_dn: u64, w_inj: u64, x: u64, m: usize, _dn: u64, act256: u64, inj_out: u64, skp: u64, s: &Stream) -> R<bool> {
        let ct = ct_of(m);
        if m >= self.tiled_min || m >= self.mx8_mma_min || m <= self.wmax() || !self.coal_dense || ct > 4 || !env_bool("FERRITE_HC_ACT_FUSE", true) {
            return Ok(false);
        }
        let (_, ks_dn) = self.plan_m(MX8, 256, 8192, m, 0, false);
        if ks_dn <= 1 || (8192 / ks_dn) % 128 != 0 { return Ok(false); }
        let ks_inj = if inj_out != 0 {
            let (_, ki) = self.plan_m(BF16, 4, 8192, m, 0, false);
            if ki < 1 || (8192 / ki) % 64 != 0 { return Ok(false); }
            ki
        } else { 0 };
        let mut off = (ks_dn * m * 256 * 4) as u64;
        off = (off + 255) & !255;
        let p_inj = if inj_out != 0 { skp + off } else { 0u64 };
        if inj_out != 0 { off += (ks_inj * m * 4 * 4) as u64; off = (off + 255) & !255; }
        if off as usize > self.skp_bytes { return Ok(false); }
        #[repr(C)] #[derive(Clone, Copy, Default)]
        struct MM { w: u64, s: u64, y: u64, ws2: f32, n: i32, ldy: i32, ks: i32, b0: i32, pad: i32 }
        #[repr(C)] #[derive(Clone, Copy)]
        struct MA { m: [MM; 6], nmat: i32, pad: i32 }
        let mut a = MA { m: [MM::default(); 6], nmat: if inj_out != 0 { 2 } else { 1 }, pad: 0 };
        a.m[0] = MM { w: w_dn, s: ws_dn, y: skp, ws2: 1.0, n: 256, ldy: 256, ks: ks_dn as i32, b0: 0, pad: MX8 as i32 };
        let mut b0 = 4 * ks_dn; // (256 + 63) / 64 = 4
        if inj_out != 0 {
            a.m[1] = MM { w: w_inj, s: 0, y: p_inj, ws2: 1.0, n: 4, ldy: 4, ks: ks_inj as i32, b0: b0 as i32, pad: BF16 as i32 };
            b0 += ks_inj; // (4 + 63) / 64 = 1
        }
        let f = &self.f[&format!("tc_coal_multi_mix_c{ct}")];
        let (ldx_, k_, m_, ksd_, ksi_) = (8192i32, 8192i32, m as i32, ks_dn as i32, ks_inj as i32);
        let grid = (b0 as u32, ((m + 8 * ct - 1) / (8 * ct)) as u32, 1);
        unsafe {
            f.launch(grid, (128, 1, 1), 0, s.s, &mut args![a, x, ldx_, k_, m_])?;
            self.skred_hc_act.launch((m as u32, 1, 1), (256, 1, 1), 0, s.s, &mut args![skp, ksd_, m_, act256, p_inj, ksi_, inj_out])?;
        }
        Ok(true)
    }

    /// Mixed-format multi-matrix projection (each mat carries its own fmt: 0=BF16, 1=FP4, 3=MX8).
    /// For small M (< tiled_min): single fused launch across all mats! For large M: groups by fmt to use tiled MMA.
    pub fn multi_mix(&self, mats: &[(usize, u64, u64, f32, usize, u64, usize)], x: u64, ldx: usize, k: usize, m: usize, cap_m: usize, skp: u64, s: &Stream) -> R<()> {
        if mats.is_empty() { return Ok(()); }
        if m <= self.wmax() && k % 512 == 0 && mats.len() <= 6 && mats.iter().all(|mm| mm.0 == MX8 || mm.0 == FP4 || mm.0 == BF16) {
            return self.multi_mix_warp(mats, x, ldx, k, m, skp, s);
        }
        if mats.iter().all(|mm| mm.0 == mats[0].0) {
            let fmt = mats[0].0;
            let v: Vec<(u64, u64, f32, usize, u64, usize)> = mats.iter().map(|&(_, w, ws, ws2, n, y, ldy)| (w, ws, ws2, n, y, ldy)).collect();
            return self.multi(fmt, &v, x, ldx, k, m, cap_m, skp, s);
        }
        if m >= self.tiled_min || k % 128 != 0 || (m >= self.csm_mx8_min && m <= self.csm_mx8_max && mats.iter().any(|mm| mm.0 == MX8 || mm.0 == FP4)) {
            // Group by fmt so large-M tiled/native MMA kernels are used
            for fm in [MX8, FP4, BF16] {
                let v: Vec<(u64, u64, f32, usize, u64, usize)> = mats.iter().filter(|mm| mm.0 == fm).map(|&(_, w, ws, ws2, n, y, ldy)| (w, ws, ws2, n, y, ldy)).collect();
                if !v.is_empty() { self.multi(fm, &v, x, ldx, k, m, cap_m, skp, s)?; }
            }
            return Ok(());
        }
        assert!(mats.len() <= 6);
        #[repr(C)] #[derive(Clone, Copy, Default)]
        struct MM { w: u64, s: u64, y: u64, ws2: f32, n: i32, ldy: i32, ks: i32, b0: i32, fmt: i32 }
        #[repr(C)] #[derive(Clone, Copy)]
        struct MA { m: [MM; 6], nmat: i32, pad: i32 }
        let mut a = MA { m: [MM::default(); 6], nmat: mats.len() as i32, pad: 0 };
        let (mut b0, mut off) = (0usize, 0u64);
        let mut red = vec![];
        let mut all_coal = self.coal_dense && ct_of(m) <= 4;
        for (i, &(fmt, w, ws, ws2, n, y, ldy)) in mats.iter().enumerate() {
            let (_, ks) = self.plan_m(fmt, n, k, m, cap_m, false);
            let coal_bk = match fmt { FP4 => 256, MX8 => 128, _ => 64 };
            if !((fmt == BF16 || fmt == FP4 || fmt == MX8) && (k / ks) % coal_bk == 0) { all_coal = false; }
            let yy = if ks > 1 { let p = skp + off; off += (ks * m * n * 4) as u64; off = (off + 255) & !255; red.push((p, ks, n, y, ldy, ws2)); p } else { y };
            a.m[i] = MM { w, s: ws, y: yy, ws2, n: n as i32, ldy: if ks > 1 { n as i32 } else { enc_ldy(ldy) }, ks: ks as i32, b0: b0 as i32, fmt: fmt as i32 };
            b0 += ((n + 63) / 64) * ks;
        }
        if off as usize > self.skp_bytes { return Err("multi_mix: split-K partials exceed the buffer".into()); }
        let ct = ct_of(m);
        let f = if all_coal { &self.f[&format!("tc_coal_multi_mix_c{ct}")] } else { &self.f[&format!("tc_multi_mix_r32_c{ct}")] };
        let (ldx_, k_, m_) = (ldx as i32, k as i32, m as i32);
        unsafe { f.launch((b0 as u32, ((m + 8 * ct - 1) / (8 * ct)) as u32, 1), (128, 1, 1), 0, s.s, &mut args![a, x, ldx_, k_, m_])?; }
        for (p, ks, n, y, ldy, ws2) in red {
            let (ks_, m_, n_, ldy_) = (ks as i32, m as i32, n as i32, enc_ldy(ldy));
            unsafe { self.skred.launch((((m * n + 255) / 256) as u32, 1, 1), (256, 1, 1), 0, s.s, &mut args![p, ks_, m_, n_, y, ldy_, ws2])?; }
        }
        Ok(())
    }

    pub fn gather(&self, src: u64, idx: u64, n: usize, rb: usize, dst: u64, s: &Stream) -> R<()> {
        let rb_ = rb as i32; unsafe { self.gath.launch((n as u32, 1, 1), (128, 1, 1), 0, s.s, &mut args![src, idx, rb_, dst])?; } Ok(())
    }
    pub fn scatter(&self, src: u64, idx: u64, n: usize, rb: usize, dst: u64, s: &Stream) -> R<()> {
        let rb_ = rb as i32; unsafe { self.scat.launch((n as u32, 1, 1), (128, 1, 1), 0, s.s, &mut args![src, idx, rb_, dst])?; } Ok(())
    }
    pub fn tiled_ok(&self, m: usize) -> bool { m >= self.tiled_min }
    /// Fused HC up (rows permuted: row 4d + s) + hc_mix for ANY M (small-M and tiled native MXFP8!)
    pub fn upmix(&self, fmt: usize, w: u64, ws: u64, x: u64, m: usize, normed: u64, mixed: u64, s: &Stream) -> R<()> {
        let m_ = m as i32;
        if m >= self.tiled_min {
            if fmt == MX8 && m >= self.mx8_mma_min && self.hcx & 1 != 0 && m >= 128 {
                // FERRITE_HCX bit 1: same tile and arithmetic, normed tile prefetched with cp.async (kernels/tcg.cu, end of file)
                let f = &self.f["tc_mxf8_upmix_x1"];
                let (sm, abl) = (2 * mx8_pt_stage(16) + 64 * 4 * 64 + 64 * 64, 0i32);
                unsafe { f.launch((((m + 63) / 64) as u32, 64, 1), (256, 1, 1), sm as u32, s.s, &mut args![w, ws, x, m_, normed, mixed, abl])?; }
            } else if fmt == MX8 && m >= self.mx8_mma_min {
                let f = &self.f["tc_mxf8_upmix_r16_s2"];
                let sm = 2 * mx8_pt_stage(16);
                unsafe { f.launch((((m + 63) / 64) as u32, 64, 1), (256, 1, 1), sm as u32, s.s, &mut args![w, ws, x, m_, normed, mixed])?; }
            } else {
                let f = if fmt == MX8 { &self.f["tc_upmix_f3_r16"] } else { &self.f["tc_upmix_f0_r16"] };
                unsafe { f.launch((64, ((m + 63) / 64) as u32, 1), (256, 1, 1), 0, s.s, &mut args![w, ws, x, m_, normed, mixed])?; }
            }
            return Ok(());
        }
        let ct = ct_of(m);
        if fmt == MX8 && m <= 16 && env_bool("FERRITE_CSM_UPMIX", false) {
            let f = &self.f[if m <= 8 { "tc_csm_upmix_mx8_c1" } else { "tc_csm_upmix_mx8_c2" }];
            unsafe { f.launch((128, 1, 1), (128, 1, 1), 0, s.s, &mut args![w, ws, x, m_, normed, mixed])?; }
            return Ok(());
        }
        let f = if self.coal_dense && fmt == MX8 && ct <= 4 {
            &self.f[&format!("tc_coal_upmix_f3_c{ct}")]
        } else {
            &self.f[&format!("tc_upmix_f{fmt}_c{ct}")]
        };
        unsafe { f.launch((128, ((m + 8 * ct - 1) / (8 * ct)) as u32, 1), (128, 1, 1), 0, s.s, &mut args![w, ws, x, m_, normed, mixed])?; }
        Ok(())
    }
    /// FERRITE_MEMX bit 1 is usable when normed (>=12 MiB) would spill L2 (m >= 768): HC down on gx_dense_xqh, HC up on upmix_x3
    pub fn hc_rinv_ok(&self, m: usize) -> bool {
        m >= self.tiled_min && m >= self.mx8_mma_min && m >= 768 && self.hcx & 1 != 0 && 256 >= self.tiled_nmin
            && self.gx.on(GX_XQ, m)
    }
    /// HC down (MXFP8, N = 256, K = 8192) with normed rebuilt from h (FERRITE_MEMX bit 1)
    pub fn hc_down_h(&self, w: u64, ws: u64, h: u64, rinv: u64, nw: u64, y: u64, ldy: usize, m: usize, s: &Stream) -> R<()> {
        self.gx.dense_xqh(&[(w, ws, 1.0, 256, y, ldy)], h, rinv, nw, 8192, m, s)
    }
    /// HC up + gate + mix with normed rebuilt from h (FERRITE_MEMX bit 1)
    pub fn upmix_h(&self, w: u64, ws: u64, x: u64, m: usize, h: u64, rinv: u64, nw: u64, mixed: u64, s: &Stream) -> R<()> {
        let f = &self.f["tc_mxf8_upmix_x2"];
        let sm = 2 * mx8_pt_stage(16) + 64 * 4 * 64 + 64 * 16 + 4 * 64;
        let m_ = m as i32;
        unsafe { f.launch((((m + 63) / 64) as u32, 64, 1), (256, 1, 1), sm as u32, s.s, &mut args![w, ws, x, m_, h, rinv, nw, mixed])?; }
        Ok(())
    }
    /// Pre-quantized Xq/Xs + FIFO-overlapped hsrc HC up + gate + mix (eliminates 64x redundant quant32!)
    #[allow(clippy::too_many_arguments)]
    pub fn upmix_h_pq(&self, w: u64, ws: u64, xq: u64, xs: u64, m: usize, h: u64, rinv: u64, nw: u64, mixed: u64, s: &Stream) -> R<()> {
        // FERRITE_UPMIX4 = number of persistent CTAs (0 = off, default): tc_mxf8_upmix_x4, bit-identical to x3
        let u4 = self.upmix4.get();
        if u4 > 0 {
            let f = &self.f["tc_mxf8_upmix_x4"];
            let m_ = m as i32;
            unsafe { f.launch((u4 as u32, 1, 1), (256, 1, 1), UX4_SMEM, s.s, &mut args![w, ws, xq, xs, m_, h, rinv, nw, mixed])?; }
            return Ok(());
        }
        let f = &self.f["tc_mxf8_upmix_x3"];
        let sm = 2 * mx8_pt_stage(16) + 64 * 4 * 64 + 64 * 16 + 4 * 64;
        let m_ = m as i32;
        unsafe { f.launch((((m + 63) / 64) as u32, 64, 1), (256, 1, 1), sm as u32, s.s, &mut args![w, ws, xq, xs, m_, h, rinv, nw, mixed])?; }
        Ok(())
    }
    fn pmoe_suf(&self) -> &'static str {
        match (self.pmoe_pf, self.pmoe_t128) { (false, false) => "", (true, false) => "_pf", (false, true) => "_t128", (true, true) => "_pf_t128" }
    }
    pub fn balanced(&self, m: usize) -> bool { self.balance && m >= self.tiled_min }
    pub fn chunk(&self) -> usize { 32 }
    /// tokens per routed-expert entry for an M-row pass (the gx expert kernels take 8*moe_ct tokens per weight tile)
    pub fn chunk_m(&self, m: usize) -> usize {
        if self.gx_moe(m) || self.use_gx_moe_sw(m) { self.gx.moe_chunk() }
        else if self.use_moe_t128(m) { 128 }
        else if self.use_moe_t64(m) { 64 }
        else { 32 }
    }
    /// tokens per entry that moe_group_f(sf4d = true) uses (grid sizing of the SF4D expert kernels must cover every entry)
    pub fn chunk_sf4d(&self, m: usize) -> usize {
        let c = self.chunk_m(m);
        if self.moe_chunk_ovr > 0 && m > self.warp_moe_maxm { c.min(self.moe_chunk_ovr) } else { c }
    }
    pub fn use_gx_moe_sw(&self, m: usize) -> bool {
        self.balanced(m) && self.group2.is_some() && self.pipe >= 2 && self.moe_nvf4_mma && m >= self.gx.min_m && env_bool("FERRITE_GX_MOE_SW", true)
    }
    pub fn can_gx_moe_sw(&self, fmt: usize, m: usize) -> bool { fmt == FP4 && self.use_gx_moe_sw(m) }
    pub fn moe_gu_sw_nv4(&self, ep: u64, ent: u64, nexp: u64, prs: u64, x: u64, m: usize, s: &Stream) -> R<(u64, u64)> {
        let ny = (256 + m * 8 / self.chunk_m(m)) as u32;
        let (xq, xs) = self.gx.pack_nv4(x, 2048, 2048, m, 2, s)?;
        self.gx.moe_gu_sw_nv4(ep, ent, nexp, prs, xq, xs, m, ny, s)
    }
    pub fn moe_dn_from_nv4(&self, ep: u64, ent: u64, nexp: u64, prs: u64, xq: u64, xs: u64, dno: u64, m: usize, s: &Stream) -> R<i32> {
        let ny = (256 + m * 8 / self.chunk_m(m)) as u32;
        let bfo: i32 = (self.bf16out && self.dn_bf != 0) as i32;
        let y = if bfo != 0 { self.dn_bf } else { dno };
        self.gx.moe(false, ep, ent, nexp, prs, xq, xs, y, bfo, ny, s)?;
        Ok(0)
    }
    pub fn use_moe_t128(&self, m: usize) -> bool {
        m >= 1024 && self.pipe >= 2 && self.moe_nvf4_mma && !self.gx_moe(m) && env_bool("FERRITE_MOE_T128", false)
    }
    pub fn use_moe_t64(&self, m: usize) -> bool {
        m >= 256 && self.pipe >= 2 && self.moe_nvf4_mma && !self.gx_moe(m) && env_bool("FERRITE_MOE_T64", true)
    }
    fn gx_moe(&self, m: usize) -> bool { self.balanced(m) && self.group2.is_some() && self.pipe >= 2 && self.moe_nvf4_mma && self.gx.on(GX_MOE, m) }
    fn gx_moe_dn(&self, m: usize) -> bool { self.gx_moe(m) && self.gx.mask & GX_MOE_DN != 0 }

    /// Group the M*8 routed (row, k) pairs by expert (256 experts): ent [cap*3], nexp [1], prs [M*8]
    pub fn moe_group(&self, ids: u64, npairs: usize, ent: u64, nexp: u64, prs: u64, s: &Stream) -> R<()> {
        self.moe_group_f(ids, npairs, false, ent, nexp, prs, s)
    }
    /// sf4d: the layer's experts run on the SF4D tensor-core kernels (tc_pmoe_sf4d*), which loop over any number of
    /// tokens per entry, so FERRITE_MOE_CHUNK (if > 0) may set the tokens per entry for M > warp_moe_maxm.
    pub fn moe_group_f(&self, ids: u64, npairs: usize, sf4d: bool, ent: u64, nexp: u64, prs: u64, s: &Stream) -> R<()> {
        let np = npairs as i32;
        if let Some(g2) = &self.group2 {
            let m = npairs / 8;
            let mut ch: i32 = if self.balanced(m) { self.chunk_m(m) as i32 } else { 0 };
            if sf4d && ch > 0 && self.moe_chunk_ovr > 0 && m > self.warp_moe_maxm { ch = self.moe_chunk_ovr as i32; }
            unsafe { g2.launch((1, 1, 1), (512, 1, 1), 0, s.s, &mut args![ids, np, ch, ent, nexp, prs])? };
            return Ok(());
        }
        if self.balanced(npairs / 8) {
            let ch = 32i32;
            unsafe { self.group_c.launch((1, 1, 1), (256, 1, 1), (npairs * 4) as u32, s.s, &mut args![ids, np, ch, ent, nexp, prs])? };
            return Ok(());
        }
        unsafe { self.group.launch((1, 1, 1), (256, 1, 1), (npairs * 4) as u32, s.s, &mut args![ids, np, ent, nexp, prs])? };
        Ok(())
    }

    /// Grouped routed experts (default FMT = 1 NVFP4 for Qwen4-35B-A3B).
    pub fn moe(&self, gu: bool, ep: u64, ent: u64, nexp: u64, prs: u64, x: u64, y: u64, m: usize, s: &Stream) -> R<()> {
        self.moe_f(FP4, gu, ep, ent, nexp, prs, x, y, m, s)
    }
    pub fn warp_moe_maxm(&self) -> usize { self.warp_moe_maxm }
    /// Fused NVFP4 / SF4D Gate+Up+SwiGLU directly into eact (eliminates gu_out DRAM traffic + moe_swiglu_b!)
    pub fn can_moe_swiglu(&self, fmt: usize, m: usize) -> bool {
        if (fmt == FP4 || fmt == SF4D32 || fmt == SF4D64) && m <= self.warp_moe_maxm && env_bool("FERRITE_MOE_SWIGLU", true) { return true; }
        fmt == FP4 && m >= self.tiled_min && self.pipe >= 2 && self.moe_nvf4_mma && !self.gx_moe(m) && env_bool("FERRITE_MOE_SWIGLU", true)
    }
    /// SFK path usable for this layer/pass: both projections SF4D64 and M <= warp_moe_maxm (<= 31).
    pub fn sfk_ok(&self, gu_fmt: usize, dn_fmt: usize, m: usize) -> bool {
        self.sfk && gu_fmt == SF4D64 && dn_fmt == SF4D64 && m <= self.warp_moe_maxm && m <= 32
    }
    /// One-time fill of the bank-replicated bf16 magnitude table read by every tc_sfk_* kernel.
    pub fn sfk_init(&self) -> R<()> {
        if !self.sfk { return Ok(()); }
        let s = Stream::null();
        unsafe { self.f["sfk_init_lut"].launch((8, 1, 1), (256, 1, 1), 0, s.s, &mut args![])?; }
        crate::cuda::ctx_sync()?;
        Ok(())
    }
    /// SFK fused gate+up+SwiGLU, writes H_32-rotated eact (consume with sfk_dn only).
    pub fn sfk_gu(&self, ep: u64, ent: u64, nexp: u64, prs: u64, x: u64, eact: u64, m: usize, s: &Stream) -> R<()> {
        let ny = if self.balanced(m) { (256 + m * 8 / self.chunk_m(m)) as u32 } else { (m * 8).min(256) as u32 };
        let nt = ((m + 7) / 8).clamp(1, 4);
        let f = &self.f[&format!("tc_sfk_gu_nt{nt}")];
        unsafe { f.launch((16, ny, 1), (256, 1, 1), 0, s.s, &mut args![ep, ent, nexp, prs, x, eact])?; }
        Ok(())
    }
    /// PMQ fused prefill gate+up+SwiGLU+H_32 usable for this layer (both projections SF4D64, down expects rotated eact)
    pub fn pmq_ok(&self, gu_fmt: usize, dn_fmt: usize, dn_h32: bool) -> bool { self.pmoe_p && gu_fmt == SF4D64 && dn_fmt == SF4D64 && dn_h32 }
    /// PMQ prefill gate+up with the routed SwiGLU + H_32 in its epilogue: writes the rotated eact (bit-identical to
    /// tc_pmoe_sf4d6_g1 + moe_swiglu_h32_b). The shared expert's SwiGLU still has to run (shared_swiglu).
    pub fn pmq_gu_sw(&self, ep: u64, ent: u64, nexp: u64, prs: u64, x: u64, eact: u64, m: usize, s: &Stream) -> R<()> {
        let ny = if self.balanced(m) { (256 + m * 8 / self.chunk_m(m)) as u32 } else { (m * 8).min(256) as u32 };
        if self.pfx & 1 != 0 {
            let nw: u32 = if self.pfx & 4 != 0 { 16 } else { 8 };
            unsafe { self.f[&format!("pfx_gu_sw_w{nw}")].launch((512 / (nw * 8), ny, 1), (nw * 32, 1, 1), pfx_smem(nw), s.s, &mut args![ep, ent, nexp, prs, x, eact])?; }
            return Ok(());
        }
        let z = 0i32;
        unsafe { self.f["tc_pmq_sf4d6_g1_sw"].launch((8, ny, 1), (256, 1, 1), 0, s.s, &mut args![ep, ent, nexp, prs, x, eact, z])?; }
        Ok(())
    }
    /// SFP (persistent streaming) fused gate+up+SwiGLU: same outputs as sfk_gu, bit for bit.
    pub fn sfp_gu(&self, ep: u64, ent: u64, nexp: u64, prs: u64, x: u64, eact: u64, m: usize, s: &Stream) -> R<()> {
        let nt = ((m + 7) / 8).clamp(1, 4);
        let f = &self.f[&format!("tc_sfp_gu_nt{nt}")];
        unsafe { f.launch((self.sfp_grid, 1, 1), (288, 1, 1), SFP_GU_SMEM, s.s, &mut args![ep, ent, nexp, prs, x, eact])?; }
        Ok(())
    }
    /// opt-dec2 FERRITE_SFF_TRACE (measurement only): arm (buf != 0) / disarm the fused-expert timestamp trace
    pub fn sff_trace_arm(&self, buf: u64) -> R<()> {
        crate::cuda::ctx_sync()?;
        self._m.set_global_bytes("g_sfftr_n", &0i32.to_le_bytes())?;
        self._m.set_global_bytes("g_sfftr", &buf.to_le_bytes())?;
        Ok(())
    }
    /// opt-dec FERRITE_SFF: sfp_gu + sfp_dn in one persistent launch (bit-identical).
    pub fn sff(&self, ep: u64, ent: u64, nexp: u64, prs: u64, x: u64, eact: u64, y: u64, m: usize, s: &Stream) -> R<()> {
        let bfo: i32 = (self.bf16out && self.dn_bf != 0) as i32;
        let y = if bfo != 0 { self.dn_bf } else { y };
        let nt = ((m + 7) / 8).clamp(1, 4);
        let (kn, smem) = if self.sff_mode == 3 { ("tc_sff3_nt", SFP_GU_SMEM) } else if self.sff_mode == 2 { ("tc_sff2_nt", SFP_GU_SMEM) } else { ("tc_sff_nt", SFP_GU_SMEM.max(SFP_DN_SMEM)) };
        let f = &self.f[&format!("{kn}{nt}")];
        let done = self.sff_done.ptr;
        unsafe { f.launch((self.sfp_grid, 1, 1), (288, 1, 1), smem, s.s, &mut args![ep, ent, nexp, prs, x, eact, y, bfo, done])?; }
        Ok(())
    }
    /// SFP down projection from the rotated eact of sfk_gu / sfp_gu.
    pub fn sfp_dn(&self, ep: u64, ent: u64, nexp: u64, prs: u64, x: u64, y: u64, m: usize, s: &Stream) -> R<()> {
        let bfo: i32 = (self.bf16out && self.dn_bf != 0) as i32;
        let y = if bfo != 0 { self.dn_bf } else { y };
        let nt = ((m + 7) / 8).clamp(1, 4);
        let f = &self.f[&format!("tc_sfp_dn_nt{nt}")];
        unsafe { f.launch((self.sfp_grid, 1, 1), (288, 1, 1), SFP_DN_SMEM, s.s, &mut args![ep, ent, nexp, prs, x, y, bfo])?; }
        Ok(())
    }
    /// SFK down projection from the rotated eact of sfk_gu.
    pub fn sfk_dn(&self, ep: u64, ent: u64, nexp: u64, prs: u64, x: u64, y: u64, m: usize, s: &Stream) -> R<()> {
        let bfo: i32 = (self.bf16out && self.dn_bf != 0) as i32;
        let y = if bfo != 0 { self.dn_bf } else { y };
        let ny = if self.balanced(m) { (256 + m * 8 / self.chunk_m(m)) as u32 } else { (m * 8).min(256) as u32 };
        let nt = ((m + 7) / 8).clamp(1, 4);
        let f = &self.f[&format!("tc_sfk_dn_nt{nt}")];
        unsafe { f.launch((16, ny, 1), (256, 1, 1), 0, s.s, &mut args![ep, ent, nexp, prs, x, y, bfo])?; }
        Ok(())
    }
    pub fn moe_gu_swiglu(&self, fmt: usize, ep: u64, ent: u64, nexp: u64, prs: u64, x: u64, eact: u64, m: usize, s: &Stream) -> R<()> {
        let ny = if self.balanced(m) { (256 + m * 8 / self.chunk_m(m)) as u32 } else { (m * 8).min(256) as u32 };
        if m <= self.warp_moe_maxm {
            let kname = match fmt {
                SF4D32 => if m <= 1 { "tc_warp_moe_sf4d5_gu_sw_c1" } else { "tc_warp_moe_sf4d5_gu_sw_c8" },
                SF4D64 => if m <= 1 { "tc_warp_moe_sf4d6_gu_sw_c1" } else { "tc_warp_moe_sf4d6_gu_sw_c8" },
                _ => if m <= 1 { "tc_warp_moe4_gu_sw_c1" } else { "tc_warp_moe4_gu_sw_c8" },
            };
            let f = &self.f[kname];
            unsafe { f.launch((64, ny, 1), (256, 1, 1), 0, s.s, &mut args![ep, ent, nexp, prs, x, eact])?; }
            return Ok(());
        }
        if self.use_moe_t128(m) {
            let f = &self.f["tc_pmoe4_nv_sw_t128_s2"];
            let sm = 2 * (128 * 80 + 128 * 8 + 128 * 72 + 128 * 8);
            unsafe { f.launch((8, ny, 1), (256, 1, 1), sm as u32, s.s, &mut args![ep, ent, nexp, prs, x, eact])?; }
            return Ok(());
        }
        if self.use_moe_t64(m) {
            let f = &self.f["tc_pmoe4_nv_sw_t64_s2"];
            let sm = 2 * (128 * 64 + 128 * 8 + 64 * 72 + 64 * 8);
            unsafe { f.launch((8, ny, 1), (256, 1, 1), sm as u32, s.s, &mut args![ep, ent, nexp, prs, x, eact])?; }
            return Ok(());
        }
        let st = self.pipe.min(3);
        let f = &self.f[&format!("tc_pmoe4_nv_sw_s{st}")];
        unsafe { f.launch((8, ny, 1), (256, 1, 1), pmoe4_nv_smem(st) as u32, s.s, &mut args![ep, ent, nexp, prs, x, eact])?; }
        Ok(())
    }
    /// TOK=64 Fused Weighted-Atomic Down NVFP4 MoE directly into moe_acc [M, 2048] f32 (eliminates 128 MiB dn_bf DRAM round-trip!)
    pub fn can_moe_dn_acc(&self, fmt: usize, m: usize) -> bool {
        fmt == FP4 && self.use_moe_t64(m) && env_bool("FERRITE_MOE_DN_ACC", false)
    }
    pub fn moe_dn_acc(&self, ep: u64, ent: u64, nexp: u64, prs: u64, x: u64, wts: u64, moe_acc: u64, m: usize, s: &Stream) -> R<()> {
        crate::cuda::zero_async(moe_acc, m * 2048 * 4, s)?;
        let ny = if self.balanced(m) { (256 + m * 8 / self.chunk_m(m)) as u32 } else { (m * 8).min(256) as u32 };
        let f = &self.f["tc_pmoe4_nv_dn_acc_t64_s2"];
        let sm = 2 * (128 * 64 + 128 * 8 + 64 * 72 + 64 * 8);
        unsafe { f.launch((16, ny, 1), (256, 1, 1), sm as u32, s.s, &mut args![ep, ent, nexp, prs, x, wts, moe_acc])?; }
        Ok(())
    }

    /// fmt 1 = NVFP4 experts, fmt 2 = native NVFP2-Dual-G8 experts (-33% DRAM), fmt 5/6 = H32-SF4D32/64 (-42% to -47% DRAM), fmt 0 = BF16
    pub fn moe_dn_sf4d(&self, fmt: usize, do_h32: bool, ep: u64, ent: u64, nexp: u64, prs: u64, x: u64, y: u64, m: usize, s: &Stream) -> R<()> {
        let bfo: i32 = (self.bf16out && self.dn_bf != 0) as i32;
        let y = if bfo != 0 { self.dn_bf } else { y };
        let ny = if self.balanced(m) { (256 + m * 8 / self.chunk_sf4d(m)) as u32 } else { (m * 8).min(256) as u32 };
        let b = if fmt == SF4D64 { 6 } else { 5 };
        if m <= self.warp_moe_maxm {
            let suf = if do_h32 { "_h32" } else { "" };
            let f = &self.f[&format!("tc_moe_sf4d{b}_dn{suf}")];
            unsafe { f.launch((16, ny, 1), (256, 1, 1), 0, s.s, &mut args![ep, ent, nexp, prs, x, y, bfo])?; }
            return Ok(());
        }
        // PMQ down (M >= 256): 4 row blocks of 128 per CTA (grid x = 4), bit-identical to tc_pmoe_sf4d6_g0; below 256 rows the
        // entries hold ~2 tokens and the old kernel's 16-way row split is as fast (measured M = 64: 7.6 vs 7.7-8.3 ms / 40 layers)
        if self.pmoe_p && fmt == SF4D64 && m >= 256 && bfo != 0 && self.pfx & 2 != 0 {
            let nw: u32 = if self.pfx & 4 != 0 { 16 } else { 8 };
            unsafe { self.f[&format!("pfx_dn_w{nw}")].launch((4, ny, 1), (nw * 32, 1, 1), pfx_smem(nw), s.s, &mut args![ep, ent, nexp, prs, x, y])?; }
            return Ok(());
        }
        let (f, nb) = if self.pmoe_p && fmt == SF4D64 && m >= 256 { (&self.f["tc_pmq_dn_r4"], 4u32) } else { (&self.f[&format!("tc_pmoe_sf4d{b}_g0{}", self.pmoe_suf())], 16u32) };
        unsafe { f.launch((nb, ny, 1), (256, 1, 1), 0, s.s, &mut args![ep, ent, nexp, prs, x, y, bfo])?; }
        Ok(())
    }
    pub fn moe_f(&self, fmt: usize, gu: bool, ep: u64, ent: u64, nexp: u64, prs: u64, x: u64, y: u64, m: usize, s: &Stream) -> R<()> {
        let bfo: i32 = (self.bf16out && self.dn_bf != 0) as i32;
        let y = if bfo != 0 && !gu { self.dn_bf } else { y };
        let ny = if self.balanced(m) { (256 + m * 8 / self.chunk_sf4d(m)) as u32 } else { (m * 8).min(256) as u32 };
        if fmt == SF4D32 || fmt == SF4D64 {
            let b = if fmt == SF4D64 { 6 } else { 5 };
            let nb = if gu { 8 } else { 16 };
            let (f, nb) = if self.pmoe_p && fmt == SF4D64 {
                if gu { (&self.f["tc_pmq_sf4d6_g1"], nb) } else if m >= 256 { (&self.f["tc_pmq_dn_r4"], 4) } else { (&self.f["tc_pmoe_sf4d6_g0"], nb) }
            } else { (&self.f[&format!("tc_pmoe_sf4d{b}_g{}{}", gu as i32, self.pmoe_suf())], nb) };
            unsafe { f.launch((nb, ny, 1), (256, 1, 1), 0, s.s, &mut args![ep, ent, nexp, prs, x, y, bfo])?; }
            return Ok(());
        }
        if fmt == FP4 && !gu && m <= self.warp_moe_dn_maxm {
            let f = &self.f[if m <= 1 { "tc_warp_moe4_dn_c1" } else { "tc_warp_moe4_dn_c8" }];
            unsafe { f.launch((256, ny, 1), (256, 1, 1), 0, s.s, &mut args![ep, ent, nexp, prs, x, y, bfo])?; }
            return Ok(());
        }
        if fmt == FP4 && (if gu { self.gx_moe(m) } else { self.gx_moe_dn(m) }) {
            let (xq, xs) = if gu { self.gx.pack_nv4(x, 2048, 2048, m, 2, s)? } else { self.gx.pack_nv4(x, 4096, 4096, m, 4, s)? };
            return self.gx.moe(gu, ep, ent, nexp, prs, xq, xs, y, bfo, ny, s);
        }
        if fmt == FP2D8 && m >= self.tiled_min {
            let nb = (if gu { 1024 } else { 2048 } / 128) as u32;
            let st = self.pipe.max(2).min(3);
            let f = &self.f[&format!("tc_pmoe2_g{}_s{st}", gu as i32)];
            unsafe { f.launch((nb, ny, 1), (256, 1, 1), pmoe2_smem(st) as u32, s.s, &mut args![ep, ent, nexp, prs, x, y, bfo])?; }
            return Ok(());
        }
        if fmt == FP4 && m >= self.tiled_min {
            let nb = (if gu { 1024 } else { 2048 } / 128) as u32;
            if self.pipe >= 2 {
                let st = self.pipe.min(3);
                if self.moe_nvf4_mma {
                    if !gu && self.use_moe_t128(m) {
                        let f = &self.f["tc_pmoe4_nv_g0_t128_s2"];
                        let sm = 2 * (128 * 80 + 128 * 8 + 128 * 72 + 128 * 8);
                        unsafe { f.launch((nb, ny, 1), (256, 1, 1), sm as u32, s.s, &mut args![ep, ent, nexp, prs, x, y, bfo])?; }
                    } else if !gu && self.use_moe_t64(m) {
                        let f = &self.f["tc_pmoe4_nv_g0_t64_s2"];
                        let sm = 2 * (128 * 64 + 128 * 8 + 64 * 72 + 64 * 8);
                        unsafe { f.launch((nb, ny, 1), (256, 1, 1), sm as u32, s.s, &mut args![ep, ent, nexp, prs, x, y, bfo])?; }
                    } else {
                        let f = &self.f[&format!("tc_pmoe4_nv_g{}_s{st}", gu as i32)];
                        unsafe { f.launch((nb, ny, 1), (256, 1, 1), pmoe4_nv_smem(st) as u32, s.s, &mut args![ep, ent, nexp, prs, x, y, bfo])?; }
                    }
                } else {
                    let f = &self.f[&format!("tc_pmoe4_g{}_s{st}", gu as i32)];
                    unsafe { f.launch((nb, ny, 1), (256, 1, 1), pmoe4_smem(st) as u32, s.s, &mut args![ep, ent, nexp, prs, x, y, bfo])?; }
                }
                return Ok(());
            }
            let f = &self.f[&format!("tc_tmoe4_g{}", gu as i32)];
            unsafe { f.launch((nb, ny, 1), (256, 1, 1), 0, s.s, &mut args![ep, ent, nexp, prs, x, y, bfo])?; }
            return Ok(());
        }
        let ct = if m <= 16 { 1 } else if m <= 48 { 2 } else { 4 };
        if fmt == BF16 {
            let f = &self.f[&format!("tc_moe0_g{}_c{ct}", gu as i32)];
            let nb = (if gu { 1024 } else { 2048 } / 64) as u32;
            unsafe { f.launch((nb, ny, 1), (128, 1, 1), 0, s.s, &mut args![ep, ent, nexp, prs, x, y, bfo])?; }
            return Ok(());
        }
        let wt = if gu { self.wt_gu.min(2).max(1) } else { self.wt_dn.min(2).max(1) };
        let kname = if fmt == FP2D8 {
            format!("tc_moe2_g{}_c{ct}_w{wt}", gu as i32)
        } else {
            format!("tc_moe4_g{}_c{ct}_w{wt}", gu as i32)
        };
        let f = &self.f[&kname];
        let nb = (if gu { 1024 } else { 2048 } / (64 * wt)) as u32;
        unsafe { f.launch((nb, ny, 1), (128, 1, 1), 0, s.s, &mut args![ep, ent, nexp, prs, x, y, bfo])?; }
        Ok(())
    }
}

pub fn amax4(w: u64, mstride: usize, rows: usize, k: usize, nmat: usize, s: &Stream) -> R<Vec<f32>> {
    let fa = &qk()?.q4_amax;
    let amax = DBuf::new(nmat * 4)?; amax.zero()?;
    let (ms, r_, k_, ap) = (mstride as u64, rows as i32, k as i32, amax.ptr);
    unsafe { fa.launch((64, nmat as u32, 1), (256, 1, 1), 0, s.s, &mut args![w, ms, r_, k_, ap])?; }
    s.sync()?;
    Ok(amax.download(nmat)?)
}
pub fn requant4(w: u64, mstride: usize, rows: usize, k: usize, nmat: usize, s: &Stream) -> R<(DBuf, DBuf, Vec<f32>)> {
    let am = amax4(w, mstride, rows, k, nmat, s)?;
    let g: Vec<f32> = am.iter().map(|&a| (a / (6.0 * 448.0)).max(1e-30)).collect();
    requant4_g(w, mstride, rows, k, nmat, g, s)
}
pub fn requant4_g(w: u64, mstride: usize, rows: usize, k: usize, nmat: usize, g: Vec<f32>, s: &Stream) -> R<(DBuf, DBuf, Vec<f32>)> {
    let fq = &qk()?.q4_quant;
    let (ms, r_, k_) = (mstride as u64, rows as i32, k as i32);
    let dg = DBuf::from_slice(&g)?;
    let codes = DBuf::new(nmat * rows * k / 2)?; let scales = DBuf::new(nmat * rows * k / 16)?;
    let (gp, cp, sp) = (dg.ptr, codes.ptr, scales.ptr);
    unsafe { fq.launch((rows as u32, nmat as u32, 1), ((k / 16) as u32, 1, 1), 0, s.s, &mut args![w, ms, r_, k_, gp, cp, sp])?; }
    s.sync()?;
    Ok((codes, scales, g))
}
pub fn requant2(w: u64, rows: usize, k: usize, s: &Stream) -> R<(DBuf, DBuf, f32)> {
    let am = amax4(w, 0, rows, k, 1, s)?;
    let g = (am[0] / (3.0 * 448.0)).max(1e-30);
    let fq = &qk()?.q2_quant;
    let codes = DBuf::new(rows * k / 4)?;
    let scales = DBuf::new(rows * k / 32)?;
    let (r_, k_, cp, sp) = (rows as i32, k as i32, codes.ptr, scales.ptr);
    unsafe { fq.launch((rows as u32, 1, 1), ((k / 32) as u32, 1, 1), 0, s.s, &mut args![w, r_, k_, g, cp, sp])?; }
    s.sync()?;
    Ok((codes, scales, g))
}
pub fn gather_bytes(src: u64, idx: &[i32], rb: usize, s: &Stream) -> R<DBuf> {
    let f = &qk()?.gather_bytes;
    let di = DBuf::from_slice(idx)?;
    let dst = DBuf::new(idx.len() * rb)?;
    let (ip, rb_, dp) = (di.ptr, rb as i32, dst.ptr);
    unsafe { f.launch((idx.len() as u32, 1, 1), (128, 1, 1), 0, s.s, &mut args![src, ip, rb_, dp])?; }
    s.sync()?;
    Ok(dst)
}

fn cpu_dot(fmt: usize, w: &[u8], s: &[u8], ws2: f32, x: &[u16], row: usize, k: usize) -> (f64, f64) {
    let (mut acc, mut aa) = (0.0f64, 0.0f64);
    for kk in 0..k {
        let wv = match fmt {
            0 => bf16_to_f32(u16::from_le_bytes([w[(row * k + kk) * 2], w[(row * k + kk) * 2 + 1]])) as f64,
            1 => E2M1[((w[row * k / 2 + kk / 2] >> (4 * (kk % 2))) & 15) as usize] as f64 * e4m3_to_f32(s[row * k / 16 + kk / 16]) as f64 * ws2 as f64,
            _ => e4m3_to_f32(w[row * k + kk]) as f64 * 2f64.powi(s[row * k / 32 + kk / 32] as i32 - 127),
        };
        let v = wv * bf16_to_f32(x[kk]) as f64;
        acc += v; aa += v.abs();
    }
    (acc, aa)
}

fn time<F: FnMut(usize) -> R<()>>(s: &Stream, iters: usize, mut f: F) -> R<f64> {
    for i in 0..3 { f(i)?; }
    s.sync()?;
    let (e0, e1) = (Event::new()?, Event::new()?);
    e0.record(s)?;
    for i in 0..iters { f(i)?; }
    e1.record(s)?; e1.sync()?;
    Ok(e1.elapsed_ms(&e0)? as f64 * 1e3 / iters as f64)
}

/// per-iteration timing with the L2 flushed (a 64 MiB memset) before every call: cold weights, as in a real prefill
fn time_cold<F: FnMut(usize) -> R<()>>(s: &Stream, iters: usize, flush: &DBuf, mut f: F) -> R<f64> {
    for i in 0..2 { f(i)?; }
    let (e0, e1) = (Event::new()?, Event::new()?);
    let mut tot = 0.0f64;
    for i in 0..iters {
        cuda::zero_async(flush.ptr, flush.bytes, s)?;
        e0.record(s)?;
        f(i)?;
        e1.record(s)?; e1.sync()?;
        tot += e1.elapsed_ms(&e0)? as f64;
    }
    Ok(tot * 1e3 / iters as f64)
}

#[repr(C)] #[derive(Clone, Copy)]
struct ExpPtr { gc: u64, gs: u64, uc: u64, us: u64, dc: u64, ds: u64, wg: f32, wu: f32, wd: f32, pad: f32 }

/// Quick GPU microbench & correctness check for Qwen4 BF16 dense + NVFP4 MoE kernels (small memory, < 4 GB).
pub fn test(view: &str) -> R<()> {
    if crate::mem_available_gib() < 8.0 { return Err("MemAvailable < 8 GiB".into()); }
    let d = Device::open(0)?;
    let v = View::open(&PathBuf::from(view))?;
    let tc = Tc::load()?;
    let s = Stream::new()?;
    let skp = DBuf::new(16 << 20)?;
    let cap_m = 64;
    let pre = "model.language_model.layers";
    let mut worst = 0.0f64;
    let mut bad_inv = 0;
    for nm in ["attn_hyper_connection.input_mix_weight_down", "linear_attn.in_proj_qkv", "mlp.gate", "self_attn.q_proj"] {
        let li = if nm.starts_with("self_attn") { 3 } else { 0 };
        let full = format!("{pre}.{li}.{nm}");
        let wi = v.info(&format!("{full}.weight")).ok_or(format!("no {full}"))?;
        let (n, k) = (wi.shape[0], wi.shape[1]);
        let w = v.bytes(&format!("{full}.weight")).unwrap();
        let dw = DBuf::from_slice(w)?;
        for m in [1usize, 6, 8, 64] {
            let mut rng = Rng::new((n * 31 + k + m) as u64);
            let x: Vec<u16> = (0..m * k).map(|_| f32_to_bf16(rng.unif())).collect();
            let dx = DBuf::from_slice(&x)?; let dy = DBuf::new(m * n * 4)?; let dy1 = DBuf::new(n * 4)?;
            tc.dense(BF16, dw.ptr, 0, 1.0, dx.ptr, k, dy.ptr, n, n, k, m, cap_m, skp.ptr, &s)?;
            let dxl = DBuf::from_slice(&x[(m - 1) * k..])?;
            tc.dense(BF16, dw.ptr, 0, 1.0, dxl.ptr, k, dy1.ptr, n, n, k, 1, cap_m, skp.ptr, &s)?;
            s.sync()?;
            let (y, y1): (Vec<f32>, Vec<f32>) = (dy.download(m * n)?, dy1.download(n)?);
            let mut err = 0.0f64;
            for r in (0..n).step_by((n / 64).max(1)) {
                let (ry, ra) = cpu_dot(BF16, w, &[], 1.0, &x[(m - 1) * k..], r, k);
                err = err.max((y[(m - 1) * n + r] as f64 - ry).abs() / (ra + 1e-30));
            }
            worst = worst.max(err);
            let inv = (0..n).all(|r| y1[r].to_bits() == y[(m - 1) * n + r].to_bits());
            if !inv { bad_inv += 1; }
            let us = time(&s, 50, |_| tc.dense(BF16, dw.ptr, 0, 1.0, dx.ptr, k, dy.ptr, n, n, k, m, cap_m, skp.ptr, &s))?;
            println!("bf16 {nm:<44} N={n:<5} K={k:<5} M={m:<3} err {err:.1e} inv {} {us:7.1} us", if inv { "ok" } else { "DIFF" });
        }
    }
    // Grouped NVFP4 MoE check on layer 0 (256 experts, ~400 MB)
    let mut keep = vec![];
    let mut ex = vec![];
    let mut host0: Vec<[(&[u8], &[u8], f32); 3]> = vec![];
    for e in 0..256 {
        let mut t = [(0u64, 0u64, 0f32); 3];
        let mut h: [(&[u8], &[u8], f32); 3] = [(&[], &[], 0.0); 3];
        for (j, pj) in ["gate_proj", "up_proj", "down_proj"].iter().enumerate() {
            let p = format!("{pre}.0.mlp.experts.{e}.{pj}");
            let c = v.bytes(&format!("{p}.weight")).unwrap(); let sc = v.bytes(&format!("{p}.weight_scale")).unwrap();
            let ws2 = v.f32_scalar(&format!("{p}.weight_scale_2")).unwrap();
            let (dc, dsc) = (DBuf::from_slice(c)?, DBuf::from_slice(sc)?);
            t[j] = (dc.ptr, dsc.ptr, ws2); h[j] = (c, sc, ws2);
            keep.push(dc); keep.push(dsc);
        }
        ex.push(ExpPtr { gc: t[0].0, gs: t[0].1, uc: t[1].0, us: t[1].1, dc: t[2].0, ds: t[2].1, wg: t[0].2, wu: t[1].2, wd: t[2].2, pad: 0.0 });
        host0.push(h);
    }
    let dep = DBuf::from_slice(&ex)?;
    let (ent, nexp, prs) = (DBuf::new(2048 * 12)?, DBuf::new(16)?, DBuf::new(256 * 8 * 4)?);
    let mut tc_f32 = Tc::load()?;
    tc_f32.bf16out = false;
    for m in [1usize, 6, 8, 64] {
        let mut rng = Rng::new(77 + m as u64);
        let mut ids = vec![0i32; m * 8];
        for r in 0..m {
            let mut ch = vec![];
            while ch.len() < 8 { let e = (rng.next() % 256) as i32; if !ch.contains(&e) { ch.push(e); } }
            ids[r * 8..r * 8 + 8].copy_from_slice(&ch);
        }
        let x: Vec<u16> = (0..m * 2048).map(|_| f32_to_bf16(rng.unif())).collect();
        let a: Vec<u16> = (0..m * 4096).map(|_| f32_to_bf16(rng.unif())).collect();
        let (dids, dx, da) = (DBuf::from_slice(&ids)?, DBuf::from_slice(&x)?, DBuf::from_slice(&a)?);
        let (dgu, ddn) = (DBuf::new(m * 8192 * 4)?, DBuf::new(m * 9 * 2048 * 4)?);
        tc_f32.moe_group(dids.ptr, m * 8, ent.ptr, nexp.ptr, prs.ptr, &s)?;
        tc_f32.moe(true, dep.ptr, ent.ptr, nexp.ptr, prs.ptr, dx.ptr, dgu.ptr, m, &s)?;
        tc_f32.moe(false, dep.ptr, ent.ptr, nexp.ptr, prs.ptr, da.ptr, ddn.ptr, m, &s)?;
        s.sync()?;
        let (gu, dn): (Vec<f32>, Vec<f32>) = (dgu.download(m * 8192)?, ddn.download(m * 9 * 2048)?);
        let mut err = 0.0f64;
        for r in [0, m - 1] {
            for kk in [0usize, 7] {
                let e = ids[r * 8 + kk] as usize;
                let h = host0[e];
                for n in (0..512).step_by(37) {
                    let (g, ga) = cpu_dot(FP4, h[0].0, h[0].1, h[0].2, &x[r * 2048..(r + 1) * 2048], n, 2048);
                    let (u, ua) = cpu_dot(FP4, h[1].0, h[1].1, h[1].2, &x[r * 2048..(r + 1) * 2048], n, 2048);
                    err = err.max((gu[r * 8192 + 2 * kk * 512 + n] as f64 - g).abs() / (ga + 1e-30));
                    err = err.max((gu[r * 8192 + (2 * kk + 1) * 512 + n] as f64 - u).abs() / (ua + 1e-30));
                }
                for n in (0..2048).step_by(97) {
                    let (dd, da_) = cpu_dot(FP4, h[2].0, h[2].1, h[2].2, &a[r * 4096 + kk * 512..r * 4096 + kk * 512 + 512], n, 512);
                    err = err.max((dn[(r * 9 + kk) * 2048 + n] as f64 - dd).abs() / (da_ + 1e-30));
                }
            }
        }
        worst = worst.max(err);
        println!("moe4 M={m:<3} err {err:.1e}");
    }
    d.sync()?;
    println!("test-tc: worst err {worst:.2e}, inv failures {bad_inv}");
    if worst > 1e-5 || bad_inv > 0 { return Err("test-tc FAILED".into()); }
    Ok(())
}

/// gemm-roof: tensor-core roof for the three mma flavours (registers, and operands re-read from shared memory per step).
pub fn gemm_roof() -> R<()> {
    use cuda::attr::*;
    let d = Device::open(0)?;
    let gx = Gx::load()?;
    let s = Stream::new()?;
    let o = DBuf::new(4)?;
    println!("GB10: SMs {}  threads/SM {}  smem/SM {} KiB  smem/block {} KiB  L2 {} MiB  clock {} MHz",
             d.attr(SM_COUNT), d.attr(MAX_THREADS_PER_SM), d.attr(MAX_SMEM_PER_SM) >> 10, d.attr(MAX_SMEM_PER_BLOCK_OPTIN) >> 10, d.attr(L2_CACHE_SIZE) >> 20, d.attr(CLOCK_RATE) / 1000);
    println!("occupancy: 100 KiB of shared memory per SM -> one 256/512-thread CTA with 50-99 KiB, or two with <= 50 KiB");
    let it = 2048i32;
    for (fl, name, fpm) in [(0usize, "bf16 m16n8k16", 4096.0f64), (3, "mxfp8 m16n8k32", 8192.0), (1, "nvfp4 m16n8k64", 16384.0)] {
        // smem rows of 144 B put the 32 lanes of a fragment load on 32 different banks; 128 B puts 8 lanes on each bank
        for (mode, stride, label) in [(0i32, 144i32, "registers"), (1, 144, "smem, no conflict"), (1, 128, "smem, 8-way bank"), (2, 144, "smem + barrier/4")] {
            let mut line = format!("{name:<15} {label:<16}");
            for (ct, blocks, threads) in [(8usize, 48u32, 256u32), (16, 48, 256), (8, 48, 512), (16, 48, 512), (8, 96, 256), (8, 144, 256), (16, 96, 256)] {
                let sm = ((threads as usize / 32) * 16 + 8 * ct) * stride as usize;
                if sm * (blocks as usize / 48) > 100 * 1024 { line += &format!("  {:>14}", "-"); continue; }
                gx.roof(fl, ct, blocks, threads, it, mode, stride, o.ptr, &s)?;
                s.sync()?;
                let (e0, e1) = (Event::new()?, Event::new()?);
                e0.record(&s)?;
                for _ in 0..3 { gx.roof(fl, ct, blocks, threads, it, mode, stride, o.ptr, &s)?; }
                e1.record(&s)?; e1.sync()?;
                let ms = e1.elapsed_ms(&e0)? as f64 / 3.0;
                let fl_tot = fpm * 4.0 * ct as f64 * it as f64 * (blocks * threads / 32) as f64;
                line += &format!("  {:>7.1} TFLOPS", fl_tot / ms * 1e-9);
            }
            println!("{line}");
        }
    }
    println!("columns: (tokens-tiles/warp, CTAs, threads) = (8,48,256) (16,48,256) (8,48,512) (16,48,512) (8,96,256) (8,144,256) (16,96,256)");
    d.sync()?;
    Ok(())
}

fn rand_bf16(n: usize, seed: u64, rowk: usize) -> Vec<u16> {
    let mut rng = Rng::new(seed);
    let mut v = vec![0u16; n];
    let mut sc = 1.0f32;
    for i in 0..n {
        if rowk > 0 && i % rowk == 0 { sc = 0.25 + 4.0 * rng.unif().abs(); }
        v[i] = f32_to_bf16(rng.unif() * sc);
    }
    v
}
fn rand_bytes(n: usize, seed: u64, lo: u8, span: u8) -> Vec<u8> {
    let mut rng = Rng::new(seed);
    let mut v = vec![0u8; n];
    for c in v.chunks_mut(8) { let x = rng.next().to_le_bytes(); for (i, b) in c.iter_mut().enumerate() { *b = if span == 0 { x[i] } else { lo + x[i] % span }; } }
    v
}
fn fnv(b: &[u8]) -> u64 { let mut h = 0xcbf29ce484222325u64; for &x in b { h ^= x as u64; h = h.wrapping_mul(0x100000001b3); } h }

/// gemm-bench: every prefill GEMM path in isolation at the real shapes (M = FERRITE_GB_M, default 4096), synthetic operands.
/// Runs the old kernels (gx mask 0) and the gx kernels from one binary, compares outputs bit for bit, prints ms and TFLOPS.
pub fn gemm_bench() -> R<()> {
    if crate::mem_available_gib() < 16.0 { return Err("MemAvailable < 16 GiB".into()); }
    let d = Device::open(0)?;
    let mut tc = Tc::load()?;
    let s = Stream::new()?;
    let m = env_usize("FERRITE_GB_M", 4096);
    let iters = env_usize("FERRITE_GB_ITERS", 8);
    let only = std::env::var("FERRITE_GB_ONLY").unwrap_or_default();
    let mask_new = if tc.gx.mask == 0 { 6 } else { tc.gx.mask };
    tc.skp_bytes = 64 << 20;
    let skp = DBuf::new(tc.skp_bytes)?;
    let cap_m = 4 * m;
    println!("gemm-bench M={m}  gx tile: dense {} rows x {} tokens, experts 128 rows x {} tokens  (register roof: bf16 122, mxfp8 242, nvfp4 486 TFLOPS; L2 -> SM stream ~1.1-1.5 TB/s, DRAM 240 GB/s)",
             16 * tc.gx.d_geo.0 * tc.gx.d_geo.3, 8 * tc.gx.d_geo.1 * tc.gx.d_geo.2, tc.gx.moe_chunk());
    // (name, fmt, [(n, bf16_out)], k)
    let cases: Vec<(&str, usize, Vec<(usize, bool)>, usize)> = vec![
        ("gdn qkv mx8 8192x2048", MX8, vec![(8192, true)], 2048),
        ("attn q/k/v mx8 8192+512+512 x2048", MX8, vec![(8192, true), (512, false), (512, false)], 2048),
        ("hc down mx8 256x8192", MX8, vec![(256, false)], 8192),
        ("gdn z fp4 4096x2048", FP4, vec![(4096, true)], 2048),
        ("out_proj fp4 2048x4096", FP4, vec![(2048, true)], 4096),
        ("shared g+u fp4 2x512x2048", FP4, vec![(512, false), (512, false)], 2048),
        ("shared down fp4 2048x512", FP4, vec![(2048, true)], 512),
        ("router bf16 256(+1)x2048", BF16, vec![(256, false), (1, false)], 2048),
    ];
    if std::env::var("FERRITE_GB_UPMIX").is_ok() {
        let h = DBuf::from_slice(&rand_bf16(m * 8192, 4321, 8192))?;
        let rv: Vec<f32> = (0..m * 4).map(|i| 0.5 + (i % 7) as f32 * 0.1).collect();
        let rinv = DBuf::from_slice(&rv)?;
        let nw = DBuf::from_slice(&rand_bf16(8192, 99, 0))?;
        let wb = DBuf::from_slice(&rand_bf16(8192 * 256, 777, 0))?;
        let (c, sc) = requant8(wb.ptr, 8192, 256, &s)?;
        let act = DBuf::from_slice(&rand_bf16(m * 256, 55, 256))?;
        let (xq, xs) = tc.gx.pack_mx8(act.ptr, 256, 256, m, 0, &s)?;
        let y = DBuf::new(m * 2048 * 2)?;
        let flops = 2.0 * (256 * 8192 * m) as f64;
        let mut h0 = 0u64;
        for (vi, v) in [0usize, 48, 96, 144, 192].iter().enumerate() {
            tc.upmix4.set(*v);
            y.zero()?;
            let us = time(&s, iters, |_| tc.upmix_h_pq(c.ptr, sc.ptr, xq, xs, m, h.ptr, rinv.ptr, nw.ptr, y.ptr, &s))?;
            s.sync()?;
            let b: Vec<u8> = y.download(m * 2048 * 2)?;
            let hh = fnv(&b);
            if vi == 0 { h0 = hh; }
            println!("upmix M={m} ncta {v:<4} {:8.3} ms {:6.1} TFLOPS {}", us / 1e3, flops / us * 1e-6, if hh == h0 { "bit-identical" } else { "DIFFERENT" });
        }
        tc.upmix4.set(0);
        return Ok(());
    }
    if std::env::var("FERRITE_GB_BULK").is_ok() {
        // pf-dense probe: streaming bandwidth with 1D bulk copies (one issuing thread per CTA, S-slot ring)
        let mo = Module::load(cuda::cubin("gemmx"))?;
        let f = mo.func("gx_bulk_probe")?;
        f.set_max_dyn_smem(98304)?;
        let big = DBuf::new(512 << 20)?;
        cuda::zero_async(big.ptr, 512 << 20, &s)?;
        let o = DBuf::new(4)?;
        for span_mb in [16usize, 512] {
            for (chunk, st) in [(4096usize, 4usize), (8192, 4), (16384, 2), (16384, 4), (32768, 2), (32768, 3), (16384, 6)] {
                for ctas in [48u32, 96, 144] {
                    let smem = chunk * st;
                    if smem * (ctas as usize / 48) > 98304 { continue; }
                    let total = 1usize << 30;
                    let nit = (total / chunk / ctas as usize) as i32;
                    let (p, span, ch, stt, op) = (big.ptr, (span_mb << 20) as u64, chunk as i32, st as i32, o.ptr);
                    let us = time(&s, 3, |_| { unsafe { f.launch((ctas, 1, 1), (32, 1, 1), smem as u32, s.s, &mut args![p, span, ch, nit, stt, op])?; } Ok(()) })?;
                    println!("bulk span {span_mb:3} MiB chunk {chunk:6} stages {st} ctas {ctas:3}: {:7.1} GB/s", (nit as usize * chunk * ctas as usize) as f64 / us / 1e3);
                }
            }
        }
        return Ok(());
    }
    if let Ok(vs) = std::env::var("FERRITE_GB_GX2") {
        // pf-dense: prefill MXFP8 GEMMs (prepacked) through gx_dense (v0) and the gx_dense2 variants listed, bit compare vs v0
        // entries: N = gx_dense2 config N, gN = gx_dense3 (blocked, bulk copies) config N
        let vars: Vec<(bool, usize)> = std::iter::once((false, 0)).chain(vs.split(',').filter_map(|v| if let Some(g) = v.strip_prefix('g') { g.parse().ok().map(|x| (true, x)) } else { v.parse().ok().map(|x| (false, x)) })).collect();
        let gcases: Vec<(&str, usize, Vec<(usize, bool)>, usize)> = vec![
            ("gdn qkv+z mx8 8192+4096 x2048", m, vec![(8192, true), (4096, true)], 2048),
            ("attn q/k/v mx8 8192+512+512 x2048", m, vec![(8192, true), (512, false), (512, false)], 2048),
            ("mix out mx8 2048x4096 (1024-row strip)", m.min(1024), vec![(2048, true)], 4096),
            ("mix out mx8 2048x4096 (full M)", m, vec![(2048, true)], 4096),
            ("shared g+u mx8 2x512x2048", m, vec![(512, false), (512, false)], 2048),
            ("shared down mx8 2048x512", m, vec![(2048, true)], 512),
        ];
        let flush = DBuf::new(64 << 20)?;
        for (name, mc, ns, k) in &gcases {
            if !only.is_empty() && !name.contains(only.as_str()) { continue; }
            let (mc, k) = (*mc, *k);
            let x = DBuf::from_slice(&rand_bf16(mc * k, 1234 + k as u64, k))?;
            let mut keep = vec![];
            let mut mats = vec![];
            let mut ys: Vec<DBuf> = vec![];
            let mut flops = 0.0f64;
            for (i, &(n, bfo)) in ns.iter().enumerate() {
                let wb = DBuf::from_slice(&rand_bf16(n * k, 77 + (i * 13 + n) as u64, 0))?;
                let (c, sc) = requant8(wb.ptr, n, k, &s)?;
                mats.push((c.ptr, sc.ptr, 1.0f32, n, 0u64, if bfo { n | BF16_OUT } else { n }));
                keep.push(c); keep.push(sc); keep.push(wb);
                let y = DBuf::new(mc * n * 4)?;
                ys.push(y);
                flops += 2.0 * (n * k * mc) as f64;
            }
            for (t, y) in mats.iter_mut().zip(&ys) { t.4 = y.ptr; }
            let (xq, xs) = tc.gx.pack_mx8(x.ptr, k, k, mc, 0, &s)?;
            let mut h0 = 0u64;
            let mut line = format!("{name:<40} M={mc}");
            tc.gx.clear_wblk();
            let xb = tc.gx.pack_x3(x.ptr, k, k, mc, 8, &s)?;
            for &(g3, v) in &vars {
                tc.gx.gx2.set(if g3 { 0 } else { v });
                tc.gx.gx3.set(if g3 { v } else { 0 });
                for y in &ys { cuda::zero_async(y.ptr, y.bytes, &s)?; }
                if g3 { tc.gx.dense3(&mats, xb, k, mc, &s)? } else { tc.gx.dense(3, &mats, xq, xs, k, mc, &s)? }
                s.sync()?;
                let mut h = 0u64;
                for (t, y) in mats.iter().zip(&ys) { let b: Vec<u8> = y.download(mc * (t.3) * if t.5 & BF16_OUT != 0 { 2 } else { 4 })?; h ^= fnv(&b).rotate_left(h as u32 & 31); }
                if v == 0 && !g3 { h0 = h; }
                let us = time(&s, iters, |_| -> R<()> { if g3 { tc.gx.dense3(&mats, xb, k, mc, &s) } else { tc.gx.dense(3, &mats, xq, xs, k, mc, &s) } })?;
                line += &format!(" | {}{v} {:.3} ms {:.0} TF{}", if g3 { "g" } else { "v" }, us / 1e3, flops / us * 1e-6, if h == h0 { "" } else { " DIFF" });
                if std::env::var("FERRITE_GB_COLD").is_ok() {
                    let tc_ = tc.gx.pack_x3(x.ptr, k, k, mc, 8, &s).map(|_| ());
                    tc_?;
                    let tcold = time_cold(&s, iters, &flush, |_| -> R<()> {
                        if g3 { let xb2 = tc.gx.pack_x3(x.ptr, k, k, mc, 8, &s)?; tc.gx.dense3(&mats, xb2, k, mc, &s) }
                        else { let (q, sc) = tc.gx.pack_mx8(x.ptr, k, k, mc, 0, &s)?; tc.gx.dense(3, &mats, q, sc, k, mc, &s) }
                    })?;
                    line += &format!(" [cold+pack {:.3}]", tcold / 1e3);
                }
                if std::env::var("FERRITE_GB_PARTS").is_ok() {
                    line += " (";
                    for (abl, nm) in [(2, "noepi"), (3, "stream"), (18, "mma")] {
                        if g3 && abl == 18 { continue; }
                        tc.gx.abl = abl;
                        let tg = time(&s, iters, |_| -> R<()> { if g3 { tc.gx.dense3(&mats, xb, k, mc, &s) } else { tc.gx.dense(3, &mats, xq, xs, k, mc, &s) } })?;
                        line += &format!("{nm} {:.3} ", tg / 1e3);
                    }
                    tc.gx.abl = 0;
                    line += ")";
                }
            }
            println!("{line}");
        }
        tc.gx.gx2.set(0);
        tc.gx.gx3.set(0);
        return Ok(());
    }
    if std::env::var("FERRITE_GB_HCDN").is_ok() {
        let k = 8192usize;
        let h = DBuf::from_slice(&rand_bf16(m * k, 4321, k))?;
        let rv: Vec<f32> = (0..m * 4).map(|i| 0.5 + (i % 7) as f32 * 0.1).collect();
        let rinv = DBuf::from_slice(&rv)?;
        let nw = DBuf::from_slice(&rand_bf16(k, 99, 0))?;
        let wb = DBuf::from_slice(&rand_bf16(256 * k, 777, 0))?;
        let (c, sc) = requant8(wb.ptr, 256, k, &s)?;
        let y = DBuf::new(m * 260 * 4)?;
        let flops = 2.0 * (256 * k * m) as f64;
        let mut h0 = 0u64;
        for v in 0..=XQH2_CFG.len() {
            tc.gx.xqh_v.set(v);
            let us = time(&s, iters, |_| tc.gx.dense_xqh(&[(c.ptr, sc.ptr, 1.0, 256, y.ptr, 260)], h.ptr, rinv.ptr, nw.ptr, k, m, &s))?;
            s.sync()?;
            let b: Vec<u8> = y.download(m * 260 * 4)?;
            let hh = fnv(&b);
            if v == 0 { h0 = hh; }
            let cfg = if v == 0 { "old".to_string() } else { format!("{:?}", XQH2_CFG[v - 1]) };
            println!("hcdn M={m} v{v} {cfg:<16} {:8.3} ms {:6.1} TFLOPS {}", us / 1e3, flops / us * 1e-6, if hh == h0 { "bit-identical" } else { "DIFFERENT" });
        }
        tc.gx.xqh_v.set(0);
        return Ok(());
    }
    for (name, fmt, ns, k) in &cases {
        if !only.is_empty() && !name.contains(only.as_str()) { continue; }
        let (fmt, k) = (*fmt, *k);
        let x = DBuf::from_slice(&rand_bf16(m * k, 1234 + k as u64, k))?;
        let mut keep = vec![];
        let mut mats = vec![];
        let mut ys: Vec<DBuf> = vec![];
        let mut flops = 0.0f64;
        for (i, &(n, bfo)) in ns.iter().enumerate() {
            let wb = DBuf::from_slice(&rand_bf16(n * k, 77 + (i * 13 + n) as u64, 0))?;
            let (w, ws, ws2) = match fmt {
                MX8 => { let (c, sc) = requant8(wb.ptr, n, k, &s)?; let r = (c.ptr, sc.ptr, 1.0f32); keep.push(c); keep.push(sc); r }
                FP4 => { let (c, sc, g) = requant4(wb.ptr, 0, n, k, 1, &s)?; let r = (c.ptr, sc.ptr, g[0]); keep.push(c); keep.push(sc); r }
                _ => (wb.ptr, 0u64, 1.0f32),
            };
            keep.push(wb);
            let y = DBuf::new(m * n * 4)?;
            mats.push((w, ws, ws2, n, y.ptr, if bfo { n | BF16_OUT } else { n }, m * n * if bfo { 2 } else { 4 }));
            ys.push(y);
            flops += 2.0 * (n * k * m) as f64;
        }
        let call: Vec<(u64, u64, f32, usize, u64, usize)> = mats.iter().map(|t| (t.0, t.1, t.2, t.3, t.4, t.5)).collect();
        let mut res = vec![];
        for mask in [0usize, mask_new] {
            tc.gx.mask = mask;
            let run = |_: usize| -> R<()> {
                if call.len() == 1 { let c = call[0]; tc.dense(fmt, c.0, c.1, c.2, x.ptr, k, c.4, c.5, c.3, k, m, cap_m, skp.ptr, &s) }
                else if fmt == BF16 { let v: Vec<_> = call.iter().map(|c| (fmt, c.0, c.1, c.2, c.3, c.4, c.5)).collect(); tc.multi_mix(&v, x.ptr, k, k, m, cap_m, skp.ptr, &s) }
                else { tc.multi(fmt, &call, x.ptr, k, k, m, cap_m, skp.ptr, &s) }
            };
            let us = time(&s, iters, run)?;
            s.sync()?;
            let mut h = 0u64;
            for (t, y) in mats.iter().zip(&ys) { let b: Vec<u8> = y.download(t.6)?; h ^= fnv(&b).rotate_left(h as u32 & 31); }
            res.push((us, h));
        }
        println!("{name:<36} old {:8.3} ms {:6.1} TFLOPS | gx {:8.3} ms {:6.1} TFLOPS | {}",
                 res[0].0 / 1e3, flops / res[0].0 * 1e-6, res[1].0 / 1e3, flops / res[1].0 * 1e-6, if res[0].1 == res[1].1 { "bit-identical" } else { "DIFFERENT" });
        if std::env::var("FERRITE_GB_PARTS").is_ok() && (fmt == FP4 || (fmt == MX8 && ns[0].0 <= 256)) {
            let mut line = "    parts:".to_string();
            tc.gx.mask = mask_new;
            for (abl, nm) in [(0, "gemm"), (2, "no epilogue"), (3, "streaming only")] {
                tc.gx.abl = abl;
                let tg = time(&s, iters, |_| if call.len() == 1 { let c = call[0]; tc.dense(fmt, c.0, c.1, c.2, x.ptr, k, c.4, c.5, c.3, k, m, cap_m, skp.ptr, &s) } else { tc.multi(fmt, &call, x.ptr, k, k, m, cap_m, skp.ptr, &s) })?;
                line += &format!(" {nm} {:.3} ms,", tg / 1e3);
            }
            tc.gx.abl = 0;
            println!("{line}");
        }
        if fmt == MX8 && ns[0].0 > 256 && std::env::var("FERRITE_GB_PARTS").is_ok() {
            let tp = time(&s, iters, |_| tc.gx.pack_mx8(x.ptr, k, k, m, 0, &s).map(|_| ()))?;
            let (xq, xs) = tc.gx.pack_mx8(x.ptr, k, k, m, 0, &s)?;
            let mut line = format!("    parts: pack {:.3} ms", tp / 1e3);
            for (abl, nm) in [(0, "gemm"), (2, "no epilogue"), (3, "streaming only"), (18, "mma only")] {
                tc.gx.abl = abl;
                let tg = time(&s, iters, |_| tc.gx.dense(3, &call, xq, xs, k, m, &s))?;
                line += &format!(", {nm} {:.3} ms", tg / 1e3);
            }
            tc.gx.abl = 0;
            println!("{line}");
        }
    }
    // routed experts: 256 experts with their own weight memory (random valid NVFP4 bytes), uniform top-8 routing
    if only.is_empty() || "experts".contains(only.as_str()) {
        let (ng, nd) = (512 * 1024, 2048 * 256);
        let (sg_, sd_) = (512 * 128, 2048 * 32);
        let per = 2 * (ng + sg_) + nd + sd_;
        let arena = DBuf::from_slice(&{
            let mut v = rand_bytes(256 * per, 99, 0, 0);
            for e in 0..256 { let b = e * per; for (o, n) in [(ng, sg_), (2 * ng + sg_, sg_), (2 * (ng + sg_) + nd, sd_)] { for x in &mut v[b + o..b + o + n] { *x = 0x28 + (*x & 0x1f); } } }
            v
        })?;
        let share = env_usize("FERRITE_GB_SHAREW", 0);
        let ex: Vec<ExpPtr> = (0..256).map(|e| {
            let b = arena.ptr + ((if share > 0 { e % share } else { e }) * per) as u64;
            ExpPtr { gc: b, gs: b + ng as u64, uc: b + (ng + sg_) as u64, us: b + (2 * ng + sg_) as u64, dc: b + (2 * (ng + sg_)) as u64, ds: b + (2 * (ng + sg_) + nd) as u64,
                     wg: 0.01, wu: 0.02, wd: 0.015, pad: 0.0 }
        }).collect();
        let dep = DBuf::from_slice(&ex)?;
        let zipf = env_usize("FERRITE_GB_SKEW", 0);
        let mut rng = Rng::new(4242);
        let mut ids = vec![0i32; m * 8];
        for r in 0..m {
            let mut ch: Vec<i32> = vec![];
            while ch.len() < 8 {
                let u = (rng.next() % 65536) as f64 / 65536.0;
                let e = if zipf > 0 { (256.0 * u.powi(zipf as i32 + 1)) as i32 } else { (u * 256.0) as i32 };
                if !ch.contains(&e) { ch.push(e); }
            }
            ids[r * 8..r * 8 + 8].copy_from_slice(&ch);
        }
        let dids = DBuf::from_slice(&ids)?;
        let x = DBuf::from_slice(&rand_bf16(m * 2048, 5, 2048))?;
        let a = DBuf::from_slice(&rand_bf16(m * 4096, 6, 512))?;
        let (ent, nexp, prs) = (DBuf::new((256 + m) * 12 + 4096)?, DBuf::new(16)?, DBuf::new(m * 8 * 4)?);
        let (dgu, ddn) = (DBuf::new(m * 8192 * 4)?, DBuf::new(m * 9 * 2048 * 4)?);
        let dnbf = DBuf::new(m * 8 * 2048 * 2)?;
        tc.dn_bf = dnbf.ptr;
        let mut res = vec![];
        for mask in [0usize, mask_new] {
            tc.gx.mask = mask;
            let tg = time(&s, iters, |_| tc.moe_group(dids.ptr, m * 8, ent.ptr, nexp.ptr, prs.ptr, &s))?;
            let tgu = time(&s, iters, |_| tc.moe(true, dep.ptr, ent.ptr, nexp.ptr, prs.ptr, x.ptr, dgu.ptr, m, &s))?;
            let tdn = time(&s, iters, |_| tc.moe(false, dep.ptr, ent.ptr, nexp.ptr, prs.ptr, a.ptr, ddn.ptr, m, &s))?;
            s.sync()?;
            let ne: Vec<i32> = nexp.download(1)?;
            let hg = fnv(&dgu.download::<u8>(m * 8192 * 2)?);
            let hd = fnv(&dnbf.download::<u8>(m * 8 * 2048 * 2)?);
            res.push((tg, tgu, tdn, hg, hd, ne[0]));
        }
        let (fg, fd) = (2.0 * (m * 8 * 1024 * 2048) as f64, 2.0 * (m * 8 * 2048 * 512) as f64);
        for (nm, i, fl) in [("experts gate+up nvfp4", 1usize, fg), ("experts down nvfp4", 2, fd)] {
            let (o, n) = (if i == 1 { res[0].1 } else { res[0].2 }, if i == 1 { res[1].1 } else { res[1].2 });
            let same = if i == 1 { res[0].3 == res[1].3 } else { res[0].4 == res[1].4 };
            println!("{nm:<36} old {:8.3} ms {:6.1} TFLOPS | gx {:8.3} ms {:6.1} TFLOPS | {}", o / 1e3, fl / o * 1e-6, n / 1e3, fl / n * 1e-6, if same { "bit-identical" } else { "DIFFERENT" });
        }
        println!("  group {:.3} / {:.3} ms, entries {} / {}", res[0].0 / 1e3, res[1].0 / 1e3, res[0].5, res[1].5);
    }
    d.sync()?;
    Ok(())
}

/// hc-bench: hyper-connection write-back kernels in isolation at M = FERRITE_HB_M (default 4096), synthetic operands.
/// Old (fwdb.cu) vs new (hcx.cu) from one binary, outputs compared bit for bit. FERRITE_HB_ABL is passed to kernels that take it.
pub fn hc_bench() -> R<()> {
    if crate::mem_available_gib() < 16.0 { return Err("MemAvailable < 16 GiB".into()); }
    let _d = Device::open(0)?;
    let s = Stream::new()?;
    let m = env_usize("FERRITE_HB_M", 4096);
    let iters = env_usize("FERRITE_HB_ITERS", 10);
    let only = std::env::var("FERRITE_HB_ONLY").unwrap_or_default();
    let (d, sd) = (2048usize, 8192usize);
    let mo = Module::load(cuda::cubin("fwdb"))?;
    let mx = Module::load(cuda::cubin("hcx"))?;
    let old = mo.func("hc_wb_norm_b")?;
    let h0 = DBuf::from_slice(&rand_bf16(m * sd, 11, sd))?;
    let h = DBuf::new(m * sd * 2)?;
    let branch = DBuf::from_slice(&rand_bf16(m * d, 12, d))?;
    let sb = DBuf::from_slice(&rand_bf16(m * 8 * d, 13, d))?;
    let sdb = DBuf::from_slice(&rand_bf16(m * d, 14, d))?;
    let mut rng = Rng::new(15);
    let wts: Vec<f32> = (0..m * 9).map(|_| rng.unif().abs() * 0.3).collect();
    let inj: Vec<f32> = (0..m * 4).map(|_| bf16_to_f32(f32_to_bf16(1.0 + rng.unif()))).collect();
    let (wts, inj) = (DBuf::from_slice(&wts)?, DBuf::from_slice(&inj)?);
    let nw = DBuf::from_slice(&rand_bf16(sd, 16, 0))?;
    let injw = DBuf::from_slice(&rand_bf16(4 * sd, 17, 0))?;
    let normed = DBuf::new(m * sd * 2)?;
    let inj_out = DBuf::new(m * 4 * 4)?;
    let (mi, nul, ns) = (m as i32, 0u64, 9i32);
    let (hp, brp, sbp, sdp, wtp, injp, nwp, nrp, iwp, iop) = (h.ptr, branch.ptr, sb.ptr, sdb.ptr, wts.ptr, inj.ptr, nw.ptr, normed.ptr, injw.ptr, inj_out.ptr);
    // (label, kernel name or "" for old, threads per block, rows per block)
    let mut vars: Vec<(String, String, usize, usize)> = vec![("old 1024/row".into(), String::new(), 1024, 1)];
    for spec in std::env::var("FERRITE_HB_VARS").unwrap_or("hc_wb_abl:1024:1".into()).split(',') {
        let p: Vec<&str> = spec.split(':').collect();
        vars.push((spec.to_string(), p[0].to_string(), p[1].parse().unwrap(), p[2].parse().unwrap()));
    }
    if only.is_empty() || only == "wtest" {
        let nb = 256usize << 20;
        let buf = DBuf::new(nb)?;
        let f = mx.func("hx_wtest")?;
        let p = buf.ptr;
        for (mode, name) in [(0i32, "16 B stores, 4 threads per line"), (1, "64 B by one thread"), (2, "2 B stores"), (3, "read line, then 64 B by one thread")] {
            let us = time(&s, 5, |_| { unsafe { f.launch((1536, 1, 1), (512, 1, 1), 0, s.s, &mut args![p, nb, mode])?; } Ok(()) })?;
            println!("DRAM write probe, {name:36}: {:6.1} GB/s", nb as f64 / us / 1e3);
        }
    }
    if only == "wtest" {
        let buf = DBuf::new(256 << 20)?;
        let f = mx.func("hx_wtest")?;
        let p = buf.ptr;
        for mb in [2usize, 4, 8, 16, 32, 64] {
            let nb = mb << 20;
            for mode in [0i32, 2, 3] {
                let us = time(&s, 200, |_| { unsafe { f.launch((96, 1, 1), (512, 1, 1), 0, s.s, &mut args![p, nb, mode])?; } Ok(()) })?;
                println!("rewrite a {mb:3} MiB window, mode {mode}: {:7.1} us  {:6.1} GB/s", us, nb as f64 / us / 1e3);
            }
        }
        return Ok(());
    }
    let abl = env_usize("FERRITE_HB_ABL", 0) as i32;
    if only.is_empty() || only.starts_with("upmix") {
        // HC up 8192x256 (MXFP8, rows permuted 4d+s) + sigmoid gate + mix over the 4 streams
        let mt = Module::load(cuda::cubin("tcg"))?;
        let up_bf = DBuf::from_slice(&rand_bf16(sd * 256, 21, 0))?;
        let (wq, wsc) = requant8(up_bf.ptr, sd, 256, &s)?;
        let x = DBuf::from_slice(&rand_bf16(m * 256, 22, 256))?;
        let nrm = DBuf::from_slice(&rand_bf16(m * sd, 23, sd))?;
        let mixed = DBuf::new(m * d * 2)?;
        let (wp, wsp, xp, np, mp) = (wq.ptr, wsc.ptr, x.ptr, nrm.ptr, mixed.ptr);
        let sm = (2 * mx8_pt_stage(16)) as u32;
        let mut ref_h = 0u64;
        let mut uv: Vec<String> = vec!["old".into(), "abl".into()];
        for v in std::env::var("FERRITE_HB_UVARS").unwrap_or_default().split(',') { if !v.is_empty() { uv.push(v.to_string()); } }
        for v in &uv {
            let run = |_: usize| -> R<()> {
                unsafe {
                    match v.as_str() {
                        "old" => { let f = mt.func("tc_mxf8_upmix_r16_s2")?; f.set_max_dyn_smem(sm as i32).ok(); f.launch((((m + 63) / 64) as u32, 64, 1), (256, 1, 1), sm, s.s, &mut args![wp, wsp, xp, mi, np, mp])?; }
                        "abl" => { let f = mt.func("tc_mxf8_upmix_abl")?; f.launch((((m + 63) / 64) as u32, 64, 1), (256, 1, 1), sm, s.s, &mut args![wp, wsp, xp, mi, np, mp, abl])?; }
                        spec => {
                            // name:threads:tokens_per_cta:ny:smem_bytes
                            let p: Vec<&str> = spec.split(':').collect();
                            let f = if p[0].starts_with("tc_") { mt.func(p[0])? } else { mx.func(p[0])? };
                            let (th, tm, ny, smb): (u32, usize, u32, u32) = (p[1].parse().unwrap(), p[2].parse().unwrap(), p[3].parse().unwrap(), p[4].parse().unwrap());
                            if smb > 48 * 1024 { f.set_max_dyn_smem(smb as i32)?; }
                            f.launch((((m + tm - 1) / tm) as u32, ny, 1), (th, 1, 1), smb, s.s, &mut args![wp, wsp, xp, mi, np, mp, abl])?;
                        }
                    }
                }
                Ok(())
            };
            mixed.zero()?;
            run(0)?; s.sync()?;
            let hsh = fnv(&mixed.download::<u8>(m * d * 2)?);
            if v == "old" { ref_h = hsh; }
            let us = time(&s, iters, run)?;
            println!("upmix                    {v:28} {:8.3} ms  {}", us / 1e3, if hsh == ref_h { "bit-identical" } else { "DIFFERENT" });
        }
        if only.starts_with("upmix") { return Ok(()); }
    }
    for moe in [false, true] {
        for with_inj in [true, false] {
            let tag = format!("wb {} {}", if moe { "moe" } else { "branch" }, if with_inj { "+inject" } else { "no-inject" });
            if !only.is_empty() && !tag.contains(only.as_str()) { continue; }
            let (iw, io) = if with_inj { (iwp, iop) } else { (0u64, 0u64) };
            let mut ref_h = 0u64;
            for (label, name, bd, rpb) in &vars {
                let f = if name.is_empty() { old } else { mx.func(name)? };
                let grid = ((m + rpb - 1) / rpb) as u32;
                let subr = env_usize("FERRITE_HB_SUBR", 0);
                let run = |_: usize| -> R<()> {
                    if subr > 0 && name.is_empty() {
                        // sub-chunked: rows [r0, r0 + subr) per launch, normed window reused (rows from 0)
                        let mut r0 = 0usize;
                        while r0 < m {
                            let g = (m - r0).min(subr) as u32; let o = r0 as u64;
                            let (h_, br_, wt_, inj_, sb_, sd_) = (hp + o * 16384, brp + o * 4096, wtp + o * 36, injp + o * 16, sbp + o * 32768, sdp + o * 4096);
                            let io_ = if io != 0 { io + o * 16 } else { 0 };
                            unsafe {
                                if moe { f.launch((g, 1, 1), (*bd as u32, 1, 1), 0, s.s, &mut args![h_, nul, nul, wt_, ns, inj_, sb_, sd_, nwp, nrp, iw, io_])?; }
                                else { f.launch((g, 1, 1), (*bd as u32, 1, 1), 0, s.s, &mut args![h_, br_, nul, nul, ns, inj_, nul, nul, nwp, nrp, iw, io_])?; }
                            }
                            r0 += subr;
                        }
                        return Ok(());
                    }
                    unsafe {
                        if name.is_empty() {
                            if moe { f.launch((grid, 1, 1), (*bd as u32, 1, 1), 0, s.s, &mut args![hp, nul, nul, wtp, ns, injp, sbp, sdp, nwp, nrp, iw, io])?; }
                            else { f.launch((grid, 1, 1), (*bd as u32, 1, 1), 0, s.s, &mut args![hp, brp, nul, nul, ns, injp, nul, nul, nwp, nrp, iw, io])?; }
                        } else {
                            let last = if name.ends_with("_abl") { abl } else { mi };
                            if moe { f.launch((grid, 1, 1), (*bd as u32, 1, 1), 0, s.s, &mut args![hp, nul, wtp, injp, sbp, sdp, nwp, nrp, iw, io, last])?; }
                            else { f.launch((grid, 1, 1), (*bd as u32, 1, 1), 0, s.s, &mut args![hp, brp, nul, injp, nul, nul, nwp, nrp, iw, io, last])?; }
                        }
                    }
                    Ok(())
                };
                cuda::copy_d2d(h.ptr, h0.ptr, m * sd * 2, &s)?;
                inj_out.zero()?;
                run(0)?; s.sync()?;
                let mut hsh = fnv(&h.download::<u8>(m * sd * 2)?);
                hsh ^= fnv(&normed.download::<u8>(m * sd * 2)?).rotate_left(7);
                hsh ^= fnv(&inj_out.download::<u8>(m * 16)?).rotate_left(13);
                if name.is_empty() { ref_h = hsh; }
                cuda::copy_d2d(h.ptr, h0.ptr, m * sd * 2, &s)?;
                let us = time(&s, iters, run)?;
                println!("{tag:24} {label:28} {:8.3} ms  {}", us / 1e3, if hsh == ref_h { "bit-identical" } else { "DIFFERENT" });
            }
        }
    }
    Ok(())
}
