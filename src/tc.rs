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
    pub balance: bool,
    pub gath: Func,
    pub scat: Func,
    skred: Func,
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
fn ct_of(m: usize) -> usize { if m <= 8 { 1 } else if m <= 16 { 2 } else if m <= 32 { 4 } else { 8 } }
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
        for n in ["tc_upmix_f0_r16", "tc_upmix_f3_r16", "tc_mxf8_upmix_r16_s2", "tc_tmoe4_g1", "tc_tmoe4_g0"] {
            f.insert(n.into(), m.func(n)?);
        }
        for ct in [1usize, 2, 4, 8] {
            let nm = format!("tc_multi_mix_r32_c{ct}"); f.insert(nm.clone(), m.func(&nm)?);
            for fm in [0usize, 3] {
                let nu = format!("tc_upmix_f{fm}_c{ct}"); f.insert(nu.clone(), m.func(&nu)?);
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
        Ok(Tc {
            _m: m, f, group, group_c, group2,
            pipe: env_usize("FERRITE_MOE_PIPE", 2),
            tpipe: env_usize("FERRITE_TC_PIPE", 2),
            bf16out: env_bool("FERRITE_MOE_BF16", true),
            dn_bf: 0, dn_bf_buf: None,
            balance: env_bool("FERRITE_MOE_BALANCE", true),
            gath, scat, skred, _mb: mb,
            target_blocks: env_usize("FERRITE_TC_BLOCKS", 192),
            min_it: env_usize("FERRITE_TC_MINIT", 1),
            skp_bytes: 16 << 20,
            plan_free: env_bool("FERRITE_TC_PLANFREE", false),
            wt_gu: env_usize("FERRITE_TC_WTGU", 1),
            wt_dn: env_usize("FERRITE_TC_WTDN", 1),
            tiled_min: if env_bool("FERRITE_TC_TILED", true) { env_usize("FERRITE_TC_TILED_MIN", 32) } else { usize::MAX },
            tiled_nmin: env_usize("FERRITE_TC_TILED_NMIN", 256),
            ksinline: env_bool("FERRITE_TC_KSINLINE", true),
            mx8_mma_min: if env_bool("FERRITE_MX8_MMA", true) { env_usize("FERRITE_MX8_MMA_MIN", 32) } else { usize::MAX },
            moe_nvf4_mma: env_bool("FERRITE_MOE_NVF4_MMA", true),
        })
    }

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
        let max_ks = if n <= 64 && m >= 256 { 4 } else { 16 };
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
        let tiled = m >= self.tiled_min && n >= self.tiled_nmin;
        let (r, ks) = self.plan_m(fmt, n, k, m, cap_m, tiled);
        let use_mx8 = fmt == MX8 && m >= self.mx8_mma_min;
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

    pub fn multi(&self, fmt: usize, mats: &[(u64, u64, f32, usize, u64, usize)], x: u64, ldx: usize, k: usize, m: usize, cap_m: usize, skp: u64, s: &Stream) -> R<()> {
        if mats.len() == 1 { let (w, ws, ws2, n, y, ldy) = mats[0]; return self.dense(fmt, w, ws, ws2, x, ldx, y, ldy, n, k, m, cap_m, skp, s); }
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
        for (i, &(w, ws, ws2, n, y, ldy)) in mats.iter().enumerate() {
            let (r, ks) = self.plan_m(fmt, n, k, m, cap_m, tiled);
            if i == 0 { r0 = r; } else if r != r0 { return Err("multi: matrices need the same R".into()); }
            let yy = if ks > 1 { let p = skp + off; off += (ks * m * n * 4) as u64; off = (off + 255) & !255; red.push((p, ks, n, y, ldy, ws2)); p } else { y };
            a.m[i] = MM { w, s: ws, y: yy, ws2, n: n as i32, ldy: if ks > 1 { n as i32 } else { enc_ldy(ldy) }, ks: ks as i32, b0: b0 as i32, pad: 0 };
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

    /// Mixed-format multi-matrix projection (each mat carries its own fmt: 0=BF16, 1=FP4, 3=MX8).
    /// For small M (< tiled_min): single fused launch across all mats! For large M: groups by fmt to use tiled MMA.
    pub fn multi_mix(&self, mats: &[(usize, u64, u64, f32, usize, u64, usize)], x: u64, ldx: usize, k: usize, m: usize, cap_m: usize, skp: u64, s: &Stream) -> R<()> {
        if mats.is_empty() { return Ok(()); }
        if mats.iter().all(|mm| mm.0 == mats[0].0) {
            let fmt = mats[0].0;
            let v: Vec<(u64, u64, f32, usize, u64, usize)> = mats.iter().map(|&(_, w, ws, ws2, n, y, ldy)| (w, ws, ws2, n, y, ldy)).collect();
            return self.multi(fmt, &v, x, ldx, k, m, cap_m, skp, s);
        }
        if m >= self.tiled_min || k % 128 != 0 {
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
        for (i, &(fmt, w, ws, ws2, n, y, ldy)) in mats.iter().enumerate() {
            let (_, ks) = self.plan_m(fmt, n, k, m, cap_m, false);
            let yy = if ks > 1 { let p = skp + off; off += (ks * m * n * 4) as u64; off = (off + 255) & !255; red.push((p, ks, n, y, ldy, ws2)); p } else { y };
            a.m[i] = MM { w, s: ws, y: yy, ws2, n: n as i32, ldy: if ks > 1 { n as i32 } else { enc_ldy(ldy) }, ks: ks as i32, b0: b0 as i32, fmt: fmt as i32 };
            b0 += ((n + 63) / 64) * ks;
        }
        if off as usize > self.skp_bytes { return Err("multi_mix: split-K partials exceed the buffer".into()); }
        let ct = ct_of(m);
        let f = &self.f[&format!("tc_multi_mix_r32_c{ct}")];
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
            if fmt == MX8 && m >= self.mx8_mma_min {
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
        let f = &self.f[&format!("tc_upmix_f{fmt}_c{ct}")];
        unsafe { f.launch((128, ((m + 8 * ct - 1) / (8 * ct)) as u32, 1), (128, 1, 1), 0, s.s, &mut args![w, ws, x, m_, normed, mixed])?; }
        Ok(())
    }
    pub fn balanced(&self, m: usize) -> bool { self.balance && m >= self.tiled_min }
    pub fn chunk(&self) -> usize { 32 }

    /// Group the M*8 routed (row, k) pairs by expert (256 experts): ent [cap*3], nexp [1], prs [M*8]
    pub fn moe_group(&self, ids: u64, npairs: usize, ent: u64, nexp: u64, prs: u64, s: &Stream) -> R<()> {
        let np = npairs as i32;
        if let Some(g2) = &self.group2 {
            let ch: i32 = if self.balanced(npairs / 8) { self.chunk() as i32 } else { 0 };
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
    /// fmt 1 = NVFP4 experts, fmt 2 = native NVFP2-Dual-G8 experts (-33% DRAM), fmt 0 = BF16 experts (native MTP)
    pub fn moe_f(&self, fmt: usize, gu: bool, ep: u64, ent: u64, nexp: u64, prs: u64, x: u64, y: u64, m: usize, s: &Stream) -> R<()> {
        let bfo: i32 = (self.bf16out && self.dn_bf != 0) as i32;
        let y = if bfo != 0 && !gu { self.dn_bf } else { y };
        let ny = if self.balanced(m) { (256 + m * 8 / 32) as u32 } else { (m * 8).min(256) as u32 };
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
                    let f = &self.f[&format!("tc_pmoe4_nv_g{}_s{st}", gu as i32)];
                    unsafe { f.launch((nb, ny, 1), (256, 1, 1), pmoe4_nv_smem(st) as u32, s.s, &mut args![ep, ent, nexp, prs, x, y, bfo])?; }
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
