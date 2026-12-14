#!/usr/bin/env python3
"""Quantize Qwen4-35B-A3B-NVFP4 routed MoE experts to Native H32-SF4D (2.375–2.625 bpw) with Block-LDLQ Hessian Compensation.

Formats (all 100% coalesced 512-element warp-stripe layout, G=64 FP8 E4M3 scales, exact H_32 Walsh-Hadamard rotation):
  - SF4D-32 (FMT=5, 2.375 bpw, -47.2% DRAM vs NVFP4): 4 sign + 5 shape bits / 4 weights (144 B/stripe + 8 B scale)
  - SF4D-64 (FMT=6, 2.625 bpw, -41.7% DRAM vs NVFP4): 4 sign + 6 shape bits / 4 weights (160 B/stripe + 8 B scale)

Modes:
  - mixed25 (default, 2.475 bpw avg): SF4D-32 on mid layers 2..37 gate/up + SF4D-64 on all down_proj & edge layers 0,1,38,39
  - sf64    (2.625 bpw uniform):      SF4D-64 across all 40 layers (gate, up, down)
  - sf32    (2.375 bpw uniform):      SF4D-32 across all 40 layers (gate, up, down)
  - sf64_e4 (2.8125 bpw avg):         SF4D-64 on layers 2..37 (gate, up, down) + NVFP4 on layers 0,1,38,39
"""
import argparse
import collections
import json
import math
import os
import re
import shutil
import time
import torch
from safetensors import safe_open
from safetensors.torch import save_file

EXP_RE = re.compile(
    r"^(model\.language_model\.layers\.(\d+)\.mlp\.experts\.(\d+)\.(gate_proj|up_proj|down_proj))\.(weight|weight_scale|weight_scale_2|input_scale)$"
)

# Canonical universal Gaussian Q2.6 uint8 4D magnitude codebooks (bit-identical to kernels/tcg.cu!)
CB32_U32 = [
    0x13131313, 0x16173c16, 0x1616163c, 0x3c161817, 0x173d1616, 0x141c4648, 0x471b1449, 0x1b481a48,
    0x461b4d15, 0x1b4b461a, 0x4b471b1a, 0x181c6d1a, 0x6d181c1a, 0x1c6f181a, 0x19191971, 0x441c4444,
    0x205c5657, 0x5b572158, 0x5a595921, 0x1e218254, 0x841d2256, 0x7e1e6120, 0x1f205289, 0x23871e56,
    0x1f608121, 0x511f208c, 0x63811f20, 0x2052208d, 0x3b219b1e, 0x229a401f, 0x9c3b221f, 0x632d6c65,
]
CB64_U32 = [
    0x1115100f, 0x12101331, 0x0f103612, 0x3c0f1113, 0x2a311115, 0x12352b15, 0x2f143613, 0x12331339,
    0x104d1013, 0x3613163c, 0x13143a3b, 0x4e311614, 0x14315016, 0x1513145d, 0x53143715, 0x13116416,
    0x3833333e, 0x3f44103d, 0x3b5c1614, 0x3b114d39, 0x3c434412, 0x175f163d, 0x1246433f, 0x6116133c,
    0x15603d16, 0x71151613, 0x15401866, 0x14174167, 0x3e196914, 0x46181367, 0x17196b47, 0x18801718,
    0x6e4d1418, 0x184c711a, 0x42194069, 0x6b194043, 0x6b43411a, 0x3e663a3a, 0x71165a17, 0x403e673c,
    0x434d1a6d, 0x71471a4d, 0x1c48516e, 0x1b1b1b96, 0x1b1b9a1c, 0x1983205d, 0x58872019, 0x1f8a5a1a,
    0xa21f1e20, 0x5b197461, 0x5f6c6a1c, 0x8f1d2167, 0x1f786857, 0x5d249721, 0x22206099, 0x59861e5a,
    0x20299861, 0x2160249b, 0x5d24249d, 0x66555669, 0x24b32428, 0x26619f23, 0x996a2726, 0x9e2b642c,
]

def u32_to_cb(u32_list):
    rows = [[v & 0xFF, (v >> 8) & 0xFF, (v >> 16) & 0xFF, (v >> 24) & 0xFF] for v in u32_list]
    return torch.tensor(rows, dtype=torch.float32, device="cuda") / 64.0

E2M1 = torch.tensor(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    device="cuda", dtype=torch.float32,
)
_B_IDX = torch.arange(256, device="cuda", dtype=torch.long)
BYTE_TO_E2M1 = torch.stack((E2M1[_B_IDX & 0xF], E2M1[_B_IDX >> 4]), dim=-1).contiguous()

H32 = torch.tensor([[1.0]], device="cuda", dtype=torch.float32)
while H32.shape[0] < 32:
    H32 = torch.cat([torch.cat([H32, H32], dim=1), torch.cat([H32, -H32], dim=1)], dim=0)
H32 = (H32 / math.sqrt(32.0)).contiguous()

CB32 = u32_to_cb(CB32_U32)
CB64 = u32_to_cb(CB64_U32)

def rot_hess_h32(H: torch.Tensor) -> torch.Tensor:
    K = H.shape[0]
    nb = K // 32
    Hr = (H.view(K, nb, 32) @ H32).view(K, K)
    Hr = (Hr.T.contiguous().view(K, nb, 32) @ H32).view(K, K).T.contiguous()
    return 0.5 * (Hr + Hr.T)

def rot_w_h32(W: torch.Tensor) -> torch.Tensor:
    N, K = W.shape
    return (W.view(N, K // 32, 32) @ H32).view(N, K)

@torch.no_grad()
def dequant_nvfp4(w_u8: torch.Tensor, s_fp8: torch.Tensor, s2: torch.Tensor) -> torch.Tensor:
    N, half_K = w_u8.shape
    vals = BYTE_TO_E2M1[w_u8.cuda().long()].view(N, half_K // 8, 16)
    sc = (s_fp8.cuda().float() * s2.cuda().float()).unsqueeze(-1)
    return (vals * sc).view(N, half_K * 2)

@torch.no_grad()
def pack_sf4d(sgn: torch.Tensor, idx: torch.Tensor, bits: int) -> torch.Tensor:
    """Pack sgn [N, K] bool (1=neg) and idx [N, K//4] int64 (0..31 or 0..63) into 512-elem warp-stripe uint8."""
    N, K = sgn.shape
    ns = K // 512
    # sgn: [N, ns, 32, 16] -> 16-bit mask in uint32 bits 0..15
    s16 = sgn.view(N, ns, 32, 16).to(torch.int64)
    shifts16 = torch.arange(16, device=sgn.device, dtype=torch.int64)
    smask = (s16 << shifts16).sum(dim=-1)  # [N, ns, 32]
    # idx: [N, ns, 32, 4]
    iq = idx.view(N, ns, 32, 4).to(torch.int64)
    lo4 = (iq & 0xF)
    w_lo_u32 = (smask | (lo4[..., 0] << 16) | (lo4[..., 1] << 20) | (lo4[..., 2] << 24) | (lo4[..., 3] << 28)).to(torch.uint32)
    w_lo_u8 = w_lo_u32.contiguous().view(torch.uint8).view(N, ns, 128)
    if bits == 6:
        hi2 = (iq >> 4) & 3
        w_hi_u8 = (hi2[..., 0] | (hi2[..., 1] << 2) | (hi2[..., 2] << 4) | (hi2[..., 3] << 6)).to(torch.uint8)
        return torch.cat([w_lo_u8, w_hi_u8], dim=-1).contiguous().view(N, K * 5 // 16)
    elif bits == 5:
        hi1 = (iq >> 4) & 1
        nib = (hi1[..., 0] | (hi1[..., 1] << 1) | (hi1[..., 2] << 2) | (hi1[..., 3] << 3)).to(torch.uint8)
        w_hi_u8 = (nib[..., 0::2] | (nib[..., 1::2] << 4)).contiguous()
        return torch.cat([w_lo_u8, w_hi_u8], dim=-1).contiguous().view(N, K * 9 // 32)
    raise ValueError(f"Unsupported bits: {bits}")

@torch.no_grad()
def dequant_sf4d(w_packed: torch.Tensor, s_u8: torch.Tensor, ws2_stored: torch.Tensor, bits: int) -> torch.Tensor:
    """Bit-exact mirror of CUDA warp kernel dequantization (self-test)."""
    N = w_packed.shape[0]
    stripe_bytes = 160 if bits == 6 else 144
    ns = w_packed.shape[1] // stripe_bytes
    K = ns * 512
    wp = w_packed.view(N, ns, stripe_bytes)
    w_lo = wp[..., :128].contiguous().view(torch.uint32).view(N, ns, 32).to(torch.int64)
    shifts16 = torch.arange(16, device=w_packed.device, dtype=torch.int64)
    sgn = ((w_lo.unsqueeze(-1) >> shifts16) & 1).bool()  # [N, ns, 32, 16]
    lo4 = torch.stack([(w_lo >> (16 + 4 * q)) & 0xF for q in range(4)], dim=-1)  # [N, ns, 32, 4]
    if bits == 6:
        wh = wp[..., 128:160].to(torch.int64)
        hi = torch.stack([(wh >> (2 * q)) & 3 for q in range(4)], dim=-1)
        cb_u8 = CB64 * 64.0
    else:
        wh = wp[..., 128:144].to(torch.int64)  # [N, ns, 16]
        even = wh & 0xF
        odd = (wh >> 4) & 0xF
        nib = torch.stack([even, odd], dim=-1).view(N, ns, 32)
        hi = torch.stack([(nib >> q) & 1 for q in range(4)], dim=-1)
        cb_u8 = CB32 * 64.0
    idx = lo4 | (hi << 4)  # [N, ns, 32, 4]
    mag = cb_u8[idx].view(N, ns, 32, 16)
    vals = torch.where(sgn, -mag, mag).view(N, K // 64, 64)
    sc = s_u8.view(torch.float8_e4m3fn).float().unsqueeze(-1) * ws2_stored.float()
    return (vals * sc).view(N, K)

@torch.no_grad()
def quant_sf4d_ldlq_batch(W_rot: torch.Tensor, L: torch.Tensor, L_qq_invs: list, cb: torch.Tensor, bits: int, per_mat_n: int):
    """Batched 4-column Block-LDLQ on W_rot [B*N, K] sharing lower-triangular Cholesky L [K, K] (G=64)."""
    BN, K = W_rot.shape
    G = 64
    c_norm = (cb ** 2).sum(-1)
    # Per-matrix g2 (so each expert keeps its own exact FP8 dynamic range!)
    wb0 = W_rot.view(BN // per_mat_n, per_mat_n, K // G, G)
    s_init = wb0.pow(2).mean(dim=-1).sqrt().clamp(min=1e-12)  # [E, N, K//G]
    g2_per_e = (s_init.amax(dim=(1, 2), keepdim=True).clamp(min=1e-30) / 448.0 * 1.15)  # [E, 1, 1]
    g2_row = g2_per_e.expand(-1, per_mat_n, 1).reshape(BN, 1)  # [BN, 1]
    s_init_2d = s_init.reshape(BN, K // G)
    s_fp8 = ((s_init_2d / g2_row).clamp(0.0, 448.0).to(torch.float8_e4m3fn).float() * g2_row).clamp(min=1e-12)

    Q = torch.empty_like(W_rot)
    A = torch.zeros_like(W_rot)
    sgn_all = torch.empty((BN, K), dtype=torch.bool, device="cuda")
    idx_all = torch.empty((BN, K // 4), dtype=torch.int64, device="cuda")
    s_u8_all = torch.empty((BN, K // G), dtype=torch.uint8, device="cuda")

    n_grp = K // G
    q_per_g = G // 4
    for g in range(n_grp - 1, -1, -1):
        g0, g1 = g * G, (g + 1) * G
        L_gg = L[g0:g1, g0:g1]
        invs = L_qq_invs[g]
        sg = s_fp8[:, g:g+1]
        for pass_i in range(2):
            A_loc = A[:, g0:g1].clone()
            Q_loc = torch.empty((BN, G), device="cuda")
            for q in range(q_per_g - 1, -1, -1):
                q0, q1 = q * 4, (q + 1) * 4
                tgt = W_rot[:, g0 + q0:g0 + q1] + A_loc[:, q0:q1] @ invs[q]
                xn = tgt / sg
                is_neg = xn < 0
                idx_c = (c_norm.unsqueeze(0) - 2.0 * (xn.abs() @ cb.T)).argmin(-1)
                q_val = torch.where(is_neg, -cb[idx_c], cb[idx_c]) * sg
                Q_loc[:, q0:q1] = q_val
                if pass_i == 1:
                    sgn_all[:, g0 + q0:g0 + q1] = is_neg
                    idx_all[:, (g0 + q0) // 4] = idx_c
                E_q = W_rot[:, g0 + q0:g0 + q1] - q_val
                if q > 0:
                    A_loc[:, :q0] += E_q @ L_gg[q0:q1, :q0]
            if pass_i == 0:
                q_unit = Q_loc / sg
                rhs = W_rot[:, g0:g1] @ L_gg + A[:, g0:g1]
                ql = q_unit @ L_gg
                s_opt = ((rhs * ql).sum(dim=-1, keepdim=True) / (ql * ql).sum(dim=-1, keepdim=True).clamp(min=1e-30)).clamp(min=1e-12)
                sb = (s_opt / g2_row).clamp(0.0, 448.0).to(torch.float8_e4m3fn)
                s_u8_all[:, g] = sb.view(torch.uint8).squeeze(-1)
                sg = (sb.float() * g2_row).clamp(min=1e-12)
        Q[:, g0:g1] = Q_loc
        E_g = W_rot[:, g0:g1] - Q_loc
        if g > 0:
            A[:, :g0] += E_g @ L[g0:g1, :g0]

    # Store ws2 = g2 / 64.0 so GPU kernel multiplies by raw Q2.6 uint8 with zero divide!
    ws2_per_e = (g2_per_e.squeeze(-1).squeeze(-1) / 64.0).contiguous()
    return Q, sgn_all, idx_all, s_u8_all, ws2_per_e

@torch.no_grad()
def quant_sf4d_rtn_single(W_rot: torch.Tensor, cb: torch.Tensor, bits: int):
    """Fallback isotropic H32 RTN for rarely-routed experts (cnt < 32)."""
    N, K = W_rot.shape
    G = 64
    wb = W_rot.view(-1, G)
    B = wb.shape[0]
    s = wb.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp(min=1e-12)
    c_norm = (cb ** 2).sum(-1)
    g2 = (s.amax().clamp(min=1e-30) / 448.0 * 1.15)
    for it in range(3):
        xn = (wb / s).view(-1, 4)
        is_neg = xn < 0
        idx_c = (c_norm.unsqueeze(0) - 2.0 * (xn.abs() @ cb.T)).argmin(-1)
        qu = torch.where(is_neg, -cb[idx_c], cb[idx_c]).view(B, G)
        s = ((wb * qu).sum(-1, keepdim=True) / (qu * qu).sum(-1, keepdim=True).clamp(min=1e-30)).clamp(min=1e-12)
        if it >= 1:
            g2 = (s.amax().clamp(min=1e-30) / 448.0)
            sb = (s / g2).clamp(0.0, 448.0).to(torch.float8_e4m3fn)
            s = (sb.float() * g2).clamp(min=1e-12)
    xn = (wb / s).view(-1, 4)
    is_neg = xn < 0
    idx_c = (c_norm.unsqueeze(0) - 2.0 * (xn.abs() @ cb.T)).argmin(-1)
    Q = (torch.where(is_neg, -cb[idx_c], cb[idx_c]).view(B, G) * s).view(N, K)
    s_u8 = (s / g2).clamp(0.0, 448.0).to(torch.float8_e4m3fn).view(torch.uint8).view(N, K // G)
    return Q, is_neg.view(N, K), idx_c.view(N, K // 4), s_u8, (g2 / 64.0)

def safe_cholesky(H: torch.Tensor, damp: float):
    """Bulletproof Cholesky with finite check and progressive damping fallback (returns None if unusable)."""
    if not torch.isfinite(H).all():
        return None
    K = H.shape[0]
    dm = H.diag().mean()
    if not torch.isfinite(dm) or dm.item() <= 1e-20:
        return None
    eye = torch.eye(K, device=H.device, dtype=H.dtype)
    for mult in (1.0, 3.0, 10.0, 30.0):
        L, info = torch.linalg.cholesky_ex(H + (damp * mult * dm) * eye)
        if int(info.item()) == 0 and torch.isfinite(L).all():
            return L
    return None

def precompute_L_invs(L: torch.Tensor, G: int = 64):
    K = L.shape[0]
    out = []
    for g in range(K // G):
        g0 = g * G
        invs = [torch.linalg.inv(L[g0 + q * 4:g0 + q * 4 + 4, g0 + q * 4:g0 + q * 4 + 4]) for q in range(G // 4)]
        out.append(invs)
    return out

def target_bits(mode: str, li: int, proj: str) -> int:
    """Returns 5 (SF4D-32), 6 (SF4D-64), or 0 (keep NVFP4)."""
    if mode == "sf64":
        return 6
    if mode == "sf32":
        return 5
    if mode == "mixed25":
        if (2 <= li <= 37) and proj in ("gate_proj", "up_proj"):
            return 5
        return 6
    if mode == "sf64_e4":
        return 6 if (2 <= li <= 37) else 0
    raise ValueError(f"Unknown mode: {mode}")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--hess", required=True)
    ap.add_argument("--dst", required=True)
    ap.add_argument("--mode", default="mixed25", choices=["mixed25", "sf64", "sf32", "sf64_e4"])
    ap.add_argument("--damp", type=float, default=0.01)
    ap.add_argument("--resume", action="store_true", help="Skip already-written output shards")
    a = ap.parse_args()

    t_all = time.time()
    os.makedirs(a.dst, exist_ok=True)
    src_rel = os.path.relpath(a.src, a.dst)
    for fn in sorted(os.listdir(a.src)):
        if fn.endswith(".safetensors") or fn in (".cache", "model.safetensors.index.json"):
            continue
        sp, dp = os.path.join(a.src, fn), os.path.join(a.dst, fn)
        if os.path.isdir(sp):
            if os.path.exists(dp): shutil.rmtree(dp)
            shutil.copytree(sp, dp)
        else:
            shutil.copy2(sp, dp)

    idx_json = json.load(open(os.path.join(a.src, "model.safetensors.index.json")))
    wm = idx_json["weight_map"]
    by_shard = collections.defaultdict(list)
    for k, sh in wm.items():
        by_shard[sh].append(k)

    # Group expert prefixes by shard -> (layer, proj) -> list of (eid, prefix)
    shard_jobs = collections.defaultdict(lambda: collections.defaultdict(list))
    for k, sh in wm.items():
        m = EXP_RE.match(k)
        if m and m.group(5) == "weight":
            prefix, li, eid, proj = m.group(1), int(m.group(2)), int(m.group(3)), m.group(4)
            bits = target_bits(a.mode, li, proj)
            if bits > 0:
                shard_jobs[sh][(li, proj, bits)].append((eid, prefix))

    def get_tensor_any(key: str) -> torch.Tensor:
        with safe_open(os.path.join(a.src, wm[key]), framework="pt") as sf:
            return sf.get_tensor(key)

    hess_cache = {}
    def get_hess(li: int):
        if li not in hess_cache:
            if len(hess_cache) >= 2:
                hess_cache.clear()
                torch.cuda.empty_cache()
            hd = torch.load(os.path.join(a.hess, f"L{li:02d}_hess.pt"), map_location="cuda")
            H_gu_rot = rot_hess_h32(hd["H_gu"].float())
            dm = H_gu_rot.diag().mean().clamp(min=1e-12)
            L_gu = torch.linalg.cholesky(H_gu_rot + (a.damp * dm) * torch.eye(2048, device="cuda"))
            invs_gu = precompute_L_invs(L_gu, 64)
            hess_cache[li] = (H_gu_rot, L_gu, invs_gu, hd["H_dn"], hd["cnt"].cpu().tolist())
        return hess_cache[li]

    new_wm = dict(wm)
    total_bytes = 0
    n_quant = 0
    out_snr_sum = 0.0
    self_tested = set()

    for sh in sorted(by_shard.keys()):
        keys = by_shard[sh]
        jobs = shard_jobs.get(sh, {})
        dst_sh = os.path.join(a.dst, sh)
        if not jobs:
            if os.path.lexists(dst_sh): os.remove(dst_sh)
            os.symlink(os.path.join(src_rel, sh), dst_sh)
            total_bytes += os.path.getsize(os.path.join(a.src, sh))
            print(f"[SYMLINK] {sh} ({len(keys)} tensors)", flush=True)
            continue

        if a.resume and os.path.exists(dst_sh) and not os.path.islink(dst_sh) and os.path.getsize(dst_sh) > 100_000_000:
            sz = os.path.getsize(dst_sh)
            total_bytes += sz
            for lst in jobs.values():
                for _, p in lst:
                    new_wm[f"{p}.weight"] = new_wm[f"{p}.weight_scale"] = new_wm[f"{p}.weight_scale_2"] = sh
            print(f"[RESUME] {sh}: existing {sz/1e9:.2f} GB", flush=True)
            continue

        t0 = time.time()
        exp_set = {p for lst in jobs.values() for _, p in lst}
        out_tensors = {}
        sh_snr = 0.0
        sh_cnt = 0

        with safe_open(os.path.join(a.src, sh), framework="pt") as sf:
            for k in keys:
                m = EXP_RE.match(k)
                if m and m.group(1) in exp_set and m.group(5) in ("weight", "weight_scale", "weight_scale_2"):
                    continue
                out_tensors[k] = sf.get_tensor(k)

            for (li, proj, bits), items in sorted(jobs.items()):
                items.sort()
                cb = CB64 if bits == 6 else CB32
                H_gu_rot, L_gu, invs_gu, H_dn_all, cnts = get_hess(li)

                if proj in ("gate_proj", "up_proj"):
                    # Batch 16 experts at once sharing L_gu!
                    B_EX = 16
                    for b0 in range(0, len(items), B_EX):
                        sub = items[b0:b0 + B_EX]
                        Ws = []
                        s2_shapes = []
                        for eid, p in sub:
                            wk, sk, s2k = f"{p}.weight", f"{p}.weight_scale", f"{p}.weight_scale_2"
                            w4 = sf.get_tensor(wk)
                            s4 = sf.get_tensor(sk) if wm[sk] == sh else get_tensor_any(sk)
                            s2 = sf.get_tensor(s2k) if wm[s2k] == sh else get_tensor_any(s2k)
                            Ws.append(rot_w_h32(dequant_nvfp4(w4, s4, s2)))
                            s2_shapes.append(tuple(s2.shape))
                        W_cat = torch.cat(Ws, dim=0)  # [B*512, 2048]
                        Q_cat, sgn_cat, idx_cat, su8_cat, ws2_vec = quant_sf4d_ldlq_batch(W_cat, L_gu, invs_gu, cb, bits, 512)
                        for bi, (eid, p) in enumerate(sub):
                            r0, r1 = bi * 512, (bi + 1) * 512
                            Wr, Qr = W_cat[r0:r1], Q_cat[r0:r1]
                            E = Wr - Qr
                            num = (E @ H_gu_rot * E).sum().item()
                            den = (Wr @ H_gu_rot * Wr).sum().item()
                            rel = math.sqrt(max(num, 0.0) / max(den, 1e-30))
                            snr = -20.0 * math.log10(max(rel, 1e-12))
                            sh_snr += snr; out_snr_sum += snr; sh_cnt += 1; n_quant += 1

                            wp = pack_sf4d(sgn_cat[r0:r1], idx_cat[r0:r1], bits)
                            su = su8_cat[r0:r1].contiguous()
                            g2s = ws2_vec[bi].reshape(s2_shapes[bi])
                            if bits not in self_tested:
                                W_chk = dequant_sf4d(wp, su, g2s, bits)
                                diff = (Qr - W_chk).abs().max().item()
                                assert diff < 1e-4, f"Pack/unpack mismatch for bits={bits}: max_diff={diff}"
                                print(f"[SELFTEST PASS] SF4D bits={bits}: pack/unpack max_diff={diff:.2e}", flush=True)
                                self_tested.add(bits)
                            wk, sk, s2k = f"{p}.weight", f"{p}.weight_scale", f"{p}.weight_scale_2"
                            out_tensors[wk] = wp.cpu()
                            out_tensors[sk] = su.cpu()
                            out_tensors[s2k] = g2s.cpu()
                            new_wm[wk] = new_wm[sk] = new_wm[s2k] = sh
                else:
                    # down_proj: [2048, 512], per-expert adaptive shrinkage Hessian!
                    eye512 = torch.eye(512, device="cuda")
                    for eid, p in items:
                        wk, sk, s2k = f"{p}.weight", f"{p}.weight_scale", f"{p}.weight_scale_2"
                        w4 = sf.get_tensor(wk)
                        s4 = sf.get_tensor(sk) if wm[sk] == sh else get_tensor_any(sk)
                        s2 = sf.get_tensor(s2k) if wm[s2k] == sh else get_tensor_any(s2k)
                        Wr = rot_w_h32(dequant_nvfp4(w4, s4, s2))
                        c_e = cnts[eid]
                        if c_e >= 32:
                            He = H_dn_all[eid].float()
                            Hr = rot_hess_h32(He) if torch.isfinite(He).all() else None
                            L_e = None
                            if Hr is not None:
                                dm = Hr.diag().mean().clamp(min=1e-12)
                                w_e = c_e / (c_e + 64.0)
                                H_eff = w_e * Hr + (1.0 - w_e) * dm * eye512
                                L_e = safe_cholesky(H_eff, a.damp)
                            if L_e is not None:
                                invs_e = precompute_L_invs(L_e, 64)
                                Qr, sgn, idx_c, su, ws2_v = quant_sf4d_ldlq_batch(Wr, L_e, invs_e, cb, bits, 2048)
                                ws2_s = ws2_v[0].reshape(tuple(s2.shape))
                                E = Wr - Qr
                                rel = math.sqrt(max((E @ Hr * E).sum().item(), 0.0) / max((Wr @ Hr * Wr).sum().item(), 1e-30))
                            else:
                                Qr, sgn, idx_c, su, ws2_s = quant_sf4d_rtn_single(Wr, cb, bits)
                                ws2_s = ws2_s.reshape(tuple(s2.shape))
                                rel = (Wr - Qr).norm().item() / max(Wr.norm().item(), 1e-30)
                        else:
                            Qr, sgn, idx_c, su, ws2_s = quant_sf4d_rtn_single(Wr, cb, bits)
                            ws2_s = ws2_s.reshape(tuple(s2.shape))
                            rel = (Wr - Qr).norm().item() / max(Wr.norm().item(), 1e-30)
                        snr = -20.0 * math.log10(max(rel, 1e-12))
                        sh_snr += snr; out_snr_sum += snr; sh_cnt += 1; n_quant += 1
                        wp = pack_sf4d(sgn, idx_c, bits)
                        su = su.contiguous()
                        if bits not in self_tested:
                            W_chk = dequant_sf4d(wp, su, ws2_s, bits)
                            diff = (Qr - W_chk).abs().max().item()
                            assert diff < 1e-4, f"Pack/unpack mismatch for bits={bits}: max_diff={diff}"
                            print(f"[SELFTEST PASS] SF4D bits={bits}: pack/unpack max_diff={diff:.2e}", flush=True)
                            self_tested.add(bits)
                        out_tensors[wk] = wp.cpu()
                        out_tensors[sk] = su.cpu()
                        out_tensors[s2k] = ws2_s.cpu()
                        new_wm[wk] = new_wm[sk] = new_wm[s2k] = sh

        save_file(out_tensors, dst_sh, metadata={"format": "pt"})
        sz = os.path.getsize(dst_sh)
        src_sz = os.path.getsize(os.path.join(a.src, sh))
        total_bytes += sz
        print(
            f"[QUANT] {sh}: {sh_cnt} mats -> {sz/1e9:.2f} GB (was {src_sz/1e9:.2f} GB) | "
            f"mean_out_SNR={sh_snr/max(1,sh_cnt):.2f} dB | {time.time()-t0:.1f}s",
            flush=True,
        )
        del out_tensors
        torch.cuda.empty_cache()
        for p_ev in (os.path.join(a.src, sh), dst_sh):
            try:
                fd = os.open(p_ev, os.O_RDONLY)
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
                os.close(fd)
            except OSError:
                pass

    with open(os.path.join(a.dst, "model.safetensors.index.json"), "w") as f:
        json.dump({"metadata": {"total_size": total_bytes}, "weight_map": new_wm}, f, indent=2)

    stats = {
        "format": f"h32-sf4d-ldlq-{a.mode}",
        "mode": a.mode,
        "n_quantized_matrices": n_quant,
        "mean_out_snr_db": round(out_snr_sum / max(1, n_quant), 3),
        "total_size_gb": round(total_bytes / 1e9, 3),
        "elapsed_sec": round(time.time() - t_all, 1),
    }
    with open(os.path.join(a.dst, "h32_sf4d_stats.json"), "w") as f:
        json.dump(stats, f, indent=2)
    for root, dirs, files in os.walk(a.dst):
        os.chmod(root, 0o755)
        for fn in files:
            fp = os.path.join(root, fn)
            if not os.path.islink(fp):
                os.chmod(fp, 0o644)
    print(f"\nH32_SF4D_DONE: {json.dumps(stats, indent=2)}", flush=True)


if __name__ == "__main__":
    main()
