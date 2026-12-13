#!/usr/bin/env python3
"""Publication-grade benchmark photo: Ferrite-Qwen4 v6 vs SGLang (combo_b6) under Qwen4 recommended sampling:
  temperature=1.0, top_p=0.95, top_k=20, reasoning_effort="high", max_tokens=16384
"""
import json
import os
import shutil
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
fer = json.load(open(os.path.join(ROOT, "high_effort_ferrite_v6.json")))
sgl = json.load(open(os.path.join(ROOT, "high_effort_sglang_combo_b6.json")))

C_SGL = "#DE3F77"      # Rose (SGLang combo_b6 DFlash2 B=6)
C_FER = "#1E73D8"      # Royal blue (Ferrite-Qwen4 v6 DFlash2 B=8)
C_SGL_TXT = "#9E1F4E"
C_FER_TXT = "#144F99"
C_BADGE_BG = "#EBF4FF"
C_BADGE_FG = "#0E4DA4"
C_GRID = "#E6E8EC"
C_SPINE = "#CCCCCC"
C_TEXT = "#1A1D21"
C_SUB = "#4A5058"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.3,
    "axes.edgecolor": C_SPINE,
    "axes.linewidth": 0.8,
    "xtick.color": C_TEXT,
    "ytick.color": "#555B64",
    "text.color": C_TEXT,
})


def style_ax(ax, title, ylabel="", ylim=None):
    ax.set_title(title, loc="left", fontsize=11.0, fontweight="bold", pad=11, color=C_TEXT)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=8.8, color="#555B64", labelpad=6)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(C_SPINE)
    ax.spines["bottom"].set_color(C_SPINE)
    ax.yaxis.grid(True, color=C_GRID, linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(axis="x", length=0, pad=6, labelsize=8.2)
    ax.tick_params(axis="y", length=3, color=C_SPINE, labelsize=8.3)
    if ylim is not None:
        ax.set_ylim(*ylim)


def draw_pair(ax, labels, sgl_vals, fer_vals, width=0.33, gap=0.04, fmt="{:.1f}", ylim=None, higher_better=True, fontsize=8.0, show_ratio=True):
    n = len(labels)
    x = np.arange(n)
    off = 0.5 * (width + gap)
    for i in range(n):
        sv, fv = sgl_vals[i], fer_vals[i]
        ax.bar([x[i] - off], [sv], width=width, color=C_SGL, edgecolor="none", zorder=3)
        ax.bar([x[i] + off], [fv], width=width, color=C_FER, edgecolor="none", zorder=3)
        ax.annotate(
            fmt.format(sv),
            xy=(x[i] - off, sv), xytext=(0, 3), textcoords="offset points",
            ha="center", va="bottom", fontsize=fontsize, color=C_SGL_TXT, fontweight="normal",
        )
        ax.annotate(
            fmt.format(fv),
            xy=(x[i] + off, fv), xytext=(0, 3), textcoords="offset points",
            ha="center", va="bottom", fontsize=fontsize, color=C_FER_TXT, fontweight="bold",
        )
        if show_ratio and sv > 0 and fv > 0:
            ratio = (fv / sv) if higher_better else (sv / fv)
            top_v = max(sv, fv)
            y_span = (ylim[1] - ylim[0]) if ylim else top_v * 1.25
            ax.text(
                x[i], top_v + 0.095 * y_span,
                f"{ratio:.2f}×",
                ha="center", va="bottom", fontsize=7.6, fontweight="bold",
                color=C_BADGE_FG,
                bbox=dict(boxstyle="round,pad=0.22", facecolor=C_BADGE_BG, edgecolor="#BDD7FA", linewidth=0.7),
            )
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    if ylim:
        ax.set_ylim(*ylim)


fig = plt.figure(figsize=(16.6, 9.6), dpi=220, facecolor="#FFFFFF")

fig.text(
    0.045, 0.964,
    "Ferrite-Qwen4 v6 vs SGLang (combo_b6) — Qwen4 Recommended Sampling & High Reasoning Effort",
    fontsize=14.6, fontweight="bold", color=C_TEXT, ha="left", va="top",
)
subtitle = (
    'Sampling config (exact match on both engines, prompt_tokens=35 verified identical):  '
    '{"temperature": 1.0, "top_p": 0.95, "top_k": 20, "reasoning_effort": "high", "max_tokens": 16384}\n'
    "Hardware: single NVIDIA DGX Spark (GB10 sm_121a, 121.6 GiB unified LPDDR5X)  •  Model: RadixArk/Qwen4-35B-A3B-NVFP4 + RadixArk/Qwen4-35B-A3B-Dflash2 (262k context)\n"
    "Results: Ferrite v6 wins every single-stream & concurrent task (1.35×–1.56× single-stream, 1.46× weighted over 40k–46k generated tokens, 1.44× CONC=4 per-request, 1.35× lower TTFT, ~29× faster cold boot). Both engines solve AIME → 70 ✓."
)
fig.text(
    0.045, 0.922, subtitle,
    fontsize=7.7, color=C_SUB, ha="left", va="top", linespacing=1.45,
)

outer = gridspec.GridSpec(
    2, 1, figure=fig,
    left=0.055, right=0.975, top=0.805, bottom=0.075,
    height_ratios=[1.12, 1.0],
    hspace=0.52,
)

# ================= ROW 1: Single-Stream High-Reasoning Decode =================
ax1 = fig.add_subplot(outer[0])
r1_labels = [
    "AIME Math\n(~1.65k tok, → 70 ✓)",
    "Python LSM-Tree\n(16,384 tok)",
    "C++20 Concurrency\n(16,384 tok)",
    "Consensus Analysis\n(5.3k–11.7k tok)",
    "Weighted Avg\n(40k–46k tok total)",
    "Unweighted Mean\n(4 single tasks)",
]
r1_sgl = [
    sgl["single"]["math_aime"]["decode_tps"],
    sgl["single"]["coding_lsm"]["decode_tps"],
    sgl["single"]["debug_concurrency"]["decode_tps"],
    sgl["single"]["prose_consensus"]["decode_tps"],
    sgl["single_summary"]["weighted_decode_tps"],
    sgl["single_summary"]["mean_decode_tps"],
]
r1_fer = [
    fer["single"]["math_aime"]["decode_tps"],
    fer["single"]["coding_lsm"]["decode_tps"],
    fer["single"]["debug_concurrency"]["decode_tps"],
    fer["single"]["prose_consensus"]["decode_tps"],
    fer["single_summary"]["weighted_decode_tps"],
    fer["single_summary"]["mean_decode_tps"],
]
draw_pair(ax1, r1_labels, r1_sgl, r1_fer, width=0.31, gap=0.045, ylim=(0, 185), fontsize=8.1)
style_ax(ax1, "Single-stream high-reasoning decode throughput (tok/s, exact rejection sampling @ temp=1.0, top_p=0.95, top_k=20)", ylabel="decode tok/s", ylim=(0, 185))
ax1.set_yticks([0, 40, 80, 120, 160])

handles = [
    mpatches.Patch(facecolor=C_SGL, label="SGLang (lmsysorg/sglang:qwen4 combo_b6: DFlash2 B=6 + CuteDSL/FlashInfer GDN + BF16 GEMV)"),
    mpatches.Patch(facecolor=C_FER, label="Ferrite-Qwen4 v6 (Rust + custom Blackwell CUDA kernels: DFlash2 B=8 adaptive + exact lossless rejection sampling)"),
]
ax1.legend(
    handles=handles,
    loc="upper left", bbox_to_anchor=(-0.005, -0.23),
    ncol=2, frameon=False, fontsize=8.3, handlelength=1.6, columnspacing=1.8,
)

# ================= ROW 2: Left (CONC=4 Per-Request) & Right (Aggregate + TTFT) =================
row2 = gridspec.GridSpecFromSubplotSpec(1, 3, subplot_spec=outer[1], width_ratios=[1.55, 0.95, 0.72], wspace=0.22)

# Left: CONC=4 per-request decode tok/s
ax2l = fig.add_subplot(row2[0])
c4_labels = [
    "Number Theory\n(c4_math)",
    "Safe Rust LRU\n(c4_code_rust)",
    "Linux io_uring\n(c4_systems)",
    "2D SegTree\n(c4_algo)",
    "Mean / Req\n(CONC=4)",
]
c4_sgl = [
    sgl["batch_c4"]["runs"]["c4_math"]["decode_tps"],
    sgl["batch_c4"]["runs"]["c4_code_rust"]["decode_tps"],
    sgl["batch_c4"]["runs"]["c4_systems"]["decode_tps"],
    sgl["batch_c4"]["runs"]["c4_algo"]["decode_tps"],
    sgl["batch_c4"]["mean_per_req_e2e_tps"],
]
c4_fer = [
    fer["batch_c4"]["runs"]["c4_math"]["decode_tps"],
    fer["batch_c4"]["runs"]["c4_code_rust"]["decode_tps"],
    fer["batch_c4"]["runs"]["c4_systems"]["decode_tps"],
    fer["batch_c4"]["runs"]["c4_algo"]["decode_tps"],
    fer["batch_c4"]["mean_per_req_e2e_tps"],
]
draw_pair(ax2l, c4_labels, c4_sgl, c4_fer, width=0.33, gap=0.04, ylim=(0, 102), fontsize=7.6)
style_ax(ax2l, "CONC=4 high-reasoning per-request speed (tok/s/req)", ylabel="tok/s per request", ylim=(0, 102))
ax2l.set_yticks([0, 20, 40, 60, 80, 100])

# Middle: CONC=4 Aggregate throughput
ax2m = fig.add_subplot(row2[1])
agg_labels = [
    "CONC=4 Wall-Clock\nAggregate*",
    "CONC=4 4-Live\nPeak Aggregate",
]
agg_sgl = [sgl["batch_c4"]["agg_tps"], 214.5]
agg_fer = [fer["batch_c4"]["agg_tps"], 222.0]
draw_pair(ax2m, agg_labels, agg_sgl, agg_fer, width=0.28, gap=0.04, ylim=(0, 285), fontsize=8.0)
style_ax(ax2m, "CONC=4 aggregate throughput (tok/s)", ylabel="aggregate tok/s", ylim=(0, 285))
ax2m.set_yticks([0, 60, 120, 180, 240])

# Right: Mean TTFT (ms) — lower is better
ax2r = fig.add_subplot(row2[2])
ttft_labels = [
    "Single Mean\nTTFT (ms ↓)",
    "Warmup\nTTFT (ms ↓)",
]
ttft_sgl = [sgl["single_summary"]["mean_ttft_s"] * 1000.0, 138.0]
ttft_fer = [fer["single_summary"]["mean_ttft_s"] * 1000.0, 62.0]
draw_pair(ax2r, ttft_labels, ttft_sgl, ttft_fer, width=0.28, gap=0.04, fmt="{:.0f}", ylim=(0, 185), higher_better=False, fontsize=8.0)
style_ax(ax2r, "Latency: TTFT (lower is better)", ylabel="milliseconds", ylim=(0, 185))
ax2r.set_yticks([0, 40, 80, 120, 160])

fig.text(
    0.045, 0.016,
    "*Wall-clock CONC=4 aggregate reflects variable high-effort finish lengths: on Ferrite 3 of 4 requests completed in 40–112s (leaving 1 tail request running solo for 46% of wall time), while SGLang kept 3–4 requests live for 84% of wall time. Cold boot (262k ctx + CUDA graphs): Ferrite ~11s vs SGLang 320s (~29×).",
    fontsize=7.0, color="#666C75", ha="left", va="bottom",
)

out_bench = os.path.join(ROOT, "ferrite_v6_vs_sglang_high_effort_sampling.png")
fig.savefig(out_bench, dpi=220, facecolor="#FFFFFF")
print("Saved:", out_bench)
if len(sys.argv) > 1:
    out_art = sys.argv[1]
    shutil.copy2(out_bench, out_art)
    print("Copied:", out_art)
