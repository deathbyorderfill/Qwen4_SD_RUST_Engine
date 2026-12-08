#!/usr/bin/env python3
"""Publication-grade 3-way benchmark dashboard:
   Stock SGLang (Base NVFP4) vs Ferrite-Qwen4 v6 (Base NVFP4) vs Ferrite-Qwen4 v6 + H16-FP2D8 (Native 2-Bit Mixed).
"""
import os
import shutil
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import numpy as np

C_SGL = "#DE3F77"      # Rose / magenta (Stock SGLang combo_b6 Base NVFP4)
C_FER = "#1E73D8"      # Royal blue (Ferrite-Qwen4 v6 Base NVFP4)
C_FP2 = "#0FA968"      # Emerald teal (Ferrite-Qwen4 v6 + H16-FP2D8 native 2-bit)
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
    ax.set_title(title, loc="left", fontsize=11.0, fontweight="bold", pad=10, color=C_TEXT)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=8.8, color="#555B64", labelpad=6)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(C_SPINE)
    ax.spines["bottom"].set_color(C_SPINE)
    ax.yaxis.grid(True, color=C_GRID, linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(axis="x", length=0, pad=6, labelsize=8.0)
    ax.tick_params(axis="y", length=3, color=C_SPINE, labelsize=8.3)
    if ylim is not None:
        ax.set_ylim(*ylim)


def add_bar_labels(ax, rects, fmt="{:.1f}", dy=2.5, fontsize=7.0, bold=True, color=C_TEXT):
    for r in rects:
        h = r.get_height()
        ax.annotate(
            fmt.format(h),
            xy=(r.get_x() + r.get_width() / 2.0, h),
            xytext=(0, dy),
            textcoords="offset points",
            ha="center", va="bottom",
            fontsize=fontsize,
            fontweight="bold" if bold else "normal",
            color=color,
        )


def draw_grouped3(ax, labels, v1, v2, v3, width=0.25, gap=0.025,
                  hatch_idx=None, fmt="{:.1f}", ylim=None, fontsize=7.0):
    x = np.arange(len(labels))
    step = width + gap
    r1 = ax.bar(x - step, v1, width=width, color=C_SGL, edgecolor="none", zorder=3)
    r2 = ax.bar(x,        v2, width=width, color=C_FER, edgecolor="none", zorder=3)
    r3 = ax.bar(x + step, v3, width=width, color=C_FP2, edgecolor="none", zorder=3)
    if hatch_idx:
        for i in hatch_idx:
            for r in (r2[i], r3[i]):
                r.set_hatch("////")
                r.set_edgecolor("#FFFFFF")
                r.set_linewidth(0.6)
    add_bar_labels(ax, r1, fmt=fmt, fontsize=fontsize, bold=False, color="#555B64")
    add_bar_labels(ax, r2, fmt=fmt, fontsize=fontsize, bold=True, color="#144F99")
    add_bar_labels(ax, r3, fmt=fmt, fontsize=fontsize, bold=True, color="#087647")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    if ylim:
        ax.set_ylim(*ylim)
    return r1, r2, r3


def draw_grouped2(ax, labels, v_base, v_fp2, width=0.33, gap=0.05, fmt="{:.1f}", ylim=None, fontsize=7.5):
    x = np.arange(len(labels))
    off = width / 2 + gap / 2
    r1 = ax.bar(x - off, v_base, width=width, color=C_FER, edgecolor="none", zorder=3)
    r2 = ax.bar(x + off, v_fp2,  width=width, color=C_FP2, edgecolor="none", zorder=3)
    add_bar_labels(ax, r1, fmt=fmt, fontsize=fontsize, bold=True, color="#144F99")
    add_bar_labels(ax, r2, fmt=fmt, fontsize=fontsize, bold=True, color="#087647")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    if ylim:
        ax.set_ylim(*ylim)
    return r1, r2


fig = plt.figure(figsize=(17.6, 11.4), dpi=220, facecolor="#FFFFFF")

fig.text(
    0.042, 0.968,
    "Stock SGLang vs Ferrite-Qwen4 v6 vs Ferrite-Qwen4 v6 + H16-FP2D8 — Qwen4-35B-A3B on one DGX Spark (1k–262k ctx)",
    fontsize=14.6, fontweight="bold", color=C_TEXT, ha="left", va="top",
)
subtitle = (
    "Apples-to-apples on one NVIDIA DGX Spark (GB10 sm_121a, 48 SMs, 121.6 GiB unified LPDDR5X): "
    "Stock = SGLang combo_b6 (Base NVFP4, DFlash2 B=6, 262k). "
    "Ferrite v6 = Rust/CUDA (Base NVFP4, adaptive B=8 DFlash2 + PLD, 8×264k).\n"
    "Ferrite v6 + H16-FP2D8 = Native 2-bit Walsh-Hadamard Dual-Codebook G8 (R=64 streaming tc_moe2 + fused topk_h16 + Edge4/DN4 + middle QKV FP4 + lossless HEAD_FP4, -2.8 GiB): "
    "1k editing 208.5 (+20% vs v6), prose 90.8 (+15%), coding_low 133.0 (+17%), 128k 3/3 SWEEP (167.5 / 91.6 / 195.1 tok/s), 4-stream 324.3 (+12%)!\n"
    "Verified Intelligence (exact same live config, greedy temp=0): GSM8K-300 = 97.0% (291/300 vs 97.7% Base), HumanEval-164 = 94.5% (155/164 vs 93.3% Base), MATH L4–5 = 58.0% (vs 62.0%), DEGEN-24 = 0/24."
)
fig.text(
    0.042, 0.935, subtitle,
    fontsize=7.35, color=C_SUB, ha="left", va="top", linespacing=1.45,
)

outer = gridspec.GridSpec(
    3, 1, figure=fig,
    left=0.055, right=0.975, top=0.835, bottom=0.065,
    height_ratios=[1.10, 1.05, 1.00],
    hspace=0.62,
)

# ================= ROW 1: Decode throughput (3-way full width) =================
ax1 = fig.add_subplot(outer[0])
r1_labels = [
    "coding\n(1k, 512 out)",
    "editing\n(1k, PLD+DF)",
    "prose\n(1k, 512 out)",
    "coding e2e\n(think=off)",
    "coding e2e\n(think=low)",
    "prose e2e\n(think=off)",
    "4 streams\n(per stream)",
    "8 streams\n(per stream)",
]
r1_sgl = [109.5, 120.1, 48.4, 82.0, 70.6, 52.0, 63.1, 44.7]
r1_fer = [158.2, 174.3, 78.7, 140.0, 113.7, 89.9, 72.5, 51.9]
r1_fp2 = [157.6, 208.5, 90.8, 139.0, 133.0, 83.9, 81.1, 51.3]
draw_grouped3(ax1, r1_labels, r1_sgl, r1_fer, r1_fp2, width=0.255, gap=0.025, hatch_idx=[6, 7], ylim=(0, 240), fontsize=7.2)
style_ax(ax1, "Decode throughput (tokens/s, speculative decoding on — PLD + adaptive DFlash2 B=8)", ylabel="decode tok/s", ylim=(0, 240))
ax1.set_yticks([0, 40, 80, 120, 160, 200, 240])

p_sgl = mpatches.Patch(facecolor=C_SGL, label="Stock SGLang combo_b6 (Base NVFP4, 262k)")
p_fer = mpatches.Patch(facecolor=C_FER, label="Ferrite-Qwen4 v6 (Base NVFP4, 8×264k)")
p_fp2 = mpatches.Patch(facecolor=C_FP2, label="Ferrite-Qwen4 v6 + H16-FP2D8 (Native 2-Bit Mixed, 8×264k)")
p_hat = mpatches.Patch(facecolor="#888888", edgecolor="#FFFFFF", hatch="////", label="Hatched = per-stream / 8×264k")
ax1.legend(
    handles=[p_sgl, p_fer, p_fp2, p_hat],
    loc="upper left", bbox_to_anchor=(-0.005, -0.23),
    ncol=4, frameon=False, fontsize=8.4, handlelength=1.7, columnspacing=1.3,
)

# ================= ROW 2: Left (Workloads + Aggregate) & Right (128k & 261k Long Context) =================
row2 = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[1], width_ratios=[1.35, 1.15], wspace=0.17)

ax2l = fig.add_subplot(row2[0])
r2l_labels = [
    "coding e2e\n(512 out)",
    "editing e2e\n(512 out)",
    "prose e2e\n(512 out)",
    "long QSA\n(5.2k ctx)",
    "4 streams\n(aggregate)",
    "8 streams\n(aggregate)",
]
r2l_sgl = [105.8, 113.0, 47.7, 32.9, 177.1, 283.6]
r2l_fer = [153.0, 162.4, 77.6, 41.1, 290.0, 415.2]
r2l_fp2 = [152.8, 191.4, 89.5, 39.9, 324.3, 410.6]
draw_grouped3(ax2l, r2l_labels, r2l_sgl, r2l_fer, r2l_fp2, width=0.26, gap=0.025, ylim=(0, 485), fontsize=7.0)
style_ax(ax2l, "Workload e2e & multi-stream aggregate (tok/s — +18% edit, +15% prose, +12% 4-stream!)", ylabel="tok/s", ylim=(0, 485))
ax2l.set_yticks([0, 100, 200, 300, 400])

ax2r = fig.add_subplot(row2[1])
r2r_labels = [
    "128k\ncoding",
    "128k\nprose",
    "128k\nediting",
    "261k\ncoding",
    "261k\nprose",
    "261k\nediting",
]
r2r_sgl = [103.1, 50.3, 134.0, 86.3, 50.8, 123.0]
r2r_fer = [152.9, 70.5, 169.0, 135.9, 84.7, 158.5]
r2r_fp2 = [167.5, 91.6, 195.1, 128.1, 81.8, 178.9]
draw_grouped3(ax2r, r2r_labels, r2r_sgl, r2r_fer, r2r_fp2, width=0.25, gap=0.035, ylim=(0, 230), fontsize=6.4)
style_ax(ax2r, "Long-context decode: 128k & 261k (128k 3/3 SWEEP over v6!)", ylabel="decode tok/s", ylim=(0, 230))
ax2r.set_yticks([0, 50, 100, 150, 200])

# ================= ROW 3: 4 panels (Prefill, Cold boot, Memory, Intelligence Quality) =================
row3 = gridspec.GridSpecFromSubplotSpec(1, 4, subplot_spec=outer[2], width_ratios=[1.70, 0.78, 0.94, 1.18], wspace=0.25)

ax3a = fig.add_subplot(row3[0])
r3a_labels = ["736 tok\n(editing)", "5.2k ctx\n(long QSA)", "128k ctx\n(FP8 QSA)", "261k ctx\n(FP8 QSA)"]
r3a_sgl = [2664, 3646, 3848, 3523]
r3a_fer = [3342, 4160, 4015, 3814]
r3a_fp2 = [3294, 4081, 3877, 3696]
draw_grouped3(ax3a, r3a_labels, r3a_sgl, r3a_fer, r3a_fp2, width=0.25, gap=0.035, fmt="{:.0f}", ylim=(0, 4800), fontsize=6.3)
style_ax(ax3a, "Prefill, 736 tok to 261k (tok/s — all beat Stock)", ylabel="prefill tok/s", ylim=(0, 4800))
ax3a.set_yticks([0, 1000, 2000, 3000, 4000])

ax3b = fig.add_subplot(row3[1])
draw_grouped3(ax3b, ["server cold boot\n(24.6× faster)"], [320.0], [13.1], [13.0], width=0.22, gap=0.04, fmt="{:.1f}s", ylim=(0, 380), fontsize=7.0)
style_ax(ax3b, "Cold boot (lower better)", ylabel="seconds", ylim=(0, 380))
ax3b.set_xlim(-0.55, 0.55)
ax3b.set_yticks([0, 100, 200, 300])

ax3c = fig.add_subplot(row3[2])
draw_grouped3(ax3c, ["4×262k\n(GiB)", "8×264k\n(GiB)"], [94.8, 94.8], [75.0, 99.0], [72.2, 96.4],
              width=0.25, gap=0.03, hatch_idx=[1], fmt="{:.1f}", ylim=(0, 122), fontsize=6.9)
style_ax(ax3c, "Memory (121.6 GiB)", ylabel="GiB", ylim=(0, 122))
ax3c.set_yticks([0, 25, 50, 75, 100])

ax3d = fig.add_subplot(row3[3])
draw_grouped2(ax3d, ["GSM8K\n(300)", "HumanEval\n(164)", "MATH L4–5\n(100)"], [97.7, 93.3, 62.0], [97.0, 94.5, 58.0],
              width=0.33, gap=0.05, fmt="{:.1f}", ylim=(0, 118), fontsize=7.3)
style_ax(ax3d, "Intelligence (DEGEN 0/24)", ylabel="accuracy (%)", ylim=(0, 118))
ax3d.set_yticks([0, 25, 50, 75, 100])

out_bench = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ferrite_v6_h16_fp2d8_vs_sglang_262k.png")
fig.savefig(out_bench, dpi=220, facecolor="#FFFFFF")
print("Saved:", out_bench)
if len(sys.argv) > 1:
    out_art = sys.argv[1]
    shutil.copy2(out_bench, out_art)
    print("Copied:", out_art)
