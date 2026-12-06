#!/usr/bin/env python3
"""Publication-grade benchmark dashboard: Ferrite-Qwen4 v6 vs SGLang on Base Qwen4-35B-A3B-NVFP4 (up to 262k ctx)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import numpy as np

C_SGL = "#DE3F77"      # Rose / magenta (SGLang combo_b6 Base)
C_FER = "#1E73D8"      # Royal blue (Ferrite-Qwen4 v6 Base)
C_GRID = "#E6E8EC"
C_SPINE = "#CCCCCC"
C_TEXT = "#1A1D21"
C_SUB = "#4A5058"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.edgecolor": C_SPINE,
    "axes.linewidth": 0.8,
    "xtick.color": C_TEXT,
    "ytick.color": "#555B64",
    "text.color": C_TEXT,
})

def style_ax(ax, title, ylabel="", ylim=None):
    ax.set_title(title, loc="left", fontsize=11.3, fontweight="bold", pad=10, color=C_TEXT)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=9, color="#555B64", labelpad=6)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(C_SPINE)
    ax.spines["bottom"].set_color(C_SPINE)
    ax.yaxis.grid(True, color=C_GRID, linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(axis="x", length=0, pad=6, labelsize=8.2)
    ax.tick_params(axis="y", length=3, color=C_SPINE, labelsize=8.5)
    if ylim is not None:
        ax.set_ylim(*ylim)

def add_bar_labels(ax, rects, fmt="{:.1f}", dy=3, fontsize=8.0, bold=True):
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
            color=C_TEXT,
        )

def draw_grouped(ax, labels, left_vals, right_vals, width=0.34, gap=0.05,
                 right_hatch_idx=None, left_color=C_SGL, right_color=C_FER, fmt="{:.1f}", ylim=None):
    x = np.arange(len(labels))
    off = width / 2 + gap / 2
    r1 = ax.bar(x - off, left_vals, width=width, color=left_color, edgecolor="none", zorder=3)
    r2 = ax.bar(x + off, right_vals, width=width, color=right_color, edgecolor="none", zorder=3)
    if right_hatch_idx:
        for i in right_hatch_idx:
            r2[i].set_hatch("////")
            r2[i].set_edgecolor("#FFFFFF")
            r2[i].set_linewidth(0.6)
    add_bar_labels(ax, r1, fmt=fmt)
    add_bar_labels(ax, r2, fmt=fmt)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    if ylim:
        ax.set_ylim(*ylim)
    return r1, r2

fig = plt.figure(figsize=(16.5, 11.0), dpi=220, facecolor="#FFFFFF")

fig.text(
    0.045, 0.967,
    "Ferrite-Qwen4 v6 vs SGLang — Base Qwen4-35B-A3B-NVFP4 on one DGX Spark (1k to 262k ctx)",
    fontsize=15.0, fontweight="bold", color=C_TEXT, ha="left", va="top",
)
subtitle = (
    "100% apples-to-apples on BASE Qwen4-35B-A3B-NVFP4: SGLang = combo_b6 (DFlash2 B=6, BF16 GEMV, CuteDSL GDN, CTX=262k). "
    "Ferrite-Qwen4 v6 = Rust/CUDA (direct BF16 GEMM epilogues, 5-barrier Schur WY, fused hc_inject, adaptive B=8 DFlash2, 8×264k).\n"
    "100% CLEAN SWEEP across every decode, prefill, concurrency, and boot bar on one NVIDIA DGX Spark (GB10 sm_121a, 48 SMs, 121.6 GiB unified LPDDR5X): "
    "128k prefill 4,015 tok/s (32.4s), 261k prefill 3,814 tok/s (68.4s), 261k decode 85–159 tok/s (1.29×–1.67× SGLang).\n"
    "Quality gates (v6): q4-oracle MX8 = 657/708 (mean |dlogprob| 0.0080 on long_qsa); GSM8K-150 = 98.7% (148/150, 0 err); 258k Needle-in-a-Haystack = PASS (3,781 tok/s)."
)
fig.text(
    0.045, 0.934, subtitle,
    fontsize=7.9, color=C_SUB, ha="left", va="top", linespacing=1.45,
)

outer = gridspec.GridSpec(
    3, 1, figure=fig,
    left=0.06, right=0.97, top=0.835, bottom=0.07,
    height_ratios=[1.10, 1.05, 0.98],
    hspace=0.62,
)

# ================= ROW 1: Decode throughput (Base vs Base, full width) =================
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
draw_grouped(ax1, r1_labels, r1_sgl, r1_fer, width=0.33, gap=0.05, right_hatch_idx=[6, 7], ylim=(0, 205))
style_ax(ax1, "Decode throughput on Base Qwen4 (tokens/s, speculative decoding on — PLD + adaptive DFlash2 B=8)", ylabel="decode tok/s", ylim=(0, 205))
ax1.set_yticks([0, 40, 80, 120, 160, 200])

p_sgl = mpatches.Patch(facecolor=C_SGL, label="SGLang combo_b6 (Base, 262k)")
p_fer = mpatches.Patch(facecolor=C_FER, label="Ferrite-Qwen4 v6 (Base, MMAX=4096, 8×264k)")
p_hat = mpatches.Patch(facecolor=C_FER, edgecolor="#FFFFFF", hatch="////", label="Ferrite-Qwen4 v6 (per-stream / 8×264k)")
ax1.legend(
    handles=[p_sgl, p_fer, p_hat],
    loc="upper left", bbox_to_anchor=(-0.005, -0.23),
    ncol=3, frameon=False, fontsize=8.8, handlelength=1.8, columnspacing=1.6,
)

# ================= ROW 2: Left (Workloads + Aggregate) & Right (128k & 261k Long Context) =================
row2 = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[1], width_ratios=[1.48, 1.08], wspace=0.18)

ax2l = fig.add_subplot(row2[0])
r2l_labels = [
    "coding e2e\n(512 out)",
    "editing e2e\n(512 out)",
    "prose e2e\n(512 out)",
    "long QSA\n(5.2k prompt)",
    "4 streams\n(aggregate)",
    "8 streams\n(aggregate)",
]
r2l_sgl = [105.8, 113.0, 47.7, 32.9, 177.1, 283.6]
r2l_fer = [153.0, 162.4, 77.6, 41.1, 290.0, 415.2]
draw_grouped(ax2l, r2l_labels, r2l_sgl, r2l_fer, width=0.34, gap=0.05, ylim=(0, 485))
style_ax(ax2l, "Workload e2e & multi-stream aggregate on Base (tok/s)", ylabel="tok/s", ylim=(0, 485))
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
draw_grouped(ax2r, r2r_labels, r2r_sgl, r2r_fer, width=0.35, gap=0.05, ylim=(0, 200))
style_ax(ax2r, "Long-context decode on Base: 128k & 261k (tok/s — 6/6 SWEEP!)", ylabel="decode tok/s", ylim=(0, 200))
ax2r.set_yticks([0, 40, 80, 120, 160])

# ================= ROW 3: 4 panels (Prefill, Cold boot, Memory, Quality) =================
row3 = gridspec.GridSpecFromSubplotSpec(1, 4, subplot_spec=outer[2], width_ratios=[1.80, 0.86, 0.90, 1.00], wspace=0.27)

ax3a = fig.add_subplot(row3[0])
r3a_labels = ["736 tok\n(editing)", "5.2k ctx\n(long QSA)", "128k ctx\n(FP8 QSA)", "261k ctx\n(FP8 QSA)"]
r3a_sgl = [2664, 3646, 3848, 3523]
r3a_fer = [3342, 4160, 4015, 3814]
draw_grouped(ax3a, r3a_labels, r3a_sgl, r3a_fer, width=0.35, gap=0.05, fmt="{:.0f}", ylim=(0, 4750))
style_ax(ax3a, "Prefill, 736 tok to 261k (tok/s — 4/4 SWEEP!)", ylabel="prefill tok/s", ylim=(0, 4750))
ax3a.set_yticks([0, 1000, 2000, 3000, 4000])

ax3b = fig.add_subplot(row3[1])
draw_grouped(ax3b, ["server cold boot\n(24.4× faster)"], [320.0], [13.1], width=0.28, gap=0.08, fmt="{:.1f}s", ylim=(0, 375))
style_ax(ax3b, "Cold boot (lower better)", ylabel="seconds", ylim=(0, 375))
ax3b.set_xlim(-0.55, 0.55)
ax3b.set_yticks([0, 100, 200, 300])

ax3c = fig.add_subplot(row3[2])
draw_grouped(ax3c, ["4×262k\n(GiB)", "8×264k\n(GiB)"], [94.8, 94.8], [75.0, 99.0],
             width=0.34, gap=0.06, right_hatch_idx=[1], fmt="{:.1f}", ylim=(0, 120))
style_ax(ax3c, "Memory (121.6 GiB)", ylabel="GiB", ylim=(0, 120))
ax3c.set_yticks([0, 25, 50, 75, 100])

ax3d = fig.add_subplot(row3[3])
draw_grouped(ax3d, ["NVFP4 ref\n(GSM8K)", "GSM8K-150\n(v6 live)"], [97.3, 98.7], [98.7, 98.7],
             width=0.34, gap=0.06, fmt="{:.1f}", ylim=(0, 118))
style_ax(ax3d, "Quality (258k Needle: PASS)", ylabel="accuracy (%)", ylim=(0, 118))
ax3d.set_yticks([0, 25, 50, 75, 100])

import os
out_bench = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ferrite_v6_base_vs_sglang_262k.png")
fig.savefig(out_bench, dpi=220, facecolor="#FFFFFF")
print("Saved:", out_bench)
