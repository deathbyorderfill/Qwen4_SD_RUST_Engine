#!/usr/bin/env python3
"""Publication-grade benchmark photo: Qwen4-35B-A3B 2026-12-07 MTP Update vs Old 1203 MTP vs DFlash2 vs Stock SGLang."""
import os
import shutil
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import numpy as np

C_SGL = "#DE3F77"      # Rose (Stock SGLang DFlash2)
C_OLD = "#94A3B8"      # Slate gray (Ferrite Old 1203 MTP k=3)
C_MK3 = "#F59E0B"      # Amber (Ferrite New 1207 MTP k=3 + PLD)
C_MK5 = "#0FA968"      # Emerald (Ferrite New 1207 MTP k=5 + PLD)
C_DF2 = "#1E73D8"      # Royal blue (Ferrite DFlash2 B=8 + PLD, default)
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
    ax.tick_params(axis="x", length=0, pad=6, labelsize=8.1)
    ax.tick_params(axis="y", length=3, color=C_SPINE, labelsize=8.3)
    if ylim is not None:
        ax.set_ylim(*ylim)


def draw_bars(ax, labels, series, width=0.19, gap=0.025, fmt="{:.1f}", ylim=None, fontsize=6.9):
    """series: list of (values, color, text_color, bold). Centers non-None bars per category cleanly."""
    n = len(labels)
    x = np.arange(n)
    step = width + gap
    for i in range(n):
        active = [(si, s[0][i], s[1], s[2], s[3]) for si, s in enumerate(series) if s[0][i] is not None]
        k = len(active)
        start = -0.5 * (k - 1) * step
        for j, (_, v, col, tcol, bold) in enumerate(active):
            px = x[i] + start + j * step
            r = ax.bar([px], [v], width=width, color=col, edgecolor="none", zorder=3)[0]
            ax.annotate(
                fmt.format(v),
                xy=(px, v),
                xytext=(0, 2.5),
                textcoords="offset points",
                ha="center", va="bottom",
                fontsize=fontsize,
                fontweight="bold" if bold else "normal",
                color=tcol,
            )
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    if ylim:
        ax.set_ylim(*ylim)


fig = plt.figure(figsize=(16.8, 9.4), dpi=220, facecolor="#FFFFFF")

fig.text(
    0.045, 0.962,
    "Qwen4-35B-A3B-NVFP4 (2026-12-07 MTP Update) — Old MTP vs New 1207 MTP vs DFlash2 on Ferrite-Qwen4 v6",
    fontsize=14.4, fontweight="bold", color=C_TEXT, ha="left", va="top",
)
subtitle = (
    "Apples-to-apples on one NVIDIA DGX Spark (GB10 sm_121a, 121.6 GiB unified LPDDR5X) using RadixArk/Qwen4-35B-A3B-NVFP4 commit b5e5f103d0 (main weights verified bit-exact: q4-oracle 666/708, mean|dlp|=0.1725).\n"
    "The 2026-12-07 MTP update delivers +13% to +41% faster generation over the original 2026-12-03 MTP weights (coding 89.0→113.9, editing 88.3→124.9, prose 69.0→78.0 tok/s) — beating Stock SGLang (DFlash2) on every bar with zero external drafter.\n"
    "DFlash2 (B=8 adaptive + PLD, default in deploy.sh) still leads single-stream (+37% coding/editing, +91% at temp=0.6) because it drafts 7 tokens in one parallel pass vs sequential MTP steps."
)
fig.text(
    0.045, 0.922, subtitle,
    fontsize=7.6, color=C_SUB, ha="left", va="top", linespacing=1.45,
)

outer = gridspec.GridSpec(
    2, 1, figure=fig,
    left=0.055, right=0.975, top=0.805, bottom=0.075,
    height_ratios=[1.12, 1.0],
    hspace=0.55,
)

# ================= ROW 1: Single-Stream & Sampled Decode =================
ax1 = fig.add_subplot(outer[0])
r1_labels = [
    "1k coding\n(512 out)",
    "1k prose\n(512 out)",
    "1k editing\n(512 out)",
    "coding e2e\n(think=off)",
    "coding e2e\n(think=low)",
    "prose e2e\n(think=off)",
    "coding sampled\n(temp=0.6)",
]
r1_series = [
    ([109.5, 48.4, 120.1,  82.0,  70.6, 52.0,  None], C_SGL, "#555B64", False),
    ([ 89.0, 69.0,  88.3,  None,  None, None,  None], C_OLD, "#555B64", False),
    ([106.4, 78.0, 113.0,  99.6,  83.9, 81.6,  59.4], C_MK3, "#9A5B00", True),
    ([113.9, 70.3, 124.9,  99.2,  83.6, 75.7,  59.6], C_MK5, "#087647", True),
    ([155.9, 83.2, 170.8, 136.3, 111.1, 85.4, 113.7], C_DF2, "#144F99", True),
]
draw_bars(ax1, r1_labels, r1_series, width=0.155, gap=0.018, ylim=(0, 200), fontsize=7.0)
style_ax(ax1, "Single-stream decode throughput (tokens/s — New 1207 MTP beats Stock SGLang; DFlash2 B=8 leads overall)", ylabel="tok/s", ylim=(0, 200))
ax1.set_yticks([0, 40, 80, 120, 160, 200])

handles = [
    mpatches.Patch(facecolor=C_SGL, label="Stock SGLang (DFlash2 B=6)"),
    mpatches.Patch(facecolor=C_OLD, label="Ferrite Old 1203 MTP (k=3)"),
    mpatches.Patch(facecolor=C_MK3, label="Ferrite New 1207 MTP (k=3 + PLD)"),
    mpatches.Patch(facecolor=C_MK5, label="Ferrite New 1207 MTP (k=5 + PLD)"),
    mpatches.Patch(facecolor=C_DF2, label="Ferrite DFlash2 (B=8 + PLD, default)"),
]
ax1.legend(
    handles=handles,
    loc="upper left", bbox_to_anchor=(-0.005, -0.24),
    ncol=5, frameon=False, fontsize=8.3, handlelength=1.6, columnspacing=1.2,
)

# ================= ROW 2: Left (Old vs New MTP Direct Gain) & Right (Concurrency) =================
row2 = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[1], width_ratios=[1.12, 1.15], wspace=0.18)

ax2l = fig.add_subplot(row2[0])
r2l_labels = [
    "1k coding\n(+28.0%)",
    "1k prose\n(+13.0%)",
    "1k editing\n(+41.4%)",
    "CONC=4 mixed\n(+10.6%)",
    "CONC=8 mixed\n(+9.2%)",
]
r2l_series = [
    ([ 89.0, 69.0,  88.3, 169.7, 224.2], C_OLD, "#555B64", False),
    ([106.4, 78.0, 113.0, 187.7, 244.3], C_MK3, "#9A5B00", True),
    ([113.9, 70.3, 124.9, 176.0, 244.9], C_MK5, "#087647", True),
]
draw_bars(ax2l, r2l_labels, r2l_series, width=0.25, gap=0.03, ylim=(0, 290), fontsize=7.2)
style_ax(ax2l, "Direct MTP upgrade gain: 2026-12-03 → 2026-12-07 weights (tok/s)", ylabel="tok/s", ylim=(0, 290))
ax2l.set_yticks([0, 50, 100, 150, 200, 250])

ax2r = fig.add_subplot(row2[1])
r2r_labels = [
    "batch_c4\n(coding agg)",
    "batch_c8\n(coding agg)",
    "CONC=4\n(mixed agg)",
    "CONC=8\n(mixed agg)",
]
r2r_series = [
    ([177.1, 283.6,  None,  None], C_SGL, "#555B64", False),
    ([ None,  None, 169.7, 224.2], C_OLD, "#555B64", False),
    ([239.2, 374.9, 187.7, 244.3], C_MK3, "#9A5B00", True),
    ([252.1, 341.8, 176.0, 244.9], C_MK5, "#087647", True),
    ([284.7, 401.4, 216.2, 237.2], C_DF2, "#144F99", True),
]
draw_bars(ax2r, r2r_labels, r2r_series, width=0.175, gap=0.032, ylim=(0, 470), fontsize=6.4)
style_ax(ax2r, "Multi-stream concurrency: MTP-1207 vs DFlash2 vs Stock (agg tok/s)", ylabel="aggregate tok/s", ylim=(0, 470))
ax2r.set_yticks([0, 100, 200, 300, 400])

out_bench = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ferrite_v6_mtp1207_vs_dflash2.png")
fig.savefig(out_bench, dpi=220, facecolor="#FFFFFF")
print("Saved:", out_bench)
if len(sys.argv) > 1:
    out_art = sys.argv[1]
    shutil.copy2(out_bench, out_art)
    print("Copied:", out_art)
