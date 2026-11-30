#!/usr/bin/env python3
"""Supplementary Figure S1 v4: V1 one-row layout; block heatmap styled after Fig. 3."""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import gridspec
from matplotlib.colors import LinearSegmentedColormap

ROOT = os.environ.get("MSC_PROJECT_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TAB = os.path.join(ROOT, "03_results", "tables")
OUT = os.path.join(ROOT, "03_results", "figures", "final")

plt.rcParams.update({
    "font.family": "Arial", "font.size": 6.5,
    "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
    "xtick.major.size": 2.0, "ytick.major.size": 2.0,
    "axes.spines.top": False, "axes.spines.right": False,
    "pdf.fonttype": 42, "ps.fonttype": 42,
})
C_IFN, C_TNF, C_GREY = "#6A86C0", "#D97757", "#9A9A9A"
CMAP = LinearSegmentedColormap.from_list(
    "auc", ["#F3F7FB", "#D6E2EE", "#A9C0D8", "#6A86C0", "#2F3B52"])
CMAP.set_bad("#E6E6E6")

panel = pd.read_csv(os.path.join(TAB, "panel_size_curve.csv"))
key = pd.read_csv(os.path.join(TAB, "key_marker_auc.csv"))
dose = pd.read_csv(os.path.join(TAB, "dose_response_GSE77814.csv"))

fig = plt.figure(figsize=(6.85, 2.70))
gs = gridspec.GridSpec(
    1, 3, width_ratios=[1.82, 1.30, 1.45],
    left=0.065, right=0.975, top=0.91, bottom=0.235, wspace=0.58)

# ---------------- panel a ----------------
axa = fig.add_subplot(gs[0])


def curve(coh, prog):
    return panel[(panel.cohort == coh) & (panel.program == prog)].sort_values("k")


d1 = curve("GSE131499", "TNF")
d2 = curve("GSE244404", "IFN")
axa.axhline(1.0, color=C_GREY, lw=0.5, ls=(0, (3, 2)), zorder=1)
axa.text(1.15, 1.015, "saturated comparisons: AUC = 1.00 at all panel sizes",
         fontsize=4.5, color=C_GREY, ha="left", va="bottom")
axa.plot(d1.k, d1.auc, "-s", color=C_TNF, ms=2.6, lw=0.8, mfc=C_TNF, mec=C_TNF,
         label="TNF-α, GSE131499", zorder=3)
axa.plot(d2.k, d2.auc, "-o", color=C_IFN, ms=2.6, lw=0.8, mfc=C_IFN, mec=C_IFN,
         label="IFN-γ, GSE244404", zorder=3)
axa.annotate("1 gene\n(ICAM1)", xy=(1, d1.auc.iloc[0]), xytext=(1.5, 0.83),
             fontsize=4.6, color=C_TNF, ha="left",
             arrowprops=dict(arrowstyle="-", lw=0.4, color=C_TNF, shrinkA=0, shrinkB=2))
axa.annotate("1 gene\n(IDO1)", xy=(1, d2.auc.iloc[0]), xytext=(1.5, 0.345),
             fontsize=4.6, color=C_IFN, ha="left",
             arrowprops=dict(arrowstyle="-", lw=0.4, color=C_IFN, shrinkA=0, shrinkB=2))
axa.set_xscale("log")
axa.set_xticks([1, 5, 20, 50, 100])
axa.set_xticklabels(["1", "5", "20", "50", "100"])
axa.set_xlim(0.9, 120)
axa.set_ylim(0.28, 1.07)
axa.set_xlabel("Genes in panel", fontsize=6.5)
axa.set_ylabel("AUC", fontsize=6.5)
axa.axvline(50, color="#CCCCCC", lw=0.4, ls=(0, (2, 2)), zorder=0)
axa.legend(loc="lower right", fontsize=4.6, frameon=False, handlelength=1.0,
           borderaxespad=0.1, labelspacing=0.2)
axa.text(0.0, 1.02, "a", transform=axa.transAxes, fontsize=8, fontweight="bold", va="bottom")

# ---------------- panel b (block heatmap, main-text style) ----------------
axb = fig.add_subplot(gs[1])
rows = ["IDO1", "CXCL11", "ICAM1", "CXCL1", "CXCL8", "IL6", "IFN 50-gene", "TNF 50-gene"]
cols = ["GSE165811", "GSE131499", "GSE244404"]
M = np.full((len(rows), len(cols)), np.nan)
for j, coh in enumerate(cols):
    kd = key[key.cohort == coh].set_index("gene")
    for i, g in enumerate(rows):
        if g in kd.index:
            M[i, j] = kd.loc[g, "auc"]
        elif g == "IFN 50-gene":
            pr = panel[(panel.cohort == coh) & (panel.program == "IFN") & (panel.k == 50)]
            if not pr.empty:
                M[i, j] = pr.auc.values[0]
        elif g == "TNF 50-gene":
            pr = panel[(panel.cohort == coh) & (panel.program == "TNF") & (panel.k == 50)]
            if not pr.empty:
                M[i, j] = pr.auc.values[0]

arr = np.ma.masked_invalid(M)
im = axb.imshow(arr, cmap=CMAP, vmin=0.55, vmax=1.0, aspect="auto")
axb.set_yticks(range(len(rows)))
axb.set_yticklabels(rows, fontsize=5.6)
axb.set_xticks(range(len(cols)))
axb.set_xticklabels([c.replace("GSE", "") for c in cols], rotation=40, ha="right", fontsize=5.4)
axb.set_xticks(np.arange(-0.5, len(cols), 1), minor=True)
axb.set_yticks(np.arange(-0.5, len(rows), 1), minor=True)
axb.grid(which="minor", color="white", lw=1.0)
axb.tick_params(which="minor", length=0)
axb.tick_params(length=0, pad=2)
for s in axb.spines.values():
    s.set_visible(False)
for i in range(len(rows)):
    for j in range(len(cols)):
        if np.isnan(M[i, j]):
            axb.text(j, i, "n.e.", ha="center", va="center", fontsize=4.7, color=C_GREY)
        else:
            axb.text(j, i, f"{M[i,j]:.2f}", ha="center", va="center", fontsize=5.0,
                     color="white" if M[i, j] > 0.88 else "#2F3B52")
cax = axb.inset_axes([1.06, 0.10, 0.055, 0.80])
cb = fig.colorbar(im, cax=cax)
cb.set_label("AUC", fontsize=5.0, labelpad=1.5)
cb.ax.tick_params(labelsize=4.6, length=1.6, width=0.4, pad=1)
cb.outline.set_linewidth(0.4)
axb.text(0.0, 1.02, "b", transform=axb.transAxes, fontsize=8, fontweight="bold", va="bottom")

# ---------------- panel c ----------------
axc = fig.add_subplot(gs[2])
d = dose.set_index("group")
pos = {"control": 0.0, "IFN_low": 0.55, "IFN_high": 1.10,
       "TNF_low": 2.05, "TNF_high": 2.60}
axc.errorbar(0, d.loc["control", "IFN_score"], yerr=d.loc["control", "IFN_sem"],
             fmt="o", ms=3.2, color="#7F7F7F", mfc="white", mec="#7F7F7F", mew=0.9,
             capsize=2.0, elinewidth=0.6, capthick=0.6, zorder=3)
for col, groups, color in [("IFN_score", ["IFN_low", "IFN_high"], C_IFN),
                           ("TNF_score", ["TNF_low", "TNF_high"], C_TNF)]:
    sem = col.replace("_score", "_sem")
    xs = [pos[g] for g in groups]
    ys = [d.loc[g, col] for g in groups]
    es = [d.loc[g, sem] for g in groups]
    axc.plot(xs, ys, "-", color=color, lw=0.7, zorder=2)
    axc.errorbar(xs, ys, yerr=es, fmt="o", ms=3.2, color=color, mfc="white",
                 mec=color, mew=0.9, capsize=2.0, elinewidth=0.6, capthick=0.6, zorder=3)
axc.axhline(0, color="#DDDDDD", lw=0.4, zorder=0)
axc.set_xticks([0, 0.55, 1.10, 2.05, 2.60])
axc.set_xticklabels(["0", "6.5", "65", "1.5", "15"], fontsize=5.2)
axc.set_xlim(-0.30, 2.95)
axc.set_ylim(-1.45, 1.30)
axc.set_xlabel("Dose (ng/mL)", fontsize=6.2)
axc.set_ylabel("Signature score", fontsize=6.0)
axc.text(0.55, -1.33, "IFN-γ", fontsize=5.2, ha="center", color=C_IFN)
axc.text(2.32, -1.33, "TNF-α", fontsize=5.2, ha="center", color=C_TNF)
axc.annotate("$P$ = 0.051", xy=(0.82, 1.12), fontsize=5.0, ha="center")
axc.annotate("$P$ = 0.39", xy=(2.32, 0.92), fontsize=5.0, ha="center")
axc.text(0.0, 1.02, "c", transform=axc.transAxes, fontsize=8, fontweight="bold", va="bottom")

fig.savefig(os.path.join(OUT, "Supplementary_Figure_S1.pdf"),
            bbox_inches="tight", pad_inches=0.02)
fig.savefig(os.path.join(OUT, "Supplementary_Figure_S1.png"), dpi=600,
            bbox_inches="tight", pad_inches=0.02)
print("saved")
