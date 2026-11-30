import os
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from adjustText import adjust_text

ROOT = os.environ.get("MSC_PROJECT_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TAB = os.path.join(ROOT, "03_results", "tables")
OUT = os.path.join(ROOT, "03_results", "figures", "paper_v10")
os.makedirs(OUT, exist_ok=True)

mpl.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
    "font.size": 7.5, "axes.labelsize": 8.5, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "legend.fontsize": 6.5, "axes.linewidth": 0.6, "xtick.major.width": 0.6,
    "ytick.major.width": 0.6, "xtick.major.size": 3, "ytick.major.size": 3,
    "axes.spines.top": False, "axes.spines.right": False,
    "savefig.dpi": 600, "pdf.fonttype": 42, "ps.fonttype": 42,
})
P_IFN, P_TNF = "#C0392B", "#E08214"
GREY, P_DOWN = "#BDBDBD", "#2166AC"

fig, axes = plt.subplots(1, 2, figsize=(6.85, 3.3))
for ax, f, col, letter, label in [
        (axes[0], "meta_IFN.csv", P_IFN, "a", "IFN-γ"),
        (axes[1], "meta_TNF.csv", P_TNF, "b", "TNF-α")]:
    d = pd.read_csv(os.path.join(TAB, f)).copy()
    d["nl"] = -np.log10(d.padj.clip(lower=1e-100))
    sig = (d.padj < 0.05) & d.sign_agree
    up, down = sig & (d.b > 0), sig & (d.b < 0)
    ax.scatter(d.b[~sig], d.nl[~sig], s=3, c=GREY, alpha=0.45, lw=0)
    ax.scatter(d.b[up], d.nl[up], s=3.5, c=col, alpha=0.75, lw=0)
    ax.scatter(d.b[down], d.nl[down], s=3.5, c=P_DOWN, alpha=0.75, lw=0)
    ax.axhline(-np.log10(0.05), color="black", lw=0.6, ls="--")
    ax.axvline(0, color="black", lw=0.6, ls=":")
    ax.set_xlabel("meta log2 fold change")
    ax.set_ylabel("-log10 adjusted P")
    ax.set_ylim(0, 126)
    xmax = max(9, d.b.max() * 1.1)
    ax.set_xlim(-4, xmax)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_title(f"{label}    (up {int(up.sum())} / down {int(down.sum())})", fontsize=8.5, pad=4)
    ax.text(-0.20, 1.04, letter, transform=ax.transAxes, fontsize=10.5, fontweight="bold", va="bottom")
    # 5 labels placed in a reserved band above the points, with leader lines
    cand = d[sig & (d.b.abs() > 2)].copy()
    cand["score"] = cand.b.abs() * cand.nl
    labs = cand.sort_values("score", ascending=False).head(5).sort_values("b")
    xs = np.linspace(-2.0, xmax - 2.0, len(labs))
    for xpos, (_, r) in zip(xs, labs.iterrows()):
        ax.annotate(r.gene, xy=(r.b, min(r.nl, 100)), xytext=(xpos, 112),
                    ha="center", va="bottom", fontsize=5.8,
                    bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="none", alpha=0.9),
                    arrowprops=dict(arrowstyle="-", lw=0.4, color="#555555",
                                    shrinkA=1, shrinkB=1))
fig.tight_layout(w_pad=1.8)
for ext in ("pdf", "tiff", "png"):
    kw = dict(dpi=600, bbox_inches="tight", facecolor="white")
    if ext == "tiff":
        kw["pil_kwargs"] = {"compression": "lzw"}
    fig.savefig(os.path.join(OUT, f"Fig4_volcano_v3.{ext}"), **kw)
print("[saved] Fig4_volcano_v3")
