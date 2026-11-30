import os
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.colors import TwoSlopeNorm
from matplotlib.lines import Line2D

ROOT = os.environ.get("MSC_PROJECT_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TAB = os.path.join(ROOT, "03_results", "tables")
OUT = os.path.join(ROOT, "03_results", "figures", "paper_v4")
os.makedirs(OUT, exist_ok=True)

mpl.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
    "font.size": 8, "axes.labelsize": 9, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
    "legend.fontsize": 7, "axes.linewidth": 0.6, "xtick.major.width": 0.6,
    "ytick.major.width": 0.6, "xtick.major.size": 3, "ytick.major.size": 3,
    "lines.linewidth": 1.2, "axes.spines.top": False, "axes.spines.right": False,
    "savefig.dpi": 600, "pdf.fonttype": 42, "ps.fonttype": 42,
})
C_UP, C_DN = "#C0392B", "#2166AC"
P_IFN, P_TNF = "#C0392B", "#E08214"

def clean_name(s, prefix):
    s = s.replace(prefix, "").replace("_", " ")
    return s.title()

def save(fig, name):
    for ext in ("pdf", "tiff", "png"):
        kw = dict(dpi=600, bbox_inches="tight", facecolor="white")
        if ext == "tiff":
            kw["pil_kwargs"] = {"compression": "lzw"}
        fig.savefig(os.path.join(OUT, f"{name}.{ext}"), **kw)
    print("[saved]", name)

def hall_dot(ax, f, letter, label, color):
    d = pd.read_csv(os.path.join(TAB, f))
    d = d[d.padj < 0.05].copy()
    d["nlp"] = -np.log10(d.padj)
    d = d.sort_values("padj").head(10).iloc[::-1]
    y = np.arange(len(d))
    up = d.NES > 0
    ax.scatter(d.NES[up], y[up], s=8 + 10 * np.sqrt(d.nlp[up]), c=color, alpha=0.85,
               edgecolor="white", linewidth=0.4, zorder=3)
    ax.scatter(d.NES[~up], y[~up], s=8 + 10 * np.sqrt(d.nlp[~up]), c=C_DN, alpha=0.85,
               edgecolor="white", linewidth=0.4, zorder=3)
    ax.axvline(0, color="black", lw=0.6, ls=":")
    ax.set_yticks(y)
    ax.set_yticklabels([clean_name(x, "HALLMARK_") for x in d.pathway], fontsize=7)
    ax.set_xlabel("Normalized enrichment score (NES)")
    ax.text(0.5, 1.04, label, transform=ax.transAxes, ha="center", fontsize=9)
    ax.text(-0.47, 1.04, letter, transform=ax.transAxes, fontsize=11, fontweight="bold", va="bottom")

fig = plt.figure(figsize=(6.85, 6.3))
gs = gridspec.GridSpec(2, 2, hspace=0.60, wspace=0.85, figure=fig,
                       height_ratios=[1.25, 1.0])
axa = fig.add_subplot(gs[0, 0])
axb = fig.add_subplot(gs[0, 1])
hall_dot(axa, "gsea_H_IFN.csv", "a", "IFN-γ (Hallmark)", P_IFN)
hall_dot(axb, "gsea_H_TNF.csv", "b", "TNF-α (Hallmark)", P_TNF)

# panel c: TF activity heatmap
tf = pd.read_csv(os.path.join(TAB, "tf_activity.csv"))
tf = tf[tf.p_value < 0.05]
top = (tf.groupby("condition", group_keys=False)
       .apply(lambda d: d.reindex(d.score.abs().sort_values(ascending=False).index).head(8)))
piv = top.pivot_table(index="source", columns="condition", values="score")
piv = piv.reindex(piv.abs().max(axis=1).sort_values(ascending=False).index)
axc = fig.add_subplot(gs[1, 0])
lim = np.nanmax(np.abs(piv.values)) * 1.05
im = axc.imshow(piv.values, cmap="RdBu_r", norm=TwoSlopeNorm(vmin=-lim, vcenter=0, vmax=lim), aspect="auto")
axc.set_xticks([0, 1]); axc.set_xticklabels(["IFN-γ", "TNF-α"], fontsize=7.5)
axc.set_yticks(range(len(piv))); axc.set_yticklabels(piv.index, fontsize=6.8)
for i in range(piv.shape[0]):
    for j in range(piv.shape[1]):
        v = piv.values[i, j]
        if np.isfinite(v):
            axc.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=6,
                     color="white" if abs(v) > lim * 0.55 else "black")
for s in axc.spines.values():
    s.set_visible(False)
axc.set_title("Transcription factor activity (ULM score)", fontsize=8, pad=4)
axc.text(-0.55, 1.05, "c", transform=axc.transAxes, fontsize=11, fontweight="bold", va="bottom")
cb = fig.colorbar(im, ax=axc, orientation="horizontal", fraction=0.06, pad=0.22, aspect=28)
cb.ax.tick_params(labelsize=5.8); cb.outline.set_linewidth(0.4)
cb.set_label("TF activity score", fontsize=6.2)

# panel d: Reactome comparison (top terms in either)
ri = pd.read_csv(os.path.join(TAB, "gsea_RE_IFN.csv"))
rt = pd.read_csv(os.path.join(TAB, "gsea_RE_TNF.csv"))
ri = ri[ri.padj < 0.05]; rt = rt[rt.padj < 0.05]
terms = list(dict.fromkeys(list(ri.sort_values("padj").pathway.head(8)) +
                           list(rt.sort_values("padj").pathway.head(8))))
d = pd.DataFrame({"term": terms,
                  "IFN": [ri.set_index("pathway").NES.get(t, np.nan) for t in terms],
                  "TNF": [rt.set_index("pathway").NES.get(t, np.nan) for t in terms]})
d = d.sort_values("IFN", ascending=False).iloc[::-1]
axd = fig.add_subplot(gs[1, 1])
y = np.arange(len(d))
for yi, r in zip(y, d.itertuples()):
    xs = [r.IFN, r.TNF]
    axd.plot([np.nanmin(xs), np.nanmax(xs)], [yi, yi], color="#CCCCCC", lw=0.8, zorder=1)
axd.scatter(d.IFN, y, s=22, color=P_IFN, edgecolor="white", linewidth=0.3, label="IFN-γ", zorder=3)
axd.scatter(d.TNF, y, s=22, marker="s", color=P_TNF, edgecolor="white", linewidth=0.3, label="TNF-α", zorder=3)
axd.axvline(0, color="black", lw=0.6, ls=":")
axd.set_yticks(y)
axd.set_yticklabels([clean_name(t, "REACTOME_") for t in d.term], fontsize=6.3)
axd.set_xlabel("NES (Reactome)")
axd.legend(frameon=False, loc="lower right", fontsize=6)
axd.text(-0.55, 1.05, "d", transform=axd.transAxes, fontsize=11, fontweight="bold", va="bottom")
axd.set_title("Top Reactome pathways", fontsize=8, pad=4)

save(fig, "Fig7_gsea_tf")
plt.close(fig)
print("done")
