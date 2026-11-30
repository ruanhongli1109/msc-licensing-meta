import os
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.colors import TwoSlopeNorm, Normalize
from matplotlib.lines import Line2D
from matplotlib.cm import ScalarMappable

ROOT = os.environ.get("MSC_PROJECT_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TAB = os.path.join(ROOT, "03_results", "tables")
OUT = os.path.join(ROOT, "03_results", "figures", "paper_v7")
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

def clean_name(s, prefix):
    return s.replace(prefix, "").replace("_", " ").title()

def save(fig, name):
    for ext in ("pdf", "tiff", "png"):
        kw = dict(dpi=600, bbox_inches="tight", facecolor="white")
        if ext == "tiff":
            kw["pil_kwargs"] = {"compression": "lzw"}
        fig.savefig(os.path.join(OUT, f"{name}.{ext}"), **kw)
    print("[saved]", name)

fig = plt.figure(figsize=(6.85, 6.5))
gs = gridspec.GridSpec(3, 2, height_ratios=[1.35, 1.05, 0.16],
                       hspace=0.62, wspace=0.95, figure=fig,
                       left=0.26, right=0.97, top=0.95, bottom=0.03)
norm = TwoSlopeNorm(vmin=-3, vcenter=0, vmax=3)
cmap = plt.get_cmap("RdBu_r")

def hall_dot(ax, f, letter, label):
    d = pd.read_csv(os.path.join(TAB, f))
    d = d[d.padj < 0.05].copy()
    d["nlp"] = -np.log10(d.padj)
    d = d.sort_values("padj").head(10).iloc[::-1]
    y = np.arange(len(d))
    sizes = 10 + 26 * (d.nlp / d.nlp.max())
    ax.scatter(d.NES, y, s=sizes, c=d.NES, cmap=cmap, norm=norm,
               edgecolor="#333333", linewidth=0.3, zorder=3)
    ax.axvline(0, color="#444444", lw=0.6, ls=":")
    ax.set_yticks(y)
    ax.set_yticklabels([clean_name(x, "HALLMARK_")[:44] for x in d.pathway], fontsize=6.6)
    ax.set_xlabel("NES")
    ax.set_xlim(-3, 3)
    ax.text(0.5, 1.05, label, transform=ax.transAxes, ha="center", fontsize=8.5)
    ax.text(-0.62, 1.05, letter, transform=ax.transAxes, fontsize=10.5, fontweight="bold", va="bottom")

axa = fig.add_subplot(gs[0, 0]); axb = fig.add_subplot(gs[0, 1])
hall_dot(axa, "gsea_H_IFN.csv", "a", "IFN-γ (Hallmark)")
hall_dot(axb, "gsea_H_TNF.csv", "b", "TNF-α (Hallmark)")

# TF heatmap
tf = pd.read_csv(os.path.join(TAB, "tf_activity.csv"))
tf = tf[tf.p_value < 0.05]
top = (tf.groupby("condition", group_keys=False)
       .apply(lambda d: d.reindex(d.score.abs().sort_values(ascending=False).index).head(8)))
piv = top.pivot_table(index="source", columns="condition", values="score")
piv = piv.reindex(piv.abs().max(axis=1).sort_values(ascending=False).index)
axc = fig.add_subplot(gs[1, 0])
lim = np.nanmax(np.abs(piv.values)) * 1.05
im = axc.imshow(piv.values, cmap="RdBu_r", norm=TwoSlopeNorm(vmin=-lim, vcenter=0, vmax=lim), aspect="auto")
axc.set_xticks([0, 1]); axc.set_xticklabels(["IFN-γ", "TNF-α"], fontsize=7)
axc.set_yticks(range(len(piv))); axc.set_yticklabels(piv.index, fontsize=6.6)
for i in range(piv.shape[0]):
    for j in range(piv.shape[1]):
        v = piv.values[i, j]
        if np.isfinite(v):
            axc.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=5.8,
                     color="white" if abs(v) > lim * 0.55 else "black")
axc.tick_params(length=0)
for s in axc.spines.values():
    s.set_visible(False)
axc.set_title("TF activity (ULM)", fontsize=8, pad=3)
axc.text(-0.62, 1.05, "c", transform=axc.transAxes, fontsize=10.5, fontweight="bold", va="bottom")
cb = fig.colorbar(im, ax=axc, fraction=0.05, pad=0.03)
cb.ax.tick_params(labelsize=5.8); cb.outline.set_linewidth(0.4)
cb.set_label("activity", fontsize=6)

# Reactome lollipop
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
    axd.plot([np.nanmin(xs), np.nanmax(xs)], [yi, yi], color="#D0D0D0", lw=0.8, zorder=1)
axd.scatter(d.IFN, y, s=20, color=P_IFN, edgecolor="white", linewidth=0.3, zorder=3)
axd.scatter(d.TNF, y, s=20, marker="s", color=P_TNF, edgecolor="white", linewidth=0.3, zorder=3)
axd.axvline(0, color="#444444", lw=0.6, ls=":")
axd.set_yticks(y)
axd.set_yticklabels([clean_name(t, "REACTOME_")[:50] for t in d.term], fontsize=5.9)
axd.set_xlabel("NES")
axd.set_title("Top Reactome pathways", fontsize=8, pad=3)
axd.text(-0.78, 1.05, "d", transform=axd.transAxes, fontsize=10.5, fontweight="bold", va="bottom")

# bottom legend band
axl = fig.add_subplot(gs[2, :]); axl.axis("off"); axl.set_xlim(0, 1); axl.set_ylim(0, 1)
sm = ScalarMappable(norm=norm, cmap=cmap); sm.set_array([])
cax = axl.inset_axes([0.02, 0.30, 0.24, 0.42])
cbar = fig.colorbar(sm, cax=cax, orientation="horizontal")
cbar.set_label("NES", fontsize=6); cbar.ax.tick_params(labelsize=5.5); cbar.outline.set_linewidth(0.4)
# size legend
sizes_ref = [10, 20, 30]
for i, nl in enumerate(sizes_ref):
    axl.scatter(0.36 + i * 0.055, 0.52, s=10 + 26 * nl / 60, color="#888888",
                edgecolor="#333333", linewidth=0.3)
axl.text(0.36, 0.90, "−log10 P", fontsize=5.8, ha="left")
axl.text(0.535, 0.52, "10 / 20 / 30", fontsize=5.6, va="center")
# group legend
axl.scatter(0.72, 0.52, s=22, color=P_IFN, edgecolor="white", linewidth=0.3)
axl.text(0.745, 0.52, "IFN-γ", fontsize=6.2, va="center")
axl.scatter(0.86, 0.52, s=22, marker="s", color=P_TNF, edgecolor="white", linewidth=0.3)
axl.text(0.885, 0.52, "TNF-α", fontsize=6.2, va="center")

save(fig, "Fig7_gsea_tf_v2")
plt.close(fig)
print("done")
