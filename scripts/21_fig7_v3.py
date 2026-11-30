import os
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.colors import TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.cm import ScalarMappable

ROOT = os.environ.get("MSC_PROJECT_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TAB = os.path.join(ROOT, "03_results", "tables")
OUT = os.path.join(ROOT, "03_results", "figures", "paper_v9")
os.makedirs(OUT, exist_ok=True)

mpl.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
    "font.size": 7.5, "axes.labelsize": 8.5, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "legend.fontsize": 5.4, "axes.linewidth": 0.6, "xtick.major.width": 0.6,
    "ytick.major.width": 0.6, "xtick.major.size": 3, "ytick.major.size": 3,
    "axes.spines.top": False, "axes.spines.right": False,
    "savefig.dpi": 600, "pdf.fonttype": 42, "ps.fonttype": 42,
})
P_IFN, P_TNF = "#C0392B", "#E08214"

def clean(s, p):
    return s.replace(p, "").replace("_", " ").title()

def save(fig, name):
    for ext in ("pdf", "tiff", "png"):
        kw = dict(dpi=600, bbox_inches="tight", facecolor="white")
        if ext == "tiff":
            kw["pil_kwargs"] = {"compression": "lzw"}
        fig.savefig(os.path.join(OUT, f"{name}.{ext}"), **kw)
    print("[saved]", name)

fig = plt.figure(figsize=(6.85, 6.0))
gs = gridspec.GridSpec(2, 2, height_ratios=[1.30, 1.05], hspace=0.55, wspace=1.55,
                       figure=fig, left=0.30, right=0.97, top=0.94, bottom=0.08)
norm = TwoSlopeNorm(vmin=-3, vcenter=0, vmax=3)
cmap = plt.get_cmap("RdBu_r")

def hall_dot(ax, f, letter, label):
    d = pd.read_csv(os.path.join(TAB, f))
    d = d[d.padj < 0.05].copy()
    d["nlp"] = -np.log10(d.padj)
    d = d.sort_values("padj").head(10).iloc[::-1]
    y = np.arange(len(d))
    ax.scatter(d.NES, y, s=10 + 26 * d.nlp / d.nlp.max(), c=d.NES, cmap=cmap, norm=norm,
               edgecolor="#333333", linewidth=0.3, zorder=3)
    ax.axvline(0, color="#444444", lw=0.6, ls=":")
    ax.set_yticks(y)
    ax.set_yticklabels([clean(x, "HALLMARK_")[:42] for x in d.pathway], fontsize=6.4)
    ax.set_xlabel("NES")
    ax.set_xlim(-3, 3)
    ax.text(0.5, 1.04, label, transform=ax.transAxes, ha="center", fontsize=8.5)
    ax.text(-0.62, 1.04, letter, transform=ax.transAxes, fontsize=10.5, fontweight="bold", va="bottom")
    # compact inset colorbar + size note inside the panel (upper-left empty area)
    cax = ax.inset_axes([0.035, 0.80, 0.30, 0.045])
    sm = ScalarMappable(norm=norm, cmap=cmap); sm.set_array([])
    cbi = fig.colorbar(sm, cax=cax, orientation="horizontal")
    cbi.set_ticks([-2, 0, 2]); cbi.ax.tick_params(labelsize=4.5, length=1.5, pad=1)
    cbi.outline.set_linewidth(0.3)
    cax.set_title("NES", fontsize=5.2, pad=1)
    ax.text(0.035, 0.72, "dot size: −log10 P", transform=ax.transAxes, fontsize=4.8)

axa = fig.add_subplot(gs[0, 0]); axb = fig.add_subplot(gs[0, 1])
hall_dot(axa, "gsea_H_IFN.csv", "a", "IFN-γ (Hallmark)")
hall_dot(axb, "gsea_H_TNF.csv", "b", "TNF-α (Hallmark)")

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
cb = fig.colorbar(im, ax=axc, fraction=0.045, pad=0.02)
cb.ax.tick_params(labelsize=5.6); cb.outline.set_linewidth(0.4)
cb.set_label("activity", fontsize=5.8)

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
axd.set_yticklabels([clean(t, "REACTOME_")[:46] for t in d.term], fontsize=5.8)
axd.set_xlabel("NES")
axd.set_title("Top Reactome pathways", fontsize=8, pad=3)
axd.text(-0.72, 1.05, "d", transform=axd.transAxes, fontsize=10.5, fontweight="bold", va="bottom")
hs = [Line2D([0], [0], marker="o", ls="", mfc=P_IFN, mec="white", ms=5, label="IFN-γ"),
      Line2D([0], [0], marker="s", ls="", mfc=P_TNF, mec="white", ms=5, label="TNF-α")]
axd.legend(handles=hs, loc="upper left", frameon=True, framealpha=0.92, edgecolor="none",
           fontsize=5.4, handletextpad=0.3, borderpad=0.3)

save(fig, "Fig7_gsea_tf_v3")
print("done")
