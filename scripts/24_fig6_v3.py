import os, re
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.colors import TwoSlopeNorm
from scipy.cluster.hierarchy import linkage, leaves_list
from scipy.spatial.distance import pdist
import statsmodels.formula.api as smf

ROOT = os.environ.get("MSC_PROJECT_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TAB = os.path.join(ROOT, "03_results", "tables")
RAW = os.path.join(ROOT, "00_raw")
OUT = os.path.join(ROOT, "03_results", "figures", "paper_v10")
os.makedirs(OUT, exist_ok=True)

mpl.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
    "font.size": 8, "axes.labelsize": 9, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 3, "ytick.major.size": 3,
    "axes.spines.top": False, "axes.spines.right": False,
    "savefig.dpi": 600, "pdf.fonttype": 42, "ps.fonttype": 42,
})
C_DMEM, C_24H, C_C = "#9E9E9E", "#C0392B", "#E08214"

def pstr(p):
    if p < 1e-3:
        return "$p$ < 0.001"
    if p < 1e-2:
        return "$p$ < 0.01"
    return f"$p$ = {p:.2f}"

score = pd.read_csv(os.path.join(TAB, "GSE291956_priming_score.csv"), encoding="utf-8-sig")
score["passage"] = score["passage"].astype(int)

fig = plt.figure(figsize=(6.85, 3.0))
gs = gridspec.GridSpec(1, 3, width_ratios=[1.35, 1.0, 1.35], wspace=0.55,
                       left=0.08, right=0.97, top=0.86, bottom=0.14)

# ---- a: line plot with direct end labels ----
ax = fig.add_subplot(gs[0])
ends = []
for cond, col, lab in [("DMEM", C_DMEM, "Unprimed"), ("INFy_24h", C_24H, "IFN-γ 24 h"),
                       ("INFy_C", C_C, "IFN-γ continuous")]:
    d = score[score.cond == cond]
    for donor, dd in d.groupby("donor"):
        ax.plot(dd.passage, dd.score, color=col, lw=0.45, alpha=0.30, zorder=1)
    g = d.groupby("passage")["score"].agg(["mean", "sem"])
    ax.errorbar(g.index, g["mean"], yerr=g["sem"], color=col, marker="o", ms=3,
                lw=1.4, capsize=0, zorder=3)
    m = smf.mixedlm("score ~ passage", d, groups=d["donor"]).fit()
    ends.append([g["mean"].iloc[-1], col, f"{lab}\n{m.params['passage']:+.02f}, {pstr(m.pvalues['passage'])}"])

ends.sort(key=lambda x: x[0])
for i in range(1, len(ends)):
    if ends[i][0] - ends[i - 1][0] < 0.30:
        ends[i][0] = ends[i - 1][0] + 0.30
for y, col, txt in ends:
    ax.text(7.18, y, txt, color=col, fontsize=5.6, va="center", ha="left")
ax.set_xlim(-0.2, 11.4)
ax.set_ylim(-2.0, 1.35)
ax.set_xlabel("Passage")
ax.set_ylabel("IFN-γ signature score (z)")
ax.set_xticks(range(8))
ax.text(-0.28, 1.03, "a", transform=ax.transAxes, fontsize=10.5, fontweight="bold", va="bottom")

# ---- b: delta ----
axb = fig.add_subplot(gs[1])
wide = score.pivot_table(index=["donor", "passage"], columns="cond", values="score").reset_index()
wide["delta"] = wide["INFy_24h"] - wide["DMEM"]
for donor, dd in wide.groupby("donor"):
    axb.plot(dd.passage, dd.delta, color="#BDBDBD", lw=0.45, alpha=0.6, zorder=1)
g = wide.groupby("passage")["delta"].agg(["mean", "sem"])
axb.errorbar(g.index, g["mean"], yerr=g["sem"], color=C_24H, marker="o",
             ms=3, lw=1.4, capsize=0, zorder=3)
m = smf.mixedlm("delta ~ passage", wide, groups=wide["donor"]).fit()
sl, p = m.params["passage"], m.pvalues["passage"]
x = np.arange(8)
axb.plot(x, m.params["Intercept"] + sl * x, color="black", lw=0.8, ls="--", zorder=2)
axb.text(0.03, 0.96, f"slope {sl:+.02f}\n{pstr(p)}", transform=axb.transAxes, va="top", fontsize=6)
axb.set_xlabel("Passage")
axb.set_ylabel("Δ score (24 h − unprimed)")
axb.set_xticks(range(8))
axb.text(-0.34, 1.03, "b", transform=axb.transAxes, fontsize=10.5, fontweight="bold", va="bottom")

# ---- c: heatmap ----
cnt = pd.read_csv(os.path.join(RAW, "GSE291956_count_matrix.tsv.gz"), sep="\t").set_index("gene_name")
cnt = cnt.groupby(level=0).sum(numeric_only=True)
logcpm = np.log2(cnt.div(cnt.sum(axis=0), axis=1) * 1e6 + 1)
meta = pd.DataFrame([{"col": c, "donor": re.search(r"Donor (\d+)", c).group(1),
                      "cond": re.search(r"Donor \d+, (\w+),", c).group(1),
                      "passage": int(re.search(r"Passage (\d+)", c).group(1))} for c in logcpm.columns])
d24 = meta[meta.cond == "INFy_24h"]
sig = pd.read_csv(os.path.join(TAB, "meta_IFN.csv"))
sig = sig[(sig.padj < 0.05) & sig.sign_agree & (sig.b > 1)]
genes = [g for g in sig.sort_values("b", ascending=False).gene if g in logcpm.index][:60]
sub = logcpm.loc[genes, d24.col]
z = sub.sub(sub.mean(axis=1), axis=0).div(sub.std(axis=1).replace(0, np.nan), axis=0)
zmat = pd.DataFrame({p: z.loc[:, d24[d24.passage == p].col].mean(axis=1) for p in range(8)}).dropna()
v = zmat.var(axis=1).sort_values(ascending=False).head(25).index
zmat = zmat.loc[v]
if len(zmat) > 3:
    zmat = zmat.iloc[leaves_list(linkage(pdist(zmat.values, metric="correlation"), method="average"))]
axc = fig.add_subplot(gs[2])
norm = TwoSlopeNorm(vmin=-1.5, vcenter=0, vmax=1.5)
im = axc.imshow(zmat.values, cmap="RdBu_r", norm=norm, aspect="auto")
axc.set_xticks(range(8)); axc.set_xticklabels([f"P{p}" for p in range(8)], fontsize=6)
axc.set_yticks(range(len(zmat))); axc.set_yticklabels(zmat.index, fontsize=5.4)
axc.tick_params(axis="y", length=0, pad=1)
for s in axc.spines.values():
    s.set_visible(False)
axc.text(-0.42, 1.03, "c", transform=axc.transAxes, fontsize=10.5, fontweight="bold", va="bottom")
axc.set_xlabel("Passage (IFN-γ 24 h)")
cb = fig.colorbar(im, ax=axc, fraction=0.045, pad=0.02)
cb.set_label("mean z-score", fontsize=6.5)
cb.ax.tick_params(labelsize=5.5)
cb.outline.set_linewidth(0.4)

for ext in ("pdf", "tiff", "png"):
    kw = dict(dpi=600, bbox_inches="tight", facecolor="white")
    if ext == "tiff":
        kw["pil_kwargs"] = {"compression": "lzw"}
    fig.savefig(os.path.join(OUT, f"Fig6_priming_score_v3.{ext}"), **kw)
print("[saved] Fig6_priming_score_v3")
