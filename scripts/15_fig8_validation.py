import os, json
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy import stats
from sklearn.metrics import roc_auc_score

ROOT = os.environ.get("MSC_PROJECT_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RAW = os.path.join(ROOT, "00_raw")
TAB = os.path.join(ROOT, "03_results", "tables")
OUT = os.path.join(ROOT, "03_results", "figures", "paper_v5")
os.makedirs(OUT, exist_ok=True)

mpl.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
    "font.size": 8, "axes.labelsize": 9, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
    "legend.fontsize": 7, "axes.linewidth": 0.6, "xtick.major.width": 0.6,
    "ytick.major.width": 0.6, "xtick.major.size": 3, "ytick.major.size": 3,
    "lines.linewidth": 1.2, "axes.spines.top": False, "axes.spines.right": False,
    "savefig.dpi": 600, "pdf.fonttype": 42, "ps.fonttype": 42,
})
P_IFN, P_TNF = "#C0392B", "#E08214"

d = pd.read_csv(os.path.join(RAW, "GSE165811_counts.csv.gz"), index_col=0)
d = d[~d.index.str.startswith("__")]
cb = ["X13", "X14", "X15", "X31", "X32", "X33", "X49", "X50", "X51"]
cp = ["X19", "X20", "X21", "X37", "X38", "X39", "X55", "X56", "X57"]
counts = d[cb + cp].apply(pd.to_numeric, errors="coerce").fillna(0)
logcpm = np.log2(counts.div(counts.sum(axis=0), axis=1) * 1e6 + 1)

def robust_sig(file, n=50, bmin=1):
    m = pd.read_csv(os.path.join(TAB, file))
    m = m[(m.padj < 0.05) & m.sign_agree & (m.b > bmin)]
    return m.sort_values("b", ascending=False).gene.head(n).tolist()

sig_ifn = robust_sig("meta_IFN.csv")
sig_tnf = robust_sig("meta_TNF.csv")

def score(mat, genes):
    g = [x for x in genes if x in mat.index]
    sub = mat.loc[g]
    sd = sub.std(axis=1)
    g = list(sd[sd > 0].index)
    z = sub.loc[g].sub(sub.loc[g].mean(axis=1), axis=0).div(sd.loc[g], axis=0)
    return z.mean(axis=0)

si = score(logcpm, sig_ifn)
st = score(logcpm, sig_tnf)
summ = json.load(open(os.path.join(TAB, "GSE165811_validation_summary.json"), encoding="utf-8"))

fig = plt.figure(figsize=(6.85, 4.6))
gs = gridspec.GridSpec(2, 2, hspace=0.55, wspace=0.45, figure=fig)

def paired_panel(ax, s, r, letter, label, color):
    a = s[cb].values; b = s[cp].values
    for i in range(len(a)):
        ax.plot([0, 1], [a[i], b[i]], color="#BDBDBD", lw=0.7, zorder=1)
    ax.scatter(np.zeros(len(a)), a, s=14, color="white", edgecolor=color, lw=0.9, zorder=3)
    ax.scatter(np.ones(len(b)), b, s=14, color=color, edgecolor="white", lw=0.4, zorder=3)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["Unprimed", "IFN-γ + TNF-α"])
    ax.set_xlim(-0.4, 1.4)
    ax.set_ylabel(f"{label} signature score (z)")
    ax.text(0.5, 1.04, label, transform=ax.transAxes, ha="center", fontsize=9)
    ax.text(-0.30, 1.04, letter, transform=ax.transAxes, fontsize=11, fontweight="bold", va="bottom")
    ax.text(0.98, 0.03, f"Δ = {r['delta']:.2f}\nP = {r['paired_p']:.1e}\nAUC = {r['auc']:.3f}",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=6.2)

paired_panel(fig.add_subplot(gs[0, 0]), si, summ["IFN"], "a", "IFN-γ", P_IFN)
paired_panel(fig.add_subplot(gs[0, 1]), st, summ["TNF"], "b", "TNF-α", P_TNF)

# panel c: concordance scatter
axc = fig.add_subplot(gs[1, 0])
dh = pd.read_csv(os.path.join(TAB, "de_GSE165811_cytokine_vs_blank.csv")).set_index("gene")
mi = pd.read_csv(os.path.join(TAB, "meta_IFN.csv")).set_index("gene")
mt = pd.read_csv(os.path.join(TAB, "meta_TNF.csv")).set_index("gene")
for genes, mm, color, label in [(sig_ifn, mi, P_IFN, "IFN genes"), (sig_tnf, mt, P_TNF, "TNF genes")]:
    g = [x for x in genes if x in dh.index and x in mm.index]
    axc.scatter(mm.loc[g, "b"], dh.loc[g, "logFC"], s=14, color=color, alpha=0.75,
                edgecolor="white", linewidth=0.3, label=label)
lim = [0, 10]
axc.plot(lim, lim, color="black", lw=0.7, ls="--")
axc.set_xlim(lim); axc.set_ylim(lim)
axc.set_xlabel("Discovery meta log2FC")
axc.set_ylabel("Holdout log2FC")
axc.legend(frameon=False, loc="lower right", fontsize=6)
axc.text(0.04, 0.96, f"same direction: {summ['IFN']['direction_concordance']*100:.0f}% / "
         f"{summ['TNF']['direction_concordance']*100:.0f}%", transform=axc.transAxes,
         va="top", fontsize=6.2)
axc.text(-0.30, 1.04, "c", transform=axc.transAxes, fontsize=11, fontweight="bold", va="bottom")

# panel d: permutation null
axd = fig.add_subplot(gs[1, 1])
null = np.loadtxt(os.path.join(TAB, "GSE165811_null_auc.txt"))
axd.hist(null, bins=40, color="#BDBDBD", edgecolor="white", lw=0.3)
axd.axvline(summ["COMBINED"]["auc"], color=P_IFN, lw=1.2, ls="--")
axd.set_xlabel("AUC of random gene sets")
axd.set_ylabel("Count")
axd.text(0.04, 0.95, f"observed AUC = {summ['COMBINED']['auc']:.2f}\n"
         f"empirical P = {summ['COMBINED']['permutation_p']:.4f}",
         transform=axd.transAxes, va="top", fontsize=6.2)
axd.text(-0.30, 1.04, "d", transform=axd.transAxes, fontsize=11, fontweight="bold", va="bottom")
axd.set_title("Random-signature null", fontsize=8, pad=3)

for ext in ("pdf", "tiff", "png"):
    kw = dict(dpi=600, bbox_inches="tight", facecolor="white")
    if ext == "tiff":
        kw["pil_kwargs"] = {"compression": "lzw"}
    fig.savefig(os.path.join(OUT, f"Fig8_validation.{ext}"), **kw)
print("[saved] Fig8_validation")
