import os, json, re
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
OUT = os.path.join(ROOT, "03_results", "figures", "paper_v6")
os.makedirs(OUT, exist_ok=True)
MAP = os.path.join(ROOT, "maps", "illumina_v4_map.csv")

mpl.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
    "font.size": 8, "axes.labelsize": 8.5, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "legend.fontsize": 6.5, "axes.linewidth": 0.6, "xtick.major.width": 0.6,
    "ytick.major.width": 0.6, "xtick.major.size": 3, "ytick.major.size": 3,
    "lines.linewidth": 1.2, "axes.spines.top": False, "axes.spines.right": False,
    "savefig.dpi": 600, "pdf.fonttype": 42, "ps.fonttype": 42,
})
P_IFN, P_TNF = "#C0392B", "#E08214"
C1, C2 = "#4E79A7", "#59A14F"

def robust_sig(file, n=50, bmin=1):
    m = pd.read_csv(os.path.join(TAB, file))
    m = m[(m.padj < 0.05) & m.sign_agree & (m.b > bmin)]
    return m.sort_values("b", ascending=False).gene.head(n).tolist()

def score(mat, genes):
    g = [x for x in genes if x in mat.index]
    sub = mat.loc[g]
    sd = sub.std(axis=1)
    g = list(sd[sd > 0].index)
    z = sub.loc[g].sub(sub.loc[g].mean(axis=1), axis=0).div(sd[g], axis=0)
    return z.mean(axis=0)

sig_ifn = robust_sig("meta_IFN.csv")
sig_tnf = robust_sig("meta_TNF.csv")

# ---- cohort 1: GSE165811 ----
d = pd.read_csv(os.path.join(RAW, "GSE165811_counts.csv.gz"), index_col=0)
d = d[~d.index.str.startswith("__")]
cb = ["X13", "X14", "X15", "X31", "X32", "X33", "X49", "X50", "X51"]
cp = ["X19", "X20", "X21", "X37", "X38", "X39", "X55", "X56", "X57"]
cnt = d[cb + cp].apply(pd.to_numeric, errors="coerce").fillna(0)
l1 = np.log2(cnt.div(cnt.sum(axis=0), axis=1) * 1e6 + 1)

# ---- cohort 2: GSE131499 ----
m2 = pd.read_csv(os.path.join(RAW, "GSE131499_series_matrix.txt.gz"), sep="\t",
                 comment="!", index_col=0).apply(pd.to_numeric, errors="coerce")
mp = pd.read_csv(MAP).dropna(subset=["SYMBOL"]).drop_duplicates("PROBEID").set_index("PROBEID")["SYMBOL"]
m2["symbol"] = m2.index.map(mp)
m2 = m2.dropna(subset=["symbol"]).groupby("symbol").mean()
import gzip
with gzip.open(os.path.join(RAW, "GSE131499_series_matrix.txt.gz"), "rt", errors="replace") as f:
    for line in f:
        if line.startswith("!Sample_title"):
            titles = [x.strip().strip('"') for x in line.rstrip("\n").split("\t")[1:]]
        elif line.startswith("!Sample_characteristics_ch1") and "treatment:" in line:
            treat = [x.strip().strip('"').split(":", 1)[1].strip() for x in line.rstrip("\n").split("\t")[1:]]
info = pd.DataFrame({"gsm": m2.columns, "title": titles, "treatment": treat})
info["prefix"] = [t.split(" (")[0] for t in titles]
info["rep"] = [re.search(r"(\d)\)$", t).group(1) for t in titles]
info["key"] = info.prefix + "_" + info.rep
ctrl = info[info.treatment.str.contains("control")].set_index("key")
trt = info[info.treatment.str.contains("IFNG")].set_index("key")
keys = [k for k in trt.index if k in ctrl.index]

s1i, s1t = score(l1, sig_ifn), score(l1, sig_tnf)
s2i, s2t = score(m2, sig_ifn), score(m2, sig_tnf)
summ1 = json.load(open(os.path.join(TAB, "GSE165811_validation_summary.json"), encoding="utf-8"))
summ2 = json.load(open(os.path.join(TAB, "GSE131499_validation_summary.json"), encoding="utf-8"))

fig = plt.figure(figsize=(6.85, 4.9))
gs = gridspec.GridSpec(2, 3, hspace=0.62, wspace=0.55, figure=fig)

def paired(ax, s, group_a, group_b, r, letter, label, color):
    a = np.array([s[x] for x in group_a]); b = np.array([s[x] for x in group_b])
    for i in range(len(a)):
        ax.plot([0, 1], [a[i], b[i]], color="#C8C8C8", lw=0.6, zorder=1)
    ax.scatter(np.zeros(len(a)), a, s=11, color="white", edgecolor=color, lw=0.8, zorder=3)
    ax.scatter(np.ones(len(b)), b, s=11, color=color, edgecolor="white", lw=0.3, zorder=3)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["Ctrl", "Stim"])
    ax.set_xlim(-0.4, 1.4)
    ax.set_ylabel("signature score (z)")
    ax.text(0.5, 1.05, label, transform=ax.transAxes, ha="center", fontsize=8)
    ax.text(-0.38, 1.05, letter, transform=ax.transAxes, fontsize=10.5, fontweight="bold", va="bottom")
    ax.text(0.03, 0.97, f"Δ={r['delta']:.2f}\nP={r['paired_p']:.1e}\nAUC={r['auc']:.2f}",
            transform=ax.transAxes, fontsize=5.8, va="top")

paired(fig.add_subplot(gs[0, 0]), s1i, cb, cp, summ1["IFN"], "a", "IFN-γ\ncohort 1", P_IFN)
paired(fig.add_subplot(gs[0, 1]), s2i,
       [ctrl.loc[k, "gsm"] for k in keys], [trt.loc[k, "gsm"] for k in keys],
       summ2["IFN"], "b", "IFN-γ\ncohort 2", P_IFN)
paired(fig.add_subplot(gs[1, 0]), s1t, cb, cp, summ1["TNF"], "d", "TNF-α\ncohort 1", P_TNF)
paired(fig.add_subplot(gs[1, 1]), s2t,
       [ctrl.loc[k, "gsm"] for k in keys], [trt.loc[k, "gsm"] for k in keys],
       summ2["TNF"], "e", "TNF-α\ncohort 2", P_TNF)

# c: AUC bars grouped by signature
axc = fig.add_subplot(gs[0, 2])
groups = {"IFN-γ": (summ1["IFN"]["auc"], summ2["IFN"]["auc"]),
          "TNF-α": (summ1["TNF"]["auc"], summ2["TNF"]["auc"])}
xs = [0, 1.6]
for gi, (name, vals) in enumerate(groups.items()):
    axc.bar([xs[gi], xs[gi] + 0.55], vals, width=0.5,
            color=[C1, C2], edgecolor="white", lw=0.5)
    for xx, v in zip([xs[gi], xs[gi] + 0.55], vals):
        axc.text(xx, v + 0.015, f"{v:.2f}", ha="center", fontsize=5.8)
axc.axhline(0.815, color="black", lw=0.6, ls="--")
axc.text(2.95, 0.83, "null 95%", ha="right", fontsize=5.5)
axc.set_xticks([0.275, 1.875])
axc.set_xticklabels(["IFN-γ", "TNF-α"])
axc.set_ylim(0, 1.08)
axc.set_ylabel("AUC")
axc.legend([plt.Rectangle((0, 0), 1, 1, color=C1), plt.Rectangle((0, 0), 1, 1, color=C2)],
           ["Cohort 1", "Cohort 2"], frameon=False, fontsize=5.5, loc="lower right",
           handlelength=0.9)
axc.text(-0.40, 1.05, "c", transform=axc.transAxes, fontsize=10.5, fontweight="bold", va="bottom")

# f: concordance
axf = fig.add_subplot(gs[1, 2])
dh = pd.read_csv(os.path.join(TAB, "de_GSE165811_cytokine_vs_blank.csv")).set_index("gene")
mi = pd.read_csv(os.path.join(TAB, "meta_IFN.csv")).set_index("gene")
mt = pd.read_csv(os.path.join(TAB, "meta_TNF.csv")).set_index("gene")
for genes, mm, color, lab in [(sig_ifn, mi, P_IFN, "IFN genes"), (sig_tnf, mt, P_TNF, "TNF genes")]:
    g = [x for x in genes if x in dh.index and x in mm.index]
    axf.scatter(mm.loc[g, "b"], dh.loc[g, "logFC"], s=9, color=color, alpha=0.75,
                edgecolor="white", linewidth=0.25, label=lab)
axf.plot([0, 10], [0, 10], color="black", lw=0.6, ls="--")
axf.set_xlim(0, 10); axf.set_ylim(0, 10)
axf.set_xlabel("discovery meta log2FC", fontsize=7)
axf.set_ylabel("cohort 1 log2FC", fontsize=7)
axf.legend(frameon=False, loc="lower right", fontsize=5.5)
axf.text(0.04, 0.96, "same direction\n100% / 98%", transform=axf.transAxes, va="top", fontsize=5.8)
axf.text(-0.42, 1.05, "f", transform=axf.transAxes, fontsize=10.5, fontweight="bold", va="bottom")

for ext in ("pdf", "tiff", "png"):
    kw = dict(dpi=600, bbox_inches="tight", facecolor="white")
    if ext == "tiff":
        kw["pil_kwargs"] = {"compression": "lzw"}
    fig.savefig(os.path.join(OUT, f"Fig8_validation.{ext}"), **kw)
print("[saved] Fig8_validation v2")
