import os, json, re, gzip
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import Patch

ROOT = os.environ.get("MSC_PROJECT_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RAW = os.path.join(ROOT, "00_raw")
TAB = os.path.join(ROOT, "03_results", "tables")
OUT = os.path.join(ROOT, "03_results", "figures", "paper_v8")
os.makedirs(OUT, exist_ok=True)
MAP = os.path.join(ROOT, "maps", "illumina_v4_map.csv")

mpl.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
    "font.size": 7.5, "axes.labelsize": 8.2, "xtick.labelsize": 6.8, "ytick.labelsize": 6.8,
    "legend.fontsize": 6.2, "axes.linewidth": 0.6, "xtick.major.width": 0.6,
    "ytick.major.width": 0.6, "xtick.major.size": 3, "ytick.major.size": 3,
    "axes.spines.top": False, "axes.spines.right": False,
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

d = pd.read_csv(os.path.join(RAW, "GSE165811_counts.csv.gz"), index_col=0)
d = d[~d.index.str.startswith("__")]
cb = ["X13", "X14", "X15", "X31", "X32", "X33", "X49", "X50", "X51"]
cp = ["X19", "X20", "X21", "X37", "X38", "X39", "X55", "X56", "X57"]
cnt = d[cb + cp].apply(pd.to_numeric, errors="coerce").fillna(0)
l1 = np.log2(cnt.div(cnt.sum(axis=0), axis=1) * 1e6 + 1)

m2 = pd.read_csv(os.path.join(RAW, "GSE131499_series_matrix.txt.gz"), sep="\t",
                 comment="!", index_col=0).apply(pd.to_numeric, errors="coerce")
mp = pd.read_csv(MAP).dropna(subset=["SYMBOL"]).drop_duplicates("PROBEID").set_index("PROBEID")["SYMBOL"]
m2["symbol"] = m2.index.map(mp)
m2 = m2.dropna(subset=["symbol"]).groupby("symbol").mean()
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
gsm_ctrl = [ctrl.loc[k, "gsm"] for k in keys]
gsm_trt = [trt.loc[k, "gsm"] for k in keys]

s1i, s1t = score(l1, sig_ifn), score(l1, sig_tnf)
s2i, s2t = score(m2, sig_ifn), score(m2, sig_tnf)
summ1 = json.load(open(os.path.join(TAB, "GSE165811_validation_summary.json"), encoding="utf-8"))
summ2 = json.load(open(os.path.join(TAB, "GSE131499_validation_summary.json"), encoding="utf-8"))

fig = plt.figure(figsize=(6.85, 5.2))
gs = gridspec.GridSpec(3, 3, height_ratios=[1, 1, 0.13], hspace=0.75, wspace=0.55,
                       figure=fig, left=0.10, right=0.97, top=0.90, bottom=0.05)

def paired(ax, s, ga, gb, r, letter, label, color):
    a = np.array([s[x] for x in ga]); b = np.array([s[x] for x in gb])
    for i in range(len(a)):
        ax.plot([0, 1], [a[i], b[i]], color="#CFCFCF", lw=0.6, zorder=1)
    ax.scatter(np.zeros(len(a)), a, s=10, color="white", edgecolor=color, lw=0.7, zorder=3)
    ax.scatter(np.ones(len(b)), b, s=10, color=color, edgecolor="white", lw=0.3, zorder=3)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["Ctrl", "Stim"])
    ax.set_xlim(-0.45, 1.45)
    ax.set_ylabel("signature score (z)", fontsize=7.5)
    ax.set_title(f"{label}\nΔ={r['delta']:.2f}   P={r['paired_p']:.1e}   AUC={r['auc']:.2f}",
                 fontsize=7.0, pad=5)
    ax.text(-0.42, 1.10, letter, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom")

paired(fig.add_subplot(gs[0, 0]), s1i, cb, cp, summ1["IFN"], "a", "IFN-γ · cohort 1", P_IFN)
paired(fig.add_subplot(gs[0, 1]), s2i, gsm_ctrl, gsm_trt, summ2["IFN"], "b", "IFN-γ · cohort 2", P_IFN)
paired(fig.add_subplot(gs[1, 0]), s1t, cb, cp, summ1["TNF"], "d", "TNF-α · cohort 1", P_TNF)
paired(fig.add_subplot(gs[1, 1]), s2t, gsm_ctrl, gsm_trt, summ2["TNF"], "e", "TNF-α · cohort 2", P_TNF)

# c: AUC bars, directly labelled by cohort
axc = fig.add_subplot(gs[0, 2])
vals = [summ1["IFN"]["auc"], summ2["IFN"]["auc"], summ1["TNF"]["auc"], summ2["TNF"]["auc"]]
xs = [0, 0.55, 1.4, 1.95]
axc.bar(xs, vals, width=0.45, color=[C1, C2, C1, C2], edgecolor="white", lw=0.4)
for xx, v in zip(xs, vals):
    axc.text(xx, v + 0.02, f"{v:.2f}", ha="center", fontsize=5.8)
axc.axhline(0.815, color="black", lw=0.6, ls="--")
axc.set_xticks(xs)
axc.set_xticklabels(["IFN-γ\nC1", "IFN-γ\nC2", "TNF-α\nC1", "TNF-α\nC2"], fontsize=5.8)
axc.set_xlim(-0.45, 2.4)
axc.set_ylim(0, 1.12)
axc.set_ylabel("AUC")
axc.set_title("cross-cohort AUC", fontsize=7.5, pad=4)
axc.text(-0.48, 1.10, "c", transform=axc.transAxes, fontsize=10, fontweight="bold", va="bottom")

# f: concordance
axf = fig.add_subplot(gs[1, 2])
dh = pd.read_csv(os.path.join(TAB, "de_GSE165811_cytokine_vs_blank.csv")).set_index("gene")
mi = pd.read_csv(os.path.join(TAB, "meta_IFN.csv")).set_index("gene")
mt = pd.read_csv(os.path.join(TAB, "meta_TNF.csv")).set_index("gene")
for genes, mm, color, lab in [(sig_ifn, mi, P_IFN, "IFN genes"), (sig_tnf, mt, P_TNF, "TNF genes")]:
    g = [x for x in genes if x in dh.index and x in mm.index]
    axf.scatter(mm.loc[g, "b"], dh.loc[g, "logFC"], s=8, color=color, alpha=0.75,
                edgecolor="white", linewidth=0.25, label=lab)
axf.plot([0, 10], [0, 10], color="black", lw=0.6, ls="--")
axf.set_xlim(0, 10); axf.set_ylim(0, 10)
axf.set_xlabel("discovery meta log2FC", fontsize=7)
axf.set_ylabel("cohort 1 log2FC", fontsize=7)
axf.legend(frameon=False, fontsize=5.8, loc="upper center", bbox_to_anchor=(0.5, -0.28), ncol=2,
           handlelength=1.0, columnspacing=1.2)
axf.set_title("signature concordance", fontsize=7.5, pad=4)
axf.text(0.03, 0.96, "same direction 100% / 98%", transform=axf.transAxes, va="top", fontsize=5.8)
axf.text(-0.48, 1.10, "f", transform=axf.transAxes, fontsize=10, fontweight="bold", va="bottom")

for ext in ("pdf", "tiff", "png"):
    kw = dict(dpi=600, bbox_inches="tight", facecolor="white")
    if ext == "tiff":
        kw["pil_kwargs"] = {"compression": "lzw"}
    fig.savefig(os.path.join(OUT, f"Fig8_validation_v3.{ext}"), **kw)
print("[saved] Fig8_validation_v3")
