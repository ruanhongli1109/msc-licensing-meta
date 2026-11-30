import os, json, re, gzip
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.lines import Line2D

ROOT = os.environ.get("MSC_PROJECT_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RAW = os.path.join(ROOT, "00_raw")
TAB = os.path.join(ROOT, "03_results", "tables")
OUT = os.path.join(ROOT, "03_results", "figures", "paper_v9")
os.makedirs(OUT, exist_ok=True)
MAP = os.path.join(ROOT, "maps", "illumina_v4_map.csv")

mpl.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
    "font.size": 7.5, "axes.labelsize": 8.2, "xtick.labelsize": 6.8, "ytick.labelsize": 6.8,
    "legend.fontsize": 5.6, "axes.linewidth": 0.6, "xtick.major.width": 0.6,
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

def boot_paired_auc(a, b, nboot=1000, seed=1):
    rng = np.random.default_rng(seed)
    n = len(a)
    vals = []
    labels = np.r_[np.zeros(n), np.ones(n)]
    for _ in range(nboot):
        idx = rng.integers(0, n, n)
        v = np.r_[a[idx], b[idx]]
        # AUC simplified by rank
        order = np.argsort(v)
        ranks = np.empty_like(order, dtype=float)
        ranks[order] = np.arange(1, len(v) + 1)
        auc = (ranks[labels == 1].sum() - n * (n + 1) / 2) / (n * n)
        vals.append(auc)
    return np.percentile(vals, [2.5, 97.5]), np.array(vals)

def paired_panel(ax, s, ga, gb, r, letter, label, color):
    a = np.array([s[x] for x in ga]); b = np.array([s[x] for x in gb])
    pos = [0, 1]
    vp = ax.violinplot([a, b], positions=pos, widths=0.72, showextrema=False, showmedians=False)
    for body in vp["bodies"]:
        body.set_facecolor(color); body.set_edgecolor(color); body.set_alpha(0.16); body.set_linewidth(0.6)
    ax.boxplot([a, b], positions=pos, widths=0.14, patch_artist=True, showfliers=False,
               boxprops=dict(facecolor="white", edgecolor=color, lw=0.8),
               medianprops=dict(color=color, lw=1.0),
               whiskerprops=dict(color=color, lw=0.7),
               capprops=dict(color=color, lw=0.7))
    for i in range(len(a)):
        ax.plot([0, 1], [a[i], b[i]], color="#BDBDBD", lw=0.55, zorder=1)
    rng = np.random.default_rng(2)
    ax.scatter(np.zeros(len(a)) + rng.uniform(-0.07, 0.07, len(a)), a, s=9, color="white",
               edgecolor=color, lw=0.7, zorder=4)
    ax.scatter(np.ones(len(b)) + rng.uniform(-0.07, 0.07, len(b)), b, s=9, color=color,
               edgecolor="white", lw=0.3, zorder=4)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["Ctrl", "Stim"])
    ax.set_xlim(-0.55, 1.55)
    ax.set_ylabel("signature score (z)", fontsize=7.5)
    span = max(a.max(), b.max()) - min(a.min(), b.min())
    ytop = max(a.max(), b.max()) + 0.10 * span
    ax.plot([0, 0, 1, 1], [ytop, ytop + 0.03 * span, ytop + 0.03 * span, ytop], color="black", lw=0.7)
    ax.text(0.5, ytop + 0.05 * span, f"P = {r['paired_p']:.1e}", ha="center", fontsize=5.8)
    ax.set_ylim(min(a.min(), b.min()) - 0.06 * span, ytop + 0.20 * span)
    ax.set_title(f"{label}\nΔ={r['delta']:.2f}   AUC={r['auc']:.2f}", fontsize=6.9, pad=4)
    ax.text(-0.48, 1.10, letter, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom")

fig = plt.figure(figsize=(6.85, 5.3))
gs = gridspec.GridSpec(2, 3, hspace=0.72, wspace=0.55, figure=fig,
                       left=0.09, right=0.97, top=0.91, bottom=0.10)

paired_panel(fig.add_subplot(gs[0, 0]), s1i, cb, cp, summ1["IFN"], "a", "IFN-γ · cohort 1", P_IFN)
paired_panel(fig.add_subplot(gs[0, 1]), s2i, gsm_ctrl, gsm_trt, summ2["IFN"], "b", "IFN-γ · cohort 2", P_IFN)
paired_panel(fig.add_subplot(gs[1, 0]), s1t, cb, cp, summ1["TNF"], "d", "TNF-α · cohort 1", P_TNF)
paired_panel(fig.add_subplot(gs[1, 1]), s2t, gsm_ctrl, gsm_trt, summ2["TNF"], "e", "TNF-α · cohort 2", P_TNF)

# c: AUC with bootstrap CI
axc = fig.add_subplot(gs[0, 2])
sets = [("IFN-γ C1", s1i, cb, cp, P_IFN, C1), ("IFN-γ C2", s2i, gsm_ctrl, gsm_trt, P_IFN, C2),
        ("TNF-α C1", s1t, cb, cp, P_TNF, C1), ("TNF-α C2", s2t, gsm_ctrl, gsm_trt, P_TNF, C2)]
xs = np.arange(len(sets)) * 0.9
for xi, (lab, s, ga, gb, col, ccol) in zip(xs, sets):
    a = np.array([s[x] for x in ga]); b = np.array([s[x] for x in gb])
    auc = 0.5 + 0.5 * np.mean(np.sign(b[:, None] - a[None, :]))
    ci, vals = boot_paired_auc(a, b, seed=int(xi * 10) + 1)
    axc.scatter(np.full(len(vals), xi) + np.random.default_rng(3).uniform(-0.11, 0.11, len(vals)),
                vals, s=2.5, color=ccol, alpha=0.18, lw=0)
    axc.bar(xi, auc, width=0.55, color=ccol, alpha=0.85, edgecolor="white", lw=0.4)
    axc.errorbar(xi, auc, yerr=[[auc - ci[0]], [ci[1] - auc]], fmt="none", ecolor="black",
                 elinewidth=0.9, capsize=2.5)
    axc.text(xi, ci[1] + 0.015, f"{auc:.2f}", ha="center", fontsize=5.6)
axc.axhline(0.815, color="black", lw=0.6, ls="--")
axc.axhline(0.5, color="#777777", lw=0.5, ls=":")
axc.set_xticks(xs)
axc.set_xticklabels(["IFN-γ\nC1", "IFN-γ\nC2", "TNF-α\nC1", "TNF-α\nC2"], fontsize=5.6)
axc.set_ylim(0, 1.12); axc.set_ylabel("AUC (bootstrap 95% CI)")
axc.set_title("cross-cohort performance", fontsize=7.2, pad=4)
axc.text(-0.50, 1.10, "c", transform=axc.transAxes, fontsize=10, fontweight="bold", va="bottom")

# f: concordance with regression band
axf = fig.add_subplot(gs[1, 2])
dh = pd.read_csv(os.path.join(TAB, "de_GSE165811_cytokine_vs_blank.csv")).set_index("gene")
mi = pd.read_csv(os.path.join(TAB, "meta_IFN.csv")).set_index("gene")
mt = pd.read_csv(os.path.join(TAB, "meta_TNF.csv")).set_index("gene")
allx, ally, cols = [], [], []
for genes, mm, color in [(sig_ifn, mi, P_IFN), (sig_tnf, mt, P_TNF)]:
    g = [x for x in genes if x in dh.index and x in mm.index]
    axf.scatter(mm.loc[g, "b"], dh.loc[g, "logFC"], s=8, color=color, alpha=0.75,
                edgecolor="white", linewidth=0.25)
    allx.extend(mm.loc[g, "b"]); ally.extend(dh.loc[g, "logFC"]); cols.extend([color] * len(g))
x = np.array(allx); y = np.array(ally)
coef = np.polyfit(x, y, 1)
grid = np.linspace(0, 10, 100)
axf.plot(grid, np.polyval(coef, grid), color="black", lw=0.8)
rng = np.random.default_rng(5)
boots = []
for _ in range(500):
    idx = rng.integers(0, len(x), len(x))
    cf = np.polyfit(x[idx], y[idx], 1)
    boots.append(np.polyval(cf, grid))
band = np.percentile(np.array(boots), [2.5, 97.5], axis=0)
axf.fill_between(grid, band[0], band[1], color="black", alpha=0.10, lw=0)
axf.plot([0, 10], [0, 10], color="#777777", lw=0.6, ls="--")
axf.set_xlim(0, 10); axf.set_ylim(0, 10)
axf.set_xlabel("discovery meta log2FC", fontsize=7)
axf.set_ylabel("cohort 1 log2FC", fontsize=7)
axf.text(0.03, 0.96, "same direction 100% / 98%", transform=axf.transAxes, va="top", fontsize=5.8)
axf.text(0.03, 0.87, "IFN genes", color=P_IFN, transform=axf.transAxes, va="top", fontsize=5.6)
axf.text(0.38, 0.87, "|", color="black", transform=axf.transAxes, va="top", fontsize=5.6)
axf.text(0.45, 0.87, "TNF genes", color=P_TNF, transform=axf.transAxes, va="top", fontsize=5.6)
axf.set_title("signature concordance", fontsize=7.2, pad=4)
axf.text(-0.50, 1.10, "f", transform=axf.transAxes, fontsize=10, fontweight="bold", va="bottom")

for ext in ("pdf", "tiff", "png"):
    kw = dict(dpi=600, bbox_inches="tight", facecolor="white")
    if ext == "tiff":
        kw["pil_kwargs"] = {"compression": "lzw"}
    fig.savefig(os.path.join(OUT, f"Fig8_validation_v4.{ext}"), **kw)
print("[saved] Fig8_validation_v4")
