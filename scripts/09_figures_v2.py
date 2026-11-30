import os, re
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib.colors import TwoSlopeNorm
from matplotlib.lines import Line2D
import matplotlib.gridspec as gridspec
from scipy.cluster.hierarchy import linkage, leaves_list
from scipy.spatial.distance import pdist
from adjustText import adjust_text
import statsmodels.formula.api as smf

ROOT = os.environ.get("MSC_PROJECT_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TAB = os.path.join(ROOT, "03_results", "tables")
RAW = os.path.join(ROOT, "00_raw")
OUT = os.path.join(ROOT, "03_results", "figures", "paper_v2")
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
P_DOWN = "#2166AC"
GREY = "#9E9E9E"
STUDY_MAP = {"AD_24h": "#4E79A7", "BMUC_24h": "#F28E2B", "MSC_10h": "#59A14F",
             "BMline_48h": "#B07AA1", "MSC_TNF": "#76B7B2", "UC_mix": "#EDC948",
             "Gingiva_mix": "#7F7F7F"}

def save(fig, name):
    for ext in ("pdf", "tiff", "png"):
        kw = dict(dpi=600, bbox_inches="tight", facecolor="white")
        if ext == "tiff":
            kw["pil_kwargs"] = {"compression": "lzw"}
        fig.savefig(os.path.join(OUT, f"{name}.{ext}"), **kw)
    print("[saved]", name)

def panel(ax, letter, dx=-0.02, dy=1.02):
    ax.text(dx, dy, letter, transform=ax.transAxes, fontsize=11, fontweight="bold", va="bottom")

# ================= Fig 1: workflow =================
fig, ax = plt.subplots(figsize=(6.85, 3.1))
ax.set_xlim(0, 100); ax.set_ylim(0, 52); ax.axis("off")

def box(x, y, w, h, text, fc="#F4F6F8", ec="#37474F", fs=6.5, bold=False):
    b = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.6,rounding_size=1.2",
                       fc=fc, ec=ec, lw=0.7)
    ax.add_patch(b)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
            fontweight="bold" if bold else "normal", linespacing=1.5)

def arrow(x1, y1, x2, y2):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>",
                                 mutation_scale=7, lw=0.8, color="#37474F"))

box(1, 6, 21, 38, "Public MSC transcriptomes\n\nGSE291956 (AD, n=73)\nGSE129165 (BM/UC, n=24)\nGSE77814 (BM line, n=27)\nGSE348230 (MSC, n=6)\nGSE224190 (UC, n=6)\nGSE269628 (gingiva, n=18)\nGSE284785 (MSC, n=6)", fs=6)
box(26, 30, 17, 14, "Per-dataset\nprocessing\n\nQC · log2CPM\nprobe→symbol", fs=6.5)
box(26, 12, 17, 13, "Donor-matched\nDE vs unprimed\n\nlimma-type\n(t or paired t)", fs=6.5)
box(47, 21, 16, 14, "Random-effects\nmeta-analysis\n\nREML (metafor)\nI² · LOO", fs=6.5, bold=True)
box(67, 30, 15, 14, "IFN-γ program\n\nIDO1 · CXCL9-11\nHLA-DRA · ICAM1", fs=6, fc="#FBEAE6", ec=P_IFN)
box(67, 12, 15, 14, "TNF-α program\n\nCXCL1-6 · IL6\nCCL2 · TNFAIP3", fs=6, fc="#FDF0E1", ec=P_TNF)
box(85, 21, 14, 14, "Priming score\n\nP0–P7 trend\nQC candidate", fs=6, fc="#EDF4EA", ec="#4E7A3A")

arrow(22.6, 30, 25.4, 36); arrow(22.6, 24, 25.4, 19)
arrow(43.6, 37, 46.4, 30); arrow(43.6, 18, 46.4, 26)
arrow(63.6, 30, 66.4, 36); arrow(63.6, 26, 66.4, 19)
arrow(82.6, 36, 84.4, 30); arrow(82.6, 19, 84.4, 26)
ax.text(50, 4, "7 datasets · 160 samples · 3 platforms (RNA-seq, Agilent, Affymetrix)", ha="center", fontsize=6.5, color="#455A64")
save(fig, "Fig1_workflow")
plt.close(fig)

# ================= Fig 2: forest with study-level estimates =================
mi = pd.read_csv(os.path.join(TAB, "meta_input_IFN.csv"), encoding="utf-8-sig")
mt = pd.read_csv(os.path.join(TAB, "meta_input_TNF.csv"), encoding="utf-8-sig")
mi_m = pd.read_csv(os.path.join(TAB, "meta_IFN.csv"))
mt_m = pd.read_csv(os.path.join(TAB, "meta_TNF.csv"))

ifn_genes = ["IDO1", "CXCL11", "HLA-DRA", "MX1", "GBP1", "OAS1", "RSAD2", "CXCL9", "BST2", "ETV7", "IFI44L", "ICAM1"]
tnf_genes = ["IL1B", "CLDN1", "CXCL3", "IL32", "ICAM1", "CXCL1", "CCL5", "CCL2", "TNFAIP3", "CXCL6", "CXCL5", "IL6"]

def forest(ax, long, meta, genes, color, letter):
    genes = [g for g in genes if g in meta.gene.values]
    y = np.arange(len(genes))[::-1]
    studies = list(dict.fromkeys(long.study))
    for yi, g in zip(y, genes):
        sub = long[long.gene == g]
        for _, r in sub.iterrows():
            col = STUDY_MAP.get(r.study, "#555555")
            ax.plot([r.logFC - 1.96 * r.se, r.logFC + 1.96 * r.se], [yi + 0.16, yi + 0.16],
                    color=col, lw=0.8, alpha=0.9, solid_capstyle="butt")
            ax.plot(r.logFC, yi + 0.16, "o", ms=2.6, color=col, mec="white", mew=0.3)
        m = meta[meta.gene == g].iloc[0]
        ax.plot([m["ci.lb"], m["ci.ub"]], [yi, yi], color="black", lw=1.5, solid_capstyle="butt")
        ax.plot(m["b"], yi, "D", ms=4.2, color=color, mec="black", mew=0.4, zorder=5)
    ax.axvline(0, color="black", lw=0.6, ls="--")
    ax.set_yticks(y); ax.set_yticklabels(genes)
    ax.set_ylim(-0.7, len(genes) - 0.3)
    ax.set_xlabel("log2 fold change (95% CI)")
    panel(ax, letter)
    # text columns on secondary axis
    axr = ax.twinx(); axr.set_ylim(ax.get_ylim()); axr.set_yticks(y)
    axr.set_yticklabels([f"{m['b'].iloc[0]:+.1f}  ({m['ci.lb'].iloc[0]:+.1f}, {m['ci.ub'].iloc[0]:+.1f})   I²={m['I2'].iloc[0]:.0f}%"
                         for g in genes for m in [meta[meta.gene == g]]], fontsize=6.2)
    axr.tick_params(axis="y", length=0, pad=2)
    axr.set_xticks([])
    for s in ("top", "right", "left", "bottom"):
        axr.spines[s].set_visible(False)
    return studies

fig = plt.figure(figsize=(6.85, 5.4))
gs = gridspec.GridSpec(2, 1, hspace=0.35)
ax1 = fig.add_subplot(gs[0]); ax2 = fig.add_subplot(gs[1])
s1 = forest(ax1, mi, mi_m, ifn_genes, P_IFN, "a")
s2 = forest(ax2, mt, mt_m, tnf_genes, P_TNF, "b")
ax1.set_xlim(min(mi.logFC.min() - 2, -1), max(mi.logFC.max() + 2, 8))
ax2.set_xlim(min(mt.logFC.min() - 2, -1), max(mt.logFC.max() + 2, 8))
ax1.text(0.5, 1.06, "IFN-γ", transform=ax1.transAxes, ha="center", fontsize=9)
ax2.text(0.5, 1.06, "TNF-α", transform=ax2.transAxes, ha="center", fontsize=9)
all_studies = list(dict.fromkeys(list(mi.study) + list(mt.study)))
handles = [Line2D([0], [0], color=STUDY_MAP.get(s, "#555555"), marker="o", ms=3, lw=0.8, label=s)
           for s in all_studies]
handles += [Line2D([0], [0], marker="D", color="black", ms=4, lw=0, mfc=P_IFN, label="meta estimate")]
fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.02), fontsize=6.2,
           columnspacing=1.0, handletextpad=0.4)
save(fig, "Fig2_forest")
plt.close(fig)

# ================= Fig 3: clustered heatmap with annotations =================
de_ifn = {"BM line 48h": "de_GSE77814_IFNg_vs_control.csv",
          "MSC 10h": "de_GSE348230_IFNg_stim_vs_naive.csv",
          "BM/UC 24h": "de_GSE129165_IFNg_vs_resting.csv",
          "AD 24h": "de_GSE291956_INFy_24h_vs_DMEM.csv"}
de_tnf = {"Gingiva mix": "de_GSE269628_cytokine_vs_control.csv",
          "UC mix": "de_GSE224190_primed_vs_ctrl.csv",
          "BM line 48h": "de_GSE77814_TNFa_vs_control.csv",
          "MSC TNF": "de_GSE284785_TNF_vs_NC.csv",
          "BM/UC 24h": "de_GSE129165_TNFa_vs_resting.csv"}
ifn_panel = ["IDO1", "CXCL11", "CXCL9", "CXCL10", "HLA-DRA", "ICAM1", "VCAM1", "CD274",
             "MX1", "OAS1", "GBP1", "STAT1", "IRF1", "BST2", "ISG20", "PSMB9"]
tnf_panel = ["CXCL1", "CXCL2", "CXCL3", "CXCL5", "CXCL6", "CXCL8", "IL6", "IL1B", "CCL2",
             "CCL5", "TNFAIP3", "TNFAIP6", "ICAM1", "VCAM1", "NFKBIA", "SOD2"]

def matrix(studies, genes):
    cols = []
    for name, f in studies.items():
        p = os.path.join(TAB, f)
        d = pd.read_csv(p).set_index("gene")["logFC"]
        cols.append(pd.Series(d.reindex(genes).values, index=genes, name=name))
    m = pd.DataFrame(cols, index=list(studies)).T
    return m

def cluster_rows(m):
    mm = m.fillna(0)
    if len(mm) > 2:
        order = leaves_list(linkage(pdist(mm.values, metric="correlation"), method="average"))
        return mm.iloc[order]
    return mm

mi3 = cluster_rows(matrix(de_ifn, ifn_panel))
mt3 = cluster_rows(matrix(de_tnf, tnf_panel))

fig = plt.figure(figsize=(6.85, 4.2))
gs = gridspec.GridSpec(1, 2, width_ratios=[4, 5], wspace=0.55)
norm = TwoSlopeNorm(vmin=-8, vcenter=0, vmax=8)
cmap = plt.get_cmap("RdBu_r").copy(); cmap.set_bad("#E6E6E6")
for k, (mat, letter, label, title_col) in enumerate([(mi3, "a", "IFN-γ", P_IFN), (mt3, "b", "TNF-α", P_TNF)]):
    ax = fig.add_subplot(gs[k])
    arr = np.ma.masked_invalid(mat.values.astype(float))
    im = ax.imshow(arr, cmap=cmap, norm=norm, aspect="auto")
    ax.set_yticks(range(len(mat.index))); ax.set_yticklabels(mat.index, fontsize=7)
    ax.set_xticks(range(len(mat.columns)))
    ax.set_xticklabels(mat.columns, rotation=40, ha="right", fontsize=6.8)
    ax.set_xticks(np.arange(-0.5, mat.shape[1], 1), minor=True)
    ax.set_yticks(np.arange(-0.5, mat.shape[0], 1), minor=True)
    ax.grid(which="minor", color="white", lw=1.0)
    ax.tick_params(which="minor", length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    # 顶部分组条：单因子 vs 混合
    for j, c in enumerate(mat.columns):
        mixed = "mix" in c
        ax.add_patch(plt.Rectangle((j - 0.5, -0.9), 1, 0.35,
                                   color="#CCCCCC" if mixed else title_col,
                                   clip_on=False, lw=0))
    panel(ax, letter, dx=-0.25, dy=1.12)
    ax.text(0.62, 1.10, label, transform=ax.transAxes, fontsize=9, ha="center")
cb = fig.colorbar(im, ax=fig.axes, orientation="horizontal", fraction=0.04, pad=0.16, aspect=40)
cb.set_label("log2 fold change (primed vs unprimed)")
cb.outline.set_linewidth(0.4)
ax.legend = None
save(fig, "Fig3_heatmap")
plt.close(fig)

# ================= Fig 4: volcano =================
fi = pd.read_csv(os.path.join(TAB, "meta_IFN.csv"))
ft = pd.read_csv(os.path.join(TAB, "meta_TNF.csv"))
fig, axes = plt.subplots(1, 2, figsize=(6.85, 3.1))
for ax, d, letter, color, label in [(axes[0], fi, "a", P_IFN, "IFN-γ"), (axes[1], ft, "b", P_TNF, "TNF-α")]:
    d = d.copy()
    d["nl"] = -np.log10(d.padj.clip(lower=1e-100))
    sig = (d.padj < 0.05) & d.sign_agree
    up, down = sig & (d.b > 0), sig & (d.b < 0)
    ax.scatter(d.b[~sig], d.nl[~sig], s=3, c=GREY, alpha=0.45, lw=0)
    ax.scatter(d.b[up], d.nl[up], s=3.5, c=color, alpha=0.75, lw=0)
    ax.scatter(d.b[down], d.nl[down], s=3.5, c=P_DOWN, alpha=0.75, lw=0)
    ax.axhline(-np.log10(0.05), color="black", lw=0.6, ls="--")
    ax.axvline(0, color="black", lw=0.6, ls=":")
    ax.set_xlabel("meta log2 fold change")
    ax.set_ylabel("-log10 adjusted P")
    ax.set_ylim(0, 104)
    ax.text(0.5, 1.05, label, transform=ax.transAxes, ha="center", fontsize=9)
    panel(ax, letter, dx=-0.18)
    ax.text(0.98, 0.97, f"up: {int(up.sum())}\ndown: {int(down.sum())}", transform=ax.transAxes,
            ha="right", va="top", fontsize=6.2)
    texts = []
    cand = d[sig & (d.b.abs() > 2)].copy()
    cand["rank"] = cand.b.abs()
    labs = cand.sort_values("rank", ascending=False).head(6)
    for _, r in labs.iterrows():
        texts.append(ax.text(r.b, r.nl, r.gene, fontsize=5.8))
    adjust_text(texts, ax=ax, expand=(1.3, 1.5), force_text=0.4,
                arrowprops=dict(arrowstyle="-", lw=0.4, color="black"))
fig.tight_layout(w_pad=1.8)
save(fig, "Fig4_volcano")
plt.close(fig)

# ================= Fig 5: LOO =================
li = pd.read_csv(os.path.join(TAB, "meta_loo_IFN.csv"))
lt = pd.read_csv(os.path.join(TAB, "meta_loo_TNF.csv"))
fig, axes = plt.subplots(1, 2, figsize=(6.85, 2.4))
for ax, d, letter, color, label in [(axes[0], li, "a", P_IFN, "IFN-γ"), (axes[1], lt, "b", P_TNF, "TNF-α")]:
    d = d.dropna(subset=["spearman"])
    x = np.arange(len(d))
    ax.bar(x, d.spearman, width=0.6, color=color, alpha=0.85, edgecolor="white", lw=0.4)
    ax.scatter(x, d.spearman, s=14, color="black", zorder=5)
    for xi, r in zip(x, d.itertuples()):
        ax.text(xi, r.spearman + 0.008, f"{r.spearman:.2f}", ha="center", fontsize=6.2)
    ax.set_xticks(x); ax.set_xticklabels([s.replace("_", " ") for s in d.excluded], rotation=30, ha="right")
    ax.set_ylim(0.5, 1.02); ax.set_ylabel("Spearman ρ (full vs LOO)")
    ax.text(0.5, 1.06, label, transform=ax.transAxes, ha="center", fontsize=9)
    panel(ax, letter, dx=-0.22)
fig.tight_layout(w_pad=1.8)
save(fig, "Fig5_loo")
plt.close(fig)

print("done")
