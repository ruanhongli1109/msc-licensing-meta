import os
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm

ROOT = os.environ.get("MSC_PROJECT_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TAB = os.path.join(ROOT, "03_results", "tables")
OUT = os.path.join(ROOT, "03_results", "figures", "paper")
os.makedirs(OUT, exist_ok=True)

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans"],
    "font.size": 7,
    "axes.labelsize": 8,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 6.5,
    "axes.linewidth": 0.5,
    "xtick.major.width": 0.5,
    "ytick.major.width": 0.5,
    "xtick.major.size": 3,
    "ytick.major.size": 3,
    "lines.linewidth": 1.0,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "savefig.dpi": 600,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

C_UP = "#D62728"
C_DOWN = "#1F77B4"
C_NS = "#BDBDBD"
C_ACCENT = "#3C5488"

def save(fig, name):
    for ext in ("pdf", "tiff", "png"):
        kw = dict(dpi=600, bbox_inches="tight", facecolor="white")
        if ext == "tiff":
            kw["pil_kwargs"] = {"compression": "lzw"}
        fig.savefig(os.path.join(OUT, f"{name}.{ext}"), **kw)
    print("[saved]", os.path.join(OUT, name))

# ---------------- Fig 2: forest plots ----------------
ifn = pd.read_csv(os.path.join(TAB, "meta_IFN.csv"))
tnf = pd.read_csv(os.path.join(TAB, "meta_TNF.csv"))

def pick(d, genes):
    return d.set_index("gene").reindex(genes).dropna(subset=["b", "ci.lb", "ci.ub"])

ifn_genes = ["IDO1", "CXCL11", "HLA-DRA", "MX1", "GBP1", "OAS1", "RSAD2", "CXCL9",
             "BST2", "ETV7", "IFI44L", "ICAM1"]
tnf_genes = ["IL1B", "CLDN1", "CXCL3", "IL32", "ICAM1", "CXCL1", "CCL5", "CCL2",
             "TNFAIP3", "CXCL6", "CXCL5", "IL6"]
di = pick(ifn, ifn_genes)
dt = pick(tnf, tnf_genes)

fig, axes = plt.subplots(1, 2, figsize=(6.85, 3.6), sharex=False)
for ax, d, label, letter in [(axes[0], di, "IFN-γ", "a"), (axes[1], dt, "TNF-α", "b")]:
    d = d.iloc[::-1]
    y = np.arange(len(d))
    ax.errorbar(d["b"], y, xerr=[d["b"] - d["ci.lb"], d["ci.ub"] - d["b"]],
                fmt="o", color=C_UP if letter == "a" else "#E64B35",
                ecolor=C_UP if letter == "a" else "#E64B35",
                ms=3.5, elinewidth=1.0, capsize=0)
    ax.axvline(0, color="black", lw=0.6, ls="--")
    ax.set_yticks(y)
    ax.set_yticklabels(d.index)
    ax.set_ylim(-0.8, len(d) - 0.2)
    xmax = max(d["ci.ub"].max() * 1.12, 1)
    xmin = min(d["ci.lb"].min() * 1.15, -0.5)
    ax.set_xlim(xmin, xmax)
    ax.set_xlabel("meta log2 fold change (95% CI)")
    ax.text(0.5, 1.045, label, transform=ax.transAxes, ha="center", fontsize=7.5, va="bottom")
    ax.text(-0.28, 1.045, letter, transform=ax.transAxes, fontsize=9, fontweight="bold", va="bottom")
    # I2 annotation on right
    ax2 = ax.twinx()
    ax2.set_ylim(ax.get_ylim())
    ax2.set_yticks(y)
    ax2.set_yticklabels([f"I²={v:.0f}%" for v in d["I2"]], fontsize=6)
    ax2.tick_params(axis="y", length=0, pad=2)
    for s in ("top", "right", "left", "bottom"):
        ax2.spines[s].set_visible(False)
    ax2.set_xticks([])
fig.tight_layout(w_pad=1.5)
save(fig, "Fig2_meta_forest")
plt.close(fig)

# ---------------- Fig 3: heatmap of log2FC ----------------
ifn_studies = {"AD 24h": "de_GSE291956_INFy_24h_vs_DMEM.csv",
               "BM/UC 24h": "de_GSE129165_IFNg_vs_resting.csv",
               "MSC 10h": "de_GSE348230_IFNg_stim_vs_naive.csv",
               "BM line 48h": "de_GSE77814_IFNg_vs_control.csv"}
tnf_studies = {"BM/UC 24h": "de_GSE129165_TNFa_vs_resting.csv",
               "MSC TNF": "de_GSE284785_TNF_vs_NC.csv",
               "BM line 48h": "de_GSE77814_TNFa_vs_control.csv",
               "UC mix": "de_GSE224190_primed_vs_ctrl.csv",
               "Gingiva mix": "de_GSE269628_cytokine_vs_control.csv"}
ifn_panel = ["IDO1", "CXCL11", "CXCL9", "CXCL10", "HLA-DRA", "ICAM1", "VCAM1", "CD274",
             "MX1", "OAS1", "GBP1", "STAT1"]
tnf_panel = ["CXCL1", "CXCL2", "CXCL3", "CXCL5", "CXCL6", "CXCL8", "IL6", "CCL2",
             "CCL5", "TNFAIP3", "TNFAIP6", "ICAM1"]

def build_matrix(studies, genes):
    cols = []
    for name, f in studies.items():
        p = os.path.join(TAB, f)
        if not os.path.exists(p):
            continue
        d = pd.read_csv(p).set_index("gene")["logFC"]
        cols.append(pd.Series(d.reindex(genes).values, index=genes, name=name))
    return pd.DataFrame(cols[::-1]).T if cols else pd.DataFrame()

mi = build_matrix(ifn_studies, ifn_panel)
mt = build_matrix(tnf_studies, tnf_panel)

fig, axes = plt.subplots(1, 2, figsize=(6.85, 3.3),
                         gridspec_kw={"width_ratios": [4, 5]})
norm = TwoSlopeNorm(vmin=-8, vcenter=0, vmax=8)
cmap = plt.get_cmap("RdBu_r").copy()
cmap.set_bad("#E8E8E8")
for ax, mat, letter, label in [(axes[0], mi, "a", "IFN-γ"), (axes[1], mt, "b", "TNF-α")]:
    arr = np.ma.masked_invalid(mat.values.astype(float))
    im = ax.imshow(arr, cmap=cmap, norm=norm, aspect="auto")
    ax.set_yticks(range(len(mat.index)))
    ax.set_yticklabels(mat.index)
    ax.set_xticks(range(len(mat.columns)))
    ax.set_xticklabels(mat.columns, rotation=45, ha="right")
    ax.set_xticks(np.arange(-0.5, len(mat.columns), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(mat.index), 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=0.8)
    ax.tick_params(which="minor", length=0)
    for i in range(len(mat.index)):
        for j in range(len(mat.columns)):
            v = mat.values[i, j]
            if np.isfinite(v):
                ax.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=5.5,
                        color="white" if abs(v) > 4.5 else "black")
    ax.text(-0.18, 1.06, letter, transform=ax.transAxes, fontsize=9, fontweight="bold", va="top")
    ax.text(0.5, 1.06, label, transform=ax.transAxes, ha="center", fontsize=7.5, va="top")
    for s in ax.spines.values():
        s.set_visible(False)
cb = fig.colorbar(im, ax=axes, orientation="vertical", fraction=0.025, pad=0.02)
cb.set_label("log2 fold change")
cb.ax.tick_params(labelsize=6)
cb.outline.set_linewidth(0.4)
save(fig, "Fig3_logFC_heatmap")
plt.close(fig)

# ---------------- Fig 4: meta volcano ----------------
fig, axes = plt.subplots(1, 2, figsize=(6.85, 3.0))
for ax, d, letter, label in [(axes[0], ifn, "a", "IFN-γ"), (axes[1], tnf, "b", "TNF-α")]:
    d = d.copy()
    d["neglog"] = -np.log10(d["padj"].clip(lower=1e-100))
    sig = (d["padj"] < 0.05) & d["sign_agree"]
    up = sig & (d["b"] > 0)
    down = sig & (d["b"] < 0)
    ax.scatter(d.loc[~sig, "b"], d.loc[~sig, "neglog"], s=2, c=C_NS, alpha=0.5, lw=0)
    ax.scatter(d.loc[up, "b"], d.loc[up, "neglog"], s=2.5, c=C_UP, alpha=0.7, lw=0)
    ax.scatter(d.loc[down, "b"], d.loc[down, "neglog"], s=2.5, c=C_DOWN, alpha=0.7, lw=0)
    ax.axhline(-np.log10(0.05), color="black", lw=0.5, ls="--")
    ax.axvline(0, color="black", lw=0.5, ls=":")
    ax.set_xlabel("meta log2 fold change")
    ax.set_ylabel("-log10 adjusted P")
    ax.set_ylim(0, 104)
    ax.text(0.5, 1.045, label, transform=ax.transAxes, ha="center", fontsize=7.5, va="bottom")
    ax.text(-0.22, 1.045, letter, transform=ax.transAxes, fontsize=9, fontweight="bold", va="bottom")
    # label a few key genes with manual offsets
    key = ({"IDO1": (-20, 2), "CXCL11": (4, 2), "ICAM1": (4, 2)}
           if letter == "a" else
           {"IL1B": (-16, -8), "CXCL1": (5, 8), "TNFAIP3": (-46, 8)})
    for g, off in key.items():
        row = d[d["gene"] == g]
        if len(row) and sig.loc[row.index[0]]:
            x, y = row["b"].iloc[0], row["neglog"].iloc[0]
            ax.annotate(g, (x, y), xytext=off, textcoords="offset points", fontsize=5.5)
    ax.set_xlim(-4, max(9, d["b"].max() * 1.1))
fig.tight_layout(w_pad=1.5)
save(fig, "Fig4_meta_volcano")
plt.close(fig)

# ---------------- Fig 5: LOO stability ----------------
loo_i = pd.read_csv(os.path.join(TAB, "meta_loo_IFN.csv"))
loo_t = pd.read_csv(os.path.join(TAB, "meta_loo_TNF.csv"))
fig, axes = plt.subplots(1, 2, figsize=(6.85, 2.2))
for ax, d, letter, label in [(axes[0], loo_i, "a", "IFN-γ"), (axes[1], loo_t, "b", "TNF-α")]:
    d = d.dropna(subset=["spearman"])
    x = np.arange(len(d))
    ax.bar(x, d["spearman"], width=0.6, color=C_ACCENT, alpha=0.85, edgecolor="white", lw=0.3)
    ax.set_xticks(x)
    ax.set_xticklabels([s.replace("_", " ") for s in d["excluded"]], rotation=30, ha="right")
    ax.set_ylim(0.5, 1.02)
    ax.set_ylabel("Spearman ρ vs full meta")
    for xi, v in zip(x, d["spearman"]):
        ax.text(xi, v + 0.01, f"{v:.2f}", ha="center", fontsize=6)
    ax.text(-0.22, 1.05, letter, transform=ax.transAxes, fontsize=9, fontweight="bold", va="top")
    ax.text(0.5, 1.05, label, transform=ax.transAxes, ha="center", fontsize=7.5, va="top")
fig.tight_layout(w_pad=1.5)
save(fig, "Fig5_loo_stability")
plt.close(fig)

print("done")
