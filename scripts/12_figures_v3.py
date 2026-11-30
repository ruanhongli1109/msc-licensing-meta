import os
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.lines import Line2D

ROOT = os.environ.get("MSC_PROJECT_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TAB = os.path.join(ROOT, "03_results", "tables")
OUT = os.path.join(ROOT, "03_results", "figures", "paper_v3")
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

# ---------------- Fig 2 v3 ----------------
mi = pd.read_csv(os.path.join(TAB, "meta_input_IFN.csv"), encoding="utf-8-sig")
mt = pd.read_csv(os.path.join(TAB, "meta_input_TNF.csv"), encoding="utf-8-sig")
mi_m = pd.read_csv(os.path.join(TAB, "meta_IFN.csv"))
mt_m = pd.read_csv(os.path.join(TAB, "meta_TNF.csv"))
ifn_genes = ["IDO1", "CXCL11", "HLA-DRA", "MX1", "GBP1", "OAS1", "RSAD2", "CXCL9", "BST2", "ETV7", "IFI44L", "ICAM1"]
tnf_genes = ["IL1B", "CLDN1", "CXCL3", "IL32", "ICAM1", "CXCL1", "CCL5", "CCL2", "TNFAIP3", "CXCL6", "CXCL5", "IL6"]

def forest_panel(fig, spec, long, meta, genes, color, letter, label):
    inner = spec.subgridspec(1, 2, width_ratios=[3.05, 1.75], wspace=0.03)
    ax = fig.add_subplot(inner[0]); axt = fig.add_subplot(inner[1])
    genes = [g for g in genes if g in meta.gene.values]
    n = len(genes)
    y = np.arange(n)[::-1]
    for i, (yi, g) in enumerate(zip(y, genes)):
        if i % 2 == 0:
            ax.axhspan(yi - 0.5, yi + 0.5, color="#F4F4F4", zorder=0, lw=0)
        sub = long[long.gene == g]
        for _, r in sub.iterrows():
            col = STUDY_MAP.get(r.study, "#555555")
            ax.plot([r.logFC - 1.96 * r.se, r.logFC + 1.96 * r.se], [yi + 0.17, yi + 0.17],
                    color=col, lw=0.7, alpha=0.55, solid_capstyle="butt", zorder=2)
            ax.plot(r.logFC, yi + 0.17, "s", ms=2.4, color=col, alpha=0.9, mew=0, zorder=3)
        m = meta[meta.gene == g].iloc[0]
        ax.plot([m["ci.lb"], m["ci.ub"]], [yi, yi], color="black", lw=1.7, solid_capstyle="butt", zorder=4)
        ax.plot(m["b"], yi, "D", ms=5.0, color=color, mec="white", mew=0.6, zorder=5)
    ax.axvline(0, color="black", lw=0.7, ls="--", zorder=1)
    ax.set_yticks(y); ax.set_yticklabels(genes, fontsize=8)
    ax.set_ylim(-0.7, n - 0.3)
    ax.set_xlim(-1.0, 13.0)
    ax.set_xticks([0, 2, 4, 6, 8, 10, 12])
    ax.set_xlabel("log2 fold change")
    ax.text(0.5, 1.03, label, transform=ax.transAxes, ha="center", fontsize=9)
    ax.text(-0.36, 1.03, letter, transform=ax.transAxes, fontsize=11, fontweight="bold", va="bottom")

    axt.set_ylim(ax.get_ylim()); axt.set_xlim(0, 1)
    axt.axis("off")
    axt.text(0.0, n - 0.10, "Pooled log2FC (95% CI)", fontsize=6.8, fontweight="bold", va="bottom")
    axt.text(0.80, n - 0.10, "I²", fontsize=6.8, fontweight="bold", va="bottom")
    for yi, g in zip(y, genes):
        m = meta[meta.gene == g].iloc[0]
        axt.text(0.0, yi, f"{m['b']:+.1f}  ({m['ci.lb']:+.1f}, {m['ci.ub']:+.1f})",
                 fontsize=7, va="center")
        axt.text(0.80, yi, f"{m['I2']:.0f}%", fontsize=7, va="center")

fig = plt.figure(figsize=(6.85, 5.9))
outer = gridspec.GridSpec(2, 1, hspace=0.40, figure=fig)
forest_panel(fig, outer[0], mi, mi_m, ifn_genes, P_IFN, "a", "IFN-γ")
forest_panel(fig, outer[1], mt, mt_m, tnf_genes, P_TNF, "b", "TNF-α")
all_studies = list(dict.fromkeys(list(mi.study) + list(mt.study)))
handles = [Line2D([0], [0], color=STUDY_MAP.get(s, "#555555"), marker="s", ms=3, lw=0.8, label=s)
           for s in all_studies]
handles += [Line2D([0], [0], marker="D", color="black", ms=4.5, lw=0, mfc=P_IFN, label="meta (IFN-γ)"),
            Line2D([0], [0], marker="D", color="black", ms=4.5, lw=0, mfc=P_TNF, label="meta (TNF-α)")]
fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.015),
           fontsize=6.2, columnspacing=1.0, handletextpad=0.4)
save(fig, "Fig2_forest")
plt.close(fig)

# ---------------- Fig 5 v3 ----------------
li = pd.read_csv(os.path.join(TAB, "loo_effects_IFN.csv"))
lt = pd.read_csv(os.path.join(TAB, "loo_effects_TNF.csv"))
rows = [("IFN", li, ["IDO1", "CXCL11", "ICAM1"], P_IFN, "a"),
        ("TNF", lt, ["IL1B", "CXCL1", "TNFAIP3"], P_TNF, "b")]

fig = plt.figure(figsize=(6.85, 4.0))
outer = gridspec.GridSpec(2, 3, hspace=0.45, wspace=0.42, figure=fig)
for r, (lab, d, genes, color, letter) in enumerate(rows):
    studies = [s for s in d.excluded.unique() if s != "full"]
    for c, g in enumerate(genes):
        ax = fig.add_subplot(outer[r, c])
        dd = d[d.gene == g]
        full = dd[dd.excluded == "full"].iloc[0]
        ys = np.arange(len(studies))[::-1]
        ax.axvspan(full["ci.lb"], full["ci.ub"], color="#BDBDBD", alpha=0.35, lw=0, zorder=0)
        ax.axvline(full["b"], color=color, lw=0.9, ls="--", zorder=1)
        for yi, s in zip(ys, studies):
            row = dd[dd.excluded == s]
            if not len(row):
                continue
            row = row.iloc[0]
            ax.errorbar(row["b"], yi, xerr=[[row["b"] - row["ci.lb"]], [row["ci.ub"] - row["b"]]],
                        fmt="o", ms=3.2, color=color, ecolor=color, elinewidth=1.0, capsize=0, zorder=3)
        lo, hi = dd["ci.lb"].min(), dd["ci.ub"].max()
        pad = (hi - lo) * 0.06
        ax.set_xlim(lo - pad, hi + pad)
        ax.set_yticks(ys)
        ax.set_yticklabels([s.replace("_", " ") for s in studies] if c == 0 else [], fontsize=6.5)
        ax.set_ylim(-0.6, len(studies) - 0.4)
        ax.set_title(g, fontsize=8, pad=3)
        ax.tick_params(axis="y", length=0)
        ax.set_xlabel("pooled log2FC after exclusion", fontsize=6.8)
        ax.text(0.04, 0.93, f"full: {full['b']:+.1f}", transform=ax.transAxes,
                fontsize=5.8, color=color, va="top")
        if c == 0:
            ax.text(-0.55, 1.10, letter, transform=ax.transAxes, fontsize=11, fontweight="bold", va="bottom")
            ax.text(-0.55, 1.02, lab, transform=ax.transAxes, fontsize=8, va="bottom")
save(fig, "Fig5_loo")
plt.close(fig)
print("done")
