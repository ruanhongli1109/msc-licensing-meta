#!/usr/bin/env python3
"""Single-gene vs signature benchmark, panel-size curve, dose-response, heterogeneity.

Addresses two reviewer/advisor questions:
  Q1 does the score track graded activation or only binary stimulation?
  Q2 what does a 50-gene signature add over one gene such as IDO1?
"""
import os
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score

ROOT = os.environ.get("MSC_PROJECT_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RAW = os.path.join(ROOT, "00_raw")
TAB = os.path.join(ROOT, "03_results", "tables")
META = os.path.join(ROOT, "02_meta")
MAP_ILM = os.path.join(ROOT, "maps", "illumina_v4_map.csv")


def robust_rank(f):
    m = pd.read_csv(os.path.join(TAB, f))
    m = m[(m.padj < 0.05) & m.sign_agree & (m.b > 1)]
    return m.sort_values("b", ascending=False).gene.tolist()


POOL_IFN = robust_rank("meta_IFN.csv")
POOL_TNF = robust_rank("meta_TNF.csv")
SIG_IFN = POOL_IFN[:50]
SIG_TNF = POOL_TNF[:50]
print("signature pools:", len(POOL_IFN), len(POOL_TNF), "| using top50")

KEY = ["IDO1", "CXCL9", "CXCL10", "CXCL11", "HLA-DRA", "ICAM1", "VCAM1",
       "CXCL1", "CXCL2", "CXCL5", "CXCL8", "IL6", "CCL2", "TNFAIP3", "TNFAIP6"]


def score(mat, genes):
    g = [x for x in genes if x in mat.index]
    sub = mat.loc[g]
    sd = sub.std(axis=1)
    g = list(sd[sd > 0].index)
    z = sub.loc[g].sub(sub.loc[g].mean(axis=1), axis=0).div(sd.loc[g], axis=0)
    return z.mean(axis=0), len(g)


def gene_table(mat, ctrl, trt, min_expr=1.0):
    X = mat[ctrl + trt].astype(float)
    X = X[X.mean(axis=1) > min_expr]
    labels = np.r_[np.zeros(len(ctrl)), np.ones(len(trt))]
    rows = []
    for g, row in X.iterrows():
        v = row.values
        if not np.all(np.isfinite(v)) or np.std(v) == 0:
            continue
        a, b = v[:len(ctrl)], v[len(ctrl):]
        sd = np.sqrt((np.var(a, ddof=1) + np.var(b, ddof=1)) / 2)
        d = (b.mean() - a.mean()) / sd if sd > 0 else np.nan
        rows.append((g, roc_auc_score(labels, v), b.mean() - a.mean(), d))
    df = pd.DataFrame(rows, columns=["gene", "auc", "delta", "cohen_d"])
    df = df.sort_values(["auc", "cohen_d"], ascending=False).reset_index(drop=True)
    df["rank"] = np.arange(1, len(df) + 1)
    df["pct"] = 100 * df["rank"] / len(df)
    return df


def evaluate(mat, ctrl, trt):
    labels = np.r_[np.zeros(len(ctrl)), np.ones(len(trt))]
    out = {}
    gt = gene_table(mat, ctrl, trt)
    for prog, sig in [("IFN", SIG_IFN), ("TNF", SIG_TNF)]:
        s, used = score(mat, sig)
        a, b = s[ctrl].values, s[trt].values
        auc = roc_auc_score(labels, np.r_[a, b])
        out[prog] = dict(auc=auc, delta=float(b.mean() - a.mean()),
                         sd_ctrl=float(a.std(ddof=1)), sd_trt=float(b.std(ddof=1)),
                         n_used=used)
    return out, gt


def panel_curve(mat, ctrl, trt, sig):
    labels = np.r_[np.zeros(len(ctrl)), np.ones(len(trt))]
    rec = []
    for k in [1, 2, 3, 5, 10, 20, 50, 100]:
        genes = [g for g in sig if g in mat.index][:k]
        s, used = score(mat, genes)
        if used == 0:
            continue
        a, b = s[ctrl].values, s[trt].values
        rec.append(dict(k=len(genes), k_used=used,
                        auc=roc_auc_score(labels, np.r_[a, b]),
                        delta=float(b.mean() - a.mean())))
    return pd.DataFrame(rec)


# ---------------- cohort loaders ----------------
def load_165811():
    d = pd.read_csv(os.path.join(RAW, "GSE165811_counts.csv.gz"), index_col=0)
    d = d[~d.index.str.startswith("__")]
    blank = ["X13", "X14", "X15", "X31", "X32", "X33", "X49", "X50", "X51"]
    prim = ["X19", "X20", "X21", "X37", "X38", "X39", "X55", "X56", "X57"]
    cnt = d[blank + prim].apply(pd.to_numeric, errors="coerce").fillna(0)
    mat = np.log2(cnt.div(cnt.sum(axis=0), axis=1) * 1e6 + 1)
    meta = pd.DataFrame({"gsm": blank + prim,
                         "cond": ["ctrl"] * 9 + ["stim"] * 9,
                         "unit": ["s1"] * 3 + ["s2"] * 3 + ["s3"] * 3
                         + ["s1"] * 3 + ["s2"] * 3 + ["s3"] * 3})
    return mat, meta


def load_131499():
    import gzip
    mat = pd.read_csv(os.path.join(RAW, "GSE131499_series_matrix.txt.gz"), sep="\t",
                      comment="!", index_col=0).apply(pd.to_numeric, errors="coerce")
    mp = pd.read_csv(MAP_ILM).dropna(subset=["SYMBOL"]).drop_duplicates("PROBEID") \
        .set_index("PROBEID")["SYMBOL"]
    mat["symbol"] = mat.index.map(mp)
    mat = mat.dropna(subset=["symbol"]).groupby("symbol").mean()
    titles, treat = None, None
    with gzip.open(os.path.join(RAW, "GSE131499_series_matrix.txt.gz"), "rt",
                   errors="replace") as f:
        for line in f:
            if line.startswith("!Sample_title"):
                titles = [x.strip().strip('"') for x in line.rstrip("\n").split("\t")[1:]]
            elif line.startswith("!Sample_characteristics_ch1") and "treatment:" in line:
                treat = [x.strip().strip('"').split(":", 1)[1].strip()
                         for x in line.rstrip("\n").split("\t")[1:]]
    meta = pd.DataFrame({"gsm": mat.columns, "title": titles, "treatment": treat})
    meta["cond"] = np.where(meta.treatment.str.contains("IFNG"), "stim", "ctrl")
    meta["unit"] = [t.split(" (")[0] for t in meta.title]
    return mat, meta


def load_244404():
    import gzip
    cnt = pd.read_csv(os.path.join(RAW, "GSE244404_raw_counts.txt.gz"), sep="\t", index_col=0)
    with gzip.open(os.path.join(RAW, "GSE244404_series_matrix.txt.gz"), "rt",
                   errors="replace") as f:
        for line in f:
            if line.startswith("!Sample_title"):
                titles = [x.strip().strip('"') for x in line.rstrip("\n").split("\t")[1:]]
                break
    rows = []
    for t in titles:
        rows.append(dict(id=t.split("_")[0],
                         medium="inflam" if "inflam" in t else "control",
                         treat="HBO" if "_HBO_" in t else ("O2" if "_O2_" in t else "untreated"),
                         time=t.split("_")[-1]))
    meta = pd.DataFrame(rows).set_index("id")
    pairs = []
    for i in range(len(meta) - 1):
        a, b = meta.iloc[i], meta.iloc[i + 1]
        if (a.treat == b.treat == "untreated" and a.medium == "control"
                and b.medium == "inflam" and a.time == b.time):
            pairs.append((a.name, b.name))
    cnt = cnt[[c for c in cnt.columns if c in meta.index]]
    hgnc = pd.read_csv(os.path.join(RAW, "hgnc_complete_set.txt"), sep="\t",
                       usecols=["symbol", "ensembl_gene_id"], dtype=str).dropna()
    emap = {}
    for sym, ids in zip(hgnc.symbol, hgnc.ensembl_gene_id):
        for i in str(ids).split("|"):
            if i:
                emap[i.split(".")[0]] = sym
    cnt["symbol"] = cnt.index.map(emap)
    mat = cnt.dropna(subset=["symbol"]).groupby("symbol").sum()
    lc = np.log2(mat.div(mat.sum(axis=0), axis=1) * 1e6 + 1)
    ctrl = [p[0] for p in pairs]
    trt = [p[1] for p in pairs]
    m = pd.DataFrame({"gsm": ctrl + trt, "cond": ["ctrl"] * len(ctrl) + ["stim"] * len(trt),
                      "unit": [f"p{i}" for i in range(len(ctrl))] * 2})
    return lc, m, ctrl, trt, pairs


def load_77814():
    m = pd.read_csv(os.path.join(RAW, "GSE77814_series_matrix.txt.gz"), sep="\t",
                    comment="!", index_col=0).apply(pd.to_numeric, errors="coerce")
    mp = pd.read_csv(os.path.join(ROOT, "maps", "GPL13497_map.csv"), encoding="utf-8-sig") \
        .set_index("PROBEID")["SYMBOL"].dropna()
    m["symbol"] = m.index.map(mp)
    m = m.dropna(subset=["symbol"]).groupby("symbol").mean()
    sm = pd.read_csv(os.path.join(META, "GSE77814_samples.csv"), encoding="utf-8-sig")
    assert list(sm["gsm"]) == list(m.columns)
    t = sm["sample_title"].tolist()
    grp = []
    for x in t:
        if x.startswith("BMSC control"):
            grp.append("control")
        elif x.startswith("IFNg+G"):
            grp.append("combo")
        elif "6.5ng" in x and x.startswith("IFNg"):
            grp.append("IFN_low")
        elif "65ng" in x and x.startswith("IFNg"):
            grp.append("IFN_high")
        elif "1.5ng" in x and x.startswith("TNFa"):
            grp.append("TNF_low")
        elif "15ng" in x and x.startswith("TNFa"):
            grp.append("TNF_high")
        else:
            grp.append("combo" if x.startswith("IFNg+TNFa") else "?")
    meta = pd.DataFrame({"gsm": m.columns, "group": grp})
    return m, meta


# ---------------- run ----------------
results = {}
gene_tabs = {}
panel = []
cohorts = {}

mat, meta = load_165811()
ctrl = meta.loc[meta.cond == "ctrl", "gsm"].tolist()
trt = meta.loc[meta.cond == "stim", "gsm"].tolist()
cohorts["GSE165811"] = (mat, meta, ctrl, trt)

mat2, meta2 = load_131499()
ctrl2 = meta2.loc[meta2.cond == "ctrl", "gsm"].tolist()
trt2 = meta2.loc[meta2.cond == "stim", "gsm"].tolist()
cohorts["GSE131499"] = (mat2, meta2, ctrl2, trt2)

lc, m3, ctrl3, trt3, pairs3 = load_244404()
cohorts["GSE244404"] = (lc, m3, ctrl3, trt3)

for name, (mat, meta, ctrl, trt) in cohorts.items():
    res, gt = evaluate(mat, ctrl, trt)
    results[name] = res
    gene_tabs[name] = gt
    for prog, sig in [("IFN", POOL_IFN), ("TNF", POOL_TNF)]:
        pc = panel_curve(mat, ctrl, trt, sig)
        pc["cohort"] = name
        pc["program"] = prog
        panel.append(pc)

# ---- summary of gene-level AUC distribution ----
summ = []
for name, gt in gene_tabs.items():
    for prog in ["IFN", "TNF"]:
        r = results[name][prog]
        keyrows = gt[gt.gene.isin(KEY)].copy()
        best = gt.iloc[0]
        summ.append(dict(cohort=name, program=prog,
                         n_genes=len(gt),
                         auc_sig=r["auc"], delta_sig=r["delta"],
                         best_gene=best.gene, best_auc=best.auc,
                         n_auc_eq1=int((gt.auc >= 0.999).sum()),
                         n_auc_ge095=int((gt.auc >= 0.95).sum()),
                         frac_auc_ge095=float((gt.auc >= 0.95).mean())))
        print(f"\n[{name} | {prog}] sig AUC={r['auc']:.3f} delta={r['delta']:.2f} | "
              f"best single={best.gene} {best.auc:.3f} | genes AUC=1: "
              f"{(gt.auc >= 0.999).sum()}/{len(gt)} | AUC>=0.95: {(gt.auc >= 0.95).mean():.1%}")
        kk = keyrows.set_index("gene")
        for g in KEY:
            if g in kk.index:
                print(f"   {g:8s} AUC={kk.loc[g,'auc']:.3f} rank={int(kk.loc[g,'rank']):5d} "
                      f"(top {kk.loc[g,'pct']:.1f}%) d={kk.loc[g,'cohen_d']:+.2f}")

pd.DataFrame(summ).to_csv(os.path.join(TAB, "benchmark_summary.csv"), index=False)
pd.concat(panel).to_csv(os.path.join(TAB, "panel_size_curve.csv"), index=False)
for name, gt in gene_tabs.items():
    gt.to_csv(os.path.join(TAB, f"gene_auc_{name}.csv"), index=False)

# ---- key-marker table across cohorts ----
km = []
for name, gt in gene_tabs.items():
    kk = gt.set_index("gene")
    for g in KEY:
        if g in kk.index:
            km.append(dict(cohort=name, gene=g, auc=kk.loc[g, "auc"],
                           delta=kk.loc[g, "delta"], rank=int(kk.loc[g, "rank"]),
                           n_genes=len(gt)))
pd.DataFrame(km).to_csv(os.path.join(TAB, "key_marker_auc.csv"), index=False)

# ---- within-cohort heterogeneity: cell-line / strain level ----
het = []
for name, (mat, meta, ctrl, trt) in cohorts.items():
    s_ifn, _ = score(mat, SIG_IFN)
    stim = meta.loc[meta.cond == "stim"]
    lines = stim.unit.unique()
    rec = []
    for u in lines:
        g = stim.loc[stim.unit == u, "gsm"].tolist()
        row = dict(cohort=name, unit=u, n=len(g),
                   score_ifn=float(s_ifn[g].mean()))
        for gg in ["IDO1", "ICAM1", "HLA-DRA", "CXCL1", "CXCL8", "IL6"]:
            if gg in mat.index:
                row[gg] = float(mat.loc[gg, g].mean())
        rec.append(row)
    df = pd.DataFrame(rec)
    df.to_csv(os.path.join(TAB, f"line_level_{name}.csv"), index=False)
    het.append(df)
    if len(df) >= 3:
        print(f"\n[{name}] line-level n={len(df)}")
        for gg in ["IDO1", "ICAM1", "HLA-DRA", "CXCL1", "CXCL8", "IL6"]:
            if gg in df.columns:
                rho, p = stats.spearmanr(df.score_ifn, df[gg])
                print(f"   score vs {gg}: rho={rho:+.2f} p={p:.3g}")

# ---- dose response GSE77814 ----
m, meta = load_77814()
s_ifn, _ = score(m, SIG_IFN)
s_tnf, _ = score(m, SIG_TNF)
dose_rows = []
for grp in ["control", "IFN_low", "IFN_high", "TNF_low", "TNF_high"]:
    g = meta.loc[meta.group == grp, "gsm"].tolist()
    row = dict(group=grp, n=len(g),
               IFN_score=float(s_ifn[g].mean()),
               IFN_sem=float(s_ifn[g].std(ddof=1) / np.sqrt(len(g))),
               TNF_score=float(s_tnf[g].mean()),
               TNF_sem=float(s_tnf[g].std(ddof=1) / np.sqrt(len(g))))
    for gg in ["IDO1", "CXCL9", "CXCL10", "CXCL11", "ICAM1", "HLA-DRA",
               "CXCL1", "CXCL8", "IL6", "CCL2"]:
        if gg in m.index:
            row[gg] = float(m.loc[gg, g].mean())
    dose_rows.append(row)
dose = pd.DataFrame(dose_rows)
dose.to_csv(os.path.join(TAB, "dose_response_GSE77814.csv"), index=False)
print("\n[GSE77814 dose response]")
print(dose[["group", "n", "IFN_score", "TNF_score", "IDO1", "CXCL1", "IL6"]].to_string(index=False))
for lo, hi in [("IFN_low", "IFN_high"), ("TNF_low", "TNF_high")]:
    a = s_ifn[meta.loc[meta.group == lo, "gsm"].values]
    b = s_ifn[meta.loc[meta.group == hi, "gsm"].values]
    print(f"  {lo} vs {hi}: IFN score diff={b.mean()-a.mean():+.2f}, "
          f"t-test p={stats.ttest_ind(b, a).pvalue:.3g}")
    a = s_tnf[meta.loc[meta.group == lo, "gsm"].values]
    b = s_tnf[meta.loc[meta.group == hi, "gsm"].values]
    print(f"                       TNF score diff={b.mean()-a.mean():+.2f}, "
          f"p={stats.ttest_ind(b, a).pvalue:.3g}")

print("\nDONE")
