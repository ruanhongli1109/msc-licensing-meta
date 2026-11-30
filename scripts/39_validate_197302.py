#!/usr/bin/env python3
"""Fourth (supportive IFN-gamma) cohort: GSE197302 MIAMI cells, vehicle vs IFN-gamma.

Input: GSE197302_Samples_H_limma.txt.gz (GEO supplementary) and the GEO series
matrix for sample annotation. Columns S1..S18 map to GSM samples; S1-S3 vehicle,
S10-S12 IFN-gamma.
"""
import gzip
import json
import os
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score

ROOT = os.environ.get("MSC_PROJECT_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TAB = os.path.join(ROOT, "03_results", "tables")
RAW = os.path.join(ROOT, "00_raw")
IN = os.path.join(ROOT, "00_raw", "GSE197302_Samples_H_limma.txt.gz")

lm = pd.read_csv(IN, sep="\t", index_col=0)
hgnc = pd.read_csv(os.path.join(RAW, "hgnc_complete_set.txt"), sep="\t",
                   usecols=["symbol", "ensembl_gene_id"], dtype=str).dropna()
emap = {}
for s, ids in zip(hgnc.symbol, hgnc.ensembl_gene_id):
    for i in str(ids).split("|"):
        if i:
            emap[i.split(".")[0]] = s
lm["symbol"] = lm.index.map(lambda x: emap.get(str(x).split(".")[0]))
mat = lm.dropna(subset=["symbol"]).groupby("symbol").mean()

VEH = ["S1", "S2", "S3"]
IFN = ["S10", "S11", "S12"]


def rank(f, n=50):
    m = pd.read_csv(os.path.join(TAB, f))
    m = m[(m.padj < 0.05) & m.sign_agree & (m.b > 1)]
    return m.sort_values("b", ascending=False).gene.head(n).tolist()


SIG = {"IFN": rank("meta_IFN.csv"), "TNF": rank("meta_TNF.csv")}


def score(mat, genes):
    g = [x for x in genes if x in mat.index]
    sub = mat.loc[g]
    sd = sub.std(axis=1)
    g = list(sd[sd > 0].index)
    z = sub.loc[g].sub(sub.loc[g].mean(axis=1), axis=0).div(sd.loc[g], axis=0)
    return z.mean(axis=0), len(g)


labels = np.r_[np.zeros(len(VEH)), np.ones(len(IFN))]
summary = {}
for prog in ["IFN", "TNF"]:
    s, used = score(mat, SIG[prog])
    a, b = s[VEH].values, s[IFN].values
    t, p = stats.ttest_ind(b, a, equal_var=False)
    summary[prog] = dict(n_genes=50, n_used=used,
                         mean_vehicle=float(a.mean()), mean_ifn=float(b.mean()),
                         delta=float(b.mean() - a.mean()),
                         auc=float(roc_auc_score(labels, np.r_[a, b])),
                         welch_p=float(p))
    m = pd.read_csv(os.path.join(TAB, f"meta_{prog}.csv")).set_index("gene")
    g = [x for x in SIG[prog] if x in mat.index]
    d = mat.loc[g, IFN].mean(axis=1) - mat.loc[g, VEH].mean(axis=1)
    summary[prog]["direction_concordance"] = float((np.sign(d) == np.sign(m.loc[g, "b"])).mean())
    summary[prog]["n_compared"] = len(g)

# differential expression (Welch, vehicle vs IFN)
a = mat[VEH].values
b = mat[IFN].values
keep = (a.mean(axis=1) > 1) | (b.mean(axis=1) > 1)
a, b = a[keep], b[keep]
m = b.mean(axis=1) - a.mean(axis=1)
se = np.sqrt(a.var(axis=1, ddof=1) / a.shape[1] + b.var(axis=1, ddof=1) / b.shape[1])
with np.errstate(divide="ignore", invalid="ignore"):
    t = m / se
    p = 2 * stats.t.sf(np.abs(t), df=len(VEH) + len(IFN) - 2)
de = pd.DataFrame({"gene": mat.index[keep], "logFC": m, "se": se, "t": t, "p": p})
de = de[np.isfinite(de.p) & (de.se > 0)].copy()
de["padj"] = stats.false_discovery_control(de.p.values)
de.sort_values("p").to_csv(os.path.join(TAB, "de_GSE197302_IFNg_vs_vehicle.csv"),
                           index=False, encoding="utf-8-sig")

with open(os.path.join(TAB, "GSE197302_validation_summary.json"), "w") as f:
    json.dump(summary, f, indent=1)

rows = []
for prog in ["IFN", "TNF"]:
    for k in [1, 2, 3, 5, 10, 20, 50]:
        s, used = score(mat, SIG[prog][:k])
        rows.append(dict(cohort="GSE197302", program=prog, k=k, k_used=used,
                         auc=roc_auc_score(labels, np.r_[s[VEH].values, s[IFN].values]),
                         delta=float(s[IFN].mean() - s[VEH].mean())))
pd.DataFrame(rows).to_csv(os.path.join(TAB, "panel_size_curve_GSE197302.csv"), index=False)

print(json.dumps(summary, indent=1))
print("top DE:", ", ".join(f"{r.gene}({r.logFC:+.2f})" for r in de.head(6).itertuples()))
