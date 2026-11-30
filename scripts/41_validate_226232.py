#!/usr/bin/env python3
"""Single-agent TNF-alpha supportive cohort: GSE226232 ADSC, control vs TNF-alpha 5 ng/mL.

Input: GSE226232_Expression_Gene.xlsx (GEO supplementary, FPKM; header on row 9).
Columns: 0ng-ml-1..3 (control), 5ng-ml-1..3 (TNF-alpha-activated).
"""
import json
import os
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score

ROOT = os.environ.get("MSC_PROJECT_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TAB = os.path.join(ROOT, "03_results", "tables")
IN = os.path.join(ROOT, "00_raw", "GSE226232_Expression_Gene.xlsx")

df = pd.read_excel(IN, header=8).dropna(subset=["Gene_Name"])
cols = ["0ng-ml-1", "0ng-ml-2", "0ng-ml-3", "5ng-ml-1", "5ng-ml-2", "5ng-ml-3"]
mat = df.set_index("Gene_Name")[cols].apply(pd.to_numeric, errors="coerce")
mat = np.log2(mat + 1)


def rank(f, n=50):
    m = pd.read_csv(os.path.join(TAB, f))
    m = m[(m.padj < 0.05) & m.sign_agree & (m.b > 1)]
    return m.sort_values("b", ascending=False).gene.head(n).tolist()


SIG = {"IFN": rank("meta_IFN.csv"), "TNF": rank("meta_TNF.csv")}
CTRL = cols[:3]
TNF = cols[3:]


def score(mat, genes):
    g = [x for x in genes if x in mat.index]
    sub = mat.loc[g]
    sd = sub.std(axis=1)
    g = list(sd[sd > 0].index)
    z = sub.loc[g].sub(sub.loc[g].mean(axis=1), axis=0).div(sd.loc[g], axis=0)
    return z.mean(axis=0), len(g)


labels = np.r_[np.zeros(len(CTRL)), np.ones(len(TNF))]
summary = {}
for prog in ["IFN", "TNF"]:
    s, used = score(mat, SIG[prog])
    a, b = s[CTRL].values, s[TNF].values
    t, p = stats.ttest_ind(b, a, equal_var=False)
    meta = pd.read_csv(os.path.join(TAB, f"meta_{prog}.csv")).set_index("gene")
    g = [x for x in SIG[prog] if x in mat.index]
    d = mat.loc[g, TNF].mean(axis=1) - mat.loc[g, CTRL].mean(axis=1)
    summary[prog] = dict(n_genes=50, n_used=used,
                         mean_control=float(a.mean()), mean_tnf=float(b.mean()),
                         delta=float(b.mean() - a.mean()),
                         auc=float(roc_auc_score(labels, np.r_[a, b])),
                         welch_p=float(p),
                         direction_concordance=float((np.sign(d) == np.sign(meta.loc[g, "b"])).mean()),
                         n_compared=len(g))

# DE (Welch)
a = mat[CTRL].values
b = mat[TNF].values
keep = (a.mean(axis=1) > 1) | (b.mean(axis=1) > 1)
a, b = a[keep], b[keep]
m = b.mean(axis=1) - a.mean(axis=1)
se = np.sqrt(a.var(axis=1, ddof=1) / a.shape[1] + b.var(axis=1, ddof=1) / b.shape[1])
with np.errstate(divide="ignore", invalid="ignore"):
    t = m / se
    p = 2 * stats.t.sf(np.abs(t), df=len(CTRL) + len(TNF) - 2)
de = pd.DataFrame({"gene": mat.index[keep], "logFC": m, "se": se, "t": t, "p": p})
de = de[np.isfinite(de.p) & (de.se > 0)].copy()
de["padj"] = stats.false_discovery_control(de.p.values)
de.sort_values("p").to_csv(os.path.join(TAB, "de_GSE226232_TNFa_vs_control.csv"),
                           index=False, encoding="utf-8-sig")

with open(os.path.join(TAB, "GSE226232_validation_summary.json"), "w") as f:
    json.dump(summary, f, indent=1)

rows = []
for prog in ["IFN", "TNF"]:
    for k in [1, 2, 3, 5, 10, 20, 50]:
        s, used = score(mat, SIG[prog][:k])
        rows.append(dict(cohort="GSE226232", program=prog, k=k, k_used=used,
                         auc=roc_auc_score(labels, np.r_[s[CTRL].values, s[TNF].values]),
                         delta=float(s[TNF].mean() - s[CTRL].mean())))
pd.DataFrame(rows).to_csv(os.path.join(TAB, "panel_size_curve_GSE226232.csv"), index=False)

print(json.dumps(summary, indent=1))
