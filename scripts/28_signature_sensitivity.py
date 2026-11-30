import os, json, re, gzip
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score

ROOT = os.environ.get("MSC_PROJECT_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RAW = os.path.join(ROOT, "00_raw")
TAB = os.path.join(ROOT, "03_results", "tables")
MAP = os.path.join(ROOT, "maps", "illumina_v4_map.csv")

def robust_sig(file, n, bmin=1):
    m = pd.read_csv(os.path.join(TAB, file))
    m = m[(m.padj < 0.05) & m.sign_agree & (m.b > bmin)]
    return m.sort_values("b", ascending=False).gene.head(n).tolist()

def score(mat, genes):
    g = [x for x in genes if x in mat.index]
    sub = mat.loc[g]
    sd = sub.std(axis=1)
    g = list(sd[sd > 0].index)
    z = sub.loc[g].sub(sub.loc[g].mean(axis=1), axis=0).div(sd[g], axis=0)
    return z.mean(axis=0), len(g)

# cohort 1
d = pd.read_csv(os.path.join(RAW, "GSE165811_counts.csv.gz"), index_col=0)
d = d[~d.index.str.startswith("__")]
cb = ["X13", "X14", "X15", "X31", "X32", "X33", "X49", "X50", "X51"]
cp = ["X19", "X20", "X21", "X37", "X38", "X39", "X55", "X56", "X57"]
cnt = d[cb + cp].apply(pd.to_numeric, errors="coerce").fillna(0)
l1 = np.log2(cnt.div(cnt.sum(axis=0), axis=1) * 1e6 + 1)
g1 = (cb, cp)

# cohort 2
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
g2 = ([ctrl.loc[k, "gsm"] for k in keys], [trt.loc[k, "gsm"] for k in keys])

house = ["ACTB", "GAPDH", "TBP", "HPRT1", "RPLP0", "PPIA", "GUSB", "YWHAZ"]

rows = []
for cohort, mat, (gc, gp) in [("GSE165811", l1, g1), ("GSE131499", m2, g2)]:
    genes_list = [("IFN", "meta_IFN.csv"), ("TNF", "meta_TNF.csv")]
    for name, file in genes_list:
        for n in (20, 50, 100):
            s, used = score(mat, robust_sig(file, n))
            a = np.array([s[x] for x in gc]); b = np.array([s[x] for x in gp])
            t, p = stats.ttest_rel(b, a)
            auc = roc_auc_score(np.r_[np.zeros(len(a)), np.ones(len(b))], np.r_[a, b])
            mm = pd.read_csv(os.path.join(TAB, file)).set_index("gene")
            dh = mat
            gs = [x for x in robust_sig(file, n) if x in dh.index and x in mm.index]
            conc = float(np.mean(np.sign(mm.loc[gs, "b"]) == np.sign(dh.loc[gs].mean(axis=1) - dh.loc[gs].mean(axis=1))))
            # direction concordance using cohort mean difference
            diff = dh.loc[gs, gp].mean(axis=1) - dh.loc[gs, gc].mean(axis=1) if len(gs) else pd.Series(dtype=float)
            conc = float(np.mean(np.sign(mm.loc[gs, "b"]) == np.sign(diff))) if len(gs) else np.nan
            rows.append({"cohort": cohort, "signature": name, "n_genes": n, "n_used": used,
                         "delta": float((b - a).mean()), "paired_p": float(p), "auc": float(auc),
                         "direction_concordance": conc})
    # housekeeping control
    s, used = score(mat, house)
    a = np.array([s[x] for x in gc]); b = np.array([s[x] for x in gp])
    t, p = stats.ttest_rel(b, a)
    auc = roc_auc_score(np.r_[np.zeros(len(a)), np.ones(len(b))], np.r_[a, b])
    rows.append({"cohort": cohort, "signature": "Housekeeping", "n_genes": len(house), "n_used": used,
                 "delta": float((b - a).mean()), "paired_p": float(p), "auc": float(auc),
                 "direction_concordance": np.nan})

out = pd.DataFrame(rows)
out.to_csv(os.path.join(TAB, "signature_sensitivity.csv"), index=False, encoding="utf-8-sig")
print(out.round(3).to_string(index=False))
