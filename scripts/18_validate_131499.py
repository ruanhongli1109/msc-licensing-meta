import os, json, re
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score

ROOT = os.environ.get("MSC_PROJECT_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RAW = os.path.join(ROOT, "00_raw")
TAB = os.path.join(ROOT, "03_results", "tables")
MAP = os.path.join(ROOT, "maps", "illumina_v4_map.csv")

mat = pd.read_csv(os.path.join(RAW, "GSE131499_series_matrix.txt.gz"), sep="\t", comment="!", index_col=0)
mat = mat.apply(pd.to_numeric, errors="coerce")
print("矩阵:", mat.shape)

mp = pd.read_csv(MAP).dropna(subset=["SYMBOL"]).drop_duplicates("PROBEID").set_index("PROBEID")["SYMBOL"]
mat["symbol"] = mat.index.map(mp)
mat = mat.dropna(subset=["symbol"]).groupby("symbol").mean()
print("基因:", mat.shape)

# 样本标签
import gzip
titles = None; treat = None
with gzip.open(os.path.join(RAW, "GSE131499_series_matrix.txt.gz"), "rt", errors="replace") as f:
    for line in f:
        if line.startswith("!Sample_title"):
            titles = [x.strip().strip('"') for x in line.rstrip("\n").split("\t")[1:]]
        elif line.startswith("!Sample_characteristics_ch1") and "treatment:" in line:
            treat = [x.strip().strip('"').split(":", 1)[1].strip() for x in line.rstrip("\n").split("\t")[1:]]
assert titles is not None and treat is not None and len(titles) == mat.shape[1]

info = pd.DataFrame({"gsm": mat.columns, "title": titles, "treatment": treat})
info["prefix"] = [t.split(" (")[0] for t in titles]
info["rep"] = [re.search(r"(\d)\)$", t).group(1) for t in titles]
info["paired_key"] = info.prefix + "_" + info.rep
print(info.groupby(["treatment"]).size().to_string())
print("配对数:", info[info.treatment == "IFNG-treated"].shape[0])

def robust_sig(file, n=50, bmin=1):
    m = pd.read_csv(os.path.join(TAB, file))
    m = m[(m.padj < 0.05) & m.sign_agree & (m.b > bmin)]
    return m.sort_values("b", ascending=False).gene.head(n).tolist()

sig_ifn = robust_sig("meta_IFN.csv")
sig_tnf = robust_sig("meta_TNF.csv")

def score(mat, genes):
    g = [x for x in genes if x in mat.index]
    sub = mat.loc[g]
    sd = sub.std(axis=1)
    g = list(sd[sd > 0].index)
    z = sub.loc[g].sub(sub.loc[g].mean(axis=1), axis=0).div(sd[g], axis=0)
    return z.mean(axis=0), len(g)

ctrl = info[info.treatment.str.contains("control")].set_index("paired_key")
trt = info[info.treatment.str.contains("IFNG")].set_index("paired_key")
keys = [k for k in trt.index if k in ctrl.index]
print("used pairs:", len(keys))

res = {}
for name, genes in [("IFN", sig_ifn), ("TNF", sig_tnf)]:
    s, used = score(mat, genes)
    a = np.array([s[ctrl.loc[k, "gsm"]] for k in keys])
    b = np.array([s[trt.loc[k, "gsm"]] for k in keys])
    t, p = stats.ttest_rel(b, a)
    s_all = np.array([s[ctrl.loc[k, "gsm"]] for k in keys] + [s[trt.loc[k, "gsm"]] for k in keys])
    auc = roc_auc_score(np.r_[np.zeros(len(keys)), np.ones(len(keys))], s_all)
    res[name] = {"n_genes": len(genes), "n_used": used, "n_pairs": len(keys),
                 "mean_ctrl": float(a.mean()), "mean_treated": float(b.mean()),
                 "delta": float((b - a).mean()), "paired_t": float(t), "paired_p": float(p),
                 "auc": float(auc)}
    print(f"{name}: used {used}, delta {(b-a).mean():.2f}, t={t:.1f}, P={p:.1e}, AUC={auc:.3f}")

# 留出集 DE
a = np.column_stack([mat[c] for c in ctrl.loc[keys, "gsm"]])
b = np.column_stack([mat[c] for c in trt.loc[keys, "gsm"]])
keep = (a.mean(axis=1) > 1) | (b.mean(axis=1) > 1)
a, b = a[keep], b[keep]
diff = b - a
n = diff.shape[1]
mfc = diff.mean(axis=1)
se = diff.std(axis=1, ddof=1) / np.sqrt(n)
with np.errstate(divide="ignore", invalid="ignore"):
    t = mfc / se
    p = 2 * stats.t.sf(np.abs(t), df=n - 1)
de = pd.DataFrame({"gene": mat.index[keep], "logFC": mfc, "se": se, "t": t, "p": p})
de.to_csv(os.path.join(TAB, "de_GSE131499_IFNg_vs_ctrl.csv"), index=False, encoding="utf-8-sig")

mi = pd.read_csv(os.path.join(TAB, "meta_IFN.csv")).set_index("gene")
mt = pd.read_csv(os.path.join(TAB, "meta_TNF.csv")).set_index("gene")
dh = de.set_index("gene")
for name, mm, genes in [("IFN", mi, sig_ifn), ("TNF", mt, sig_tnf)]:
    g = [x for x in genes if x in dh.index and x in mm.index]
    rho, pv = stats.spearmanr(mm.loc[g, "b"], dh.loc[g, "logFC"])
    conc = float(np.mean(np.sign(mm.loc[g, "b"]) == np.sign(dh.loc[g, "logFC"])))
    res[name].update({"spearman": float(rho), "spearman_p": float(pv),
                      "direction_concordance": conc, "n_compared": len(g)})
    print(f"{name} concordance: n={len(g)}, rho={rho:.3f}, P={pv:.1e}, same direction={conc:.1%}")

with open(os.path.join(TAB, "GSE131499_validation_summary.json"), "w", encoding="utf-8") as f:
    json.dump(res, f, ensure_ascii=False, indent=1)
print("done")
