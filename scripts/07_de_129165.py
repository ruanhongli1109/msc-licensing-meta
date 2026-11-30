import gzip, os, re
import numpy as np
import pandas as pd
from scipy import stats

ROOT = os.environ.get("MSC_PROJECT_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RAW = os.path.join(ROOT, "00_raw")
TAB = os.path.join(ROOT, "03_results", "tables")
META = os.path.join(ROOT, "02_meta")
MAP = os.path.join(ROOT, "maps", "hgu133a2_map.csv")

# 探针注释
mp = pd.read_csv(MAP)
mp = mp.dropna(subset=["SYMBOL"]).drop_duplicates("PROBEID").set_index("PROBEID")["SYMBOL"]

# 表达矩阵（series matrix，已 log2 归一化）
mat = pd.read_csv(os.path.join(RAW, "GSE129165_series_matrix.txt.gz"), sep="\t",
                  comment="!", index_col=0)
mat = mat.apply(pd.to_numeric, errors="coerce")
print("矩阵:", mat.shape)

# 样本元数据
s = pd.read_csv(os.path.join(META, "GSE129165_samples.csv"), encoding="utf-8-sig")
titles = s["sample_title"].tolist()
gsms = s["gsm"].tolist()
assert list(mat.columns) == gsms, "列顺序与 manifest 不一致"
s["tissue"] = [t.split(",")[0] for t in titles]
s["rep"] = [re.search(r"rep(\d)", t).group(1) for t in titles]
conds = []
for t in titles:
    if "resting" in t:
        conds.append("resting")
    elif "IFN" in t:
        conds.append("IFNg")
    elif "TNF" in t:
        conds.append("TNFa")
    elif "IL-1" in t:
        conds.append("IL1b")
    else:
        conds.append("?")
s["cond"] = conds
print(s.groupby(["tissue", "cond"]).size().to_string())

# 探针压到基因
mat["symbol"] = mat.index.map(mp)
mat = mat.dropna(subset=["symbol"])
mat = mat.groupby("symbol").mean()
print("基因数:", mat.shape[0])

def paired_de(mat, pairs):
    a = np.column_stack([mat[c] for c, _ in pairs])
    b = np.column_stack([mat[c] for _, c in pairs])
    keep = (a.mean(axis=1) > 1) | (b.mean(axis=1) > 1)
    a, b = a[keep], b[keep]
    d = a - b
    n = d.shape[1]
    m = d.mean(axis=1)
    se = d.std(axis=1, ddof=1) / np.sqrt(n)
    with np.errstate(divide="ignore", invalid="ignore"):
        t = m / se
        p = 2 * stats.t.sf(np.abs(t), df=n - 1)
    res = pd.DataFrame({"gene": mat.index[keep], "logFC": m, "se": se, "t": t, "p": p, "n_pairs": n})
    res = res[np.isfinite(res["p"]) & (res["se"] > 0)].copy()
    res["padj"] = stats.false_discovery_control(res["p"].values)
    return res.sort_values("p")

for cond, name in [("IFNg", "IFNg"), ("TNFa", "TNFa"), ("IL1b", "IL1b")]:
    pairs = []
    for (tissue, rep), sub in s.groupby(["tissue", "rep"]):
        primed = sub.loc[sub.cond == cond, "gsm"]
        rest = sub.loc[sub.cond == "resting", "gsm"]
        if len(primed) == 1 and len(rest) == 1:
            pairs.append((primed.iloc[0], rest.iloc[0]))
    res = paired_de(mat, pairs)
    res.to_csv(os.path.join(TAB, f"de_GSE129165_{name}_vs_resting.csv"), index=False, encoding="utf-8-sig")
    top = ", ".join(res.head(5).apply(lambda r: f"{r.gene}({r.logFC:+.2f})", axis=1))
    print(f"[saved] GSE129165 {name}: {len(res)} 基因, {len(pairs)} 对 | {top}")

res = pd.read_csv(os.path.join(TAB, "de_GSE129165_IFNg_vs_resting.csv")).set_index("gene")
key = ["IDO1", "CXCL9", "CXCL10", "CXCL11", "CD274", "TNFAIP6", "HLA-DRA", "ICAM1"]
print("\nIFN-γ 关键基因:")
print(res.reindex(key)[["logFC", "p"]].round(3).to_string())
