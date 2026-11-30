import os, re
import numpy as np
import pandas as pd
from scipy import stats

ROOT = os.environ.get("MSC_PROJECT_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RAW = os.path.join(ROOT, "00_raw")
TAB = os.path.join(ROOT, "03_results", "tables")
META = os.path.join(ROOT, "02_meta")

mp = pd.read_csv(os.path.join(RAW, "GSE224190_gene_FPKM.txt.gz"), sep="\t").set_index("id")["Symbol"].dropna()

cnt = pd.read_csv(os.path.join(RAW, "GSE269628_raw_counts.txt.gz"), sep="\t", index_col=0)
cnt.index = cnt.index.str.strip('"')
cnt.columns = cnt.columns.str.strip('"')
cnt["symbol"] = cnt.index.map(mp)
cnt = cnt.dropna(subset=["symbol"]).groupby("symbol").mean(numeric_only=True)
logcpm = np.log2(cnt.div(cnt.sum(axis=0), axis=1) * 1e6 + 1)

# 列名 I115xx -> 样本号 5xx
sample_no = {c: str(int(c[1:]) - 11000) for c in logcpm.columns}

meta = pd.read_csv(os.path.join(META, "GSE269628_samples.csv"), encoding="utf-8-sig")
meta["sample_no"] = meta["sample_title"].str.split("_").str[0]
meta["cond"] = meta["sample_title"].str.split("_").str[1]
meta["time"] = meta["sample_title"].str.split("_").str[2]
meta["individual"] = meta["individual"].astype(str)
info = meta.set_index("sample_no")

print("映射核对（样本号 -> 标题）:")
for c in logcpm.columns:
    no = sample_no[c]
    print(f"  {c} -> {no}: {info.loc[no, 'sample_title']}")

print("\n标志基因 log2CPM（列=样本号）:")
markers = ["IDO1", "CXCL9", "CXCL10", "CXCL11", "CD274", "HLA-DRA", "FOS", "EGR1"]
sub = logcpm.loc[markers]
sub.columns = [sample_no[c] for c in sub.columns]
print(sub.round(1).to_string())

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

for cond, name in [("Cytokine", "cytokine"), ("OxLDL", "oxLDL")]:
    pairs = []
    for (ind, t), subset in info.groupby(["individual", "time"]):
        cond_sample = subset.index[subset["cond"] == cond].tolist()
        ctrl_sample = subset.index[subset["cond"] == "Control"].tolist()
        if len(cond_sample) == 1 and len(ctrl_sample) == 1:
            a = [c for c, s in sample_no.items() if s == cond_sample[0]][0]
            b = [c for c, s in sample_no.items() if s == ctrl_sample[0]][0]
            pairs.append((a, b))
    res = paired_de(logcpm, pairs)
    res.to_csv(os.path.join(TAB, f"de_GSE269628_{name}_vs_control.csv"), index=False, encoding="utf-8-sig")
    top = ", ".join(res.head(5).apply(lambda r: f"{r.gene}({r.logFC:+.2f})", axis=1))
    print(f"\n[saved] {name} vs control: {len(res)} 基因, {len(pairs)} 对 | {top}")
    key = ["IDO1", "CXCL9", "CXCL10", "CXCL11", "CD274", "HLA-DRA", "ICAM1", "CXCL8", "IL6"]
    print(res.set_index("gene").reindex(key)[["logFC", "p"]].round(2).to_string())
