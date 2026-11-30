import gzip, os, re
import numpy as np
import pandas as pd
from scipy import stats

ROOT = os.environ.get("MSC_PROJECT_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RAW = os.path.join(ROOT, "00_raw")
META = os.path.join(ROOT, "02_meta")
TAB = os.path.join(ROOT, "03_results", "tables")

def load_series(gse):
    mat = pd.read_csv(os.path.join(RAW, f"{gse}_series_matrix.txt.gz"), sep="\t",
                      comment="!", index_col=0)
    return mat.apply(pd.to_numeric, errors="coerce")

def collapse(mat, map_csv):
    mp = pd.read_csv(map_csv, encoding="utf-8-sig").set_index("PROBEID")["SYMBOL"].dropna()
    mat = mat.copy()
    mat["symbol"] = mat.index.map(mp)
    mat = mat.dropna(subset=["symbol"])
    return mat.groupby("symbol").mean()

def de_unpaired(mat, group_a, group_b):
    a = mat[group_a].values
    b = mat[group_b].values
    keep = (a.mean(axis=1) > 1) | (b.mean(axis=1) > 1)
    a, b = a[keep], b[keep]
    m = a.mean(axis=1) - b.mean(axis=1)
    se = np.sqrt(a.var(axis=1, ddof=1) / a.shape[1] + b.var(axis=1, ddof=1) / b.shape[1])
    with np.errstate(divide="ignore", invalid="ignore"):
        t = m / se
        p = 2 * stats.t.sf(np.abs(t), df=len(group_a) + len(group_b) - 2)
    res = pd.DataFrame({"gene": mat.index[keep], "logFC": m, "se": se, "t": t, "p": p,
                        "n_a": len(group_a), "n_b": len(group_b)})
    res = res[np.isfinite(res["p"]) & (res["se"] > 0)].copy()
    res["padj"] = stats.false_discovery_control(res["p"].values)
    return res.sort_values("p")

def de_paired(mat, pairs):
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

def save(res, name):
    res.to_csv(os.path.join(TAB, name + ".csv"), index=False, encoding="utf-8-sig")
    top = ", ".join(res.head(5).apply(lambda r: f"{r.gene}({r.logFC:+.2f})", axis=1))
    print(f"[saved] {name}: {len(res)} genes | {top}")

# ---------- GSE77814 ----------
m = load_series("GSE77814")
m = collapse(m, os.path.join(ROOT, "maps", "GPL13497_map.csv"))
meta = pd.read_csv(os.path.join(META, "GSE77814_samples.csv"), encoding="utf-8-sig")
meta["gsm"] = meta["gsm"]
mat_cols = list(m.columns)
assert list(meta["gsm"]) == mat_cols, "列顺序不一致"
titles = meta["sample_title"].tolist()
ctrl = [g for g, t in zip(mat_cols, titles) if t.startswith("BMSC control")]
ifn = [g for g, t in zip(mat_cols, titles) if t.startswith("IFNg ")]
tnf = [g for g, t in zip(mat_cols, titles) if t.startswith("TNFa ")]
combo = [g for g, t in zip(mat_cols, titles) if t.startswith("IFNg+TNFa")]
print("GSE77814 分组:", len(ctrl), len(ifn), len(tnf), len(combo))
save(de_unpaired(m, ifn, ctrl), "de_GSE77814_IFNg_vs_control")
save(de_unpaired(m, tnf, ctrl), "de_GSE77814_TNFa_vs_control")
save(de_unpaired(m, combo, ctrl), "de_GSE77814_IFNgTNFa_vs_control")

# ---------- GSE122091 ----------
if not os.path.exists(os.path.join(META, "GPL20115_map.csv")):
    print("GPL20115 注释缺失，跳过 GSE122091")
    raise SystemExit
m2 = load_series("GSE122091")
m2 = collapse(m2, os.path.join(META, "GPL20115_map.csv"))
meta2 = pd.read_csv(os.path.join(META, "GSE122091_samples.csv"), encoding="utf-8-sig")
assert list(meta2["gsm"]) == list(m2.columns), "列顺序不一致"
titles2 = meta2["sample_title"].tolist()
d0 = {re.search(r"Day0-(\d)", t).group(1): g for g, t in zip(m2.columns, titles2) if t.startswith("Day0")}
d1 = {re.search(r"Day1-(\d)", t).group(1): g for g, t in zip(m2.columns, titles2) if t.startswith("Day1")}
d3 = {re.search(r"Day3-(\d)", t).group(1): g for g, t in zip(m2.columns, titles2) if t.startswith("Day3")}
save(de_paired(m2, [(d1[r], d0[r]) for r in d0]), "de_GSE122091_IFNg_day1_vs_day0")
save(de_paired(m2, [(d3[r], d0[r]) for r in d0]), "de_GSE122091_IFNg_day3_vs_day0")
