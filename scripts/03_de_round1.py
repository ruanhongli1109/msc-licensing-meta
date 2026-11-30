import gzip, os, re, tarfile
import numpy as np
import pandas as pd
from scipy import stats

ROOT = os.environ.get("MSC_PROJECT_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RAW = os.path.join(ROOT, "00_raw")
TAB = os.path.join(ROOT, "03_results", "tables")
os.makedirs(TAB, exist_ok=True)

def log2cpm(counts_df):
    lib = counts_df.sum(axis=0)
    cpm = counts_df.div(lib, axis=1) * 1e6
    return np.log2(cpm + 1)

def paired_de(mat, group_a, group_b, pairs, min_expr=1):
    """mat: genes x samples (log2). groups: boolean masks. pairs: list of (a_col,b_col)."""
    a = np.column_stack([mat[c] for c, _ in pairs])
    b = np.column_stack([mat[c] for _, c in pairs])
    keep = (a.mean(axis=1) > min_expr) | (b.mean(axis=1) > min_expr)
    a, b = a[keep], b[keep]
    diff = a - b
    n = diff.shape[1]
    mean_diff = diff.mean(axis=1)
    se = diff.std(axis=1, ddof=1) / np.sqrt(n)
    with np.errstate(divide="ignore", invalid="ignore"):
        t = mean_diff / se
    p = 2 * stats.t.sf(np.abs(t), df=n - 1)
    res = pd.DataFrame({"gene": mat.index[keep], "logFC": mean_diff,
                        "se": se, "t": t, "p": p, "n_pairs": n})
    return res

def save(res, name):
    res = res.sort_values("p")
    res["padj"] = stats.false_discovery_control(res["p"].values) if hasattr(stats, "false_discovery_control") else res["p"]
    out = os.path.join(TAB, name + ".csv")
    res.to_csv(out, index=False, encoding="utf-8-sig")
    print(f"[saved] {name}: {len(res)} genes | top: " +
          ", ".join(res.head(5).apply(lambda r: f"{r.gene}({r.logFC:+.2f})", axis=1)))
    return res

# ---------- GSE291956 ----------
g = pd.read_csv(os.path.join(RAW, "GSE291956_count_matrix.tsv.gz"), sep="\t").set_index("gene_name")
meta = []
for c in g.columns:
    m = re.search(r"Donor (\d+), (\w+), Passage (\d+)", c)
    meta.append({"col": c, "donor": m.group(1), "cond": m.group(2), "passage": int(m.group(3))})
meta = pd.DataFrame(meta)
# 技术重复先平均
meta["key"] = meta.donor + "_" + meta.cond + "_P" + meta.passage.astype(str)
g2 = g.T.groupby(meta.key.values).mean().T
key_meta = meta.drop_duplicates("key").set_index("key")
logcpm = log2cpm(g2)
logcpm = logcpm[~logcpm.index.duplicated()]
for cond in ("INFy_24h", "INFy_C"):
    pairs = []
    for (d, p), sub in key_meta.groupby(["donor", "passage"]):
        pairs.append((f"{d}_{cond}_P{p}", f"{d}_DMEM_P{p}"))
    res = paired_de(logcpm, None, None, pairs)
    save(res, f"de_GSE291956_{cond}_vs_DMEM")

# ---------- GSE224190 ----------
f = pd.read_csv(os.path.join(RAW, "GSE224190_gene_FPKM.txt.gz"), sep="\t")
sym = f.set_index("id")["Symbol"].dropna()
expr = f.set_index("Symbol").drop(columns=["id"])
expr = expr[~expr.index.duplicated()]
logm = np.log2(expr + 1)
pairs = [(f"primed-{i}_fpkm", f"ctrl-{i}_fpkm") for i in (1, 2, 3)]
save(paired_de(logm, None, None, pairs), "de_GSE224190_primed_vs_ctrl")

# ---------- GSE284785 ----------
x = pd.read_excel(os.path.join(RAW, "GSE284785_gene_counts.xlsx"))
x.columns = [str(c) for c in x.columns]
sym_col = [c for c in x.columns if "Symbol" in c][0]
cnt_cols = [c for c in x.columns if "Read Count" in c or "rep" in c]
cnt = x.set_index(sym_col)[cnt_cols]
cnt.index = cnt.index.astype(str).str.strip("'")
cnt = cnt[~cnt.index.duplicated()]
rename = {}
for c in cnt.columns:
    m = re.search(r"rep\s*(\d)", c)
    i = m.group(1) if m else "?"
    rename[c] = ("NC" if "NC" in c else "TNF") + i
cnt = cnt.rename(columns=rename)
logcpm = log2cpm(cnt.astype(float))
pairs = [(f"TNF{i}", f"NC{i}") for i in (1, 2, 3)]
save(paired_de(logcpm, None, None, pairs), "de_GSE284785_TNF_vs_NC")

# ---------- GSE348230 ----------
rows = {}
with tarfile.open(os.path.join(RAW, "GSE348230_RAW.tar")) as t:
    for m in t.getmembers():
        if not m.name.endswith(".genes.results.gz"):
            continue
        opener = gzip.GzipFile(fileobj=t.extractfile(m))
        d = pd.read_csv(opener, sep="\t")
        base = m.name.replace(".genes.results.gz", "")
        rows[base] = d.set_index("gene_id")["TPM"]
rna = pd.DataFrame(rows)
rna = rna.rename(index=lambda s: s.split(".")[0])
rna["symbol"] = rna.index.map(sym)
rna = rna.dropna(subset=["symbol"]).groupby("symbol").mean()
# 直接用列名配对
pairs = []
for c in rna.columns:
    if "Stim" in c:
        naive = c.replace("Stim", "Naive")
        if naive in rna.columns:
            pairs.append((c, naive))
logm = np.log2(rna + 1)
save(paired_de(logm, None, None, pairs), "de_GSE348230_IFNg_stim_vs_naive")

print("完成，结果在", TAB)
