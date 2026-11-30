import gzip, io, os, re, tarfile, zlib
import numpy as np
import pandas as pd
from scipy import stats

ROOT = os.environ.get("MSC_PROJECT_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RAW = os.path.join(ROOT, "00_raw")
TAB = os.path.join(ROOT, "03_results", "tables")

def gunzip_bytes(d):
    z = zlib.decompressobj(31)
    return z.decompress(d) + z.flush()

sym = pd.read_csv(os.path.join(RAW, "GSE224190_gene_FPKM.txt.gz"), sep="\t").set_index("id")["Symbol"].dropna()

rows = {}
with tarfile.open(os.path.join(RAW, "GSE348230_RAW.tar")) as t:
    for m in t.getmembers():
        if not m.name.endswith(".genes.results.gz"):
            continue
        raw = gunzip_bytes(t.extractfile(m).read())
        d = pd.read_csv(io.BytesIO(raw), sep="\t")
        d = d.drop_duplicates("gene_id")
        print(m.name, "行数:", len(d))
        if len(d) < 50000:
            print("   -> 文件不完整，跳过该样本")
            continue
        base = m.name.replace(".genes.results.gz", "")
        rows[base] = d.set_index("gene_id")["TPM"]

rna = pd.DataFrame(rows)
rna = rna[~rna.index.duplicated()]

naive_cols = {re.search(r"rep(\d)", c).group(1): c for c in rna.columns if "Naive" in c}
stim_cols = {re.search(r"rep(\d)", c).group(1): c for c in rna.columns if "Stim" in c}
pairs = [(stim_cols[r], naive_cols[r]) for r in sorted(stim_cols) if r in naive_cols]
print("配对数:", pairs)

logm = np.log2(rna + 1)
a = np.column_stack([logm[c] for c, _ in pairs])
b = np.column_stack([logm[c] for _, c in pairs])
keep = (a.mean(axis=1) > 1) | (b.mean(axis=1) > 1)
a, b = a[keep], b[keep]
diff = a - b
n = diff.shape[1]
mean_diff = diff.mean(axis=1)
se = diff.std(axis=1, ddof=1) / np.sqrt(n)
t = mean_diff / se
p = 2 * stats.t.sf(np.abs(t), df=n - 1)
res = pd.DataFrame({"gene": logm.index[keep], "logFC": mean_diff, "se": se,
                    "t": t, "p": p, "n_pairs": n})
res["padj"] = stats.false_discovery_control(res["p"].values)
res = res.sort_values("p")
res.to_csv(os.path.join(TAB, "de_GSE348230_IFNg_stim_vs_naive.csv"), index=False, encoding="utf-8-sig")
print("[saved]", len(res), "基因 | top:",
      ", ".join(res.head(5).apply(lambda r: f"{r.gene}({r.logFC:+.2f})", axis=1)))
key = ["IDO1", "CXCL9", "CXCL10", "CXCL11", "CD274", "TNFAIP6", "HLA-DRA", "ICAM1"]
print(res.set_index("gene").reindex(key)[["logFC", "p"]].round(3).to_string())
