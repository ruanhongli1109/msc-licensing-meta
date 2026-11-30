import os, json
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score

ROOT = os.environ.get("MSC_PROJECT_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RAW = os.path.join(ROOT, "00_raw")
TAB = os.path.join(ROOT, "03_results", "tables")

cnt = pd.read_csv(os.path.join(RAW, "GSE244404_raw_counts.txt.gz"), sep="\t", index_col=0)
mp = pd.read_csv(os.path.join(RAW, "GSE224190_gene_FPKM.txt.gz"), sep="\t").set_index("id")["Symbol"].dropna()
cnt["symbol"] = cnt.index.map(mp)
cnt = cnt.dropna(subset=["symbol"]).groupby("symbol").mean(numeric_only=True)
logcpm = np.log2(cnt.div(cnt.sum(axis=0), axis=1) * 1e6 + 1)

ctrl = ["I11533", "I11535", "I11547", "I11549"]   # untreated control 24h/72h
prim = ["I11534", "I11536", "I11548", "I11550"]   # untreated inflam 24h/72h

def robust_sig(file, n=50, bmin=1):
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

res = {}
for name, file in [("IFN", "meta_IFN.csv"), ("TNF", "meta_TNF.csv")]:
    genes = robust_sig(file)
    s, used = score(logcpm, genes)
    a = np.array([s[c] for c in ctrl]); b = np.array([s[p] for p in prim])
    t, p = stats.ttest_rel(b, a)
    auc = roc_auc_score(np.r_[np.zeros(4), np.ones(4)], np.r_[a, b])
    res[name] = {"n_pairs": 4, "n_used": used, "delta": float((b - a).mean()),
                 "paired_t": float(t), "paired_p": float(p), "auc": float(auc),
                 "mean_ctrl": float(a.mean()), "mean_primed": float(b.mean())}
    print(f"{name}: used {used}, delta={(b-a).mean():.2f}, t={t:.2f}, P={p:.3f}, AUC={auc:.3f}")

# gene-level concordance
a = np.column_stack([logcpm[c] for c in ctrl]); b = np.column_stack([logcpm[p] for p in prim])
keep = (a.mean(axis=1) > 1) | (b.mean(axis=1) > 1)
a, b = a[keep], b[keep]
diff = b - a
mfc = diff.mean(axis=1)
se = diff.std(axis=1, ddof=1) / 2
de = pd.DataFrame({"gene": logcpm.index[keep], "logFC": mfc, "se": se})
de.to_csv(os.path.join(TAB, "de_GSE244404_inflam_vs_ctrl.csv"), index=False, encoding="utf-8-sig")
mi = pd.read_csv(os.path.join(TAB, "meta_IFN.csv")).set_index("gene")
mt = pd.read_csv(os.path.join(TAB, "meta_TNF.csv")).set_index("gene")
dh = de.set_index("gene")
for name, mm in [("IFN", mi), ("TNF", mt)]:
    genes = robust_sig("meta_IFN.csv" if name == "IFN" else "meta_TNF.csv")
    g = [x for x in genes if x in dh.index and x in mm.index]
    rho, pv = stats.spearmanr(mm.loc[g, "b"], dh.loc[g, "logFC"]) if len(g) > 2 else (np.nan, np.nan)
    conc = float(np.mean(np.sign(mm.loc[g, "b"]) == np.sign(dh.loc[g, "logFC"]))) if g else np.nan
    res[name].update({"spearman": float(rho), "spearman_p": float(pv),
                      "direction_concordance": conc, "n_compared": len(g)})
    print(f"{name} concordance: n={len(g)}, rho={rho:.2f}, same direction={conc:.0%}")

with open(os.path.join(TAB, "GSE244404_validation_summary.json"), "w", encoding="utf-8") as f:
    json.dump(res, f, ensure_ascii=False, indent=1)
print("done")
