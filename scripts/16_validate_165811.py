import os, json
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score

ROOT = os.environ.get("MSC_PROJECT_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RAW = os.path.join(ROOT, "00_raw")
TAB = os.path.join(ROOT, "03_results", "tables")

d = pd.read_csv(os.path.join(RAW, "GSE165811_counts.csv.gz"), index_col=0)
d = d[~d.index.str.startswith("__")]
cols_blank = ["X13", "X14", "X15", "X31", "X32", "X33", "X49", "X50", "X51"]
cols_prim = ["X19", "X20", "X21", "X37", "X38", "X39", "X55", "X56", "X57"]
counts = d[cols_blank + cols_prim].apply(pd.to_numeric, errors="coerce").fillna(0)
logcpm = np.log2(counts.div(counts.sum(axis=0), axis=1) * 1e6 + 1)

def robust_sig(file, n=50, bmin=1):
    m = pd.read_csv(os.path.join(TAB, file))
    m = m[(m.padj < 0.05) & m.sign_agree & (m.b > bmin)]
    return m.sort_values("b", ascending=False).gene.head(n).tolist()

sig_ifn = robust_sig("meta_IFN.csv", 50)
sig_tnf = robust_sig("meta_TNF.csv", 50)
sig_comb = list(dict.fromkeys(robust_sig("meta_IFN.csv", 25) + robust_sig("meta_TNF.csv", 25)))

def score(mat, genes):
    g = [x for x in genes if x in mat.index]
    sub = mat.loc[g]
    sd = sub.std(axis=1)
    g = sd[sd > 0].index
    z = sub.loc[g].sub(sub.loc[g].mean(axis=1), axis=0).div(sd.loc[g], axis=0)
    return z.mean(axis=0), g

res = {}
for name, genes in [("IFN", sig_ifn), ("TNF", sig_tnf), ("COMBINED", sig_comb)]:
    s, used = score(logcpm, genes)
    a = s[cols_blank].values
    b = s[cols_prim].values
    t, p = stats.ttest_rel(b, a)
    labels = np.r_[np.zeros(9), np.ones(9)]
    auc = roc_auc_score(labels, s[cols_blank + cols_prim].values)
    res[name] = {"n_genes": len(genes), "n_used": len(used),
                 "mean_blank": float(a.mean()), "mean_primed": float(b.mean()),
                 "delta": float((b - a).mean()), "paired_t": float(t), "paired_p": float(p),
                 "auc": float(auc)}
    print(f"{name}: used {len(used)} genes | blank {a.mean():.2f} vs primed {b.mean():.2f} "
          f"| delta {(b-a).mean():.2f} | paired t={t:.1f}, P={p:.1e} | AUC={auc:.3f}")

# holdout DE (paired)
x = logcpm.values
a = np.column_stack([logcpm[c] for c in cols_blank])
b = np.column_stack([logcpm[c] for c in cols_prim])
keep = (a.mean(axis=1) > 1) | (b.mean(axis=1) > 1)
a, b = a[keep], b[keep]
diff = b - a
n = diff.shape[1]
m = diff.mean(axis=1)
se = diff.std(axis=1, ddof=1) / np.sqrt(n)
t = m / se
p = 2 * stats.t.sf(np.abs(t), df=n - 1)
de = pd.DataFrame({"gene": logcpm.index[keep], "logFC": m, "se": se, "t": t, "p": p})
de.to_csv(os.path.join(TAB, "de_GSE165811_cytokine_vs_blank.csv"), index=False, encoding="utf-8-sig")

# 一致性：发现集 meta vs 留出集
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

# 置换检验（合并签名）
base, _ = score(logcpm, sig_comb)
obs_auc = res["COMBINED"]["auc"]
shared = [g for g in logcpm.index if g in mi.index and g in mt.index]
shared = [g for g in shared if logcpm.loc[g].std() > 0]
rng = np.random.default_rng(1)
null = []
for _ in range(2000):
    gs = rng.choice(shared, size=min(len(sig_comb), len(shared)), replace=False)
    s, _ = score(logcpm, list(gs))
    null.append(roc_auc_score(np.r_[np.zeros(9), np.ones(9)], s[cols_blank + cols_prim].values))
null = np.array(null)
emp_p = (1 + np.sum(null >= obs_auc)) / (len(null) + 1)
res["COMBINED"].update({"null_mean": float(null.mean()), "null_q95": float(np.quantile(null, 0.95)),
                        "permutation_p": float(emp_p)})
print(f"Permutation: null AUC {null.mean():.3f} (95% {np.quantile(null,0.95):.3f}), "
      f"observed {obs_auc:.3f}, empirical P={emp_p:.4f}")
np.savetxt(os.path.join(TAB, "GSE165811_null_auc.txt"), null)

with open(os.path.join(TAB, "GSE165811_validation_summary.json"), "w", encoding="utf-8") as f:
    json.dump(res, f, ensure_ascii=False, indent=1)
print("done")
