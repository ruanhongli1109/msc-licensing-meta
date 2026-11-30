import os, re
import numpy as np
import pandas as pd

ROOT = os.environ.get("MSC_PROJECT_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RAW = os.path.join(ROOT, "00_raw")
TAB = os.path.join(ROOT, "03_results", "tables")

cnt = pd.read_csv(os.path.join(RAW, "GSE291956_count_matrix.tsv.gz"), sep="\t").set_index("gene_name")
cnt = cnt.groupby(level=0).sum(numeric_only=True)
logcpm = np.log2(cnt.div(cnt.sum(axis=0), axis=1) * 1e6 + 1)

meta = pd.DataFrame([{
    "col": c,
    "donor": re.search(r"Donor (\d+)", c).group(1),
    "cond": re.search(r"Donor \d+, (\w+),", c).group(1),
    "passage": int(re.search(r"Passage (\d+)", c).group(1)),
} for c in logcpm.columns])
# 技术重复平均
key = meta.donor + "_" + meta.cond + "_P" + meta.passage.astype(str)
expr = logcpm.T.groupby(key.values).mean().T
kmeta = meta.drop_duplicates("col").assign(key=key.values).drop_duplicates("key").set_index("key")

sig = pd.read_csv(os.path.join(TAB, "meta_IFN.csv"))
sig = sig[(sig.padj < 0.05) & sig.sign_agree & (sig.b > 1)]
genes = [g for g in sig.sort_values("b", ascending=False).gene if g in expr.index][:100]
print("signature genes:", len(genes), genes[:15])

sub = expr.loc[genes]
z = sub.sub(sub.mean(axis=1), axis=0).div(sub.std(axis=1).replace(0, np.nan), axis=0)
score = z.mean(axis=0)

out = kmeta.loc[score.index].copy()
out["score"] = score.values
out.to_csv(os.path.join(TAB, "GSE291956_priming_score.csv"), index=False, encoding="utf-8-sig")

tab = out.groupby(["cond", "passage"])["score"].agg(["mean", "std", "count"]).round(3)
print(tab.to_string())

# 线性趋势
for cond in ["DMEM", "INFy_24h", "INFy_C"]:
    d = out[out.cond == cond]
    coef = np.polyfit(d.passage, d.score, 1)[0]
    print(f"{cond}: slope per passage = {coef:+.3f}")

# 诱导幅度（24h - DMEM，同供者同代次）
wide = out.pivot_table(index=["donor", "passage"], columns="cond", values="score")
wide["delta_24h"] = wide["INFy_24h"] - wide["DMEM"]
print("\ndelta 24h by passage:")
print(wide.groupby("passage")["delta_24h"].agg(["mean", "std"]).round(2).to_string())
print("delta slope:", np.polyfit(wide.reset_index().passage, wide.reset_index().delta_24h, 1)[0])
