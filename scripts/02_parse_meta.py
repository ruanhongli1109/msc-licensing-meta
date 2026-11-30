import gzip, glob, os, tarfile
import pandas as pd

ROOT = os.environ.get("MSC_PROJECT_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RAW = os.path.join(ROOT, "00_raw")
META = os.path.join(ROOT, "02_meta")
os.makedirs(META, exist_ok=True)

def unquote(s):
    s = s.strip()
    if len(s) >= 2 and s[0] == '"' and s[-1] == '"':
        s = s[1:-1]
    return s

FIELDS = ["Sample_title", "Sample_geo_accession", "Sample_source_name_ch1",
          "Sample_organism_ch1", "Sample_characteristics_ch1"]

def parse_matrix(path):
    rows = {}
    order = []
    with gzip.open(path, "rt", encoding="utf-8", errors="replace") as f:
        for line in f:
            if not line.startswith("!Sample_"):
                continue
            key, _, val = line.rstrip("\n").partition("\t")
            key = key[1:]
            if key not in FIELDS:
                continue
            vals = [unquote(x) for x in val.split("\t")]
            if key == "Sample_characteristics_ch1":
                if "chars" not in rows:
                    rows["chars"] = []
                rows["chars"].append(vals)
            else:
                rows[key] = vals
                order.append(key)
    n = len(rows["Sample_title"])
    out = []
    for i in range(n):
        d = {
            "sample_title": rows["Sample_title"][i],
            "gsm": rows["Sample_geo_accession"][i],
            "source": rows["Sample_source_name_ch1"][i] if "Sample_source_name_ch1" in rows else "",
            "organism": rows["Sample_organism_ch1"][i] if "Sample_organism_ch1" in rows else "",
        }
        for c in rows.get("chars", []):
            for item in c[i].split("; "):
                if ":" in item:
                    k, v = item.split(":", 1)
                    d[k.strip()] = v.strip()
        out.append(d)
    return pd.DataFrame(out)

for path in sorted(glob.glob(os.path.join(RAW, "GSE*_series_matrix.txt.gz"))):
    gse = os.path.basename(path).split("_")[0]
    df = parse_matrix(path)
    df.insert(0, "dataset", gse)
    df.insert(1, "sample_id", [f"{gse}_{i+1:02d}" for i in range(len(df))])
    df.to_csv(os.path.join(META, f"{gse}_samples.csv"), index=False, encoding="utf-8-sig")
    print("=" * 15, gse, len(df), "样本")
    print(df[["sample_id", "sample_title", "source"]].to_string(index=False, max_colwidth=70))

# GSE348230 无 series matrix，从 RAW.tar 文件名生成
tar_path = os.path.join(RAW, "GSE348230_RAW.tar")
rows = []
with tarfile.open(tar_path, "r") as t:
    for m in t.getmembers():
        name = m.name
        if not name.endswith(".genes.results.gz"):
            continue
        base = name.replace(".genes.results.gz", "")
        gsm, rest = base.split("_", 1)
        parts = rest.split("_")
        cond = parts[0]
        state = "_".join(parts[1:-1])
        rep = parts[-1]
        rows.append({"dataset": "GSE348230", "sample_id": f"GSE348230_{len(rows)+1:02d}",
                     "gsm": gsm, "sample_title": base, "cytokine": cond,
                     "state": state, "replicate": rep, "file": name})
df = pd.DataFrame(rows)
df.to_csv(os.path.join(META, "GSE348230_samples.csv"), index=False, encoding="utf-8-sig")
print("=" * 15, "GSE348230", len(df), "样本")
print(df[["sample_id", "gsm", "cytokine", "state", "replicate"]].to_string(index=False))

# 合并总清单
all_df = []
for f in sorted(glob.glob(os.path.join(META, "GSE*_samples.csv"))):
    all_df.append(pd.read_csv(f, encoding="utf-8-sig"))
combined = pd.concat(all_df, ignore_index=True)
combined.to_csv(os.path.join(META, "all_samples_manifest.csv"), index=False, encoding="utf-8-sig")
print("\n总样本数:", len(combined), "| 数据集数:", combined["dataset"].nunique())
