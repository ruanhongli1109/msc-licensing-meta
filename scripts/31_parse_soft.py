import gzip, os
import pandas as pd

ROOT = os.environ.get("MSC_PROJECT_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RAW = os.path.join(ROOT, "00_raw")
META = os.path.join(ROOT, "02_meta")

def parse_platform(soft_path, out_csv):
    header = None
    rows = []
    with gzip.open(soft_path, "rt", encoding="utf-8", errors="replace") as f:
        in_table = False
        for line in f:
            if line.startswith("!platform_table_begin"):
                in_table = True
                continue
            if line.startswith("!platform_table_end"):
                break
            if not in_table:
                continue
            parts = line.rstrip("\n").split("\t")
            if header is None:
                header = parts
                print(soft_path.split("/")[-1], "列:", header[:12])
                # 找基因符号列
                sym_col = None
                for want in ("gene symbol", "genesymbol", "gene_symbol", "symbol"):
                    hit = [x for x in header if x.strip().lower() == want]
                    if hit:
                        sym_col = hit[0]
                        break
                if sym_col is None:
                    hit = [x for x in header if x.strip().lower() == "gene"]
                    sym_col = hit[0] if hit else None
                print("  使用符号列:", sym_col)
                continue
            rows.append(parts)
    if header is None or sym_col is None:
        print("  未找到平台表/符号列")
        return None
    id_idx = 0  # 第一列是探针 ID
    sym_idx = header.index(sym_col)
    rec = {}
    for r in rows:
        if len(r) > sym_idx:
            rec[r[id_idx]] = r[sym_idx].strip()
    m = pd.Series(rec, name="SYMBOL")
    m = m[m != ""]
    m.index.name = "PROBEID"
    m.to_csv(out_csv, encoding="utf-8-sig")
    print(f"  探针 {len(rec)}，有符号 {len(m)} -> {out_csv}")
    return m

p1 = os.path.join(RAW, "GPL13497_family.soft.gz")
p2 = os.path.join(RAW, "GPL20115_family.soft.gz")
parse_platform(p1, os.path.join(ROOT, "maps", "GPL13497_map.csv"))
parse_platform(p2, os.path.join(META, "GPL20115_map.csv"))
