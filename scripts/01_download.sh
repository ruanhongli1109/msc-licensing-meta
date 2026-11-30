#!/bin/bash
set -u
ROOT="$HOME/projects/msc_prime_meta"
mkdir -p "$ROOT"/{00_raw,01_scripts,02_meta,03_results/{tables,figures,objects},04_logs,05_reports}
cd "$ROOT/00_raw" || exit 1
BASE="https://ftp.ncbi.nlm.nih.gov/geo/series"

dl() {
  url="$1"; out="$2"
  if [ -s "$out" ]; then echo "[skip] $out"; return; fi
  if command -v aria2c >/dev/null 2>&1; then
    aria2c -q -x8 -s8 --auto-file-renaming=false --allow-overwrite=true -d . -o "$out" "$url" && echo "[ok] $out"
  else
    curl -fsSL --retry 3 -o "$out" "$url" && echo "[ok] $out"
  fi
  if [ ! -s "$out" ]; then echo "[FAIL] $out"; fi
}

dl "$BASE/GSE77nnn/GSE77814/matrix/GSE77814_series_matrix.txt.gz" GSE77814_series_matrix.txt.gz
dl "$BASE/GSE129nnn/GSE129165/matrix/GSE129165_series_matrix.txt.gz" GSE129165_series_matrix.txt.gz
dl "$BASE/GSE122nnn/GSE122091/matrix/GSE122091_series_matrix.txt.gz" GSE122091_series_matrix.txt.gz
dl "$BASE/GSE224nnn/GSE224190/matrix/GSE224190_series_matrix.txt.gz" GSE224190_series_matrix.txt.gz
dl "$BASE/GSE269nnn/GSE269628/matrix/GSE269628_series_matrix.txt.gz" GSE269628_series_matrix.txt.gz
dl "$BASE/GSE291nnn/GSE291956/matrix/GSE291956_series_matrix.txt.gz" GSE291956_series_matrix.txt.gz
dl "$BASE/GSE348nnn/GSE348230/matrix/GSE348230_series_matrix.txt.gz" GSE348230_series_matrix.txt.gz
dl "$BASE/GSE284nnn/GSE284785/matrix/GSE284785_series_matrix.txt.gz" GSE284785_series_matrix.txt.gz

dl "$BASE/GSE224nnn/GSE224190/suppl/GSE224190_gene_FPKM.txt.gz" GSE224190_gene_FPKM.txt.gz
dl "$BASE/GSE269nnn/GSE269628/suppl/GSE269628_raw_counts_OxLDL.txt.gz" GSE269628_raw_counts.txt.gz
dl "$BASE/GSE291nnn/GSE291956/suppl/GSE291956_count_matrix.tsv.gz" GSE291956_count_matrix.tsv.gz
dl "$BASE/GSE284nnn/GSE284785/suppl/GSE284785_gene_counts.xlsx" GSE284785_gene_counts.xlsx
dl "$BASE/GSE348nnn/GSE348230/suppl/GSE348230_RAW.tar" GSE348230_RAW.tar

echo "---- 文件清单 ----"
ls -lh
