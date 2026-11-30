#!/bin/bash
# Download GEO files used in this study into 00_raw/
set -u
mkdir -p 00_raw && cd 00_raw || exit 1
B=https://ftp.ncbi.nlm.nih.gov/geo/series
dl(){ [ -s "$2" ] || curl -fsSL --retry 3 -o "$2" "$1"; }
dl $B/GSE291nnn/GSE291956/suppl/GSE291956_count_matrix.tsv.gz GSE291956_count_matrix.tsv.gz
dl $B/GSE291nnn/GSE291956/matrix/GSE291956_series_matrix.txt.gz GSE291956_series_matrix.txt.gz
dl $B/GSE129nnn/GSE129165/matrix/GSE129165_series_matrix.txt.gz GSE129165_series_matrix.txt.gz
dl $B/GSE77nnn/GSE77814/matrix/GSE77814_series_matrix.txt.gz GSE77814_series_matrix.txt.gz
dl $B/GSE348nnn/GSE348230/suppl/GSE348230_RAW.tar GSE348230_RAW.tar
dl $B/GSE224nnn/GSE224190/suppl/GSE224190_gene_FPKM.txt.gz GSE224190_gene_FPKM.txt.gz
dl $B/GSE269nnn/GSE269628/suppl/GSE269628_raw_counts_OxLDL.txt.gz GSE269628_raw_counts.txt.gz
dl $B/GSE284nnn/GSE284785/suppl/GSE284785_gene_counts.xlsx GSE284785_gene_counts.xlsx
dl $B/GSE165nnn/GSE165811/suppl/GSE165811_counts.csv.gz GSE165811_counts.csv.gz
dl $B/GSE131nnn/GSE131499/matrix/GSE131499_series_matrix.txt.gz GSE131499_series_matrix.txt.gz
dl $B/GSE244nnn/GSE244404/suppl/GSE244404_raw_counts.txt.gz GSE244404_raw_counts.txt.gz
dl $B/GSE197nnn/GSE197302/suppl/GSE197302_Samples_H_limma.txt.gz GSE197302_Samples_H_limma.txt.gz
dl $B/GSE197nnn/GSE197302/suppl/GSE197302_RAW.tar GSE197302_RAW.tar
dl $B/GSE226nnn/GSE226232/suppl/GSE226232_Expression_Gene.xlsx GSE226232_Expression_Gene.xlsx
mkdir -p ../resources/gmt
dl https://data.broadinstitute.org/gsea-msigdb/msigdb/release/2024.1.Hs/h.all.v2024.1.Hs.symbols.gmt ../resources/gmt/h.all.symbols.gmt
dl https://data.broadinstitute.org/gsea-msigdb/msigdb/release/2024.1.Hs/c2.cp.reactome.v2024.1.Hs.symbols.gmt ../resources/gmt/c2.cp.reactome.symbols.gmt
echo "Done."
