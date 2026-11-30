# Cross-dataset meta-analysis of MSC immunomodulatory programs

Analysis code and derived result tables for:

**Cross-dataset meta-analysis defines transferable IFN-gamma and TNF-alpha immunomodulatory programs in human mesenchymal stromal cells**

## Repository layout

- `scripts/`: analysis scripts in run order (download, preprocessing, differential expression, meta-analysis, enrichment, validation, figures).
- `maps/`: gene-symbol maps for Agilent GPL13497, Illumina HumanHT-12 v4 (GPL10558) and Affymetrix HG-U133A 2.0 (GPL571).
- `signatures/`: frozen 50-gene IFN-gamma and TNF-alpha signatures.
- `results_tables/`: meta-analysis, leave-one-out, validation, benchmark and panel-size result tables.
- `resources/gmt/`: MSigDB Hallmark and Reactome gene sets (2024.1.Hs).
- `00_raw/`: downloaded GEO files (not tracked; created by `download_data.sh`).
- `02_meta/`: sample manifests (created by `02_parse_meta.py`; not tracked).
- `03_results/`: intermediate outputs (not tracked).

## Requirements

- Python 3.11 with numpy, pandas, scipy, scikit-learn, statsmodels, matplotlib, adjustText, openpyxl.
- R 4.6 with metafor, fgsea, decoupleR, dorothea, hgu133a2.db, illuminaHumanv4.db.
- `environment.yml` lists the Python environment used for the analysis.

## Data

All primary data are public GEO datasets. Run `bash download_data.sh` from the repository root; files are placed in `00_raw/`, and the MSigDB GMT files in `resources/gmt/`. Illumina and Affymetrix maps are provided in `maps/`.

Datasets: GSE291956, GSE129165, GSE77814, GSE348230, GSE224190, GSE269628, GSE284785 (discovery); GSE165811, GSE131499 (validation); GSE244404, GSE197302, GSE226232 (supportive); GSE115149 (single-cell).

## Run order

1. `download_data.sh` - obtain raw data and GMT files.
2. `02_parse_meta.py` - build sample manifests.
3. `03_de_round1.py`, `04_de_348230.py`, `07_de_129165.py`, `26_de_agilent.py` - per-dataset differential expression.
4. `05_prep_meta.py`, `06_run_meta.R` - random-effects meta-analysis and leave-one-out.
5. `30_run_meta_rnaseq.R`, `14_gsea_tf.R` - RNA-seq-only meta-analysis, fgsea and decoupleR.
6. `11_priming_score.py` - passage analysis.
7. `16_validate_165811.py`, `18_validate_131499.py`, `39_validate_197302.py`, `41_validate_226232.py`, `28_signature_sensitivity.py` - validation.
8. `36_single_gene_benchmark.py`, `37_supp_figure_s1.py`, `38_supp_table_s2.py` - single-gene benchmark, panel-size curve and supplementary figure/table.
9. Figure scripts `08_*` to `24_*` - main and supplementary figures.

Python scripts resolve the project root from their own location; R scripts expect to be run from the repository root. Outputs are written under `03_results/` and curated result tables under `results_tables/`.

## License

Code is released under the MIT License (see `LICENSE`). Derived result tables are released under CC BY 4.0. Primary data remain subject to the terms of the original GEO records.

## Citation

Please cite the manuscript. Update `CITATION.cff` with the final author list and repository URL before publication.
