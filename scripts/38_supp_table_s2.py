#!/usr/bin/env python3
"""Build Supplementary Table S2 workbook."""
import os
import pandas as pd

ROOT = os.environ.get("MSC_PROJECT_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TAB = os.path.join(ROOT, "03_results", "tables")
OUT = os.path.join(ROOT, "03_results", "tables",
                   "Supplementary_Table_S2_single_gene_benchmark.xlsx")

readme = pd.DataFrame({
    "Sheet": [
        "Benchmark_summary",
        "Key_markers",
        "Panel_size_curve",
        "Gene_AUC_GSE165811",
        "Gene_AUC_GSE131499",
        "Gene_AUC_GSE244404",
        "Dose_response_GSE77814",
        "Line_level_GSE165811",
        "Line_level_GSE131499",
        "Line_level_GSE244404",
    ],
    "Content": [
        "AUC, delta score and gene-level AUC distribution per program and cohort",
        "AUC of prespecified marker genes across validation cohorts",
        "AUC and delta score as a function of panel size (1-100 genes)",
        "Single-gene AUC for every expressed gene, GSE165811 (control vs stimulated)",
        "Single-gene AUC for every expressed gene, GSE131499 (control vs IFN-gamma)",
        "Single-gene AUC for every expressed gene, GSE244404 (control vs inflammatory medium)",
        "Signature scores and marker expression across IFN-gamma and TNF-alpha doses (GSE77814)",
        "Per-strain signature score and marker expression, GSE165811",
        "Per-cell-line signature score and marker expression, GSE131499",
        "Per-patient signature score and marker expression, GSE244404",
    ],
    "Note": [
        "Gene-level AUC saturates in small cohorts; see text",
        "n.e. = gene excluded from analysis because of background expression",
        "k = number of signature genes used",
        "AUC computed across all samples of the cohort",
        "AUC computed across all samples of the cohort",
        "Four paired samples; AUC granularity 0.125",
        "Values are mean log2 expression (arrays); score is mean z-score",
        "Three strains, three replicates each",
        "Eight cell lines, three replicates each",
        "Four paired samples",
    ],
})

dose = pd.read_csv(os.path.join(TAB, "dose_response_GSE77814.csv"))

sheets = {
    "README": readme,
    "Benchmark_summary": pd.read_csv(os.path.join(TAB, "benchmark_summary.csv")),
    "Key_markers": pd.read_csv(os.path.join(TAB, "key_marker_auc.csv")),
    "Panel_size_curve": pd.read_csv(os.path.join(TAB, "panel_size_curve.csv")),
    "Gene_AUC_GSE165811": pd.read_csv(os.path.join(TAB, "gene_auc_GSE165811.csv")),
    "Gene_AUC_GSE131499": pd.read_csv(os.path.join(TAB, "gene_auc_GSE131499.csv")),
    "Gene_AUC_GSE244404": pd.read_csv(os.path.join(TAB, "gene_auc_GSE244404.csv")),
    "Dose_response_GSE77814": dose,
}

for coh in ["GSE165811", "GSE131499", "GSE244404"]:
    f = os.path.join(TAB, f"line_level_{coh}.csv")
    if os.path.exists(f):
        sheets[f"Line_level_{coh}"] = pd.read_csv(f)

with pd.ExcelWriter(OUT, engine="openpyxl") as w:
    for name, df in sheets.items():
        df.to_excel(w, sheet_name=name[:31], index=False)
        ws = w.sheets[name[:31]]
        for col in ws.columns:
            width = min(max(len(str(c.value)) if c.value is not None else 0 for c in col) + 2, 48)
            ws.column_dimensions[col[0].column_letter].width = max(width, 10)
        ws.freeze_panes = "A2"

print("saved", OUT, os.path.getsize(OUT) / 1e6, "MB")
