suppressPackageStartupMessages({
  library(fgsea)
  library(decoupleR)
  library(dorothea)
})
TMP <- Sys.getenv("MSC_RESULTS_DIR", file.path(getwd(), "03_results", "tables"))
GMT_DIR <- Sys.getenv("MSC_GMT_DIR", file.path(getwd(), "resources", "gmt"))

read_gmt <- function(f) {
  lines <- readLines(f, warn = FALSE)
  parts <- strsplit(lines, "\t")
  out <- lapply(parts, function(x) x[-c(1, 2)])
  names(out) <- vapply(parts, function(x) x[1], character(1))
  out
}
h_list <- read_gmt(file.path(GMT_DIR, "h.all.symbols.gmt"))
re_list <- read_gmt(file.path(GMT_DIR, "c2.cp.reactome.symbols.gmt"))

read_meta <- function(grp) {
  d <- read.csv(file.path(TMP, paste0("meta_", grp, ".csv")),
                stringsAsFactors = FALSE, fileEncoding = "UTF-8-BOM")
  d <- d[!is.na(d$b) & !is.na(d$se) & d$se > 0, ]
  d
}

run_gsea <- function(d, pathways, tag) {
  stats <- d$b
  names(stats) <- d$gene
  stats <- sort(stats, decreasing = TRUE)
  set.seed(1)
  res <- fgsea(pathways = pathways, stats = stats, minSize = 10, maxSize = 500, eps = 0)
  res <- as.data.frame(res)
  res$leadingEdge <- vapply(res$leadingEdge, function(x) paste(x, collapse = ";"), character(1))
  res <- res[order(res$padj, -abs(res$NES)), ]
  write.csv(res, file.path(TMP, paste0("gsea_", tag, ".csv")), row.names = FALSE)
  cat(tag, ":", nrow(res), "pathways, sig =", sum(res$padj < 0.05, na.rm = TRUE), "\n")
  print(head(res[res$padj < 0.05, c("pathway", "NES", "padj", "size")], 8))
  res
}

di <- read_meta("IFN_rnaseq")
dt <- read_meta("TNF_rnaseq")
gi_h <- run_gsea(di, h_list, "H_IFN")
gt_h <- run_gsea(dt, h_list, "H_TNF")
gi_r <- run_gsea(di, re_list, "RE_IFN")
gt_r <- run_gsea(dt, re_list, "RE_TNF")

# TF activity
common <- intersect(di$gene, dt$gene)
ti <- di$b[match(common, di$gene)] / di$se[match(common, di$gene)]
tt <- dt$b[match(common, dt$gene)] / dt$se[match(common, dt$gene)]
ti <- pmin(pmax(ti, -10), 10)
tt <- pmin(pmax(tt, -10), 10)
mat <- cbind(IFN = ti, TNF = tt)
rownames(mat) <- common
data("dorothea_hs", package = "dorothea")
net <- dorothea_hs[dorothea_hs$confidence %in% c("A", "B", "C"), ]
tf <- tryCatch(
  run_ulm(mat, net, .source = "tf", .target = "target", .mor = "mor", minsize = 5),
  error = function(e) {
    cat("run_ulm failed:", conditionMessage(e), "\n")
    decouple(mat, net, .source = "tf", .target = "target", .mor = "mor",
             statistics = "ulm", minsize = 5)
  }
)
write.csv(tf, file.path(TMP, "tf_activity.csv"), row.names = FALSE)
cat("TF rows:", nrow(tf), "\n")
print(head(tf[order(-abs(tf$score)), c("source", "condition", "score", "p_value")], 10))
