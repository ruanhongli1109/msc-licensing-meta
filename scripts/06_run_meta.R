suppressPackageStartupMessages(library(metafor))

TMP <- Sys.getenv("MSC_RESULTS_DIR", file.path(getwd(), "03_results", "tables"))

run_meta <- function(infile, outfile) {
  d <- read.csv(infile, stringsAsFactors = FALSE, fileEncoding = "UTF-8-BOM")
  genes <- unique(d$gene)
  res <- vector("list", length(genes))
  for (i in seq_along(genes)) {
    sub <- d[d$gene == genes[i], ]
    if (nrow(sub) < 2) next
    fit <- tryCatch(rma(yi = logFC, sei = se, data = sub, method = "REML"),
                    error = function(e) NULL, warning = function(w) {
                      suppressWarnings(rma(yi = logFC, sei = se, data = sub, method = "REML"))
                    })
    if (is.null(fit)) next
    res[[i]] <- data.frame(
      gene = genes[i], k = nrow(sub), b = as.numeric(fit$beta)[1], se = fit$se,
      ci.lb = fit$ci.lb, ci.ub = fit$ci.ub, pval = fit$pval,
      I2 = fit$I2, tau2 = fit$tau2,
      sign_agree = (all(sub$logFC > 0) || all(sub$logFC < 0)),
      min_fc = min(sub$logFC), max_fc = max(sub$logFC)
    )
  }
  out <- do.call(rbind, res)
  out$padj <- p.adjust(out$pval, "BH")
  out <- out[order(out$pval), ]
  write.csv(out, outfile, row.names = FALSE)
  cat(infile, "->", nrow(out), "genes\n")
  out
}

run_loo <- function(infile, full_res, outfile) {
  d <- read.csv(infile, stringsAsFactors = FALSE, fileEncoding = "UTF-8-BOM")
  studies <- unique(d$study)
  rows <- list()
  for (s in studies) {
    dd <- d[d$study != s, ]
    genes <- unique(dd$gene)
    res <- vector("list", length(genes))
    for (i in seq_along(genes)) {
      sub <- dd[dd$gene == genes[i], ]
      if (nrow(sub) < 2) next
      fit <- tryCatch(rma(yi = logFC, sei = se, data = sub, method = "REML"),
                      error = function(e) NULL)
      if (is.null(fit)) next
      res[[i]] <- data.frame(gene = genes[i], b = as.numeric(fit$beta)[1], pval = fit$pval)
    }
    loo <- do.call(rbind, res)
    m <- merge(full_res[, c("gene", "b")], loo[, c("gene", "b")], by = "gene")
    rho <- cor(m$b.x, m$b.y, method = "spearman")
    top1 <- full_res$gene[order(full_res$pval)][1:200]
    top2 <- loo$gene[order(loo$pval)][1:200]
    rows[[s]] <- data.frame(excluded = s, n_genes = nrow(m),
                            spearman = round(rho, 4),
                            top200_overlap = length(intersect(top1, top2)))
    cat("  LOO exclude", s, ": rho =", round(rho, 4), "\n")
  }
  out <- do.call(rbind, rows)
  write.csv(out, outfile, row.names = FALSE)
  out
}

for (grp in c("IFN", "TNF")) {
  inf <- file.path(TMP, paste0("meta_input_", grp, ".csv"))
  out <- run_meta(inf, file.path(TMP, paste0("meta_", grp, ".csv")))
  cat("== top 10", grp, "==\n")
  print(head(out[, c("gene", "k", "b", "ci.lb", "ci.ub", "pval", "padj", "I2", "sign_agree")], 10))
  cat("  稳健基因 (padj<0.05 且方向一致):", sum(out$padj < 0.05 & out$sign_agree, na.rm = TRUE), "\n")
  run_loo(inf, out, file.path(TMP, paste0("meta_loo_", grp, ".csv")))
}
