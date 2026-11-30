suppressPackageStartupMessages(library(metafor))
TMP <- Sys.getenv("MSC_RESULTS_DIR", file.path(getwd(), "03_results", "tables"))
for (grp in c("IFN_rnaseq", "TNF_rnaseq")) {
  d <- read.csv(file.path(TMP, paste0("meta_input_", grp, ".csv")),
                stringsAsFactors = FALSE, fileEncoding = "UTF-8-BOM")
  genes <- unique(d$gene)
  res <- vector("list", length(genes))
  for (i in seq_along(genes)) {
    sub <- d[d$gene == genes[i], ]
    if (nrow(sub) < 2) next
    fit <- tryCatch(rma(yi = logFC, sei = se, data = sub, method = "REML"),
                    error = function(e) NULL)
    if (is.null(fit)) next
    res[[i]] <- data.frame(gene = genes[i], k = nrow(sub), b = as.numeric(fit$beta)[1],
                           se = fit$se, ci.lb = fit$ci.lb, ci.ub = fit$ci.ub,
                           pval = fit$pval, I2 = fit$I2,
                           sign_agree = (all(sub$logFC > 0) || all(sub$logFC < 0)))
  }
  out <- do.call(rbind, res)
  out$padj <- p.adjust(out$pval, "BH")
  out <- out[order(out$pval), ]
  write.csv(out, file.path(TMP, paste0("meta_", grp, ".csv")), row.names = FALSE)
  cat(grp, nrow(out), "genes\n")
}
