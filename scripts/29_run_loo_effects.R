suppressPackageStartupMessages(library(metafor))
TMP <- Sys.getenv("MSC_RESULTS_DIR", file.path(getwd(), "03_results", "tables"))

for (grp in c("IFN", "TNF")) {
  d <- read.csv(file.path(TMP, paste0("meta_input_", grp, ".csv")),
                stringsAsFactors = FALSE, fileEncoding = "UTF-8-BOM")
  studies <- unique(d$study)
  rows <- list()
  genes <- unique(d$gene)
  for (g in genes) {
    sub <- d[d$gene == g, ]
    if (nrow(sub) < 2) next
    fit <- tryCatch(rma(yi = logFC, sei = se, data = sub, method = "REML"),
                    error = function(e) NULL)
    if (!is.null(fit)) {
      rows[[length(rows) + 1]] <- data.frame(gene = g, excluded = "full",
                                             b = as.numeric(fit$beta)[1], se = fit$se,
                                             ci.lb = fit$ci.lb, ci.ub = fit$ci.ub)
    }
    for (s in studies) {
      dd <- sub[sub$study != s, ]
      if (nrow(dd) < 2) next
      f2 <- tryCatch(rma(yi = logFC, sei = se, data = dd, method = "REML"),
                     error = function(e) NULL)
      if (!is.null(f2)) {
        rows[[length(rows) + 1]] <- data.frame(gene = g, excluded = s,
                                               b = as.numeric(f2$beta)[1], se = f2$se,
                                               ci.lb = f2$ci.lb, ci.ub = f2$ci.ub)
      }
    }
  }
  out <- do.call(rbind, rows)
  write.csv(out, file.path(TMP, paste0("loo_effects_", grp, ".csv")), row.names = FALSE)
  cat(grp, nrow(out), "rows\n")
}
