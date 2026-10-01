suppressPackageStartupMessages({
  library(dplyr)
  library(tidyr)
  library(stringr)
  library(purrr)
  library(ggplot2)
  library(tibble)
})

parse_args <- function(args) {
  result <- list(input_dir = NULL, output_dir = NULL)
  i <- 1
  while (i <= length(args)) {
    key <- args[[i]]
    if (key %in% c("--help", "-h")) {
      cat("Usage: Rscript plot_feature_ablation.R --input-dir DIR [--output-dir DIR]\n")
      quit(status = 0)
    }
    if (!key %in% c("--input-dir", "--output-dir") || i == length(args)) {
      stop("Unknown or incomplete option: ", key)
    }
    result[[if (key == "--input-dir") "input_dir" else "output_dir"]] <- args[[i + 1]]
    i <- i + 2
  }
  if (is.null(result$input_dir)) stop("--input-dir is required")
  if (is.null(result$output_dir)) result$output_dir <- result$input_dir
  result
}

compute_recall_percentiles <- function(similarity) {
  n <- nrow(similarity)
  if (n != ncol(similarity)) stop("Aligned gene similarity matrix must be square")
  null_scores <- similarity[row(similarity) != col(similarity)]
  null_scores <- null_scores[is.finite(null_scores)]
  if (!length(null_scores)) return(rep(NA_real_, n))
  truth_scores <- diag(similarity)
  vapply(seq_len(n), function(i) {
    if (!is.finite(truth_scores[[i]])) return(NA_real_)
    mean(null_scores < truth_scores[[i]])
  }, numeric(1))
}

read_expression <- function(path) {
  data <- read.csv(path, check.names = FALSE, stringsAsFactors = FALSE)
  ids <- as.character(data[[1]])
  data <- data[, -1, drop = FALSE]
  if (anyNA(ids) || any(!nzchar(ids))) stop("Invalid cell IDs in ", path)
  rownames(data) <- ids
  as.matrix(data)
}

feature_map <- c(
  results_400K_COR = "Refinebio COR",
  results_400K_COV = "Refinebio COV",
  results_400K_Ratio_MAD = "Refinebio RMAD",
  results_Human_scRNAseq_COR = "HPCA COR",
  results_Human_scRNAseq_COV = "HPCA COV",
  results_Human_scRNAseq_Ratio_MAD = "HPCA RMAD"
)

args <- parse_args(commandArgs(trailingOnly = TRUE))
input_dir <- normalizePath(args$input_dir, winslash = "/", mustWork = TRUE)
dir.create(args$output_dir, recursive = TRUE, showWarnings = FALSE)
output_dir <- normalizePath(args$output_dir, winslash = "/", mustWork = TRUE)
missing_dirs <- names(feature_map)[!dir.exists(file.path(input_dir, names(feature_map)))]
if (length(missing_dirs)) {
  stop("Missing edge-ablation result folders: ", paste(missing_dirs, collapse = ", "))
}

per_gene <- imap_dfr(feature_map, function(label, folder_name) {
  folder <- file.path(input_dir, folder_name)
  truth_paths <- list.files(folder, pattern = "^X_true.*\\.csv$", full.names = TRUE)
  pred_paths <- list.files(folder, pattern = "^X_pred.*\\.csv$", full.names = TRUE)
  if (length(truth_paths) != 1 || length(pred_paths) != 1) {
    stop("Expected exactly one true/prediction CSV pair in ", folder)
  }
  truth <- read_expression(truth_paths[[1]])
  pred <- read_expression(pred_paths[[1]])
  cells <- intersect(rownames(truth), rownames(pred))
  genes <- intersect(colnames(truth), colnames(pred))
  if (!length(cells) || !length(genes)) stop("No aligned cells/genes in ", folder)
  truth <- truth[cells, genes, drop = FALSE]
  pred <- pred[cells, genes, drop = FALSE]
  similarity <- stats::cor(truth, pred, use = "pairwise.complete.obs", method = "pearson")
  tibble(
    edge = label,
    gene = genes,
    correlation = diag(similarity),
    recall = compute_recall_percentiles(similarity)
  )
})

write.csv(per_gene, file.path(output_dir, "figure4f_feature_ablation_per_gene.csv"), row.names = FALSE)
plot_data <- per_gene %>%
  pivot_longer(c(correlation, recall), names_to = "metric", values_to = "value") %>%
  mutate(metric = recode(metric, correlation = "Correlation", recall = "Recall percentile")) %>%
  filter(is.finite(value))
edge_order <- plot_data %>%
  group_by(edge) %>%
  summarize(median_correlation = median(value[metric == "Correlation"], na.rm = TRUE), .groups = "drop") %>%
  arrange(median_correlation) %>%
  pull(edge)
plot_data$edge <- factor(plot_data$edge, levels = edge_order)

figure <- ggplot(plot_data, aes(x = edge, y = value, fill = metric)) +
  geom_boxplot(width = 0.5, outlier.shape = 0.2, coef = 1) +
  facet_grid(. ~ metric, scales = "free_y") +
  scale_fill_manual(values = c("Correlation" = "#f8766d", "Recall percentile" = "#00bfc4")) +
  labs(x = "Edge", y = NULL, title = "Per-gene correlation and recall by edge") +
  theme_bw(base_size = 18) +
  theme(axis.text.x = element_text(angle = 45, hjust = 1), legend.position = "none")

ggsave(file.path(output_dir, "figure4f_feature_ablation.png"), figure, width = 9, height = 5, dpi = 300)
ggsave(file.path(output_dir, "figure4f_feature_ablation.pdf"), figure, width = 9, height = 5)
writeLines(capture.output(sessionInfo()), file.path(output_dir, "figure4f_R_sessionInfo.txt"))
writeLines(c(
  paste0("created_utc=", format(Sys.time(), tz = "UTC", usetz = TRUE)),
  paste0("command=", paste(commandArgs(), collapse = " ")),
  paste0("input_dir=", input_dir),
  paste0("output_dir=", output_dir)
), file.path(output_dir, "figure4f_run_record.txt"))
cat("Saved Figure 4F outputs to ", output_dir, "\n", sep = "")
