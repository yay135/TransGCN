###############################
## Figure 4C: tissue-level correlation by platform
###############################
library(tidyverse)

script_arg <- grep("^--file=", commandArgs(), value = TRUE)
plot_dir <- if (length(script_arg)) {
  dirname(normalizePath(sub("^--file=", "", script_arg[1]), winslash = "/", mustWork = TRUE))
} else {
  getwd()
}
trailing_args <- commandArgs(trailingOnly = TRUE)
if (length(trailing_args) > 2) {
  stop("Usage: Rscript plot_figure4c_xenium_visium.R [score_root] [output_dir]")
}
score_dir <- if (length(trailing_args) >= 1) {
  normalizePath(trailing_args[1], winslash = "/", mustWork = TRUE)
} else {
  plot_dir
}
output_dir <- if (length(trailing_args) >= 2) {
  normalizePath(trailing_args[2], winslash = "/", mustWork = FALSE)
} else {
  plot_dir
}
dir.create(output_dir, recursive = TRUE, showWarnings = FALSE)

read_platform_scores <- function(platform, relative_path) {
  path <- file.path(score_dir, relative_path)
  if (!file.exists(path)) stop("Missing correlation values: ", path)
  readr::read_csv(path, show_col_types = FALSE) %>%
    mutate(platform = platform)
}

tissue_order <- c(
  "Brain Normal", "Skin Cancer", "Breast Cancer", "Colon Cancer",
  "Lung Normal", "Ovarian Cancer", "Prostate Normal"
)

corr <- bind_rows(
  read_platform_scores("Xenium", "xenium_bat_results/per_gene_correlation_values.csv"),
  read_platform_scores("Visium HD", "visium_results/per_gene_correlation_values.csv")
) %>%
  filter(level == "per_gene", model == "TransGCN", tissue != "All tissues", is.finite(corr)) %>%
  mutate(
    tissue = factor(tissue, levels = tissue_order),
    platform = factor(platform, levels = c("Xenium", "Visium HD"))
  )

mean_labels <- corr %>%
  group_by(platform, tissue) %>%
  summarise(mean_corr = mean(corr, na.rm = TRUE), .groups = "drop")

p_gene_by_platform <- ggplot(corr, aes(x = tissue, y = corr)) +
  geom_boxplot(
    aes(
      group = interaction(tissue, platform),
      fill = platform,
      color = platform
    ),
    position = position_dodge(width = 0.72),
    width = 0.27,
    outlier.size = 0.3,
    outlier.alpha = 0.4,
    linewidth = 0.55
  ) +
  stat_summary(
    aes(group = interaction(tissue, platform)),
    fun = mean,
    geom = "point",
    position = position_dodge(width = 0.72),
    size = 0.8,
    color = "black",
    shape = 21,
    fill = "white"
  ) +
  geom_text(
    data = mean_labels,
    aes(
      label = sprintf("%.2f", mean_corr),
      y = 1.3,
      group = interaction(tissue, platform)
    ),
    position = position_dodge(width = 0.72),
    color = "black",
    size = 3.2
  ) +
  scale_fill_manual(values = c("Xenium" = "#4C78A8", "Visium HD" = "white")) +
  scale_color_manual(values = c("Xenium" = "#2F4F6F", "Visium HD" = "black")) +
  scale_y_continuous(breaks = seq(0, 1, by = 0.2), minor_breaks = NULL) +
  coord_cartesian(ylim = c(0, 1.35)) +
  labs(
    title = "TransGCN performance by tissue and platform",
    x = "Tissue",
    y = "Correlation",
    fill = "Platform",
    color = "Platform"
  ) +
  theme_classic(base_size = 13) +
  theme(
    axis.text.x = element_text(angle = 30, hjust = 1),
    axis.text.y = element_text(size = 12),
    axis.title = element_text(size = 13),
    plot.title = element_text(size = 16, hjust = 0.5),
    legend.position = "top",
    legend.direction = "horizontal",
    plot.margin = margin(6, 8, 6, 8)
  )

out_png <- file.path(output_dir, "figure4c_xenium_visium.png")
out_pdf <- file.path(output_dir, "figure4c_xenium_visium.pdf")
ggsave(out_png, p_gene_by_platform, width = 6.3, height = 4.5, dpi = 300, bg = "white")
ggsave(out_pdf, p_gene_by_platform, width = 6.3, height = 4.5, bg = "white")
input_files <- c(
  file.path(score_dir, "xenium_bat_results/per_gene_correlation_values.csv"),
  file.path(score_dir, "visium_results/per_gene_correlation_values.csv")
)
writeLines(capture.output(sessionInfo()), file.path(output_dir, "figure4c_R_sessionInfo.txt"))
writeLines(c(
  paste0("created_utc=", format(Sys.time(), tz = "UTC", usetz = TRUE)),
  paste0("command=", paste(commandArgs(), collapse = " ")),
  paste0("score_root=", score_dir),
  paste0("output_dir=", output_dir),
  paste0("input=", normalizePath(input_files, winslash = "/", mustWork = TRUE)),
  paste0("input_size_bytes=", file.info(input_files)$size)
), file.path(output_dir, "figure4c_run_record.txt"))
message("Wrote ", out_png)
message("Wrote ", out_pdf)
