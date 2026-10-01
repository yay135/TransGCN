suppressPackageStartupMessages({
  library(dplyr)
  library(ggplot2)
})

script_arg <- grep("^--file=", commandArgs(), value = TRUE)
if (!length(script_arg)) stop("Run this script with Rscript so its location can be resolved")
script_path <- normalizePath(sub("^--file=", "", script_arg[1]), winslash = "/")
plot_dir <- dirname(script_path)
package_root <- normalizePath(file.path(plot_dir, "../../.."), winslash = "/", mustWork = TRUE)
default_output_dir <- file.path(package_root, "analyses", "outputs", "figure4g")
trailing_args <- commandArgs(trailingOnly = TRUE)
if (length(trailing_args) > 2) {
  stop("Usage: Rscript cell_cluster_vs_perf.R [per_cell_csv] [output_png]")
}
per_cell_path <- if (length(trailing_args) >= 1) {
  normalizePath(trailing_args[1], winslash = "/", mustWork = TRUE)
} else {
  file.path(default_output_dir, "per_cell_knn_performance.csv")
}
out_png <- if (length(trailing_args) >= 2) {
  normalizePath(trailing_args[2], winslash = "/", mustWork = FALSE)
} else {
  file.path(default_output_dir, "figure4g.png")
}
out_stats <- if (length(trailing_args) >= 2) {
  paste0(tools::file_path_sans_ext(out_png), "_spatial_associations.csv")
} else {
  file.path(default_output_dir, "tool_platform_spatial_associations.csv")
}
dir.create(dirname(out_png), recursive = TRUE, showWarnings = FALSE)
dir.create(dirname(out_stats), recursive = TRUE, showWarnings = FALSE)
bin_width <- 3

if (!file.exists(per_cell_path)) {
  stop("Missing per-cell metric data: ", per_cell_path,
       ". Run analyses/code/figure4/build_knn_distance_bench.py first.")
}

per_cell <- read.csv(per_cell_path, stringsAsFactors = FALSE) %>%
  filter(
    is.finite(median_knn_distance),
    is.finite(per_cell_correlation),
    !is.na(tool), !is.na(tissue), !is.na(platform)
  )
if (nrow(per_cell) == 0) stop("No valid per-cell rows in ", per_cell_path)

# Use common distance bins, while computing density separately within each
# tissue/platform/tool combination. Each displayed point is one such group.
dmin <- floor(min(per_cell$median_knn_distance) / bin_width) * bin_width
dmax <- ceiling(max(per_cell$median_knn_distance) / bin_width) * bin_width
breaks <- seq(dmin, dmax + bin_width, by = bin_width)

bin_df <- per_cell %>%
  mutate(
    dist_bin = cut(
      median_knn_distance,
      breaks = breaks,
      include.lowest = TRUE,
      right = TRUE
    )
  ) %>%
  filter(!is.na(dist_bin)) %>%
  group_by(tool, tissue, platform, dist_bin) %>%
  summarise(
    n_cells = n(),
    x = mean(median_knn_distance, na.rm = TRUE),
    y = mean(per_cell_correlation, na.rm = TRUE),
    .groups = "drop"
  ) %>%
  group_by(tool, tissue, platform) %>%
  mutate(pct_cells = 100 * n_cells / sum(n_cells)) %>%
  ungroup()

correlation_stats <- function(d) {
  n_bins <- nrow(d)
  if (n_bins < 3 || sd(d$x) == 0 || sd(d$y) == 0) {
    return(tibble(n_bins = n_bins, r = NA_real_, p = NA_real_, slope = NA_real_))
  }
  test <- cor.test(d$x, d$y, method = "pearson")
  fit <- lm(y ~ x, data = d)
  tibble(
    n_bins = n_bins,
    r = unname(test$estimate),
    p = test$p.value,
    slope = unname(coef(fit)[["x"]])
  )
}

stats_df <- bin_df %>%
  group_by(tool, platform) %>%
  group_modify(~ correlation_stats(.x)) %>%
  ungroup() %>%
  mutate(label = if_else(
    is.finite(r),
    sprintf("R = %.2f\nP = %s", r, format.pval(p, digits = 1, eps = 0.001)),
    "Insufficient bins\nfor correlation"
  ))
write.csv(stats_df, out_stats, row.names = FALSE)

tool_order <- c("TransGCN", "SpaGE", "GraphST", "Tangram", "stPlus", "Seurat", "PASTA")
tool_order <- intersect(tool_order, unique(per_cell$tool))
platform_order <- intersect(c("Xenium", "Visium HD"), unique(per_cell$platform))
if (!length(tool_order) || !length(platform_order)) {
  stop("Input must contain at least one recognized tool and spatial platform")
}
panel_order <- unlist(lapply(platform_order, function(platform) {
  paste(platform, tool_order, sep = "__")
}))
bin_df$tool <- factor(bin_df$tool, levels = tool_order)
stats_df$tool <- factor(stats_df$tool, levels = tool_order)
bin_df$platform <- factor(bin_df$platform, levels = platform_order)
stats_df$platform <- factor(stats_df$platform, levels = platform_order)
bin_df$panel_id <- factor(paste(bin_df$platform, bin_df$tool, sep = "__"), levels = panel_order)
stats_df$panel_id <- factor(paste(stats_df$platform, stats_df$tool, sep = "__"), levels = panel_order)

p <- ggplot(bin_df, aes(x = x, y = y)) +
  geom_point(aes(color = pct_cells), size = 1.5, alpha = 0.9) +
  geom_smooth(
    aes(group = interaction(tool, platform)),
    method = "lm",
    formula = y ~ x,
    se = FALSE,
    color = "grey20",
    linewidth = 0.45
  ) +
  geom_label(
    data = stats_df,
    aes(label = label),
    x = -Inf,
    y = Inf,
    hjust = -0.05,
    vjust = 1.1,
    inherit.aes = FALSE,
    size = 3.36,
    fill = "white",
    linewidth = 0,
    label.padding = grid::unit(0.08, "lines")
  ) +
  scale_color_viridis_c(option = "C", name = "% of dataset cells\nin distance bin") +
  facet_wrap(
    vars(panel_id),
    nrow = 2,
    scales = "free_x",
    labeller = labeller(panel_id = function(x) sub("^.*__", "", x)),
    drop = TRUE
  ) +
  labs(
    x = paste0("Mean kNN distance (bin width = ", bin_width, ")"),
    y = "Mean per-cell correlation",
    title = "Per-cell imputation performance vs. spatial distance"
  ) +
  theme_bw(base_size = 11) +
  theme(
    strip.text = element_text(face = "plain", size = 11),
    plot.title = element_text(hjust = 0.5, size = 16),
    axis.text = element_blank(),
    axis.title = element_text(size = 12),
    legend.position = "right",
    legend.title = element_text(size = 11),
    legend.text = element_text(size = 10)
  )

plot_grob <- ggplotGrob(p)
facet_layout <- ggplot_build(p)$layout$layout
plot_grob <- gtable::gtable_add_cols(plot_grob, grid::unit(0.24, "in"), pos = 0)
panel_grobs <- plot_grob$layout[grepl("^panel-", plot_grob$layout$name), ]
for (platform in platform_order) {
  platform_layout <- facet_layout[facet_layout$panel_id == paste(platform, tool_order[1], sep = "__") |
                                    grepl(paste0("^", platform, "__"), as.character(facet_layout$panel_id)), ]
  panel_names <- paste0("panel-", platform_layout$COL, "-", platform_layout$ROW)
  panel_rows <- panel_grobs[match(panel_names, panel_grobs$name), ]
  panel_rows <- panel_rows[!is.na(panel_rows$t), ]
  platform_row <- unique(platform_layout$ROW)
  strip_name <- paste0("strip-t-", unique(platform_layout$COL), "-", platform_row)
  strip_rows <- plot_grob$layout[plot_grob$layout$name %in% strip_name, ]
  top <- min(c(panel_rows$t, strip_rows$t), na.rm = TRUE)
  bottom <- max(panel_rows$b, na.rm = TRUE)
  plot_grob <- gtable::gtable_add_grob(
    plot_grob,
    grid::textGrob(platform, rot = 90, gp = grid::gpar(fontsize = 11, fontface = "plain")),
    t = top, b = bottom, l = 1, r = 1,
    clip = "off", name = paste0("platform-label-", gsub(" ", "-", platform))
  )
}

ggsave(out_png, plot_grob, width = 9, height = 5, dpi = 300, bg = "white")
record_dir <- dirname(out_png)
writeLines(capture.output(sessionInfo()), file.path(record_dir, "figure4g_R_sessionInfo.txt"))
writeLines(c(
  paste0("created_utc=", format(Sys.time(), tz = "UTC", usetz = TRUE)),
  paste0("command=", paste(commandArgs(), collapse = " ")),
  paste0("input_csv=", normalizePath(per_cell_path, winslash = "/", mustWork = TRUE)),
  paste0("output_png=", normalizePath(out_png, winslash = "/", mustWork = TRUE)),
  paste0("output_statistics=", normalizePath(out_stats, winslash = "/", mustWork = TRUE))
), file.path(record_dir, "figure4g_run_record.txt"))
message("Wrote ", out_png)
message("Wrote ", out_stats)
