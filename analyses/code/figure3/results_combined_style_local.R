# Combine saved Xenium and Visium scores; existing scripts/figures are untouched.
suppressPackageStartupMessages(library(tidyverse))
script_arg <- grep("^--file=", commandArgs(), value = TRUE)
plot_dir <- if (length(script_arg)) {
  dirname(normalizePath(sub("^--file=", "", script_arg[1]), winslash = "/", mustWork = TRUE))
} else if (file.exists("results_combined_style_local.R")) {
  getwd()
} else {
  file.path(getwd(), "plot")
}
trailing_args <- commandArgs(trailingOnly = TRUE)
if (length(trailing_args) > 2) {
  stop("Usage: Rscript results_combined_style_local.R [score_root] [output_dir]")
}
score_dir <- if (length(trailing_args) >= 1) {
  normalizePath(trailing_args[1], winslash = "/", mustWork = TRUE)
} else {
  plot_dir
}
out_dir <- if (length(trailing_args) >= 2) {
  normalizePath(trailing_args[2], winslash = "/", mustWork = FALSE)
} else {
  file.path(plot_dir, "combined_results")
}
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)
platforms <- c("Xenium", "Visium")
models <- c("SpaGE", "GraphST", "Seurat", "Tangram", "stPlus", "PASTA", "TransGCN")
tissues <- c("Brain Normal", "Skin Cancer", "Breast Cancer", "Colon Cancer",
             "Lung Normal", "Ovarian Cancer", "Prostate Normal", "All tissues")
palette <- setNames(scales::hue_pal()(length(models)), models)
shapes <- c(Xenium = 16, Visium = 21)
platform_labels <- c(Xenium = "Xenium", Visium = "Visium HD")
number_size <- 6 # millimetres; approximately 17 pt on the export canvas
inputs <- tibble()

read_scores <- function(platform, relative_path) {
  path <- file.path(score_dir, relative_path)
  if (!file.exists(path)) stop("Missing saved scores: ", path)
  inputs <<- bind_rows(inputs, tibble(platform = platform, input_csv = path))
  readr::read_csv(path, show_col_types = FALSE) %>%
    mutate(model = recode(as.character(model), "Graph ST" = "GraphST"),
           platform = factor(platform, levels = platforms))
}
read_recall_means <- function(platform, relative_path) {
  path <- file.path(score_dir, relative_path)
  if (!file.exists(path)) stop("Missing saved recall scores: ", path)
  readr::read_csv(path, show_col_types = FALSE) %>%
    mutate(model = recode(as.character(model), "Graph ST" = "GraphST")) %>%
    filter(is.finite(recall)) %>%
    group_by(tissue, model) %>%
    summarise(mean_recall = mean(recall), .groups = "drop") %>%
    mutate(tissue = factor(tissue, levels = tissues),
           platform = factor(platform, levels = platforms))
}
check_groups <- function(data, expected) {
  groups <- data %>% distinct(platform, tissue, model)
  if (nrow(groups) != expected) stop("Incomplete platform/tissue/model coverage: ", nrow(groups), " groups.")
}
combined_theme <- function() {
  theme_classic(base_size = 28) +
    theme(legend.position = "bottom", legend.title = element_blank(),
          axis.text = element_text(size = 26, color = "black"),
          axis.title = element_text(size = 28),
          strip.text = element_text(size = 28),
          plot.title = element_text(size = 32),
          legend.text = element_text(size = 26),
          panel.spacing = grid::unit(0.7, "lines"),
          plot.margin = margin(14, 18, 14, 14))
}
platform_scale <- function() {
  scale_shape_manual(values = shapes, breaks = platforms,
                     labels = unname(platform_labels[platforms]),
                     guide = guide_legend(override.aes = list(color = "black", fill = "white", size = 5)))
}
# Use one wide canvas for all three main metrics so they stack at equal size.
save_figure <- function(p, stem, width = 28, height = 10) {
  ggsave(file.path(out_dir, paste0(stem, ".png")), p, width = width, height = height, dpi = 300, bg = "white")
  ggsave(file.path(out_dir, paste0(stem, ".svg")), p, device = grDevices::svg,
         width = width, height = height, bg = "white")
}

# 1. Correlation: paired filled/hollow boxes with platform-specific means.
corr <- bind_rows(
  read_scores("Xenium", "xenium_bat_results/per_gene_correlation_values.csv"),
  read_scores("Visium", "visium_results/per_gene_correlation_values.csv")
) %>% filter(level == "per_gene", is.finite(corr))
check_groups(corr, 98)
corr_model_order <- corr %>%
  group_by(model) %>%
  summarise(order_score = mean(corr), .groups = "drop") %>%
  arrange(desc(order_score), match(model, models)) %>%
  pull(model)
corr <- bind_rows(corr, mutate(corr, tissue = "All tissues")) %>%
  mutate(tissue = factor(tissue, levels = tissues),
         x = match(model, corr_model_order) + if_else(platform == "Xenium", -0.19, 0.19),
         fill_key = paste(model, platform, sep = "::"))
fill_palette <- c(setNames(scales::alpha(palette, 0.65), paste(models, "Xenium", sep = "::")),
                  setNames(rep("white", length(models)), paste(models, "Visium", sep = "::")))
corr_means <- corr %>% group_by(tissue, model, platform, x) %>%
  summarise(mean_corr = mean(corr), .groups = "drop")
write_csv(corr_means, file.path(out_dir, "correlation_mean_labels.csv"))
p_corr <- ggplot(corr, aes(x = x, y = corr, group = interaction(model, platform))) +
  geom_boxplot(aes(fill = fill_key, color = model), width = 0.32, outlier.shape = NA,
               linewidth = 0.9) +
  geom_point(data = corr_means, aes(y = mean_corr, shape = platform),
             color = "black", fill = "white", size = 3.3, stroke = 0.9) +
  geom_text(data = corr_means, aes(y = if_else(platform == "Xenium", 1.48, 1.22), label = sprintf("%.2f", mean_corr)),
            color = "black", size = number_size) +
  scale_color_manual(values = palette, guide = "none") +
  scale_fill_manual(values = fill_palette, guide = "none") +
  platform_scale() +
  scale_x_continuous(breaks = seq_along(corr_model_order), labels = corr_model_order,
                     limits = c(0.5, length(corr_model_order) + 0.5)) +
  coord_cartesian(ylim = c(-1, 1.65)) +
  facet_wrap(~tissue, nrow = 2) +
  labs(title = "Top gene correlation (Xenium and Visium HD)", x = "Model", y = "Correlation") +
  combined_theme() + theme(axis.text.x = element_text(angle = 30, hjust = 1))
save_figure(p_corr, "correlation_boxplot_xenium_visium")

# 2. Recall: pair saved percentile summaries with mean recall markers.
recall <- bind_rows(
  read_scores("Xenium", "xenium_recall_interval_results/recall_percentile_summary.csv"),
  read_scores("Visium", "visium_recall_interval_results/recall_percentile_summary.csv")
) %>% mutate(tissue = factor(tissue, levels = tissues))
check_groups(recall, 112)
recall_means <- bind_rows(
  read_recall_means("Xenium", "xenium_recall_results/recall_values.csv"),
  read_recall_means("Visium", "visium_recall_results/recall_values.csv")
)
recall <- recall %>% left_join(recall_means, by = c("tissue", "model", "platform"))
stopifnot(!anyNA(recall$mean_recall))
recall_rank <- recall %>%
  group_by(tissue, model) %>%
  summarise(order_score = mean(mean_recall), .groups = "drop") %>%
  arrange(tissue, order_score, match(model, models)) %>%
  mutate(recall_panel_key = paste(as.character(tissue), model, sep = "::"))
recall <- recall %>%
  left_join(recall_rank %>% select(tissue, model, recall_panel_key), by = c("tissue", "model")) %>%
  mutate(recall_panel_key = factor(recall_panel_key, levels = recall_rank$recall_panel_key))
write_csv(recall, file.path(out_dir, "recall_percentile_summary.csv"))
recall_headers <- recall_rank %>%
  group_by(tissue) %>% slice_tail(n = 1) %>% ungroup() %>%
  select(tissue, recall_panel_key) %>%
  crossing(platform = factor(platforms, levels = platforms)) %>%
  mutate(label_x = if_else(platform == "Xenium", 1.22, 1.70))
 p_recall <- ggplot(recall, aes(y = recall_panel_key, color = model)) +
  lapply(c("Xenium", "Visium"), function(platform_name) {
    platform_data <- filter(recall, platform == platform_name)
    offset <- position_nudge(y = if (platform_name == "Xenium") 0.24 else -0.24)
    list(
      geom_segment(data = platform_data, aes(x = p10, xend = p90, yend = recall_panel_key),
                   position = offset, linewidth = 0.8),
      geom_segment(data = platform_data, aes(x = p25, xend = p75, yend = recall_panel_key),
                   position = offset, linewidth = 2.8, lineend = "round"),
      geom_point(data = platform_data, aes(x = mean_recall, shape = platform), position = offset,
                 color = "black", fill = "white", size = 4, stroke = 1)
    )
  }) +
  geom_text(aes(x = if_else(platform == "Xenium", 1.22, 1.70),
                label = sprintf("%.2f", mean_recall)),
            color = "black", size = number_size) +
  geom_point(data = recall_headers, aes(x = label_x, y = recall_panel_key, shape = platform),
             position = position_nudge(y = 0.8), inherit.aes = FALSE,
             color = "black", fill = "white", size = 4, stroke = 1,
             show.legend = FALSE) +
  scale_color_manual(values = palette, guide = "none") + platform_scale() +
  scale_x_continuous(limits = c(0, 1.94), breaks = c(0, 0.5, 1),
                     expand = expansion(mult = c(0.03, 0.03))) +
  scale_y_discrete(labels = function(x) sub("^.*::", "", x),
                   expand = expansion(add = c(0.6, 1.2))) +
  facet_wrap(~tissue, nrow = 2, scales = "free_y") +
  labs(title = "Recall distribution (Xenium and Visium HD)", x = "Recall score", y = NULL) +
  combined_theme()
save_figure(p_recall, "recall_intervals_xenium_visium")

# 3. RMSE: one model order per panel, ranked by the two platforms' average.
rmse <- bind_rows(
  read_scores("Xenium", "xenium_rmse_results/rmse_summary.csv"),
  read_scores("Visium", "visium_rmse_results/rmse_summary.csv")
) %>% mutate(tissue = factor(tissue, levels = c(tissues[1:7], "Mean across tissues")))
check_groups(rmse, 112)
write_csv(rmse, file.path(out_dir, "rmse_summary.csv"))
# The plot occupies 0..panel_max; two annotation columns occupy the space after it.
rmse_breaks <- function(limits) {
  panel_max <- limits[2] / (1.94 * 1.04)
  ticks <- pretty(c(0, panel_max), n = 3)
  ticks[ticks >= 0 & ticks <= panel_max * (1 + 1e-8)]
}
for (metric in c("median_normalized_rmse", "median_rmse")) {
  model_scores <- rmse %>% mutate(value = .data[[metric]])
  rank_order <- model_scores %>% group_by(tissue, model) %>%
    summarise(rank_score = mean(value), .groups = "drop") %>%
    arrange(tissue, desc(rank_score), model) %>% group_by(tissue) %>%
    mutate(row = row_number()) %>% ungroup()
  dots <- model_scores %>% left_join(rank_order, by = c("tissue", "model")) %>%
    mutate(row_key = paste(tissue, model, sep = "::"))
  key_levels <- rank_order %>% transmute(key = paste(tissue, model, sep = "::")) %>% pull(key)
  dots <- dots %>% mutate(row_key = factor(row_key, levels = key_levels)) %>%
    group_by(tissue) %>% mutate(panel_max = max(value),
                               label_x = panel_max * if_else(platform == "Xenium", 1.22, 1.70)) %>%
    ungroup()
  rmse_headers <- dots %>% distinct(tissue, platform, label_x, panel_max)
  position <- position_dodge(width = 0.9, orientation = "y", reverse = TRUE)
  normalized <- metric == "median_normalized_rmse"
  p_rmse <- ggplot(dots, aes(x = value, y = row_key, color = model, group = platform)) +
    geom_point(aes(shape = platform), position = position, fill = "white", size = 4.5, stroke = 1.2) +
    geom_text(aes(x = label_x, label = sprintf("%.2f", value)),
              color = "black", size = number_size) +
    geom_point(data = rmse_headers, aes(x = label_x, shape = platform), y = length(models) + 0.8,
               inherit.aes = FALSE, color = "black", fill = "white", size = 4, stroke = 1,
               show.legend = FALSE) +
    geom_blank(aes(x = panel_max * 1.94)) +
    scale_color_manual(values = palette, guide = "none") + platform_scale() +
    scale_y_discrete(labels = function(x) sub("^.*::", "", x), expand = expansion(add = c(0.6, 1.2))) +
    scale_x_continuous(limits = c(0, NA), expand = expansion(mult = c(0.04, 0.04)),
                       breaks = rmse_breaks) +
    facet_wrap(~tissue, nrow = 2, scales = "free") +
    labs(title = paste0(if (normalized) "Median normalized RMSE" else "Median RMSE on saved expression scales",
                        " (Xenium and Visium HD)"),
         x = if (normalized) "RMSE / true-expression SD (lower is better)" else "RMSE on saved expression scale", y = NULL) +
    combined_theme()
  save_figure(p_rmse, if (normalized) "normalized_rmse_xenium_visium" else "raw_rmse_xenium_visium")
  if (normalized) p_rmse_normalized <- p_rmse
}

# Keep the normalized RMSE ordering available for its own panels.
stack_order <- p_rmse_normalized$data %>% distinct(tissue, model, row) %>%
  mutate(tissue = if_else(as.character(tissue) == "Mean across tissues",
                          "All tissues", as.character(tissue)),
         tissue = factor(tissue, levels = tissues)) %>%
  arrange(tissue, row) %>% mutate(row_key = paste(tissue, model, sep = "::"))
recall_stack_data <- recall %>% mutate(row_key = recall_panel_key)
stopifnot(!anyNA(recall_stack_data$row_key))
write_csv(stack_order, file.path(out_dir, "stacked_model_order.csv"))
p_recall_stack <- ggplot(recall_stack_data, aes(y = row_key, color = model, group = platform)) +
  lapply(c("Xenium", "Visium"), function(platform_name) {
    platform_data <- filter(recall_stack_data, platform == platform_name)
    # Nudge both segment endpoints so the percentile intervals stay horizontal.
    offset <- position_nudge(y = if (platform_name == "Xenium") 0.225 else -0.225)
    list(
      geom_segment(data = platform_data, aes(x = p10, xend = p90, yend = row_key),
                   position = offset, linewidth = 0.8),
      geom_segment(data = platform_data, aes(x = p25, xend = p75, yend = row_key),
                   position = offset, linewidth = 2.8, lineend = "round"),
      geom_point(data = platform_data, aes(x = mean_recall, shape = platform), position = offset,
                 color = "black", fill = "white", size = 4, stroke = 1)
    )
  }) +
  geom_text(aes(x = if_else(platform == "Xenium", 1.22, 1.70), label = sprintf("%.2f", mean_recall)),
            color = "black", size = number_size) +
  geom_point(data = recall_headers, aes(x = label_x, y = recall_panel_key, shape = platform),
             position = position_nudge(y = 0.8), inherit.aes = FALSE,
             color = "black", fill = "white", size = 4, stroke = 1,
             show.legend = FALSE) +
  scale_color_manual(values = palette, guide = "none") + platform_scale() +
  scale_x_continuous(limits = c(0, 1.94), breaks = c(0, 0.5, 1),
                     expand = expansion(mult = c(0.03, 0.03))) +
  scale_y_discrete(labels = function(x) sub("^.*::", "", x),
                   expand = expansion(add = c(0.6, 1.2))) +
  facet_wrap(~tissue, nrow = 2, scales = "free_y") +
  labs(title = "Recall distribution (Xenium and Visium HD)", x = "Recall score", y = NULL) +
  combined_theme() + theme(legend.position = "none")

# Preserve three equal-height areas and one shared legend at the very bottom.
stacked_plots <- lapply(list(p_corr + theme(legend.position = "none"),
                            p_recall_stack, p_rmse_normalized), ggplotGrob)
stacked_figure <- gtable::gtable(
  widths = grid::unit(1, "null"),
  heights = grid::unit(rep(1, 3), "null")
)
stacked_figure <- gtable::gtable_add_grob(
  stacked_figure, grobs = stacked_plots, t = seq_along(stacked_plots), l = 1,
  clip = "off", name = c("correlation", "recall", "normalized_rmse")
)
save_figure(stacked_figure, "all_three_metrics_stacked_xenium_visium", 28, 30)
ggplot2::ggsave(
  file.path(out_dir, "figure3.jpg"),
  stacked_figure, width = 28, height = 30, dpi = 300, bg = "white", device = "jpeg"
)

# Retain the additional PASTA-only view, labeled for the loaded feature type.
pasta <- rmse %>% filter(model == "PASTA") %>%
  mutate(tissue = factor(tissue, levels = rev(c(tissues[1:7], "Mean across tissues"))),
         panel_max = max(median_normalized_rmse),
         label_x = panel_max * if_else(platform == "Xenium", 1.22, 1.70))
pasta_headers <- pasta %>% distinct(platform, label_x)
pasta_kind <- if (n_distinct(pasta$feature_type) == 1) unique(pasta$feature_type) else "feature"
p_pasta <- ggplot(pasta, aes(x = median_normalized_rmse, y = tissue, group = platform)) +
  geom_point(aes(shape = platform), color = palette[["PASTA"]], fill = "white", size = 4.5,
             stroke = 1.2, position = position_dodge(width = 0.9, orientation = "y", reverse = TRUE)) +
  geom_text(aes(x = label_x, label = sprintf("%.2f", median_normalized_rmse)), size = number_size) +
  geom_point(data = pasta_headers, aes(x = label_x, shape = platform), y = 8.8,
             inherit.aes = FALSE, color = "black", fill = "white", size = 4, stroke = 1,
             show.legend = FALSE) +
  geom_blank(aes(x = panel_max * 1.94)) +
  platform_scale() +
  scale_y_discrete(expand = expansion(add = c(0.6, 1.2))) +
  scale_x_continuous(limits = c(0, NA), expand = expansion(mult = c(0.04, 0.04)), breaks = rmse_breaks) +
  labs(title = paste0("PASTA: median normalized ", pasta_kind, " RMSE (Xenium and Visium HD)"),
       x = "RMSE / true-expression SD (lower is better)", y = NULL) + combined_theme()
save_figure(p_pasta, paste0("pasta_", pasta_kind, "_rmse_xenium_visium"), 24, 12)
write_csv(inputs, file.path(out_dir, "input_score_tables.csv"))
writeLines(capture.output(sessionInfo()), file.path(out_dir, "R_sessionInfo.txt"))
writeLines(c(
  paste0("created_utc=", format(Sys.time(), tz = "UTC", usetz = TRUE)),
  paste0("command=", paste(commandArgs(), collapse = " ")),
  paste0("score_root=", score_dir),
  paste0("output_dir=", out_dir)
), file.path(out_dir, "R_run_record.txt"))
message("Saved combined figures to ", out_dir)
