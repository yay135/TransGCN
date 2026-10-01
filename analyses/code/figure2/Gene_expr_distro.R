library(SingleCellExperiment)
library(zellkonverter)
library(Matrix)
library(ggplot2)
library(dplyr)


rnaseq_files <- list(
  "../GSE205506/combined_union.h5ad",
  "../GSE227136/combined_union.h5ad",
  "../GSE72056/scRNAseq_with_inferred_coords.h5ad",
  "../Human_Breast_Cancer/scRNAseq_with_inferred_coords.h5ad"
)

cosmx_files <- list(
  "../yeh_hgsoc/cosmx_ovary.h5ad"
)

xenium_files <- list(
  "../GSE205506/Xenium_V1_hColon_Cancer_Base_FFPE_outs.h5ad",
  "../GSE227136/Xenium_Preview_Human_Non_diseased_Lung_With_Add_on_FFPE_outs.h5ad",
  "../GSE72056/Xenium_V1_hSkin_Melanoma_Base_FFPE_outs.h5ad",
  "../Human_Breast_Cancer/Xenium_V1_FFPE_Human_Breast_IDC_With_Addon_outs_xenium_output.h5ad"
)


visium_files <- list(
  "../GSE205506_visium/visium_conformed.h5ad",
  "../GSE227136_visium/visium_conformed.h5ad",
  "../GSE72056_visium/visium_conformed.h5ad",
  "../Human_Breast_Cancer_visium/visium_conformed.h5ad"
)


cos_list <- lapply(cosmx_files, function(f) readH5AD(f, reader = "R"))
names(cos_list) <- list( "Human Ovary Cancer CosMx")

sce_list <- lapply(xenium_files, function(f) readH5AD(f, reader = "R"))
names(sce_list) <- list(
  "Human Colon Cancer Xen",
  "Human Lung Cancer Xen",
  "Human Skin Cancer Xen",
  "Human Breast Cancer Xen"
)

scp_list <- lapply(visium_files, function(f) readH5AD(f, reader = "R"))
names(scp_list) <- list(
  "Human Colon Cancer Visium",
  "Human Lung Cancer Visium",
  "Human Skin Cancer Visium",
  "Human Breast Cancer Visium"
)

rnaseq_list <- lapply(rnaseq_files, function(f) readH5AD(f, reader = "R"))
names(rnaseq_list) <- list(
  "Human Colon Cancer Rseq",
  "Human Lung Cancer Rseq",
  "Human Skin Cancer Rseq",
  "Human Breast Cancer Rseq"
)

all_list <- c(rnaseq_list, sce_list, scp_list, cos_list)


sample_info <- data.frame(
  sample = names(all_list),
  Platform = c(rep(c("scRNA-seq"), 4), rep(c("Xenium"), 4), rep(c("Visium HD"), 4), rep(c("CosMx"), 1)),
  Tissue = c(
    "Human Colon Cancer", "Human Lung Normal",
    "Human Skin Cancer", "Human Breast Cancer",
    "Human Colon Cancer", "Human Lung Normal",
    "Human Skin Cancer", "Human Breast Cancer",
    "Human Colon Cancer", "Human Lung Normal",
    "Human Skin Cancer", "Human Breast Cancer",
   "Human Ovarian Cancer"
  ),
  stringsAsFactors = FALSE
)


expr_means_list <- lapply(names(all_list), function(sname) {
  se <- all_list[[sname]]
  mat <- assay(se, "X") # genes x cells, this is your "X" assay

  if (sample_info$Platform[sample_info$sample == sname] %in% c("CosMx", "scRNA-seq")) {
    print(sname)
    mat_log <- mat
  } else {
    mat_log <- log1p(mat)
  }

  gene_means <- Matrix::rowMeans(mat_log)
  data.frame(
    sample = sname,
    Platform = sample_info$Platform[sample_info$sample == sname],
    mean_log_expr = as.numeric(gene_means),
    stringsAsFactors = FALSE
  )
})

expr_means_df <- bind_rows(expr_means_list)

# expr_means_df <- expr_means_df %>%
#   left_join(sample_info, by = "sample")

expr_means_filt <- expr_means_df %>%
  group_by(Platform) %>%
  filter(mean_log_expr > 0.1) %>% # tweak threshold if needed
  ungroup()


ggplot(
  expr_means_filt,
  aes(x = mean_log_expr, color = Platform)
) +
  geom_density(alpha = 0.5) +
  # facet_grid(Platform ~ .) +   # ← one column, stacked vertically
  theme_classic(base_size = 15) +
  labs(
    title = "Expression profile",
    x     = "Avg. log1p exp per gene",
    y     = "Density"
  ) +
  coord_cartesian(xlim = c(0, 1.5)) +
  scale_color_manual(
    values = c(
      "CosMx"     = "#1f77b4", # blue
      "scRNA-seq" = "#2ca02c", # green
      "Xenium"    = "#ff7f0e", # orange
      "Visium HD"    = "#FF0E0E"
    )
  ) +
  theme(
    legend.position = "none"
  )
ggsave("expression_Distro.png", height = 4, width = 3)



# build detection fraction per gene per sample
det_list <- lapply(names(all_list), function(sname) {
  sce <- all_list[[sname]]
  mat <- assay(sce, "X") # genes x cells
  det_frac <- Matrix::rowMeans(mat > 0) # fraction of cells expressing gene

  data.frame(
    sample = sname,
    det_frac = as.numeric(det_frac),
    stringsAsFactors = FALSE
  )
})

det_df <- bind_rows(det_list) %>% left_join(sample_info, by = "sample")


ggplot(det_df, aes(x = det_frac, color = Platform)) +
  geom_density(alpha = 0.5) +
  theme_classic(base_size = 15) +
  labs(
    title = "Detect fraction",
    x     = "Expressing cells frac.",
    y     = "Density"
  ) +
  coord_cartesian(xlim = c(0, 0.6)) +
  scale_color_manual(
    values = c(
      "CosMx"     = "#1f77b4", # blue
      "scRNA-seq" = "#2ca02c", # green
      "Xenium"    = "#ff7f0e",
      "Visium HD"    = "#FF0E0E" # orange
    )
  ) +
  theme(
    legend.position = c(0.6, 0.5), # Positions the legend near the left edge, centered vertically
  )

ggsave("detection_rate.png", height = 4, width =3)
