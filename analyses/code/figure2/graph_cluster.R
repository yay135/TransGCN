# Load packages
library(tidyverse)
library(ggplot2)
library(reshape2)
library(pheatmap)
library(dplyr)
library(arrow)

library(igraph)
library(ggraph)

# install.packages(c("tidyverse","patchwork"))
library(patchwork)

library(VennDiagram)
library(grid)

# This archived R implementation expects the manuscript-era Parquet exports,
# which are not part of the clean upload. The supported portable recreation is
# analyses/code/figure2/replot_figure2_inverse_rmad.py using bundled edge files.
legacy_parquet_dir <- Sys.getenv("TRANSGCN_LEGACY_PARQUET_DIR", unset = "")
read_legacy_edge_matrix <- function(filename) {
      if (!nzchar(legacy_parquet_dir)) {
            stop(
                  "Legacy edge Parquet inputs are not bundled. Set TRANSGCN_LEGACY_PARQUET_DIR only if you have the original exports; otherwise run analyses/code/figure2/replot_figure2_inverse_rmad.py.",
                  call. = FALSE
            )
      }
      path <- file.path(legacy_parquet_dir, filename)
      if (!file.exists(path)) stop("Missing legacy edge Parquet input: ", path, call. = FALSE)
      as.matrix(arrow::read_parquet(path))
}

psize <- 2

# Helper: compute cluster membership if missing (uses abs(weight) for Louvain)
ensure_membership <- function(g) {
      if (!"cluster" %in% vertex_attr_names(g)) {
            w <- if ("weight" %in% edge_attr_names(g)) abs(E(g)$weight) else NULL
            cl <- cluster_louvain(g, weights = w)
            V(g)$cluster <- as.factor(membership(cl))
      }
      g
}

# Main: extract per-graph node/cluster summaries
graph_cluster_stats <- function(g, graph_name,
                                major_min = 50,
                                major_frac = 0.01, # ≥1% of nodes by default
                                compute_cluster_density = TRUE) {
      g <- ensure_membership(g)

      n <- vcount(g)
      deg <- degree(g)
      nodes <- tibble(
            graph = graph_name,
            gene = V(g)$name %||% as.character(seq_len(n)),
            cluster = as.factor(V(g)$cluster),
            degree = as.numeric(deg)
      )

      # cluster-level summaries
      sizes <- nodes %>% count(cluster, name = "size")
      clust <- nodes %>%
            group_by(cluster) %>%
            summarise(
                  size = n(),
                  mean_degree = mean(degree),
                  median_degree = median(degree),
                  .groups = "drop"
            )

      if (compute_cluster_density) {
            # internal edge density per cluster (skip singletons)
            dens <- map_dfr(clust$cluster, function(cu) {
                  vids <- which(V(g)$cluster == cu)
                  if (length(vids) < 2) {
                        return(tibble(cluster = cu, density = NA_real_, edges = 0))
                  }
                  sg <- induced_subgraph(g, vids)
                  e <- ecount(sg)
                  max_e <- length(vids) * (length(vids) - 1) / 2
                  tibble(cluster = cu, density = if (max_e > 0) e / max_e else NA_real_, edges = e)
            })
            clust <- clust %>% left_join(dens, by = "cluster")
      }

      # major clusters definition
      thr <- max(major_min, ceiling(major_frac * n))
      clust <- clust %>% mutate(is_major = size >= thr)

      # graph-level summary
      summary <- tibble(
            graph = graph_name,
            n_nodes = n,
            n_edges = ecount(g),
            n_clusters = n_distinct(nodes$cluster),
            n_major_clusters = sum(clust$is_major),
            avg_nodes_per_cluster = mean(clust$size),
            sd_nodes_per_cluster = sd(clust$size),
            avg_degree_per_node = mean(nodes$degree),
            sd_degree_per_node = sd(nodes$degree)
      )

      list(summary = summary, nodes = nodes, clusters = clust)
}

`%||%` <- function(a, b) if (is.null(a)) b else a

fast_single_quantile <- function(x, p, na.rm = TRUE) {
      if (na.rm) x <- x[!is.na(x)]
      n <- length(x)
      if (n == 0) {
            return(NA_real_)
      }
      # Type-1 index (no interpolation); adjust if you want type=7 behavior
      k <- max(1L, min(n, floor((n - 1) * p) + 1L))
      sort(x, partial = k)[k]
}

# Example: 95th percentile

# ---- Example correlation matrix ----
corr1 <- read_legacy_edge_matrix("HOMO_SAPIENS.tsv_cor.parquet")
corr <- corr1
# thr <- fast_single_quantile(corr, 0.999)
# thr <- 40
# thr <- 1.5
thr <- 0.7
adj <- (abs(corr) >= thr) * abs(corr)
# ensure symmetry
adj <- pmax(adj, t(adj))
# remove not connected nodes
adj <- adj[rowSums(adj) > 1, colSums(adj) > 1]

g_corr <- graph_from_adjacency_matrix(adj, mode = "undirected", weighted = TRUE, diag = FALSE)
g_corr <- simplify(g_corr)

cl <- cluster_louvain(g_corr, weights = E(g_corr)$weight)
mem <- membership(cl)

V(g_corr)$cluster <- as.factor(mem)

ggraph(g_corr, layout = "fr") +
      geom_edge_link(aes(alpha = abs(weight)), color = "gray60") +
      geom_node_point(size = 2, aes(color = cluster)) +
      scale_color_discrete(guide = "none") +
      labs(x = "FR X", y = "FR Y", title = "Correlation") +
      theme_minimal(base_size = 12) + # use minimal instead of void
      theme(
            axis.title = element_text(size = 12),
            axis.text = element_blank(), # optional: keep no tick labels
            panel.grid = element_blank(),
            plot.background = element_rect(fill = "white"),
            legend.position = "none"
      )


ggsave("cor_graph_400k.png", height = 4, width = 4)

# ---- Example covariance matrix ----
corr2 <- read_legacy_edge_matrix("HOMO_SAPIENS.tsv_cov.parquet")
corr <- corr2
# thr <- fast_single_quantile(corr, 0.999)
# thr <- 40
thr <- 1.5
# thr <- 0.7
adj <- (abs(corr) >= thr) * abs(corr)
# ensure symmetry
adj <- pmax(adj, t(adj))
# remove not connected nodes
adj <- adj[rowSums(adj) > 0, colSums(adj) > 0]

g_cov <- graph_from_adjacency_matrix(adj, mode = "undirected", weighted = TRUE, diag = FALSE)
g_cov <- simplify(g_cov)


cl <- cluster_louvain(g_cov, weights = E(g_cov)$weight)
mem <- membership(cl)

V(g_cov)$cluster <- as.factor(mem)

ggraph(g_cov, layout = "fr") +
      geom_edge_link(aes(alpha = abs(weight)), color = "gray60") +
      geom_node_point(size = psize, aes(color = cluster)) +
      scale_color_discrete(guide = "none") +
      labs(x = "FR X", y = "FR Y", title = "Covariance") +
      theme_minimal(base_size = 12) + # use minimal instead of void
      theme(
            axis.title = element_text(size = 12),
            axis.text = element_blank(), # optional: keep no tick labels
            panel.grid = element_blank(),
            plot.background = element_rect(fill = "white"),
            legend.position = "none"
      )


ggsave("cov_graph_400k.png", height = 4, width = 4)


# ---- Example inverse RMAD matrix ----
# Inverse RMAD is the score used for edge selection: larger values indicate
# stronger tissue-specific separation. Use a fixed cutoff so this illustrative
# graph is comparable in scale to the correlation and covariance graphs above.
corr3 <- read_legacy_edge_matrix("HOMO_SAPIENS.tsv_ratio_MAD_inv.parquet")
corr <- corr3
thr <- 50
adj <- (abs(corr) >= thr) * abs(corr)
# ensure symmetry
adj <- pmax(adj, t(adj))
# remove not connected nodes
adj <- adj[rowSums(adj) > 0, colSums(adj) > 0]

g_rm <- graph_from_adjacency_matrix(adj, mode = "undirected", weighted = TRUE, diag = FALSE)
g_rm <- simplify(g_rm)


cl <- cluster_louvain(g_rm, weights = E(g_rm)$weight)
mem <- membership(cl)

V(g_rm)$cluster <- as.factor(mem)

ggraph(g_rm, layout = "fr") +
      geom_node_point(size = psize, aes(color = cluster)) +
      scale_color_discrete(guide = "none") +
      labs(x = "FR X", y = "FR Y", title = "Inverse RMAD") +
      theme_minimal(base_size = 12) + # use minimal instead of void
      theme(
            axis.title = element_text(size = 12),
            axis.text = element_blank(), # optional: keep no tick labels
            panel.grid = element_blank(),
            plot.background = element_rect(fill = "white"),
            legend.position = "none"
      )


ggsave("mad_graph_400k_inverse_rmad.png", height = 4, width = 4)


# ---- Example combined matrix ----

# thr <- fast_single_quantile(corr, 0.999)
thr3 <- thr
thr2 <- 1.5
thr1 <- 0.7
adj1 <- (abs(corr1) >= thr1) * abs(corr1)
adj2 <- (abs(corr2) >= thr2) * abs(corr2)
adj3 <- (abs(corr3) >= thr3) * abs(corr3)
# ensure symmetry
adj1 <- pmax(adj1, t(adj1))
adj2 <- pmax(adj2, t(adj2))
adj3 <- pmax(adj3, t(adj3))

adj1 <- adj1 > 0 & adj1 < 1
adj2 <- adj2 > 0
adj3 <- adj3 > 0

# union adj
adj <- pmax(adj1, adj2, adj3)

# remove not connected

adj <- adj[rowSums(adj) > 0, colSums(adj) > 0]

g <- graph_from_adjacency_matrix(adj, mode = "undirected", weighted = FALSE, diag = FALSE)
g <- simplify(g)


cl <- cluster_louvain(g, weights = E(g)$weight)
mem <- membership(cl)

V(g)$cluster <- as.factor(mem)

ggraph(g, layout = "fr") +
      geom_edge_link(aes(alpha = 0.5), color = "gray60") +
      geom_node_point(size = psize, aes(color = cluster)) +
      scale_color_discrete(guide = "none") +
      labs(x = "FR X", y = "FR Y", title = "Combined Union") +
      theme_minimal(base_size = 15) + # use minimal instead of void
      theme(
            axis.title = element_text(size = 12),
            axis.text = element_blank(), # optional: keep no tick labels
            panel.grid = element_blank(),
            plot.background = element_rect(fill = "white"),
            legend.position = "none"
      )


ggsave("comined_graph_400k.png", height = 6, width = 6)


# Figure 2L summarizes the full top-5% edge graph for each metric, matching
# the edge-selection rule used for the Figure 2K overlap diagram.
top5_graph <- function(M) {
      ut <- upper.tri(M, diag = FALSE)
      vals <- abs(M[ut])
      cutoff <- as.numeric(quantile(vals, probs = 0.95, na.rm = TRUE, type = 7))
      adj <- (abs(M) >= cutoff) * abs(M)
      adj <- pmax(adj, t(adj))
      adj <- adj[rowSums(adj) > 0, colSums(adj) > 0]
      simplify(graph_from_adjacency_matrix(adj, mode = "undirected", weighted = TRUE, diag = FALSE))
}

g_corr_top5 <- top5_graph(corr1)
g_cov_top5 <- top5_graph(corr2)
g_rm_top5 <- top5_graph(corr3)

s1 <- graph_cluster_stats(g_corr_top5, "Correlation")
s2 <- graph_cluster_stats(g_cov_top5, "Covariance")
s3 <- graph_cluster_stats(g_rm_top5, "Inverse RMAD")

summ_all <- bind_rows(s1$summary, s2$summary, s3$summary)
nodes_all <- bind_rows(s1$nodes, s2$nodes, s3$nodes)
clust_all <- bind_rows(s1$clusters, s2$clusters, s3$clusters)

summ_long <- summ_all %>%
      select(graph, n_clusters, avg_nodes_per_cluster) %>%
      pivot_longer(
            cols = c(n_clusters, avg_nodes_per_cluster),
            names_to = "metric",
            values_to = "value"
      )

p_count <- summ_long %>%
      filter(metric == "n_clusters") %>%
      ggplot(aes(x = graph, y = value)) +
      geom_col(width = 0.42, fill = "#4C72B0") +
      geom_text(aes(label = round(value)), vjust = -0.3, size = 3) +
      labs(title = "Cluster Count", y = "count", x = NULL) +
      theme_minimal(base_size = 12) +
      theme(axis.text.x = element_text(angle = 30, hjust = 1))

p_size <- summ_long %>%
      filter(metric == "avg_nodes_per_cluster") %>%
      mutate(x_pos = (as.numeric(factor(graph, levels = c("Correlation", "Covariance", "Inverse RMAD"))) - 1) * 0.45 + 0.3) %>%
      ggplot(aes(x = x_pos, y = value)) +
      geom_col(width = 0.15, fill = "#DD8452") +
      geom_text(aes(label = round(value)), vjust = -0.3, size = 2.5) +
      labs(title = "Average Cluster Size", y = "genes per cluster", x = NULL) +
      theme_minimal(base_size = 12) +
      scale_x_continuous(
            breaks = c(0.3, 0.75, 1.2),
            labels = c("Correlation", "Covariance", "Inverse RMAD"),
            limits = c(0, 1.5)
      ) +
      theme(axis.text.x = element_text(angle = 30, hjust = 1))

(p_count + p_size + plot_layout(widths = c(0.7, 1.3))) + plot_annotation(title = "Graph Summary")

ggsave("mjor_inverse_rmad.png", width = 4, height = 4)


M1 <- corr1
M2 <- corr2
M3 <- corr3


get_top5_edge_idx <- function(M, use_abs = TRUE) {
  ut <- upper.tri(M, diag = FALSE)
  vals <- M[ut]

  if (use_abs) {
    vals <- abs(vals)
  }

  cutoff <- as.numeric(quantile(vals, probs = 0.95, na.rm = TRUE, type = 7))
  idx <- which(vals >= cutoff)

  list(
    idx = idx,
    cutoff = cutoff,
    n_edges = length(idx),
    n_total_upper = length(vals)
  )
}

# -----------------------------
# Extract the top 5% edges for Figure 2K
# -----------------------------
res1 <- get_top5_edge_idx(M1, use_abs = TRUE)
res2 <- get_top5_edge_idx(M2, use_abs = TRUE)
res3 <- get_top5_edge_idx(M3, use_abs = TRUE)

E1 <- res1$idx
E2 <- res2$idx
E3 <- res3$idx

cat("Matrix 1 cutoff:", res1$cutoff, "\n")
cat("Matrix 2 cutoff:", res2$cutoff, "\n")
cat("Matrix 3 cutoff:", res3$cutoff, "\n")
cat("Edges kept per matrix:\n")
cat("M1:", length(E1), "\n")
cat("M2:", length(E2), "\n")
cat("M3:", length(E3), "\n\n")

# -----------------------------
# Overlap counts
# -----------------------------
n123 <- length(Reduce(intersect, list(E1, E2, E3)))

n12 <- length(intersect(E1, E2)) - n123
n13 <- length(intersect(E1, E3)) - n123
n23 <- length(intersect(E2, E3)) - n123

n1_only <- length(setdiff(E1, union(E2, E3)))
n2_only <- length(setdiff(E2, union(E1, E3)))
n3_only <- length(setdiff(E3, union(E1, E2)))

cat("Overlap counts:\n")
cat("M1 only:", n1_only, "\n")
cat("M2 only:", n2_only, "\n")
cat("M3 only:", n3_only, "\n")
cat("M1 & M2 only:", n12, "\n")
cat("M1 & M3 only:", n13, "\n")
cat("M2 & M3 only:", n23, "\n")
cat("M1 & M2 & M3:", n123, "\n\n")

# Pairwise overlap rates
pair12 <- length(intersect(E1, E2))
pair13 <- length(intersect(E1, E3))
pair23 <- length(intersect(E2, E3))

cat("Pairwise overlap proportions:\n")
cat(sprintf("M1 vs M2: %.4f\n", pair12 / length(E1)))
cat(sprintf("M1 vs M3: %.4f\n", pair13 / length(E1)))
cat(sprintf("M2 vs M3: %.4f\n", pair23 / length(E2)))
cat("\n")

# Jaccard indices
j12 <- pair12 / length(union(E1, E2))
j13 <- pair13 / length(union(E1, E3))
j23 <- pair23 / length(union(E2, E3))

cat("Jaccard indices:\n")
cat(sprintf("M1 vs M2: %.4f\n", j12))
cat(sprintf("M1 vs M3: %.4f\n", j13))
cat(sprintf("M2 vs M3: %.4f\n", j23))
cat("\n")


options(scipen = 999)

n1 <- length(E1)
n2 <- length(E2)
n3 <- length(E3)

n12 <- length(intersect(E1, E2))
n13 <- length(intersect(E1, E3))
n23 <- length(intersect(E2, E3))
n123 <- length(Reduce(intersect, list(E1, E2, E3)))
formatKM <- function(x) {
  if (x >= 1e6) {
    paste0(round(x / 1e6, 1), "M")
  } else if (x >= 1e3) {
    paste0(round(x / 1e3, 1), "K")
  } else {
    as.character(x)
  }
}

# region counts
a_only <- n1 - n12 - n13 + n123
b_only <- n2 - n12 - n23 + n123
ab_only <- n12 - n123
c_only <- n3 - n13 - n23 + n123
ac_only <- n13 - n123
bc_only <- n23 - n123
abc <- n123

region_labels <- sapply(
  c(a_only, b_only, c_only, ab_only, ac_only, bc_only, abc),
  formatKM
)

png("graph_venn_inverse_rmad.png", width = 3.5, height = 3.5, units = "in", res = 300)

grid.newpage()

venn.plot <- draw.triple.venn(
  area1 = n1,
  area2 = n2,
  area3 = n3,
  n12 = n12,
  n13 = n13,
  n23 = n23,
  n123 = n123,
  category = c("Correlation", "Covariance", "Inverse RMAD"),
  fill = c("skyblue", "salmon", "palegreen3"),
  # move labels
  cat.pos = c(-30, 30, 180),   # top left, top right, bottom
  cat.dist = c(0.08, 0.08, 0.04),  # push top labels up, bottom label down
#   margin = 0.05,       
  alpha = 0.5,
  cex = 0,          # hide default region numbers
  cat.cex = 1.3,    # smaller set labels
  print.mode = "raw"
)

grid.draw(venn.plot)

# overlay formatted labels at the standard triple-venn positions
grid.text(region_labels[1], x = 0.18, y = 0.63, gp = gpar(fontsize = 13))
grid.text(region_labels[2], x = 0.82, y = 0.63, gp = gpar(fontsize = 13))
grid.text(region_labels[3], x = 0.50, y = 0.16, gp = gpar(fontsize = 13))
grid.text(region_labels[4], x = 0.50, y = 0.75, gp = gpar(fontsize = 12))
grid.text(region_labels[5], x = 0.30, y = 0.42, gp = gpar(fontsize = 10))
grid.text(region_labels[6], x = 0.70, y = 0.42, gp = gpar(fontsize = 10))
grid.text(region_labels[7], x = 0.50, y = 0.53, gp = gpar(fontsize = 10, fontface = "bold"))

dev.off()
