#!/usr/bin/env Rscript

suppressPackageStartupMessages({
  library(clusterProfiler)
  library(org.Hs.eg.db)
  library(data.table)
  library(dplyr)
})

args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 1L || length(args) > 2L) {
  stop("Usage: Rscript go_enrichment_7b.R <output-directory> [workers]")
}
out_dir <- normalizePath(args[[1]], winslash = "/", mustWork = TRUE)
requested_workers <- if (length(args) >= 2L) as.integer(args[[2]]) else 4L
if (is.na(requested_workers) || requested_workers < 1L) stop("workers must be a positive integer")
available_cores <- parallel::detectCores(logical = FALSE)
if (is.na(available_cores)) available_cores <- 1L
workers <- min(requested_workers, available_cores)
marker_file <- file.path(out_dir, "marker_gene_lists.csv")
universe_file <- file.path(out_dir, "gene_universes.csv")
markers <- fread(marker_file)
universes <- fread(universe_file)

required <- c("tissue", "cell_type", "source", "gene")
if (!all(required %in% names(markers)) || !all(required %in% names(universes))) {
  stop("Marker and universe CSVs must contain: ", paste(required, collapse = ", "))
}

map_symbols <- function(symbols) {
  symbols <- unique(toupper(trimws(as.character(symbols))))
  symbols <- symbols[!is.na(symbols) & nzchar(symbols)]
  if (length(symbols) == 0L) return(character())
  mapped <- suppressMessages(tryCatch(
    bitr(symbols, fromType = "SYMBOL", toType = "ENTREZID", OrgDb = org.Hs.eg.db),
    error = function(e) NULL
  ))
  if (is.null(mapped) || nrow(mapped) == 0L) return(character())
  unique(as.character(mapped$ENTREZID))
}

group_key <- c("tissue", "cell_type", "source")
analysis_groups <- unique(markers[, ..group_key])
analysis_groups <- analysis_groups[
  !is.na(cell_type) & cell_type != "__ALL_TESTED__"
]

mapping_rows <- list()
tasks <- list()
task_i <- 0L
map_i <- 0L
ontologies <- c("BP", "MF", "CC")
background_cache <- new.env(parent = emptyenv())
message(sprintf(
  "Preparing GO tests for %d marker groups (requested workers: %d; using: %d).",
  nrow(analysis_groups), requested_workers, workers
))
flush.console()

for (i in seq_len(nrow(analysis_groups))) {
  tissue <- analysis_groups$tissue[[i]]
  cell_type <- analysis_groups$cell_type[[i]]
  source <- analysis_groups$source[[i]]

  marker_rows <- markers[["tissue"]] == tissue &
    markers[["cell_type"]] == cell_type &
    markers[["source"]] == source
  group_genes <- unique(markers[["gene"]][marker_rows])
  background_key <- paste(tissue, source, sep = "\r")
  if (!exists(background_key, envir = background_cache, inherits = FALSE)) {
    universe_rows <- universes[["tissue"]] == tissue &
      universes[["source"]] == source &
      universes[["cell_type"]] == "__ALL_TESTED__"
    group_universe <- unique(universes[["gene"]][universe_rows])
    assign(
      background_key,
      list(symbols = group_universe, entrez = map_symbols(group_universe)),
      envir = background_cache
    )
  }
  cached_background <- get(background_key, envir = background_cache, inherits = FALSE)
  group_universe <- cached_background$symbols
  bg_ids <- cached_background$entrez
  gene_ids <- intersect(map_symbols(group_genes), bg_ids)
  map_i <- map_i + 1L
  mapping_rows[[map_i]] <- data.table(
    tissue = tissue,
    cell_type = cell_type,
    source = source,
    n_marker_symbols = length(unique(group_genes)),
    n_marker_entrez_in_universe = length(gene_ids),
    n_universe_symbols = length(unique(group_universe)),
    n_universe_entrez = length(bg_ids)
  )
  if (length(gene_ids) == 0L || length(bg_ids) == 0L) next

  for (ontology in ontologies) {
    task_i <- task_i + 1L
    tasks[[task_i]] <- list(
      tissue = tissue,
      cell_type = cell_type,
      source = source,
      ontology = ontology,
      gene_ids = gene_ids,
      bg_ids = bg_ids
    )
  }
}

run_go_task <- function(task) {
  tryCatch({
    enrichment <- clusterProfiler::enrichGO(
      gene = task$gene_ids,
      universe = task$bg_ids,
      OrgDb = org.Hs.eg.db::org.Hs.eg.db,
      keyType = "ENTREZID",
      ont = task$ontology,
      pAdjustMethod = "BH",
      pvalueCutoff = 1,
      qvalueCutoff = 1,
      minGSSize = 5,
      maxGSSize = 500,
      readable = TRUE
    )
    result <- data.table::as.data.table(as.data.frame(enrichment))
    if (nrow(result)) {
      result[["tissue"]] <- task$tissue
      result[["cell_type"]] <- task$cell_type
      result[["source"]] <- task$source
      result[["ontology"]] <- task$ontology
    }
    list(result = result, error = NA_character_)
  }, error = function(e) {
    list(
      result = data.table::data.table(),
      error = conditionMessage(e)
    )
  })
}

all_results <- list()
error_rows <- list()
if (length(tasks)) {
  message(sprintf("Running %d GO tests with %d worker(s).", length(tasks), workers))
  flush.console()
  if (workers == 1L || length(tasks) == 1L) {
    for (i in seq_along(tasks)) {
      task <- tasks[[i]]
      message(sprintf(
        "GO test %d/%d: %s | %s | %s | %s",
        i, length(tasks), task$tissue, task$cell_type, task$source, task$ontology
      ))
      flush.console()
      outcome <- run_go_task(task)
      if (nrow(outcome$result)) all_results[[length(all_results) + 1L]] <- outcome$result
      if (!is.na(outcome$error)) {
        error_rows[[length(error_rows) + 1L]] <- data.table(
          tissue = task$tissue, cell_type = task$cell_type, source = task$source,
          ontology = task$ontology, error = outcome$error
        )
      }
    }
  } else {
    cluster <- parallel::makeCluster(workers, type = "PSOCK")
    completed <- 0L
    tryCatch({
      batch_size <- workers
      batch_starts <- seq.int(1L, length(tasks), by = batch_size)
      for (batch_start in batch_starts) {
        batch_end <- min(batch_start + batch_size - 1L, length(tasks))
        message(sprintf(
          "Dispatching GO tests %d-%d/%d (completed %d/%d).",
          batch_start, batch_end, length(tasks), completed, length(tasks)
        ))
        flush.console()
        batch_outcomes <- parallel::parLapplyLB(
          cluster,
          tasks[batch_start:batch_end],
          run_go_task
        )
        for (j in seq_along(batch_outcomes)) {
          task <- tasks[[batch_start + j - 1L]]
          outcome <- batch_outcomes[[j]]
          if (nrow(outcome$result)) all_results[[length(all_results) + 1L]] <- outcome$result
          if (!is.na(outcome$error)) {
            error_rows[[length(error_rows) + 1L]] <- data.table(
              tissue = task$tissue, cell_type = task$cell_type, source = task$source,
              ontology = task$ontology, error = outcome$error
            )
          }
        }
        completed <- batch_end
        message(sprintf("Completed GO tests %d/%d.", completed, length(tasks)))
        flush.console()
      }
    }, finally = {
      parallel::stopCluster(cluster)
    })
  }
}

mapping_summary <- if (length(mapping_rows)) rbindlist(mapping_rows, fill = TRUE) else data.table(
  tissue = character(), cell_type = character(), source = character(),
  n_marker_symbols = integer(), n_marker_entrez_in_universe = integer(),
  n_universe_symbols = integer(), n_universe_entrez = integer()
)
fwrite(mapping_summary, file.path(out_dir, "gene_mapping_summary.csv"))

go_errors <- if (length(error_rows)) rbindlist(error_rows, fill = TRUE) else data.table(
  tissue = character(), cell_type = character(), source = character(),
  ontology = character(), error = character()
)
fwrite(go_errors, file.path(out_dir, "go_enrichment_errors.csv"))

if (length(all_results)) {
  go_results <- rbindlist(all_results, fill = TRUE)
  setcolorder(go_results, c("tissue", "cell_type", "source", "ontology", setdiff(names(go_results), c("tissue", "cell_type", "source", "ontology"))))
  go_results[, significant_FDR_0_05 := !is.na(p.adjust) & p.adjust < 0.05]
} else {
  go_results <- data.table(
    tissue = character(), cell_type = character(), source = character(),
    ontology = character(), ID = character(), Description = character(),
    GeneRatio = character(), BgRatio = character(), pvalue = numeric(),
    p.adjust = numeric(), qvalue = numeric(), geneID = character(),
    Count = integer(), significant_FDR_0_05 = logical()
  )
}
fwrite(go_results, file.path(out_dir, "go_enrichment_all_terms.csv"))

if (nrow(go_results)) {
  significant <- go_results[significant_FDR_0_05 == TRUE]
  reference <- significant[source == "scRNAseq", .(tissue, cell_type, ontology, go_id = ID)]
  setkey(reference, tissue, cell_type, ontology, go_id)
  comparisons <- list()
  comparison_i <- 0L
  for (spatial_source in c("Original_Xenium", "Imputed_Xenium")) {
    spatial <- significant[source == spatial_source, .(tissue, cell_type, ontology, go_id = ID)]
    groups <- unique(rbind(
      reference[, .(tissue, cell_type, ontology)],
      spatial[, .(tissue, cell_type, ontology)]
    ))
    for (j in seq_len(nrow(groups))) {
      tissue_value <- groups[["tissue"]][[j]]
      cell_type_value <- groups[["cell_type"]][[j]]
      ontology_value <- groups[["ontology"]][[j]]
      ref_rows <- reference[["tissue"]] == tissue_value &
        reference[["cell_type"]] == cell_type_value &
        reference[["ontology"]] == ontology_value
      spatial_rows <- spatial[["tissue"]] == tissue_value &
        spatial[["cell_type"]] == cell_type_value &
        spatial[["ontology"]] == ontology_value
      ref_terms <- unique(reference[["go_id"]][ref_rows])
      spatial_terms <- unique(spatial[["go_id"]][spatial_rows])
      intersection_n <- length(intersect(ref_terms, spatial_terms))
      union_n <- length(union(ref_terms, spatial_terms))
      comparison_i <- comparison_i + 1L
      comparisons[[comparison_i]] <- data.table(
        tissue = tissue_value,
        cell_type = cell_type_value,
        ontology = ontology_value,
        spatial_source = spatial_source,
        n_scRNA_significant_terms = length(ref_terms),
        n_spatial_significant_terms = length(spatial_terms),
        n_shared_significant_terms = intersection_n,
        scRNA_term_recall = if (length(ref_terms)) intersection_n / length(ref_terms) else NA_real_,
        term_jaccard = if (union_n) intersection_n / union_n else NA_real_,
        shared_go_ids = paste(sort(intersect(ref_terms, spatial_terms)), collapse = ";")
      )
    }
  }
  term_comparison <- if (length(comparisons)) rbindlist(comparisons, fill = TRUE) else data.table()
} else {
  term_comparison <- data.table(
    tissue = character(), cell_type = character(), ontology = character(),
    spatial_source = character(), n_scRNA_significant_terms = integer(),
    n_spatial_significant_terms = integer(), n_shared_significant_terms = integer(),
    scRNA_term_recall = numeric(), term_jaccard = numeric(), shared_go_ids = character()
  )
}
fwrite(term_comparison, file.path(out_dir, "go_term_recovery_vs_scrna.csv"))

writeLines(capture.output(sessionInfo()), file.path(out_dir, "R_sessionInfo.txt"))

message("Wrote GO results to: ", out_dir)
