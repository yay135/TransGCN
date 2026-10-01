suppressPackageStartupMessages({
  library(Seurat)
  library(zellkonverter)
  library(SingleCellExperiment)
  library(SummarizedExperiment)
  library(Matrix)
  library(HDF5Array)
  library(rhdf5)
  library(jsonlite)
})

Sys.setenv(HDF5_USE_FILE_LOCKING = "FALSE")
# or once per session:
rhdf5::h5disableFileLocking()

# zellkonverter/anndataR can fail on AnnData nullable metadata such as
# /uns/log1p/base encoded as null. Remove that metadata from a temp copy only.
sanitize_h5ad_for_zellkonverter <- function(path) {
  h5 <- rhdf5::H5Fopen(path)
  has_null_log1p_base <- rhdf5::H5Lexists(h5, "uns/log1p/base")
  rhdf5::H5Fclose(h5)

  if (!has_null_log1p_base) {
    return(path)
  }

  rhdf5::h5closeAll()
  tmp <- file.path(
    tempdir(),
    paste0(tools::file_path_sans_ext(basename(path)), "_zellkonverter_", Sys.getpid(), ".h5ad")
  )
  file.copy(path, tmp, overwrite = TRUE)
  rhdf5::h5delete(tmp, "uns/log1p/base")
  message("Using temporary zellkonverter-compatible h5ad: ", tmp)
  tmp
}

# --- tiny util: same sanitization everywhere
sanitize_feats <- function(x) make.unique(tolower(gsub("_", "-", x)))

# --- read only gene names from .h5ad without loading matrices
read_h5ad_genes <- function(path) {
  # common locations for AnnData var index
  cand <- c("var/_index", "var/index", "var/names", "var/gene_ids", "var/gene_id")
  h5 <- rhdf5::H5Fopen(path)
  on.exit(rhdf5::H5Fclose(h5), add = TRUE)
  for (p in cand) {
    if (rhdf5::H5Lexists(h5, p)) {
      g <- rhdf5::h5read(path, p)
      return(as.character(g))
    }
  }
  stop("Could not find gene index in var/ of ", path)
}

# --- choose a primary matrix name present in the file (X or a layer)
detect_matrix_name <- function(path) {
  print(path)
  h5 <- rhdf5::H5Fopen(path)
  on.exit(rhdf5::H5Fclose(h5), add = TRUE)
  # prefer sparse CSR/CSC 'X' if present; otherwise try layers/logcounts/data/counts
  if (rhdf5::H5Lexists(h5, "X")) {
    return("X")
  }
  # scan layers/ for likely choices
  if (rhdf5::H5Lexists(h5, "layers")) {
    ls <- rhdf5::h5ls(path, "layers")$name
    cand <- c("counts", "logcounts", "data", "raw", "norm")
    for (c in cand) if (c %in% ls) {
      return(file.path("layers", c))
    }
    # fallback: first layer
    if (length(ls)) {
      return(file.path("layers", ls[[1]]))
    }
  }
  # ultimate fallback
  return("X")
}

# --- HDF5-backed, subset first, THEN realize to sparse & Seurat
load_h5ad_subset_to_seurat <- function(path, genes_keep, cells_keep = NULL,
                                       assay_name = "RNA", matrix_name = NULL) {
  if (is.null(matrix_name)) matrix_name <- detect_matrix_name(path)

  # HDF5-backed read; data stay on disk
  sce <- zellkonverter::readH5AD(path, use_hdf5 = TRUE)

  # Pick which assay matrix inside the SCE corresponds to matrix_name
  # zellkonverter maps X -> assay "X"; layers/xxx -> assay "xxx"
  an <- SummarizedExperiment::assayNames(sce)
  # normalize the mapping
  short <- if (grepl("^layers/", matrix_name)) sub("^layers/", "", matrix_name) else matrix_name
  pick <- if (short %in% an) short else an[1] # safest fallback

  # sanitize feature names to match outer 'genes_keep'
  rownames(sce) <- sanitize_feats(rownames(sce))

  # intersect & order

  if (is.null(genes_keep) || length(genes_keep) == 0) {
    genes_keep <- rownames(sce)
  }

  genes_keep <- intersect(genes_keep, rownames(sce))
  if (length(genes_keep) < 50) stop("Too few genes after intersection in ", path)

  # choose cells (if provided) WITHOUT realizing data
  if (!is.null(cells_keep)) {
    cells_keep <- intersect(cells_keep, colnames(sce))
  } else {
    cells_keep <- colnames(sce)
  }

  sce_sub <- sce[genes_keep, cells_keep, drop = FALSE]

  # pull only the chosen assay slice; still HDF5-backed (HDF5Matrix/DelayedMatrix)
  am <- SummarizedExperiment::assay(sce_sub, pick)

  # realize to sparse *after* subsetting → big RAM win
  # Coerce to dgCMatrix; first coerce to dense R matrix would blow memory—avoid that.
  # HDF5Array::readSparseMatrix() tries to read efficiently when possible; otherwise we chunk.
  to_dgc <- function(m, block_ncol = 512, drop_tol = 0) {
    if (inherits(m, "dgCMatrix")) {
      return(m)
    }

    # 1) Fast path for HDF5-backed matrices (if supported)
    if (requireNamespace("HDF5Array", quietly = TRUE)) {
      out <- try(HDF5Array::readSparseMatrix(m), silent = TRUE)
      if (!inherits(out, "try-error")) {
        if (drop_tol > 0) out <- Matrix::drop0(out, tol = drop_tol)
        return(out)
      }
    }

    # 2) Fallback: blocked reads -> one sparseMatrix build
    nr <- nrow(m)
    nc <- ncol(m)

    i_list <- vector("list", ceiling(nc / block_ncol))
    j_list <- vector("list", ceiling(nc / block_ncol))
    x_list <- vector("list", ceiling(nc / block_ncol))

    b <- 0L
    for (j0 in seq.int(1L, nc, by = block_ncol)) {
      b <- b + 1L
      j1 <- min(nc, j0 + block_ncol - 1L)

      # one big disk read per block (much faster than per-column)
      blk <- as.matrix(m[, j0:j1, drop = FALSE])

      if (drop_tol > 0) blk[abs(blk) <= drop_tol] <- 0

      nz <- which(blk != 0, arr.ind = TRUE)
      if (nrow(nz)) {
        i_list[[b]] <- nz[, 1]
        j_list[[b]] <- nz[, 2] + (j0 - 1L)
        x_list[[b]] <- blk[nz]
      } else {
        i_list[[b]] <- integer(0)
        j_list[[b]] <- integer(0)
        x_list[[b]] <- numeric(0)
      }
    }

    i <- unlist(i_list, use.names = FALSE)
    j <- unlist(j_list, use.names = FALSE)
    x <- unlist(x_list, use.names = FALSE)

    Matrix::sparseMatrix(i = i, j = j, x = x, dims = c(nr, nc), giveCsparse = TRUE)
  }

  print("Converting to dgCMatrix...")
  print(paste("is all zero? ", !any(am != 0, na.rm = TRUE)))
  mat <- to_dgc(am)
  dimnames(mat) <- list(genes_keep, cells_keep)
  obj <- Seurat::CreateSeuratObject(counts = mat, assay = assay_name)
  Seurat::DefaultAssay(obj) <- assay_name
  obj
}

strat_mask <- function(X, frac) {
  gmeans <- Matrix::rowMeans(X) # genes x cells matrix
  qs <- quantile(gmeans, probs = seq(0, 1, length.out = 6))
  mask <- rep(FALSE, length(gmeans))
  for (k in 1:5) {
    idx <- which(gmeans >= qs[k] & gmeans <= qs[k + 1])
    if (length(idx) > 0) {
      take <- max(1, round(frac * length(idx)))
      mask[sample(idx, take)] <- TRUE
    }
  }
  mask
}

pear <- function(x, y) {
  if (sd(x) == 0 || sd(y) == 0) {
    return(0)
  }
  suppressWarnings(cor(x, y))
}

GAD <- function(object, assay = NULL, slot = NULL, layer = NULL, ...) {
  if (!is.null(slot) && is.null(layer)) layer <- slot
  SeuratObject::GetAssayData(object = object, assay = assay, layer = layer, ...)
}

# ---------------------------
# CLI args & setup (unchanged)
args <- commandArgs(trailingOnly = TRUE)
getArg <- function(k, default = NULL) {
  i <- which(args == k)
  if (!length(i)) {
    return(default)
  }
  args[i + 1]
}

lowercase_genes_seurat <- function(
  seurat_obj,
  assay = NULL,
  check_duplicates = TRUE,
  verbose = TRUE
) {
  stopifnot(inherits(seurat_obj, "Seurat"))

  if (is.null(assay)) {
    assay <- DefaultAssay(seurat_obj)
  }

  genes <- rownames(seurat_obj[[assay]])
  if (is.null(genes)) {
    stop("No gene names found in assay: ", assay)
  }

  new_genes <- tolower(genes)

  if (check_duplicates && any(duplicated(new_genes))) {
    dup <- unique(new_genes[duplicated(new_genes)])
    stop(
      "Lowercasing introduces duplicated gene names (e.g. ",
      paste(head(dup, 5), collapse = ", "),
      ")"
    )
  }

  if (verbose) {
    message("Converting ", length(genes), " gene names to lowercase.")
  }

  RenameFeatures(seurat_obj, new.names = new_genes)
}

check_seurat_sparsity <- function(
  seurat_obj,
  assay = NULL,
  layer = "counts",
  verbose = TRUE
) {
  stopifnot(inherits(seurat_obj, "Seurat"))

  if (is.null(assay)) assay <- DefaultAssay(seurat_obj)

  mat <- GetAssayData(seurat_obj, assay = assay, layer = layer)

  if (!inherits(mat, "Matrix")) {
    stop("Layer '", layer, "' is not a Matrix.")
  }

  nnz <- length(mat@x)
  total <- prod(dim(mat))
  sparsity <- 1 - nnz / total

  res <- list(
    n_genes = nrow(mat),
    n_cells = ncol(mat),
    nonzero_entries = nnz,
    total_entries = total,
    sparsity = sparsity,
    all_zero = (nnz == 0)
  )

  if (verbose) {
    message(
      "Genes: ", res$n_genes,
      " | Cells: ", res$n_cells
    )
    message("Non-zero entries: ", res$nonzero_entries)
    message("Sparsity: ", round(100 * res$sparsity, 2), "%")
    message("All zero matrix: ", res$all_zero)
  }

  return(res)
}


drop_genes_seurat <- function(
  seurat_obj,
  genes = NULL, # character vector of gene names to drop
  patterns = NULL, # regex patterns to drop (e.g. "^MT-", "^RPL|^RPS")
  assay = NULL, # default = active assay
  verbose = TRUE
) {
  stopifnot(inherits(seurat_obj, "Seurat"))

  if (is.null(assay)) {
    assay <- DefaultAssay(seurat_obj)
  }

  all_genes <- rownames(seurat_obj[[assay]])

  if (is.null(all_genes)) {
    stop("No feature names found in assay: ", assay)
  }

  drop_set <- character(0)

  # explicit genes
  if (!is.null(genes)) {
    drop_set <- union(drop_set, intersect(genes, all_genes))
  }

  # regex patterns
  if (!is.null(patterns)) {
    pat_hits <- unique(unlist(lapply(
      patterns,
      function(p) grep(p, all_genes, value = TRUE)
    )))
    drop_set <- union(drop_set, pat_hits)
  }

  keep_genes <- setdiff(all_genes, drop_set)

  if (verbose) {
    message(
      "Dropping ", length(drop_set), " genes; keeping ",
      length(keep_genes), " genes."
    )
  }

  subset(seurat_obj, features = keep_genes)
}



hasFlag <- function(k) any(args == k)

x_path <- getArg("--xenium_h5ad")
s_path <- getArg("--scrna_h5ad")
out_dir <- getArg("--out_dir")

mode <- toupper(getArg("--mode", "LSGO")) # LSGO or X2X
mask_frac <- as.numeric(getArg("--mask_frac", "0.3"))
max_cells <- as.integer(getArg("--max_cells", "10000"))
n_targets <- as.integer(getArg("--n_targets", "1000"))
hvgs <- as.integer(getArg("--n_hvgs", "-1"))
seed <- as.integer(getArg("--seed", "0"))
pre_sc <- hasFlag("--pre_normalized_sc")
pre_sp <- hasFlag("--pre_normalized_sp")

hvg_file <- getArg("--hvg_file", NULL)

x_path_zell <- sanitize_h5ad_for_zellkonverter(x_path)
s_path_zell <- sanitize_h5ad_for_zellkonverter(s_path)

# x_path <- "Xenium_V1_hColon_Cancer_Base_FFPE_outs.h5ad"
# s_path <- "combined_union.trim_50000_2000.h5ad"

# out_dir <- "results_seurat"
# mode <- "LSGO"
# mask_frac <- as.numeric("0.16")
# max_cells <- as.integer("3000")
# n_targets <- as.integer("1000")
# seed <- as.integer("42")

# pre_sc <- TRUE
# pre_sp <- FALSE

# hvgs <- 1000

# hvg_file <- "combined_union.trim_50000_2000.hvg800.h5ad"


set.seed(seed)
dir.create(out_dir, showWarnings = TRUE, recursive = TRUE)
# ---------------------------
# 1) read only gene names (cheap) & compute shared
genes_sp_raw <- read_h5ad_genes(x_path)
genes_sc_raw <- read_h5ad_genes(s_path)
genes_sp <- sanitize_feats(genes_sp_raw)
genes_sc <- sanitize_feats(genes_sc_raw)

shared <- intersect(genes_sp, genes_sc)
if (length(shared) < 200) stop("Too few shared genes between inputs.")

# 2) choose cells to keep without loading data
#    We’ll sample up to max_cells from each and later intersect with real cell names.
sample_vec <- function(n, nmax) if (n <= nmax) seq_len(n) else sample.int(n, nmax)


# We don't know actual cell names yet (cheap to list with zellkonverter metadata though).
# Load minimally to get colnames without realizing matrices:
get_cellnames <- function(path) {
  sce <- zellkonverter::readH5AD(path, use_hdf5 = TRUE)
  colnames(sce)
}
cn_sp <- get_cellnames(x_path_zell)
cn_sc <- get_cellnames(s_path_zell)
cells_sp_keep <- cn_sp[sample_vec(length(cn_sp), max_cells)]
cells_sc_keep <- cn_sc[sample_vec(length(cn_sc), max_cells)]

# 3) Build Seurat objects from *subsetted* HDF5-backed slices
sc_shared <- load_h5ad_subset_to_seurat(s_path_zell, genes_keep = shared, cells_keep = cells_sc_keep, assay_name = "RNA")
sp_shared <- load_h5ad_subset_to_seurat(x_path_zell, genes_keep = shared, cells_keep = cells_sp_keep, assay_name = "RNA")


sp_all <- load_h5ad_subset_to_seurat(x_path_zell, genes_keep = NULL, cells_keep = cells_sp_keep, assay_name = "RNA")
sc_all <- load_h5ad_subset_to_seurat(s_path_zell, genes_keep = NULL, cells_keep = cells_sc_keep, assay_name = "RNA")


DefaultAssay(sp_shared) <- "RNA"
DefaultAssay(sc_shared) <- "RNA"

DefaultAssay(sp_all) <- "RNA"
DefaultAssay(sc_all) <- "RNA"

print("Loaded Seurat objects.")

# optional: normalize (use same recipe for both if not pre-normalized)
if (!pre_sp) {
  sp_shared <- NormalizeData(sp_shared,
    normalization.method = "LogNormalize",
    scale.factor = 1e4, verbose = FALSE
  )
} else {
  # If pre-normalized, make sure "data" layer exists
  if (!"data" %in% Layers(sp_shared[["RNA"]])) {
    message("sp: no 'data' layer found, copying from counts")
    sp_shared[["RNA"]] <- SetAssayData(sp_shared[["RNA"]],
      layer = "data",
      new.data = GAD(sp_shared, slot = "counts")
    )
  }
}


if (!pre_sp) {
  sp_all <- NormalizeData(sp_all,
    normalization.method = "LogNormalize",
    scale.factor = 1e4, verbose = FALSE
  )
} else {
  # If pre-normalized, make sure "data" layer exists
  if (!"data" %in% Layers(sp_all[["RNA"]])) {
    message("sp: no 'data' layer found, copying from counts")
    sp_all[["RNA"]] <- SetAssayData(sp_all[["RNA"]],
      layer = "data",
      new.data = GAD(sp_all, slot = "counts")
    )
  }
}

if (!pre_sc) {
  sc_shared <- NormalizeData(sc_shared,
    normalization.method = "LogNormalize",
    scale.factor = 1e4, verbose = FALSE
  )
} else {
  # If pre-normalized, make sure "data" layer exists
  if (!"data" %in% Layers(sc_shared[["RNA"]])) {
    message("sc: no 'data' layer found, copying from counts")
    sc_shared[["RNA"]] <- SetAssayData(sc_shared[["RNA"]],
      layer = "data",
      new.data = GAD(sc_shared, slot = "counts")
    )
  }
}

if (!pre_sc) {
  sc_all <- NormalizeData(sc_all,
    normalization.method = "LogNormalize",
    scale.factor = 1e4, verbose = FALSE
  )
} else {
  # If pre-normalized, make sure "data" layer exists
  if (!"data" %in% Layers(sc_all[["RNA"]])) {
    message("sc: no 'data' layer found, copying from counts")
    sc_all[["RNA"]] <- SetAssayData(sc_all[["RNA"]],
      layer = "data",
      new.data = GAD(sc_all, slot = "counts")
    )
  }
}

print("Normalized data.")

# 5) Only keep shared genes actually present (and ordered identically)
shared <- intersect(rownames(sp_shared), rownames(sc_shared))
sp_shared <- sp_shared[shared, ]
sc_shared <- sc_shared[shared, ]

hvg_genes <- character(0)

if (hvgs > 0) {
  message("Selecting top ", hvgs, " HVGs from sc data")

  sc_all <- FindVariableFeatures(sc_all,
    selection.method = "vst",
    nfeatures = hvgs,
    verbose = FALSE
  )

  hvg_genes <- VariableFeatures(sc_all)
  print(str(hvg_genes))
} else {
  message("Skipping HVG selection since --n_hvgs <= 0")
}


if (hvg_file != "" && !is.null(hvg_file)) {
  if (length(hvg_genes) > 0) {
    message("Warning: both n_hvgs > 0 and hvg_file provided; using hvg_file.")
  }

  message("Loading HVGs from file: ", hvg_file)
  hvg_genes <- sanitize_feats(read_h5ad_genes(hvg_file))
}

print("Filtered to shared genes.")

# 6) Compute reductions on shared features (still lean)
sp_all <- ScaleData(sp_all, features = shared, layer = "data", verbose = FALSE)
sp_all <- RunPCA(sp_all, features = shared, npcs = 50, verbose = FALSE)
sc_all <- ScaleData(sc_all, features = shared, layer = "data", verbose = FALSE)
sc_all <- RunPCA(sc_all, features = shared, npcs = 50, verbose = FALSE)

sc_shared <- ScaleData(sc_shared, features = shared, layer = "data", verbose = FALSE)
sc_shared <- RunPCA(sc_shared, features = shared, npcs = 50, verbose = FALSE)
sp_shared <- ScaleData(sp_shared, features = shared, layer = "data", verbose = FALSE)
sp_shared <- RunPCA(sp_shared, features = shared, npcs = 50, verbose = FALSE)

print("Computed PCA.")

# ---- your LSGO / X2X blocks remain the same below ----

if (hvgs > 0) {
  sp_all <- drop_genes_seurat(sp_all, hvg_genes)

  anchors <- FindTransferAnchors(
    reference = sc_all, query = sp_all, features = shared, dims = 1:30,
    reference.reduction = "pca", normalization.method = "LogNormalize"
  )
  refdata_mat <- GAD(sc_all, slot = "data")[hvg_genes, , drop = FALSE] # genes x cells
  pred <- TransferData(anchorset = anchors, refdata = refdata_mat, dims = 1:30)
  X_pred_hvg <- t(GAD(pred, slot = "data")[hvg_genes, , drop = FALSE]) # cells x genes

  write.csv(X_pred_hvg, file = file.path(out_dir, "pred_hvgs_seurat.csv"))
}


if (mode == "LSGO") {
  # Full matrix for mask construction
  Xsp_all <- GAD(sp_shared, slot = "data")[shared, , drop = FALSE]  # genes x cells
  mask <- strat_mask(Xsp_all, mask_frac)

  fit_genes  <- shared[!mask]
  eval_genes <- shared[ mask]
  if (length(eval_genes) < 5) stop("Too few masked genes. Lower --mask_frac.")

  # Save truth BEFORE dropping genes from query
  X_true <- t(Xsp_all[eval_genes, , drop = FALSE])   # cells x eval_genes

  # Drop eval genes from query so model cannot "peek"
  sp_query <- drop_genes_seurat(sp_shared, genes = eval_genes)

  anchors <- FindTransferAnchors(
    reference = sc_shared,
    query = sp_query,
    features = fit_genes,
    dims = 1:30,
    reference.reduction = "pca",
    normalization.method = "LogNormalize"
  )

  # Refdata must only include genes present in reference
  sc_mat <- GAD(sc_shared, slot = "data")
  genes_use <- intersect(eval_genes, rownames(sc_mat))
  if (length(genes_use) < 5) stop("Too few eval genes present in reference.")

  refdata_mat <- sc_mat[genes_use, , drop = FALSE]   # genes x cells
  pred <- TransferData(anchorset = anchors, refdata = refdata_mat, dims = 1:30)
  message("Predicted masked genes.")

  # Predictions are only for genes_use
  X_pred <- t(GAD(pred, slot = "data")[genes_use, , drop = FALSE])  # cells x genes_use

  # Align truth to genes_use and same order
  X_true_use <- X_true[, genes_use, drop = FALSE]

  gene_r <- sapply(seq_len(ncol(X_true_use)), function(j)
    pear(as.numeric(X_true_use[, j]), as.numeric(X_pred[, j]))
  )
  cell_r <- sapply(seq_len(nrow(X_true_use)), function(i)
    pear(as.numeric(X_true_use[i, ]), as.numeric(X_pred[i, ]))
  )

  write.csv(
    data.frame(gene = genes_use, pearson_r = gene_r),
    file = file.path(out_dir, "per_gene_corr_LSGO_seurat.csv"),
    row.names = FALSE
  )

  summ <- list(
    mode = "LSGO",
    n_cells = ncol(Xsp_all),
    n_genes_total = length(shared),
    n_genes_masked_eval = length(eval_genes),
    n_genes_eval_in_reference = length(genes_use),
    gene_corr_mean = mean(gene_r),
    gene_corr_median = unname(stats::median(gene_r)),
    cell_corr_mean = mean(cell_r)
  )

  write(toJSON(summ, auto_unbox = TRUE, pretty = TRUE),
        file.path(out_dir, "summary_LSGO_seurat.json"))

  write.csv(X_true_use, file = file.path(out_dir, "X_true_masked_seurat.csv"))
  write.csv(X_pred,     file = file.path(out_dir, "X_pred_masked_seurat.csv"))
} else {
  stop("Unknown --mode")
}

