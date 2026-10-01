# TransGCN 

This repository contains the reusable TransGCN graph, sample-generation, training, and inference code; input-preparation tools; six baseline benchmark workflows; and the manuscript analysis/plotting export in `analyses/`. Original and prepared study data, shared edge matrices, and large analysis/intermediate files are distributed in the companion Zenodo data archive and restored at their repository-relative paths; see [Data package setup](#data-package-setup) before running data-dependent workflows. The exact manuscript PDF and Supplementary Table 1 source workbook are in `reference/`; trained model checkpoints are not included. The limited frozen prediction and summary files in `analyses/` support figure reproduction but are not substitutes for rerunning training, inference, metric calculation, or biological analyses. See [`reproducibility/`](reproducibility/README.md) and its per-panel map for the reproducibility boundary and outstanding requirements.

The parent source workspace contains 14 TransGCN `spatial_set_transformer.pt` model weights (Xenium and Visium for each of seven tissues), plus 14 paired `gene_edge_index.pt` files. [`reproducibility/CHECKPOINT_INVENTORY.tsv`](reproducibility/CHECKPOINT_INVENTORY.tsv) records model and edge-index sizes/hashes, the exact source prediction paths and hashes, and their package counterparts. All 14 source prediction CSVs hash-match the corresponding bundled TransGCN prediction inputs. The weights and edge indices remain outside this clean upload; only five checkpoint run IDs were found in matching retained cloud logs, so complete training-to-checkpoint provenance is not established. The package validator checks inventory coverage and prediction-path records; `python tools/validate_reproducibility.py --verify-checkpoint-prediction-checksums` rehashes the 14 bundled predictions against the recorded source digests. A separate Figure 6 checkpoint candidate is also not linked to the bundled Figure 6 TransGCN H5AD.

For panel-by-panel manuscript alignment, the [`reproducibility/PANEL_RUN_INDEX.tsv`](reproducibility/PANEL_RUN_INDEX.tsv) joins every mapped panel to commands, code, dependencies, outputs, and its upstream reproduction boundary. The six method-specific benchmark recipes and output files are indexed in [`benchmark/BENCHMARK_RUN_INDEX.tsv`](benchmark/BENCHMARK_RUN_INDEX.tsv). [`reproducibility/DEPENDENCY_PROFILES.tsv`](reproducibility/DEPENDENCY_PROFILES.tsv) documents environment requirements, and `tools/validate_reproducibility.py` checks panel and benchmark-manifest coverage. The main launcher is `core/benchmark_transgcn.py`. The original cloud environment export is preserved at [`reference/transgcn_311_environment.yml`](reference/transgcn_311_environment.yml). The runnable [`environment.yml`](environment.yml) retains its Linux package builds and pinned Python/CUDA dependencies, removes the cloud machine's absolute Conda prefix, renames the environment, and adds pinned `igraph`, `leidenalg`, `pyarrow`, `scikit-misc`, and `tangram-sc` packages required by analysis/runtime scripts. It targets Linux x86_64, CPython 3.11.16, and the PyTorch CUDA 12.6 build. The separate [`environment-r.yml`](environment-r.yml) and [`setup_r_runtime.sh`](setup_r_runtime.sh) provide the R 4.4.1 runtime used with the analyses/benchmark `renv.lock` files.

## Linux environment

From this directory, create and activate the environment. If this checkout is under a Windows-mounted drive in WSL (such as `/mnt/e`), set `TRANSGCN_RUNTIME_DIR` to a new directory on Debian's native Linux filesystem first; otherwise the default `.runtime/` is used. Replace `your-linux-user` with your Debian username.

```bash
# WSL only: uncomment and replace your-linux-user for a checkout under /mnt/<drive>.
# export TRANSGCN_RUNTIME_DIR=/home/your-linux-user/.cache/transgcn_pipeline_upload
bash setup_linux.sh
bash setup_r_runtime.sh
runtime_dir="$(realpath "${TRANSGCN_RUNTIME_DIR:-.runtime}")"
source "${runtime_dir}/miniforge/etc/profile.d/conda.sh"
conda activate "${runtime_dir}/envs/transgcn311_repro"
export PATH="${runtime_dir}/r-runtime/bin:${PATH}"
export TRANSGCN_R_PREFIX="${runtime_dir}/r-runtime"
export PKG_CONFIG_PATH="${runtime_dir}/r-runtime/lib/pkgconfig:${runtime_dir}/r-runtime/share/pkgconfig${PKG_CONFIG_PATH:+:${PKG_CONFIG_PATH}}"
export R_MAKEVARS_SITE="$(pwd)/reproducibility/Makevars.site"
export LIBARROW_BINARY=linux-x86_64
export LIBARROW_BUILD=false
export RENV_PATHS_LIBRARY_ROOT="${runtime_dir}/renv_libraries"
export RENV_PATHS_CACHE="${runtime_dir}/renv_cache"
```

The setup script creates a new isolated environment and does not remove or overwrite an existing one. CUDA runs require an NVIDIA driver compatible with the CUDA 12.6 runtime. Use `--device cpu` for a CPU run.

The Python/CUDA environment is pinned in `environment.yml`. The separate `environment-r.yml` installs R 4.4.1, compilers, and native libraries/tools used by the R projects; `setup_r_runtime.sh` creates it using the same runtime directory. `reproducibility/Makevars.site` configures the C++20, position-independent build flags required by locked Arrow 23 and exposes Conda's FreeType headers. The `LIBARROW_*` settings select Arrow's version-matched Linux x86_64 C++ library instead of compiling that large library from source. The `renv.lock` files pin the analyses and Seurat benchmark R/CRAN/Bioconductor package trees (Bioconductor 3.20). The commands above keep renv libraries and downloads under the runtime directory rather than inside the checkout. Restore them with `(cd analyses && Rscript -e 'renv::restore()')` and `(cd benchmark && Rscript -e 'renv::restore()')`.

To validate an existing installation without changing it:

```bash
runtime_dir="$(realpath "${TRANSGCN_RUNTIME_DIR:-.runtime}")"
"${runtime_dir}/envs/transgcn311_repro/bin/python" \
  tools/check_environment.py
```

Add `--require-cuda` if the experiment requires a detected GPU. `environment.yml` is the dependency source of truth; `setup_linux.sh` uses the official PyTorch CUDA wheel index for its pinned PyTorch build.

## Data package setup

Before running any data-dependent workflow, download `TransGCN_data.tar` and `TransGCN_data.tar.sha256` from the [TransGCN data archive on Zenodo (DOI: 10.5281/zenodo.23091061)](https://doi.org/10.5281/zenodo.23091061). Save both files in this repository's root—the directory containing this README—then run the following commands from that directory to verify and extract the archive:

```bash
sha256sum -c TransGCN_data.tar.sha256
tar -xf TransGCN_data.tar
sha256sum -c TRANSGCN_DATA_SHA256SUMS.txt
```

The archive preserves the paths used by the workflows. The final command verifies the extracted package files; its uniquely named README and manifest do not overwrite this repository's README or existing `SHA256SUMS.txt`. All 49 files over 100 MiB are excluded from normal Git tracking and restored by this extraction step. The small source/input files remain available in GitHub; generated files under `analyses/outputs/` remain ignored except for the five selected large validation/intermediate assets supplied by this archive.

## Data files after restore

After extracting the Zenodo archive, `data/original/` contains locally available original assay files and source files for the marker-reference datasets. `data/prepared_tangram/` contains the exact prepared h5ad inputs selected for the tissue workflows. The archive contains 99 original/prepared dataset assets (about 22.5 GiB), plus two documentation files. The very large, untrimmed 47 GiB brain h5ad intermediate is not included: the original compressed brain source and the trimmed workflow input are included instead.

The archive includes all original source files that were present in the source workspace. For Supplementary Table 1 entries whose raw accession download was not present, the prepared workflow input is included when available and the missing raw source is marked in the crosswalk. In particular, the Refinebio and HPCA expression sources are not included as raw expression matrices; their precomputed edge resources are in `edges/` after extraction.

The full row-level mapping—including the Supplementary Table 1 count, platform, use, PMID, accession, source URL, bundled data paths, and availability note—is in [`data/S1_CROSSWALK.tsv`](data/S1_CROSSWALK.tsv). Paths in that file and the table below are relative to this package root. The manuscript catalogue is `Supplementary Table S1. Datasets used in the study`; the source workbook is included at [`reference/supplementary_table1.xlsx`](reference/supplementary_table1.xlsx), beside the exact manuscript PDF.

## Quick HPCA covariance experiment

This example uses the included lung workflow inputs and exactly one edge pair: the HPCA human-logcounts covariance matrix and its gene list. It does not pass correlation or ratio/MAD edges to sample generation.

```bash
python experiments/quick_hpca_covariance.py \
  --xenium-h5ad data/prepared_tangram/lung_normal/lung_xenium.h5ad \
  --scrna-h5ad data/prepared_tangram/lung_normal/lung_scrna_tangram_coords.trim_50000_2000.h5ad \
  --out-dir runs/quick_hpca_lung \
  --device cuda \
  --epochs 2
```

Use `--dry-run` to inspect the commands without reading the h5ad inputs or starting training. The output directory must be new or empty. Increase `--epochs` for a real experiment or set `--device cpu` when no supported GPU is available.

## Baseline comparisons

The six other manuscript methods—GraphST, PASTA, Seurat, SpaGE-style, stPlus, and Tangram—are in [`benchmark/`](benchmark/README.md). Their per-tool settings and outputs are mapped in [`benchmark/BENCHMARK_RUN_INDEX.tsv`](benchmark/BENCHMARK_RUN_INDEX.tsv); [`benchmark/run_study_benchmarks.py`](benchmark/run_study_benchmarks.py) can dry-run or execute the full seven-workflow × two-platform prediction grid, optionally including fresh TransGCN runs and downstream-ready metric manifests.

## Manuscript analyses and plotting

The [`analyses/`](analyses/README.md) folder contains figure-analysis scripts, frozen summaries, benchmark inputs, and editable layouts. A checksummed bundle of historical tool predictions and intermediate outputs now supports exact downstream rebuilds for Figures 3, 4G, and 5; see [`analyses/data/manuscript_predictions/README.md`](analyses/data/manuscript_predictions/README.md) and its Supplementary Table 1 row links. Figure 5 and Figure 8 also have fresh TransGCN training/inference runners, but original checkpoints are not bundled, so retrained predictions are not expected to match bit-for-bit. Figure 7A-B has a downstream marker-transfer/overlap/GO/plot runner using included raw marker-reference data and checksummed manuscript-era observed/predicted H5AD pairs; the all-tissue downstream analysis and plots have now completed in the pinned Linux runtime and match the frozen result tables by row key, but those predictions cannot be regenerated without the original checkpoints. Figure 7C's seven-tissue analysis and plots have also completed on Linux from prepared scRNA inputs and included Refinebio/HPCA edge matrices; manuscript-displayed Union labels and stars are unchanged, with a small prostate inverse-RMAD edge variance documented in the validation record. Other boundaries are panel-specific and recorded in the reproduction map. Figure 4 skin and colon assets correspond to the **Human Skin Preview Data** and **Human Colorectal Cancer, 11 mm Capture Area (FFPE)** entries in Supplementary Table S1. The complete catalogue crosswalk is [`data/S1_CROSSWALK.tsv`](data/S1_CROSSWALK.tsv); [`reference/`](reference/README.md) keeps the exact manuscript and catalogue source, and [`reproducibility/MANUSCRIPT_FIGURE_MAP.tsv`](reproducibility/MANUSCRIPT_FIGURE_MAP.tsv) links panels to their inputs, code, recipes, and current reproduction status.

## Rebuild Figures 3, 4G, and 5 from the bundled historical outputs

These commands regenerate downstream manuscript tables and plots without rerunning the six external baseline tools. Use new, empty output directories for each run. Figure 3 intentionally uses gene-level PASTA inputs for recall and pathway-level PASTA inputs for correlation/RMSE; the manifests and data provenance are described in the linked data README.

```bash
python analyses/code/figure3/recompute_figure3_metrics.py \
  --manifest analyses/data/manuscript_predictions/figure3_manifest.csv \
  --recall-manifest analyses/data/manuscript_predictions/figure3_recall_gene_manifest.csv \
  --rmse-manifest analyses/data/manuscript_predictions/figure3_rmse_pathway_manifest.csv \
  --root-dir . --output-dir runs/figure3_recomputed --hash-inputs
Rscript analyses/code/figure3/results_combined_style_local.R \
  runs/figure3_recomputed \
  runs/figure3_recomputed/combined_results

python analyses/code/figure4/build_knn_distance_bench.py \
  --manifest analyses/data/manuscript_predictions/figure4g_manifest.csv \
  --root-dir . --output-dir runs/figure4g_recomputed --hash-inputs
Rscript analyses/code/figure4/cell_cluster_vs_perf.R \
  runs/figure4g_recomputed/per_cell_knn_performance.csv \
  runs/figure4g_recomputed/figure4g.png

python analyses/code/figure5/build_figure5_variance_metrics.py \
  --manifest analyses/data/manuscript_predictions/figure5_variance_manifest.csv \
  --root-dir . --output-dir runs/figure5_recomputed --hash-inputs
```

These downstream rebuilds were executed and compared with frozen manuscript-era values; exact commands and numerical tolerances are recorded in [`reproducibility/VALIDATION_RECORD.md`](reproducibility/VALIDATION_RECORD.md) and the panel map. The repo still does not contain original model checkpoints, so these exact prediction outputs—not fresh retraining—are the reproducible source for the manuscript values.

## Full multi-edge TransGCN workflow

For a package-relative run with a saved command/runtime/input/output record, use the wrapper below. It reads the matching `workflows/*.json`, selects the bundled prepared scRNA and spatial inputs, and passes all six bundled edge priors by default. Each run records a deterministic SHA-256 manifest for the source code and study configuration as well as the Git revision when available; dataset hashes remain opt-in because the h5ad inputs are large. Preview it first with `--dry-run`; `--hash-inputs` records full SHA-256 hashes of its inputs.

```bash
python reproducibility/run_transgcn.py \
  --workflow lung_normal --platform xenium --mode LSGO \
  --device cuda --epochs 100 --hash-inputs --dry-run

# Remove --dry-run to execute; output is written to a new timestamped runs/ directory.
python reproducibility/run_transgcn.py \
  --workflow lung_normal --platform xenium --mode LSGO \
  --device cuda --epochs 100 --hash-inputs
```

To use only the HPCA human-logcounts covariance edge, set `--edge-set hpca-cov`. The separate `experiments/quick_hpca_covariance.py` offers the short two-epoch smoke experiment.

## Figure 5 and Figure 8 end-to-end

Figure 5A-B has an MC-dropout rerunner. Preview all 14 workflows/platforms first:

```bash
python analyses/code/figure5/run_figure5_end_to_end.py \
  --output-dir runs/figure5_full --device cuda --dry-run
```

Remove `--dry-run` to train, aggregate, and plot. Detailed metrics, output files, and limitations are in [`analyses/README.md`](analyses/README.md).

Figure 8A-B has an all-tissues orchestration script that preflights the included inputs, trains one model per tissue/platform, runs both sensitivity experiments with each fixed checkpoint, and writes the metric tables, plots, and provenance records. Preview the 14-run plan first:

```bash
python analyses/code/figure8/run_figure8_end_to_end.py \
  --output-dir runs/figure8_full --device cuda --dry-run
```

Remove `--dry-run` to execute. This is GPU/time/storage intensive. The original checkpoints are not included, so a fresh run follows the same experimental design but cannot guarantee the original manuscript's exact prediction values; see the panel map for the wider manuscript reproducibility boundary.

Figure 6A-R can be rebuilt from the bundled Original Xenium and seven method-prediction H5ADs. All eight inputs map to Supplementary Table 1 row 9. Preflight the manifest, then run the Leiden/UMAP analysis on up to 10,000 cells and the tissue-segmentation/ARI analysis on all cells (CPU/RAM intensive):

```bash
# The launcher activates the dedicated, Windows-version-matched Leiden environment.
bash analyses/run_with_figure6_env.sh python analyses/code/figure6/run_figure6_end_to_end.py \
  --output-dir analyses/outputs/figure6_rebuilt --dry-run
bash analyses/run_with_figure6_env.sh python analyses/code/figure6/run_figure6_end_to_end.py \
  --output-dir analyses/outputs/figure6_rebuilt --hash-inputs
```

The launcher finds the package-local `.runtime` or the WSL native-Linux cache at `~/.cache/transgcn_pipeline_upload_runtime` (or uses `TRANSGCN_RUNTIME_DIR` when set) and activates `figure6_windows_stack_linux`; the Python runners refuse to proceed under another environment. The run writes tables, plots, the A-R composite, and `run_metadata.json` under that output directory. The complete matched-version Linux run completed in about 13m37s at `analyses/outputs/figure6_linux_windows_stack_replay_20261001/`; it used the existing prediction H5ADs without retraining or rerunning baseline tools, and verified all input hashes. Results still differ numerically from the frozen Windows/manuscript-era tables. See [`analyses/data/figure6/README.md`](analyses/data/figure6/README.md) and [`analyses/outputs/figure6_drift_diagnosis_20261001.md`](analyses/outputs/figure6_drift_diagnosis_20261001.md) for exact comparisons and package versions. Training and benchmark jobs are wired into the documented commands but are not launched during this validation pass.

For the six non-TransGCN baselines, [`benchmark/run_all_baselines.sh`](benchmark/run_all_baselines.sh) runs one tissue/platform pair with the checked-in manuscript settings. Supply each pair from the corresponding `workflows/*.json`; the output path must be new/empty. Baseline runner details and method caveats are in [`benchmark/README.md`](benchmark/README.md).

Run the package integrity and path audit after copying/extracting the repository:

```bash
python tools/validate_reproducibility.py \
  --json-out analyses/outputs/reproducibility_audit.json
```

For full data-integrity checks, add `--verify-figure6-checksums` to verify the
eight Figure 6 H5ADs (about 1.7 GB), and `--verify-manuscript-data-checksums`
for the 6.5 GB of Figure 3/4G/5 inputs.

This checks the bundled manuscript/S1 SHA-256 digests, edge checksum manifest and paths, all manuscript-prediction input manifests and file sizes, the Figure 6 input sizes, every S1 crosswalk path, all seven workflow input paths, and that Figures 1–8 have panel records. Use `--verify-edge-checksums`, `--verify-figure6-checksums`, and `--verify-manuscript-data-checksums` to hash the approximately 8 GiB edge bundle, 1.7 GB Figure 6 inputs, and 6.5 GB manuscript prediction/intermediate inputs. These full checks are optional for quick audits. The audit does not execute training or certify model retraining agreement.

Run the launcher from `core/` so its relative helper imports resolve. This example uses the lung workflow's prepared inputs:

```bash
cd core
python benchmark_transgcn.py \
  --xenium_h5ad ../data/prepared_tangram/lung_normal/lung_xenium.h5ad \
  --scrna_h5ad ../data/prepared_tangram/lung_normal/lung_scrna_tangram_coords.trim_50000_2000.h5ad \
  --mode X2X \
  --device cuda \
  --edge_cov_gene_list \
    ../edges/HOMO_SAPIENS.tsv_cov.npy.gz ../edges/HOMO_SAPIENS.tsv_genes.txt \
    ../edges/HOMO_SAPIENS.tsv_cor.npy.gz ../edges/HOMO_SAPIENS.tsv_genes.txt \
    ../edges/HOMO_SAPIENS.tsv_ratio_MAD_inv.npy.gz ../edges/HOMO_SAPIENS.tsv_genes.txt \
    ../edges/human_logcounts.csv_cor.npy.gz ../edges/human_logcounts.csv_genes.txt \
    ../edges/human_logcounts.csv_cov.npy.gz ../edges/human_logcounts.csv_genes.txt \
    ../edges/human_logcounts.csv_ratio_MAD_inv.npy.gz ../edges/human_logcounts.csv_genes.txt
```

`--mode LSGO` produces masked-gene prediction tables; `--mode X2X` produces an extended spatial h5ad. `--max_edges` can cap the graph for a memory-limited smoke test. Use `--key_sc` and `--key_xe` to preserve sample/section grouping when those columns are present in the h5ad files. See each workflow JSON for its prepared input paths and linked Supplementary Table 1 entries.

## Package layout

| Path | Role |
|---|---|
| `core/` | TransGCN graph construction, sample generation, model training, inference, and spatial compatibility checks |
| `preprocess/` | h5ad conversion, spatial-input preparation, trimming, and gene-name helpers |
| `experiments/quick_hpca_covariance.py` | HPCA-only covariance experiment runner |
| `benchmark/` | Six baseline benchmark runners, local support code, and Linux launcher |
| `analyses/` | Figure 1–8 analysis/plotting scripts, frozen plot inputs, Figure 4 result slices, and editable source layouts |
| `analyses/data/manuscript_predictions/` | Checksummed manuscript-era truth/prediction/variance CSVs and Figure 3/4G/5 manifests; see its README for per-panel and S1 links |
| `analyses/data/figure6/inputs/` | Seven colon-Xenium method-prediction H5ADs, indexed with Original Xenium in the S1-row-9 Figure 6 manifest |
| `reference/` | Exact target manuscript PDF, source Supplementary Table 1 workbook, and source checksums |
| `reproducibility/` | Per-panel manuscript-to-input/code/command/status record and reproducibility notes |
| `reproducibility/VALIDATION_RECORD.md` | Recorded full-data integrity audit, rebuilt figure comparisons, test outcome, and remaining environment limits |
| `reproducibility/run_transgcn.py` | One workflow/platform/mode TransGCN run with a JSON execution record and optional checksums |
| `edges/` | Six shared edge matrices and their gene lists for the original all-edge launcher |
| `data/original/` | Original assay and marker-reference source files available locally |
| `data/prepared_tangram/` | Prepared h5ad inputs used by the tissue workflows |
| `data/S1_CROSSWALK.tsv` | Row-level mapping from Supplementary Table 1 to local files, edge resources, or unavailable raw sources |
| `workflows/` | Package-relative tissue input paths and Supplementary Table 1 dataset names |
| `environment.yml` | Pinned Conda and pip environment based on the cloud run |
| `setup_linux.sh` | Creates the pinned environment and checks its critical imports and versions |
| `environment-r.yml` | R 4.4.1 runtime and Linux build libraries for the locked R projects |
| `setup_r_runtime.sh` | Creates and verifies the separate Linux R runtime |
| `tools/check_environment.py` | Validates installed Python and pipeline dependency versions |
| `SHA256SUMS.txt` | SHA-256 checksums for the bundled edge matrices and gene lists |
| `tools/verify_edge_files.py` | Verifies checksums of the bundled edge resources |
| `tools/validate_reproducibility.py` | Audits manuscript/S1 integrity, input-manifest coverage and sizes; optional flags hash the large data/edge bundles |
| `tools/package_manuscript_predictions.py` | Re-imports original manuscript-era prediction outputs from the source workspace and writes provenance/manifests |

## Supplementary Table 1 crosswalk

The names, counts, platform/use labels, PMID/accessions, and source links below follow Supplementary Table S1. “Prepared input” means the local file directly supplied to the TransGCN workflow. “Original files” lists source assets included when they were present locally; a prepared h5ad may also be listed in `data/prepared_tangram/`.

| Supplementary Table 1 dataset | Cell count; platform / use | PMID / accession | Bundled files and pipeline connection |
|---|---|---|---|
| Refinebio | 418,074; RNA-seq Microarray / Train | — | `edges/HOMO_SAPIENS.tsv_*` edge resources; raw Refinebio expression inputs are not present. |
| [Lung Normal scRNA-seq](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE227136) | 475,047; scRNA-seq / Train | 36993211/38548990; GSE227136 | Prepared: `data/prepared_tangram/lung_normal/lung_scrna_tangram_coords.trim_50000_2000.h5ad`; raw accession files not present. |
| [Xenium Human Lung Preview](https://www.10xgenomics.com/datasets/xenium-human-lung-preview-data-1-standard) | 531,165; Xenium / Test | — | Original: `data/original/lung_normal/Xenium/`; prepared: `data/prepared_tangram/lung_normal/lung_xenium.h5ad`. |
| [Lung Normal Visium HD](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE178361) | 1,175; Visium HD / Test | 35355018; GSE178361 | Original: `data/original/lung_normal/Visium/`; prepared: `data/prepared_tangram/lung_normal/lung_visium.h5ad`. |
| [Colon Cancer scRNA-seq](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE205506) | 324,020; scRNA-seq / Train | 37172580/39055918; GSE205506 | Prepared: `data/prepared_tangram/colon_cancer/colon_scrna_tangram_coords.trim_50000_2000.h5ad`; raw accession files not present. |
| [Human Colorectal Cancer, 11 mm Capture Area (FFPE)](https://www.10xgenomics.com/datasets/human-colorectal-cancer-11-mm-capture-area-ffpe-2-standard) | 9,080; Visium HD / Test | — | Original: `data/original/colon_cancer/Visium/`; prepared: `data/prepared_tangram/colon_cancer/colon_visium.h5ad`. |
| [FFPE Human Colorectal Cancer Data with Human Immuno-Oncology Profiling Panel and Custom Add-on](https://www.10xgenomics.com/datasets/ffpe-human-colorectal-cancer-data-with-human-immuno-oncology-profiling-panel-and-custom-add-on-1-standard) | 388,175; Xenium / Test | — | Original: `data/original/colon_cancer/Xenium/`; prepared: `data/prepared_tangram/colon_cancer/colon_xenium.h5ad`. |
| [Breast Cancer scRNA-seq](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE176078) | 100,064; scRNA-seq / Train | 34493872/35933466/41188599; GSE176078 | Prepared: `data/prepared_tangram/breast_cancer/breast_scrna_tangram_coords.trim_50000_2000.h5ad`; raw accession files not present. |
| [Xenium Prime FFPE Human Breast Cancer](https://www.10xgenomics.com/datasets/xenium-prime-ffpe-human-breast-cancer) | 576,963; Xenium / Test | — | Original: `data/original/breast_cancer/Xenium/`; prepared: `data/prepared_tangram/breast_cancer/breast_xenium.h5ad`. |
| [Breast Cancer Visium HD](https://www.10xgenomics.com/datasets/human-breast-cancer-visium-fresh-frozen-whole-transcriptome-1-standard) | 4,898; Visium HD / Test | — | Original: `data/original/breast_cancer/Visium/`; prepared: `data/prepared_tangram/breast_cancer/breast_visium.h5ad`. |
| [Skin Cancer scRNA-seq](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE72056) | 4,645; scRNA-seq / Train; marker validation | 27124452; GSE72056 | Prepared: `data/prepared_tangram/skin_cancer/skin_scrna_tangram_coords.trim_50000_2000.h5ad`; marker source: `data/original/marker_references/GSE72056/`. |
| [Human Skin Preview Data](https://www.10xgenomics.com/datasets/human-skin-preview-data-xenium-human-skin-gene-expression-panel-1-standard) | 87,499; Xenium / Test | — | Original: `data/original/skin_cancer/Xenium/`; prepared: `data/prepared_tangram/skin_cancer/skin_xenium.h5ad`. |
| [Human Melanoma](https://www.10xgenomics.com/datasets/human-melanoma-if-stained-ffpe-2-standard) | 3,458; Visium HD / Test | — | Original: `data/original/skin_cancer/Visium/`; prepared: `data/prepared_tangram/skin_cancer/skin_visium.h5ad`. |
| [HGSOC CosMx](https://zenodo.org/records/12613839) | 491,792; “CoxMx” / Train (platform label as printed in S1) | Zenodo 12613839 | Workflow input: `data/prepared_tangram/ovarian_cancer/ovarian_scrna_tangram_coords.trim_50000_2000.h5ad`; original Zenodo files are not present locally. |
| [FFPE Human Ovarian Cancer Data with Human Immuno-Oncology Profiling Panel and Custom Add-on](https://www.10xgenomics.com/datasets/ffpe-human-ovarian-cancer-data-with-human-immuno-oncology-profiling-panel-and-custom-add-on-1-standard) | 247,636; Xenium / Test | — | Original: `data/original/ovarian_cancer/Xenium/`; prepared: `data/prepared_tangram/ovarian_cancer/ovarian_xenium.h5ad`. |
| [Human Ovarian Cancer (FFPE)](https://www.10xgenomics.com/datasets/human-ovarian-cancer-1-standard) | 3,455; Visium HD / Test | — | Prepared: `data/prepared_tangram/ovarian_cancer/ovarian_visium.h5ad`; original Visium source files not present. |
| [Human brain scRNA-seq (SCimilarity)](https://zenodo.org/records/10895214) | 2,387,817; scRNA-seq / Train | 39566551; Zenodo 10895214 | Original: `data/original/brain_normal/scRNA-seq/brain.h5ad.xz`; prepared: `data/prepared_tangram/brain_normal/brain_scrna_tangram_coords.trim_50000_2000.h5ad`. |
| [V1_Human_Brain_Section_1](https://cf.10xgenomics.com/samples/spatial-exp/1.1.0/V1_Human_Brain_Section_1/V1_Human_Brain_Section_1_web_summary.html) | 4,910; Visium / Test | — | Original: `data/original/brain_normal/Visium/`; prepared: `data/prepared_tangram/brain_normal/brain_visium.h5ad`. |
| [Human brain Xenium (XE1)](https://zenodo.org/records/15425563) | 92,526; Xenium / Test | 40696148; Zenodo 15425563 | Original: `data/original/brain_normal/Xenium/`; prepared: `data/prepared_tangram/brain_normal/brain_xenium.h5ad`. |
| [Prostate STAMP CosMx (STAMP_51)](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSM8814980) | 21,627; CosMx / Train | 40532697; GSM8814980 | Original: `data/original/prostate_normal/CosMx/`; prepared: `data/prepared_tangram/prostate_normal/prostate_cosmx.trim_50000_2000.h5ad`. |
| [Prostate STAMP Xenium (STAMP_116)](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSM9075579) | 18,279; Xenium / Test | 40532697; GSM9075579 | Original: `data/original/prostate_normal/Xenium/`; prepared: `data/prepared_tangram/prostate_normal/prostate_xenium.h5ad`. |
| [Normal Human Prostate (FFPE)](https://www.10xgenomics.com/datasets/normal-human-prostate-ffpe-1-standard-1-3-0) | 2,543; Visium / Test | — | Original: `data/original/prostate_normal/Visium/`; prepared: `data/prepared_tangram/prostate_normal/prostate_visium.h5ad`. |
| [Ovarian cancer scRNA-seq (marker reference)](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE165897) | 51,786; scRNA-seq / Marker validation | 35196078/38168227; GSE165897 | Original count and cell-info files: `data/original/marker_references/GSE165897/`; marker reference only. |
| [Colorectal cancer scRNA-seq (marker reference)](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE132465) | 63,689; scRNA-seq / Marker validation | 32451460; GSE132465 | Original count and annotation files: `data/original/marker_references/GSE132465/`; marker reference only. |
| [Human Primary Cell Atlas (HPCA)](https://bioconductor.org/packages/celldex) | 713; Microarray / Train | 24053356; celldex | HPCA edge resources: `edges/human_logcounts.csv_*`; raw expression input is not present. |

The crosswalk preserves the catalogue wording, including “CoxMx” for the HGSOC CosMx platform label. A prepared file listed for a dataset is the file used by the package workflow; it does not imply the complete raw accession download is also present.

## Reproducibility notes

- Verify the edge resources with `python tools/verify_edge_files.py`.
- The Ensembl-to-gene-name cache used during edge construction is bundled in `core/ensembl_to_gene_name_cache.json`.
- `--seed` is propagated through sample generation, training, and inference. Training requests deterministic PyTorch algorithms where available; some CUDA graph operations may still be nondeterministic, so exact numerical identity is only expected on the same software and hardware stack.
- The prepared h5ad files make the listed workflows runnable without repeating data conversion. Original source files are included where locally available; use the Supplementary Table 1 accession/source links and `data/S1_CROSSWALK.tsv` to obtain raw sources that are absent.
- Generated h5ad predictions, checkpoints, sample folders, logs, and benchmark directories are outputs and are not part of this clean upload.

## Contact
- Steven Yan: fxy134@miami.edu; yanfy135@gmail.com

# TransGCN
