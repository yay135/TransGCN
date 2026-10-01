# TransGCN analyses and plotting

This folder contains the manuscript figure-analysis and plotting export, including analysis scripts, frozen summary tables, the Figure 4 benchmark slices and reference inputs, frozen Figure 6 panel assets, and editable source layouts. The source inventory and reproducibility boundary are documented in [`MANIFEST.md`](MANIFEST.md).

## Linux setup

From the package root, bootstrap the pinned Miniforge installer and create the Python environment documented from the cloud training/test environment. By default, the installer, Conda package cache, Python environment, and pip cache stay under the ignored package-local `.runtime/` directory. If the checkout is on a Windows-mounted drive in WSL, set `TRANSGCN_RUNTIME_DIR` to a new absolute path on a native Linux filesystem before setup to avoid Windows-mount symlink limitations; source files and analysis outputs still stay in this package.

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
python tools/check_environment.py
Rscript --version
```

### Figure 6 Linux environment matched to the Windows package versions

For a separate Linux environment that matches the Python and Figure 6 stack recorded in the Windows run, create the dedicated Conda prefix below. This does not modify `transgcn311_repro`. On WSL with the checkout under `/mnt/<drive>`, set `TRANSGCN_RUNTIME_DIR` to a native-Linux path as described above.

```bash
runtime_dir="$(realpath "${TRANSGCN_RUNTIME_DIR:-.runtime}")"
source "${runtime_dir}/miniforge/etc/profile.d/conda.sh"
conda env create \
  --prefix "${runtime_dir}/envs/figure6_windows_stack_linux" \
  --file analyses/environment-figure6-windows-stack.yml
bash analyses/run_with_figure6_env.sh python analyses/code/figure6/run_figure6_end_to_end.py \
  --output-dir analyses/outputs/figure6_linux_windows_stack_RUN_ID \
  --hash-inputs --hash-outputs
```

`run_with_figure6_env.sh` activates the dedicated environment before launching the command and rejects a missing environment. It uses `.runtime` by default, and automatically falls back to `~/.cache/transgcn_pipeline_upload_runtime` when that native-Linux WSL runtime contains the Figure 6 environment; set `TRANSGCN_RUNTIME_DIR` to use any other runtime location. The Figure 6 Python runners also check that this environment is active, so calling them directly from the general environment fails with an actionable message. The run uses the existing manifest-listed H5AD predictions; it does not retrain TransGCN or rerun the six imputation/benchmark tools. It does run the full Figure 6 analysis, including all-cell tissue clustering/ARI and figure assembly. Use a new output directory for each run. The environment file pins the Windows package versions while Conda resolves Linux-compatible builds; matching version numbers does not make Linux and Windows binaries or numerical libraries identical.

`setup_linux.sh` verifies the Miniforge installer SHA-256 before running it. The Python environment pins the cloud environment's Python 3.11/CUDA 12.6 packages, including `scikit-misc` for Scanpy's Seurat-v3 HVG method and Python igraph/Leiden support for graph and clustering scripts. `setup_r_runtime.sh` creates an isolated R 4.4.1 runtime and native build dependencies from `environment-r.yml`; the project activation files bootstrap the pinned renv version, and each lockfile pins its own R/CRAN/Bioconductor packages. The package-config path exposes the runtime's headers/libraries, `R_MAKEVARS_SITE` configures C++20/PIC and FreeType headers for the locked Arrow/plotting packages, and `LIBARROW_*` selects the version-matched Linux x86_64 Arrow library. The two `RENV_PATHS_*` variables keep restored package libraries and caches out of the checkout. Restore the checked-in projects:

```bash
(cd analyses && Rscript -e 'renv::restore()')
(cd benchmark && Rscript -e 'renv::restore()')
```

The lockfiles pin the observed R 4.4.1 and Bioconductor 3.20 package sets, including transitive dependencies. The analyses and benchmark projects activate their own `renv` libraries; the Figure 7 and benchmark launchers explicitly select the matching project for nested R processes. Figure 7B saves `sessionInfo()` with its results, and the end-to-end runner records R/Bioconductor versions and caps BLAS/OpenMP thread pools by default.

Run figure commands from this directory. Outputs are generated when the scripts run and are not all stored in advance.

Run the fast analysis regression tests from the package root with `python -m unittest discover -s analyses/tests`. These cover Figure 2A-C metric transforms, Figure 2 weighted graph helpers, Figure 3 metric definitions/output layout, Figure 4D-E heatmap labels against values printed in the manuscript, and Figure 4G's kNN/per-cell metric builder on synthetic inputs. To additionally execute the synthetic Figure 2D-G Seurat-v3/PCA/Leiden/UMAP and plot-export smoke test (first run may compile numerical kernels), run `TRANSGCN_RUN_SLOW_TESTS=1 python -m unittest analyses.tests.test_figure2_dg_smoke` in Bash.

## Figure reproduction

```bash
# Figure 2A-C: platform expression and detection summaries from prepared h5ads
python code/figure2/rebuild_figure2_abc.py

# Figure 2D-G: seeded Seurat-v3/PCA/Leiden/UMAP rerun on prepared h5ads
python code/figure2/rebuild_figure2_dg.py

# Figure 2H-L: weighted networks, edge overlap, and graph summaries
python code/figure2/replot_figure2_inverse_rmad.py

# Figure 3: rebuild the exact manuscript-era metrics from the bundled paired outputs
python code/figure3/recompute_figure3_metrics.py \
  --manifest data/manuscript_predictions/figure3_manifest.csv \
  --recall-manifest data/manuscript_predictions/figure3_recall_gene_manifest.csv \
  --rmse-manifest data/manuscript_predictions/figure3_rmse_pathway_manifest.csv \
  --root-dir .. \
  --output-dir ../runs/figure3_recomputed \
  --hash-inputs
Rscript code/figure3/results_combined_style_local.R \
  ../runs/figure3_recomputed ../runs/figure3_recomputed/combined_results

# Or plot the bundled frozen Figure 3 metric tables
Rscript code/figure3/results_combined_style_local.R

# Figure 4A-B, 4C, and the gene-subset analysis
python code/figure4/plot_figure4_ab_with_pasta.py
Rscript code/figure4/plot_figure4c_xenium_visium.R \
  ../runs/figure3_recomputed ../runs/figure4c_recomputed
python code/figure4/experiment_figure4_gene_subset_cosine.py

# Figure 4D-E from included per-gene recall outputs
python code/figure4/plot_figure4de_recall_thresholds.py

# Figure 4F: rerun six edge-prior ablations (GPU recommended), then plot
bash code/figure4/run_feature_ablation.sh --device cuda
Rscript code/figure4/plot_feature_ablation.R \
  --input-dir ../runs/figure4f_edge_ablation \
  --output-dir ../runs/figure4f_edge_ablation

# Figure 4G: regenerate all 98 per-cell metrics from bundled predictions, then plot
python code/figure4/build_knn_distance_bench.py \
  --manifest data/manuscript_predictions/figure4g_manifest.csv \
  --root-dir .. \
  --output-dir ../runs/figure4g_recomputed \
  --hash-inputs
Rscript code/figure4/cell_cluster_vs_perf.R \
  ../runs/figure4g_recomputed/per_cell_knn_performance.csv \
  ../runs/figure4g_recomputed/figure4g.png

# Figure 5: recompute both manuscript-era summary tables and plots from the
# separately recorded truth/prediction/MC-variance input triplets
python code/figure5/build_figure5_variance_metrics.py \
  --manifest data/manuscript_predictions/figure5_variance_manifest.csv \
  --root-dir .. \
  --output-dir ../runs/figure5_recomputed \
  --hash-inputs

# Or rebuild Figure 4G's plot from the bundled frozen per-cell table
Rscript code/figure4/cell_cluster_vs_perf.R

# Figure 5A-B: train selected TransGCN workflows with MC-dropout variance and rebuild metrics/plots
python code/figure5/run_figure5_end_to_end.py \
  --output-dir ../runs/figure5_full \
  --device cuda --epochs 100 --seed 42 --dry-run

# Remove --dry-run to train the default seven tissues x two platforms.
# Figure 5 outputs include per-platform gene tables, plots, and run metadata.
python code/figure5/run_figure5_end_to_end.py \
  --output-dir ../runs/figure5_full \
  --device cuda --epochs 100 --seed 42

# Figure 6A-R: validate the eight inputs linked to S1 row 9
bash run_with_figure6_env.sh python analyses/code/figure6/run_figure6_end_to_end.py \
  --output-dir analyses/outputs/figure6_rebuilt --dry-run

# Then rerun clustering, spatial segmentation, ARI, tables, and the composite.
# Tissue clustering uses all Xenium cells and can require substantial RAM and CPU time.
bash run_with_figure6_env.sh python analyses/code/figure6/run_figure6_end_to_end.py \
  --output-dir analyses/outputs/figure6_rebuilt --hash-inputs

# Figures 5 and 6 from the bundled frozen summaries/panels (plot-only)
bash run_with_figure6_env.sh python analyses/code/figure6/rerun_figure5_6.py --plot-only \
  --output-dir analyses/outputs/figure5_6
bash run_with_figure6_env.sh python analyses/code/figure6/assemble_figure6.py \
  --leiden-dir analyses/code/figure6/leiden_benchmarks \
  --spatial-dir analyses/code/figure6/figs_tissue \
  --cluster-count-plot analyses/outputs/figure5_6/figure6/n_clusters_bar.png \
  --ari-plot analyses/outputs/figure5_6/figure6/ari_vs_original_xenium.png \
  --output analyses/outputs/figure5_6/figure6/figure6_A_R_with_stats.png

# Figure 7A-B end-to-end: rebuild marker references, analyze the bundled
# manuscript-era observed/predicted pairs, run GO enrichment, and plot.
python code/figure7/run_figure7_end_to_end.py \
  --output-dir outputs/figure7_full --workers 4 --blas-threads 1 --dry-run

# Remove --dry-run to execute. Add --hash-inputs/--hash-outputs for full digests.
python code/figure7/run_figure7_end_to_end.py \
  --output-dir outputs/figure7_full --workers 4 --blas-threads 1 --hash-inputs --hash-outputs

# Reuse marker-reference H5ADs if already built:
python code/figure7/run_figure7_end_to_end.py \
  --reference-dir outputs/figure7_full/reference_h5ads \
  --output-dir outputs/figure7_downstream_only --workers 4 --blas-threads 1

# Plot-only comparison from the bundled frozen manuscript-era analysis tables:
python code/figure7/plot_scrna_overlap_7A.py \
  --results-dir code/figure7/validation_rank_auc_v2
python code/figure7/plot_go_term_recovery_7B.py \
  --results-dir code/figure7/go_marker_comparison_7B_rank_auc_v2

# Figure 7C: rebuild tissue networks, overlap tests, plots, logs, and run record
python code/figure7/run_figure7c_end_to_end.py \
  --output-dir outputs/figure7c_full --hash-inputs --hash-outputs

# Quick HPCA-only covariance experiment (one tissue; exploratory, not manuscript settings)
python code/figure7/run_figure7c_end_to_end.py \
  --bulk-prefixes edges/human_logcounts.csv \
  --metrics covariance \
  --tissues "colon cancer" \
  --max-cells 5000 \
  --max-genes 500 \
  --output-dir outputs/figure7c_hpca_covariance_quick

# Figure 8A-B: end-to-end retraining, fixed-weight sensitivity runs, and plots
python code/figure8/run_figure8_end_to_end.py \
  --output-dir ../runs/figure8_full \
  --device cuda --epochs 100 --seed 42 --dry-run

# Remove --dry-run to run all seven tissues on Xenium and Visium HD.
# This is GPU/time/storage intensive; use --workflows and --platforms to select a subset.
python code/figure8/run_figure8_end_to_end.py \
  --output-dir ../runs/figure8_full \
  --device cuda --epochs 100 --seed 42

# Add --hash-inputs and/or --hash-outputs to record SHA-256 digests (can add substantial I/O).

# Replot the bundled frozen manuscript summaries without running inference
python code/figure8/plot_masking_metrics.py \
  --summary_csv data/figure8/masking_summary_metrics.csv \
  --output_dir outputs/figure8/masking
python code/figure8/plot_neighborhood_sensitivity.py \
  --summary_csv data/figure8/neighborhood_sensitivity_summary_metrics.csv \
  --output_dir outputs/figure8/neighborhood
python code/figure8/assemble_figure8.py \
  --masking-plot outputs/figure8/masking/masking_metrics_lineplot.png \
  --neighborhood-plot outputs/figure8/neighborhood/neighborhood_sensitivity_lineplot.png \
  --output-stem outputs/figure8/figure8_composite
```

Figures 1 and 2 and the final panel assembly are retained as editable PowerPoint/XCF source layouts in [`source_layouts/`](source_layouts/). Figure 2A-G have portable runners using included prepared h5ads; the complete A-L prepared-input rebuilds ran on Linux, with commands, package versions, counts, warnings, and outputs documented in [`../reproducibility/VALIDATION_RECORD.md`](../reproducibility/VALIDATION_RECORD.md). These are reproducible prepared-input analyses, not exact original-input reruns because some source GSE/author-prepared inputs and preprocessing records are unavailable. Figure 2H-L are rebuilt from bundled edge matrices using thresholds documented in the manuscript-era graph script, including its correlation weighted-degree filter and node-only 2J rendering. The supported portable runner is `code/figure2/replot_figure2_inverse_rmad.py`. The older `graph_cluster.R` is retained as an archival source variant: its original Refinebio Parquet exports are not bundled, so it requires `TRANSGCN_LEGACY_PARQUET_DIR` if those files are supplied separately. The graph method is seeded, but igraph/R/Python version and algorithm differences mean community assignments and layouts need not be pixel-identical. See [`../reproducibility/MANUSCRIPT_FIGURE_MAP.tsv`](../reproducibility/MANUSCRIPT_FIGURE_MAP.tsv) for panel-level provenance and limitations.

## Relationship to the package data and Supplementary Table 1

The manuscript's dataset catalogue is **Supplementary Table S1, “Datasets used in the study.”** The complete row-level crosswalk is [`../data/S1_CROSSWALK.tsv`](../data/S1_CROSSWALK.tsv); its paths are relative to the package root. It connects each catalogue entry to original or prepared inputs in [`../data/`](../data/), edge resources in [`../edges/`](../edges/), and tissue workflows in [`../workflows/`](../workflows/).

Figure 7A-B uses the observed-Xenium and TransGCN-predicted H5AD pairs in [`data/figure7/`](data/figure7/README.md), plus marker-reference sources catalogued in S1 rows 13, 25, and 26. The Figure 7 runner converts those raw references to AnnData, transfers labels, calls markers, computes overlap/enrichment and GO recovery, and exports plots. The six H5AD files are checksummed manuscript-era post-inference intermediates, not raw data or model checkpoints. Thus downstream analyses are rerunnable, but original predictions cannot be regenerated from scratch because the original TransGCN checkpoints and their complete training/inference record are absent. The marker test uses one-sided Mann–Whitney tests with BH FDR <0.01 and AUC ≥0.60; overlap uses one-sided hypergeometric tests with global BH correction; GO tests use source-specific tested backgrounds and clusterProfiler BH adjustment, retaining terms at FDR <0.05 and comparing recall over the captioned 120 paired cell-type/ontology comparisons. The all-tissue Linux run completed from the bundled raw S1 marker references and manuscript-era prediction H5ADs at [`outputs/figure7_linux_validation_20260930/`](outputs/figure7_linux_validation_20260930/); its run record includes SHA-256 input/output inventories and the plots. This validates downstream analysis, not original TransGCN inference. The validation record and subset/global-FDR distinction are in [`data/figure7/VALIDATION.md`](data/figure7/VALIDATION.md).

The analysis-specific `skin cancer/` and `colon cancer/` folders contain the exact prepared reference files and prediction/truth CSV slices used by the Figure 4 comparisons. These correspond to the **Human Skin Preview Data** and **Human Colorectal Cancer, 11 mm Capture Area (FFPE)** rows in Supplementary Table S1. The root `data/` folder remains the canonical location for the package's original and prepared input datasets; these copies are retained here so the figure scripts work with their original relative paths. The CSVs are frozen method outputs for figure reproduction, not a substitute for rerunning methods in [`../benchmark/`](../benchmark/).

Figure 7C's `run_figure7c_end_to_end.py` consumes the seven prepared scRNA inputs in S1 rows 4, 7, 10, 13, 16, 19, and 22, plus Refinebio and HPCA edge matrices in S1 rows 3 and 27. Defaults use up to 50,000 cells (seed 42), log2(X+1), a 10% gene-detection filter, and the three metrics plotted in the manuscript. Correlation/inverse-RMAD edges use the 95th percentile with a 0.4 minimum; covariance uses its 95th percentile without a scale-dependent floor. The wrapper builds tissue, source-specific bulk, overlap, and Union edge lists; hypergeometric statistics and BH-adjusted p-values; the Figure 7C plots; per-stage logs; and `run_record.json` with source, input, runtime, and output inventories. Full seven-tissue runs now complete on both Windows and the pinned Linux runtime. The 21 Union-panel percentages rounded to one decimal place and all significance stars match the manuscript in both environments. Windows matched all 84 bundled source-specific edge files byte-for-byte; Linux matched 80/84, with the four differences confined to prostate inverse-RMAD. Linux selected 64 additional prostate tissue pairs versus Windows; the Union overlap moves from 10.1258% to 10.1413%, but both display as 10.1% and retain the same significance stars. See [`data/figure7/VALIDATION.md`](data/figure7/VALIDATION.md) and the run-specific records. Raw Refinebio and HPCA expression is not included; their precomputed edge matrices are the S1-catalogued analysis inputs. The small HPCA-only command above changes scope/sampling and is exploratory, not an exact manuscript reproduction.

Figure 5's exact manuscript-era truth, prediction, and MC-variance CSVs are bundled in [`data/manuscript_predictions/`](data/manuscript_predictions/README.md). `build_figure5_variance_metrics.py` rebuilds the table and platform plots from the 14 recorded input triplets; the downstream result matches the frozen tables, including duplicate gene labels. `run_figure5_end_to_end.py` also supports fresh TransGCN training and inference, but the original checkpoints are absent, so new predictions are not expected to be bitwise identical.

Figure 6's eight source/prediction H5ADs (Original Xenium plus seven methods) are indexed in [`data/figure6/inputs/figure6_input_manifest.csv`](data/figure6/inputs/figure6_input_manifest.csv); all eight link to Supplementary Table 1 row 9. `run_figure6_end_to_end.py` runs Leiden/UMAP, all-cell tissue segmentation and ARI, table generation, and A-R assembly in a new output directory, recording inputs and settings in `run_metadata.json`. The matched-version Linux run completed on 2026-10-01. Leiden/UMAP used up to 10,000 cells, while tissue segmentation and ARI used all 647,524 Xenium cells. Counts and ARIs differ from the frozen Windows/manuscript-era tables; see [`data/figure6/README.md`](data/figure6/README.md). This is a completed downstream rebuild, not an exact numerical reproduction.

Figure 8A-B now has a package-local end-to-end runner. `run_figure8_end_to_end.py` preflights workflow inputs, trains one six-edge TransGCN model for each selected tissue/platform, then uses that same checkpoint for the 10/20/30/50% inference-only predictor masking sweep and the 32/64/128/256-cell neighborhood sweep. It aggregates the per-gene metrics, creates both panels, and assembles them as `figure8_composite.png` and `figure8_composite.pdf`. The sensitivity stages use the workflow's prepared spatial h5ad, seed 42 by default, and write paired predictions, per-gene metrics, portable paths, exact command lines, run metadata, combined metric tables, and plots under the chosen output directory. No model checkpoints are bundled: these runs retrain from scratch, so they are reproducible executions of the documented recipe, not a claim of numerical identity to the original manuscript checkpoints. The default 14 training/inference combinations are resource intensive; use `--workflows` and `--platforms` to select a test subset. Panel A's plotted title says “Visium,” while its manuscript caption says “Visium HD”; the plotter preserves the graphic's label and this discrepancy is recorded in the panel map.

If a model run already exists (or the manuscript-era checkpoint is supplied separately), the two single-dataset runners accept either its benchmark artifact directory or its `run_transgcn.py` run directory as `--model-dir`. For example, run `run_masking_sensitivity.py` and `run_neighborhood_sensitivity.py` with `--workflow brain_normal --platform xenium`, distinct new output directories under `../runs/figure8_existing/{masking,neighborhood}/brain_xenium`, and the same model directory; then call the two plotters on those masking and neighborhood roots. This avoids retraining and ensures both sensitivity panels use the identical supplied weights.

The figure export also contains frozen analysis summaries used by Figures 3, 5–8. Those are derived analysis assets rather than additional dataset catalogue entries. Use the S1 crosswalk for source dataset/accession details and the figure code/data folders here for the manuscript analysis and plot derivations. The exact manuscript PDF and S1 workbook are retained in [`../reference/`](../reference/README.md), with SHA-256 digests for integrity checks.

## Scope and limitations

- Figures 3, 4G, and 5 have bundled exact manuscript-era prediction/intermediate inputs and package-relative metric/plot rebuilds. Figure 3 uses separate gene-level recall and pathway-level PASTA correlation/RMSE manifests; Figure 4G rebuilds all 98 tool/tissue/platform combinations; Figure 5 rebuilds its 14 independent TransGCN variance triplets. Figure 6's package-relative runner consumes its eight manifest inputs and builds the clustering/segmentation analysis and A-R composite. Its matched-version Linux run completed on 2026-10-01; Leiden/UMAP used up to 10,000 cells, and tissue segmentation/ARI used all cells. Cluster counts and ARIs differ from the frozen Windows/manuscript-era tables, as detailed in the Figure 6 validation record. Figure 8A-B and Figure 5's fresh-training mode retrain because original checkpoints are not bundled; training jobs were not executed in this validation pass. Figure 7A-B completed an all-tissue Linux downstream run from bundled raw marker references and checksummed manuscript-era predictions, with all three tissues, GO enrichment, plots, and hashed run metadata; original model inference remains unavailable. Figure 7C's full Linux run also completed from prepared inputs and included edge matrices; all 21 one-decimal Union labels and significance stars match the manuscript, with a small prostate inverse-RMAD edge-set variance documented in `VALIDATION_RECORD.md`. Raw Refinebio/HPCA expression remains unavailable.
- Figure 4A-B/C/G and its gene-subset analysis use included reference inputs and benchmark slices. Figure 4D-E summaries can be recalculated from per-gene recall files; Figure 4F has a six-run ablation launcher that regenerates its per-gene results from prepared colon inputs and the six bundled edge matrices.
- Figure 4G's `build_knn_distance_bench.py` uses `data/manuscript_predictions/figure4g_manifest.csv` to rebuild all 98 per-cell score/distance sets and `cell_cluster_vs_perf.R` regenerates the plot/statistics. The rebuilt 14 tool/platform correlations, slopes, and bin counts match the frozen association table exactly; the largest p-value difference was about 1e-16.
- Figure 3's `recompute_figure3_metrics.py` uses three explicit manifests: the primary correlation/RMSE pairs, the gene-level recall pairs, and the pathway-level PASTA RMSE override. Rebuilt correlation values match the frozen tables to floating-point precision, and the corrected feature-type split preserves manuscript-era PASTA recall and RMSE inputs. Strict recall can differ by a single off-diagonal comparison at rare exact ties because the historical R and current NumPy implementations use different floating-point kernels; the maximum observed Visium difference was about 4.6e-4 (one rank step). All input paths and SHA-256 values are recorded in the output run manifest.
- [`data/manuscript_predictions/README.md`](data/manuscript_predictions/README.md) documents the six prediction/intermediate manifests and maps their rows to Supplementary Table 1. `DATA_PROVENANCE.csv` includes package path, source path, size, and SHA-256 for every imported file. `tools/validate_reproducibility.py --verify-manuscript-data-checksums` performs the full data hash audit; the default run checks manifest completeness, path safety/existence, and file sizes.
- The Figure 4G manifest has one row per tissue/platform/tool and columns `tissue`, `platform`, `tool`, `spatial_h5ad`, `true_csv`, and `pred_csv`. It accepts `model` instead of `tool` as the method column; each spatial h5ad must include cell coordinates under one of the fields documented in the builder's module docstring.
- Figure 1 and Figure 2 are retained as editable layouts. Figure 2's original upstream GSE inputs are absent, and the legacy scripts retain their original external paths.
- The six baseline implementations and their runnable benchmark workflows are maintained separately in [`../benchmark/`](../benchmark/README.md). This folder carries only the exact frozen result slices needed to reproduce the associated manuscript plots.
- Figure 3/4G/5 downstream results can be rebuilt from the bundled original prediction/intermediate inputs. Figure 7A-B's all-tissue downstream stages are validated on Linux from bundled manuscript-era prediction H5ADs and raw marker-reference inputs; original TransGCN inference remains unavailable without its checkpoints and training record. Figure 7C's all-tissue Linux run is complete from prepared scRNA inputs and precomputed bulk edge matrices; raw Refinebio/HPCA expression is absent, and prostate inverse-RMAD has the small cross-platform edge-set variance recorded in `VALIDATION_RECORD.md`. Figure 6's downstream run used the matched Linux environment; Leiden/UMAP was capped at 10,000 cells, while tissue segmentation/ARI used all cells. Counts and ARIs differ from the frozen Windows/manuscript-era tables; exact values and package versions are in `data/figure6/README.md`. Figure 4F and Figure 8 training/benchmark entrypoints are wired into the panel map and run index but were not executed, per the project run policy; original checkpoints are also absent, so fresh training cannot be expected to match the manuscript exactly. The analyses and benchmark R lockfiles restored successfully on Linux; remaining panel-specific gaps are tracked in `VALIDATION_RECORD.md`.
- Plot generation is deterministic only to the extent supported by each script and its numerical libraries; the package's pinned Python environment and `R-packages.txt` are the reproducibility baseline. Record the OS, R/Bioconductor versions, GPU/driver, command, and seed for a fresh execution.
