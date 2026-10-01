# Baseline benchmarks

This folder contains the six non-TransGCN benchmark runners used in the tissue comparisons: GraphST, PASTA, Seurat, SpaGE-style, stPlus, and Tangram. The runner scripts were identical across the seven source tissue folders, so one canonical copy is kept here. Inputs are shared with the parent package under `../data/prepared_tangram/`; benchmark outputs are not bundled.

[`BENCHMARK_RUN_INDEX.tsv`](BENCHMARK_RUN_INDEX.tsv) is the method-level record: it lists each runner, local implementation source, dependency profile, one-pair command, exact launcher settings, output filenames, manuscript links, and method-specific reproduction/license boundaries. Choose the prepared inputs by workflow and platform from `../workflows/*.json`; connect those inputs to Supplementary Table 1 with `../data/S1_CROSSWALK.tsv`.

## Contents and implementation notes

| Method | Runner | Implementation/dependency |
|---|---|---|
| GraphST | `tools/benchmark_graphST.py` | GraphST 1.1.1 source is included at `tools/GraphST/`; see the licensing note below. |
| PASTA | `tools/benchmark_pasta.py` | Local PASTA source snapshot is under `vendor/PASTA/pasta/`; pathway input is `data/pathways.gmt`. See `vendor/PASTA/PROVENANCE.md` for its upstream commit and local changes. |
| Seurat | `tools/benchmark_seurat_transfer_memory_efficient.R` | R runner; restore the locked benchmark R project before running. |
| SpaGE-style | `tools/benchmark_spage.py` | The repository's reproducible CORAL/MNN/CCA alignment baseline; it is a local SpaGE-style implementation, not an upstream SpaGE package. |
| stPlus | `tools/benchmark_stplus.py` | Local model source is included at `tools/stPlus/`. |
| Tangram | `tools/benchmark_tangram.py` | Uses `tangram-sc==1.0.4` from the parent `environment.yml`. |

The Python runners use the parent environment (`bash ../setup_linux.sh` when run from this directory, or `bash setup_linux.sh` from the package root). It includes scanpy, anndata, PyTorch, torch-geometric, Tangram, and the shared scientific Python dependencies. The Seurat runner uses the separate R runtime created by `bash setup_r_runtime.sh` from the package root. Follow the root Linux setup instructions to prepend that runtime's `bin/` directory to `PATH`, then restore the pinned CRAN/Bioconductor dependency tree from this project's `renv.lock` with `Rscript -e 'renv::restore()'`. The study and one-pair launchers select this `renv` project for their nested R process.

The PASTA and stPlus source snapshots did not contain license files in the local source folders. Their attribution comments are retained; check the upstream licensing terms before redistributing this package publicly. GraphST's installed package metadata and bundled license disagree (metadata says MIT; `LICENSE.md` says AGPL-3.0), so treat its source as AGPL-3.0 unless the upstream project clarifies otherwise.

## Run all six baselines

From the package root, using the included lung workflow inputs:

```bash
bash benchmark/run_all_baselines.sh \
  data/prepared_tangram/lung_normal/lung_xenium.h5ad \
  data/prepared_tangram/lung_normal/lung_scrna_tangram_coords.trim_50000_2000.h5ad \
  runs/lung_xenium_baselines
```

The output directory must be new or empty. The script runs sequentially and stops on the first failure; outputs from earlier methods are retained. Set `PYTHON_BIN` or `RSCRIPT_BIN` to select executables. The STPlus runner defaults to CUDA to match the source batch script; set `STPLUS_DEVICE=cpu` when CUDA is unavailable. Repeat the launcher for each of the seven workflow contexts and both spatial platforms for the full 14-pair baseline grid; the included example is only the lung/Xenium pair.

The command preserves the source batch-script settings: GraphST masks 25% of genes, stPlus 75%, and PASTA, Seurat, SpaGE-style, and Tangram 16%. These are the checked-in baseline settings and should not be treated as an equal-mask comparison. For custom settings, invoke a runner in `tools/` directly and consult its `--help` output.

## Run the full 14-pair benchmark grid

From the package root, the study driver repeats the one-pair launcher for all seven workflows and both spatial platforms. Preview the full command plan first; this does not create the output directory:

```bash
python benchmark/run_study_benchmarks.py \
  --output-dir runs/full_benchmark_study \
  --include-transgcn --device cuda --epochs 100 --seed 42 \
  --output-variance --hash-inputs --hash-outputs --dry-run
```

Remove `--dry-run` to execute. This is a large, sequential GPU/CPU/storage workload; omit `--include-transgcn` for the six baselines alone, or select a subset with `--workflows` and `--platforms`. A completed run writes per-stage logs and `benchmark_study_run_metadata.json`, plus fresh all-gene Figure 3 and Figure 4G prediction manifests. With `--output-variance`, it also writes a Figure 5 TransGCN variance manifest. The fresh PASTA matrices are gene-level, so this driver creates an all-gene comparison and does not reproduce the manuscript's pathway-level primary PASTA Figure 3 values. Original TransGCN checkpoints are absent, so new model predictions need not match the manuscript values.

Run downstream analyses from the package root using the generated manifest paths recorded in `benchmark_study_run_metadata.json`:

```bash
python analyses/code/figure3/recompute_figure3_metrics.py \
  --manifest runs/full_benchmark_study/figure3_fresh_all_gene_manifest.csv \
  --root-dir . --output-dir runs/full_benchmark_study/figure3_all_gene_metrics --hash-inputs
Rscript analyses/code/figure3/results_combined_style_local.R \
  runs/full_benchmark_study/figure3_all_gene_metrics \
  runs/full_benchmark_study/figure3_all_gene_metrics/combined_results

python analyses/code/figure4/build_knn_distance_bench.py \
  --manifest runs/full_benchmark_study/figure4g_fresh_manifest.csv \
  --root-dir . --output-dir runs/full_benchmark_study/figure4g_metrics --hash-inputs
Rscript analyses/code/figure4/cell_cluster_vs_perf.R \
  runs/full_benchmark_study/figure4g_metrics/per_cell_knn_performance.csv \
  runs/full_benchmark_study/figure4g_metrics/figure4g.png

python analyses/code/figure5/build_figure5_variance_metrics.py \
  --manifest runs/full_benchmark_study/figure5_fresh_transgcn_variance_manifest.csv \
  --root-dir . --output-dir runs/full_benchmark_study/figure5_metrics --hash-inputs
```

The Figure 3 command above produces an all-gene PASTA analysis variant. Use the separate bundled pathway-level PASTA inputs when reproducing the published Figure 3 panels exactly.

## Fresh benchmark outputs versus manuscript-era inputs

The runners write method-specific truth/prediction CSV filenames listed in `BENCHMARK_RUN_INDEX.tsv`. The normalized, checksummed pairs consumed by the published Figure 3/4G metric rebuilds are separately retained under `../analyses/data/manuscript_predictions/` and referenced by their manifests. Fresh runs are useful for rerunning the benchmark recipes but are not asserted to reproduce those historical prediction files exactly. In particular, this PASTA adapter writes per-gene matrices, while the primary manuscript Figure 3 PASTA correlation/RMSE table uses separately retained pathway-level inputs; do not substitute one feature space for the other.

## Reproducibility scope

The package includes the baseline adapters and the local source implementations available in the manuscript workspace. It does not bundle Seurat's R package library or the full original upstream repositories for PASTA and stPlus. The exact prepared assay h5ads and dataset-source availability are documented in `../data/S1_CROSSWALK.tsv`.

The Seurat R dependency tree is pinned in `benchmark/renv.lock` (R 4.4.1, Bioconductor 3.20); restore it before running the R adapter and retain `sessionInfo()` with results. Its renv dependency restore and study-driver tests passed on Linux. Full six-method benchmark jobs were not executed in this validation pass; the one-pair and 14-pair launchers and per-tool settings are wired above and in `BENCHMARK_RUN_INDEX.tsv`. Python baseline dependencies follow the parent pinned environment.

Run the study-driver manifest tests from the package root with `python -m unittest discover -s benchmark/tests`.
