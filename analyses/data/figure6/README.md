# Figure 6 input record

`inputs/figure6_input_manifest.csv` is the authoritative input list for the
Figure 6A-R pipeline. It contains the original colon Xenium assay and all seven
comparison prediction H5ADs (GraphST, PASTA, Seurat, SpaGE, stPlus, Tangram,
and TransGCN). All eight inputs map to the FFPE Human Colorectal Cancer Xenium
dataset in Supplementary Table 1, row 9. Each manifest row records byte size
and SHA-256; the runner always checks file size, and `--hash-inputs` verifies
each full digest. The original assay is stored under
`data/original/colon_cancer/Xenium/`; method prediction files are stored beside
this manifest under `inputs/`.

Run from the package root:

```bash
# Check that every declared input exists and inspect the complete run plan.
bash analyses/run_with_figure6_env.sh python analyses/code/figure6/run_figure6_end_to_end.py \
  --output-dir analyses/outputs/figure6_rebuilt --dry-run

# Recompute Leiden/UMAP, spatial segmentation, ARI, summary tables, and Figure 6A-R.
bash analyses/run_with_figure6_env.sh python analyses/code/figure6/run_figure6_end_to_end.py \
  --output-dir analyses/outputs/figure6_rebuilt --hash-inputs
```

The launcher activates `figure6_windows_stack_linux` from the runtime prefix
(`.runtime` by default, with automatic fallback to
`~/.cache/transgcn_pipeline_upload_runtime` when present; set
`TRANSGCN_RUNTIME_DIR` for a custom location). It refuses to continue if the
environment is absent or the requested Figure 6 runner is not running inside
it.

The output directory must be new or empty. `--hash-inputs` records SHA-256 for
all eight source H5ADs (approximately 1.7 GB total); add
`--hash-outputs` to record hashes for generated result files. Run metadata
records the manifest, S1 links, file sizes, optional verified digests, parameters, software versions,
command, source-tree fingerprint, and output inventory.

The tissue-segmentation Leiden and its ARI comparison use all cells;
`--plot-max-cells` (default 10,000) caps the Leiden/UMAP analysis input and
spatial rendering sample. The original all-cell segmentation can be
memory- and CPU-intensive. The
bundled H5ADs are post-inference results, not trained model checkpoints, so this
workflow reproduces the Figure 6 analysis from those prediction inputs but does
not retrain TransGCN. The historical panel PNGs and CSV summaries remain
available in `analyses/code/figure6/leiden_benchmarks/` and
`analyses/code/figure6/figs_tissue/` for reference and plot-only assembly.

## Validation record

The initial Linux run below used the general Linux stack and is retained as a
historical comparison. The later complete rerun used the dedicated
`figure6_windows_stack_linux` environment; its metadata and outputs are in
[`figure6_linux_windows_stack_replay_20261001`](../../outputs/figure6_linux_windows_stack_replay_20261001/run_metadata.json),
and the cross-platform comparison is summarized in
[`figure6_drift_diagnosis_20261001.md`](../../outputs/figure6_drift_diagnosis_20261001.md).
Use the launcher commands above with a new output directory for current runs.

The complete pipeline was run on Windows on 2026-09-30 and on Linux on
2026-10-01. Both runs used the same eight manifest inputs and completed the
all-cell clustering/segmentation, tables, and A-R composite. The Linux
[run metadata](../../outputs/figure6_linux_validation_20261001/run_metadata.json)
records all eight input hashes, 26 output hashes, software versions, source
fingerprint, and UTC timestamps; the run took 58 minutes 54 seconds. The
Windows [run metadata](../../outputs/figure6_full_validation_20260930_retry/run_metadata.json)
is retained separately.

The initial Linux output is a complete downstream rebuild, but it does not numerically
match the frozen Windows/manuscript-era summary. The table reports cluster
counts and ARI as `Linux / frozen`:

| Input/tool | Leiden clusters | Tissue clusters | ARI |
|---|---:|---:|---:|
| Original Xenium | 26 / 30 | — | — |
| GraphST | 18 / 14 | 10 / 10 | 0.0645215 / 0.0619793 |
| Seurat | 23 / 22 | 16 / 18 | 0.1956299 / 0.1541795 |
| SpaGE | 18 / 20 | 15 / 17 | 0.1727309 / 0.1874507 |
| stPlus | 15 / 15 | 13 / 13 | 0.1723335 / 0.1518173 |
| Tangram | 17 / 19 | 14 / 14 | 0.1431613 / 0.1005910 |
| TransGCN | 19 / 21 (manuscript: 22) | 16 / 15 | 0.3014531 / 0.2434695 |
| PASTA | 21 / 19 | 14 / 14 | 0.0867117 / 0.0831325 |

The Linux runtime used Scanpy 1.11.5, NumPy 2.4.6, SciPy 1.17.1,
scikit-learn 1.9.0, igraph 1.0.0, and leidenalg 0.12.0; the Windows run used
Scanpy 1.11.4, NumPy 2.3.3, SciPy 1.15.3, scikit-learn 1.5.2, igraph 0.11.8,
and leidenalg 0.10.2. These version differences may affect numerical and graph
results, but their contribution has not been isolated. Do not describe Figure 6
as an exact numerical reproduction until this drift is resolved; preserve both
run folders and compare at manuscript-reported precision. The exact historical
commands, interpreter paths, and environments are retained in each run's
`run_metadata.json`; those archived invocations predate the environment-
enforcing launcher and are not current run instructions.
