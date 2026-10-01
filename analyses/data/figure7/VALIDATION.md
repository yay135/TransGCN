# Figure 7A-B pipeline validation record

## All-tissue downstream run

On 2026-09-30, the Figure 7A-B runner completed its four downstream analysis
and plotting stages for skin melanoma, ovarian cancer, and colorectal cancer.
The all-tissue run started at 00:04:52 EDT and finished at 01:07:18 EDT. It
used the already-built, checksummed marker-reference H5ADs from
`analyses/outputs/figure7_full_validation_20260929/reference_h5ads`; their
`reference_build_metadata.json` records the raw source-matrix hashes. The
runner also hashed those reference files and metadata alongside all six
observed/imputed Xenium inputs and the marker definition file.

From the package root, the executed command was:

```bash
python analyses/code/figure7/run_figure7_end_to_end.py \
  --reference-dir analyses/outputs/figure7_full_validation_20260929/reference_h5ads \
  --output-dir analyses/outputs/figure7_full_validation_rerun_20260930 \
  --workers 4 --blas-threads 1 --hash-inputs --hash-outputs
```

The run record reports `complete`, four successful stages, 11 hashed inputs,
and SHA-256 digests for 25 outputs. The full record and captured commands are
in `analyses/outputs/figure7_full_validation_rerun_20260930/run_record.json`;
stage logs are in the same directory's `pipeline.log`. Reference conversion
from the bundled raw source matrices was separately completed and recorded in
`analyses/outputs/figure7_full_validation_20260929/reference_h5ads/reference_build_metadata.json`.

## Comparison with frozen manuscript-era results

- Figure 7A produced all 72 tissue/cell-type rows. Counts, overlap percentages,
  enrichment statistics, and global BH-adjusted q-values matched the frozen
  all-tissue table across all rows. The CSV byte hashes differed, but the
  row-keyed numeric comparison had zero differences.
- Figure 7B produced the 120 captioned cell-type/ontology/source comparisons.
  `go_term_recovery_vs_scrna.csv` is byte-identical to the frozen table
  (`SHA-256 1d182549ad455de7dc19b3945f78e0b53fa3c425e9784a27f1863fd4114bf481`).
- Both plotters generated PNG and PDF files. The Figure 7A marker-overlap
  heatmap and Figure 7B GO-term recovery plot were visually checked.

## Runtime and reproducibility boundary

The run used a Windows host (Python platform string
`Windows-10-10.0.26200-SP0`), Python 3.11.3, AnnData 0.12.3, NumPy 2.3.3,
pandas 2.3.3, SciPy 1.15.3, scikit-learn 1.5.2, statsmodels 0.14.5,
and Matplotlib 3.10.0. R was 4.4.1 with clusterProfiler 4.14.6 and
org.Hs.eg.db 3.20.0. The recorded thread caps were OpenBLAS/OMP/MKL/NumExpr
1 and `LOKY_MAX_CPU_COUNT=4`; all 501 GO tests completed. R emitted locale
startup warnings and reported that several installed packages were built
under R 4.4.2 or 4.4.3. The full R session is retained as
`figure7b/R_sessionInfo.txt` under the run directory.

The run's source snapshot is SHA-256
`8f20cac6c56d8427c9edc84a595b3ba621e19779dfdb83be9f50f3e8f7521851`
(123 files); `git_revision` is null because this package directory has no Git
checkout metadata. The run validates all-tissue downstream reproduction from
the bundled manuscript-era predictions and raw-source-derived reference files.
It does not retrain the original TransGCN predictions: provenance-verified
manuscript checkpoints are not included. This execution was on Windows, not a
clean Linux/CUDA installation. The analysis and benchmark projects now have
separate `renv.lock` files that pin R 4.4.1 and Bioconductor 3.20; at the time
of this Windows run, lockfile restoration on Linux had not yet been validated
(the subsequent restore is recorded below). Figure 7C's raw
Refinebio/HPCA expression inputs are also not bundled; only the documented
prepared inputs/edge matrices are available for that analysis.

## Linux all-tissue downstream run

On 2026-09-30, the complete Figure 7A-B runner finished under Debian WSL2 in
the pinned Linux environment. It rebuilt the melanoma, ovarian-cancer, and
colorectal-cancer marker references from the bundled raw S1 sources, then
ran marker calling, overlap/enrichment, all 501 GO tests, and both plotters.
The hashed run record, generated tables, reference H5ADs, plots, and stage log
are in `analyses/outputs/figure7_linux_validation_20260930/`.

The Linux Figure 7A overlap and enrichment tables match their frozen
manuscript-era tables exactly after row-key sorting. The 120-row Figure 7B
recovery table also matches every parsed value and column after sorting by
tissue, cell type, ontology, and spatial source; its byte hash differs from
the frozen Windows-era CSV, so this is a value-level rather than byte-level
identity claim. The run used the included post-inference H5AD pairs and does
not recreate TransGCN predictions from checkpoints.
