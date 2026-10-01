# Export manifest

## Included

- Figure-generation and figure-composition scripts for Figures 2–8.
- Frozen correlation, recall, RMSE, Monte Carlo variability, and sensitivity
  summaries used by the final plots.
- Marker/GO/network-overlap tables used by Figure 7.
- Editable source layouts for Figure 1 and Figures 2–8.
- Exact skin-Xenium and colon-Visium HD CSV/H5AD inputs used by Figure 4.
- 273 checksummed manuscript-era benchmark/intermediate inputs for Figures 3,
  4G, and 5, with figure-specific manifests, S1 row links, source paths, byte
  sizes, and SHA-256 digests under `data/manuscript_predictions/`.
- Eight original colon-Xenium source/prediction H5ADs for Figure 6 under the
  S1-row-9 manifest in `data/figure6/`; a package-relative end-to-end
  clustering/segmentation/composition runner writes a recorded run to a fresh
  output directory. The full all-cell analysis still needs Linux validation.
- Frozen Figure 6 panel images and summary tables used for plot-only assembly.
- The manuscript PDF and Supplementary Table 1 workbook in the package-level
  `reference/` directory, with SHA-256 hashes and an S1-to-file crosswalk.
- A per-panel manuscript reproducibility map in `reproducibility/`.
- A regression test for the Figure 4D-E threshold labels against the manuscript.
- Portable Figure 2A-C platform-metric calculation and Figure 2D-G seeded
  clustering runners from package-local prepared assays; Figure 2H-L weighted
  network/overlap/summary runner from packaged edge matrices.
- Manifest-driven Figure 3 correlation/recall/RMSE, Figure 4G per-cell/kNN,
  and Figure 5 predictive-variance recomputation from bundled original inputs.
  Figure 3 preserves distinct gene-level recall and pathway-level PASTA
  correlation/RMSE sources; full-table rebuilds were compared with frozen
  manuscript-era values.
- Figure 7C's package-relative tissue-network regeneration from the seven
  prepared scRNA inputs and the Refinebio/HPCA edge matrices, with explicit
  run metadata and an end-to-end synthetic test. Raw bulk expression matrices
  are not included; the packaged edge matrices are the catalogue inputs.
- Figure 7A-B's marker-reference builders and combined marker/overlap/GO/plot
  runner, plus the exact six manuscript-era observed/predicted Xenium H5ADs
  needed to rerun downstream analyses. SHA-256 digests and pair dimensions are
  documented under `data/figure7/`; a single-tissue validation is recorded in
  `data/figure7/VALIDATION.md`; original model checkpoints are absent.
- Figure 8A-B's package-local masking and neighborhood inference runners and
  an end-to-end driver that trains models, runs both fixed-weight sensitivity
  experiments, recomputes metrics, and assembles the manuscript figure. Synthetic
  tests cover gene masking, metric formulas, checkpoint provenance, and assembly.
- Figure 5's variance-enabled TransGCN training orchestrator and aggregation
  runner, with synthetic checks for per-gene Pearson correlation, MC-variance
  averaging/normalization, and selecting unambiguous recorded model runs.

## Excluded

- Final rendered manuscript figures.
- Python bytecode, caches, logs, temporary files, and presentation artifacts.
- Full tissue-wide model-training inputs and benchmark archives.
- Legacy upstream GSE files referenced by the old Figure 2 scripts.

## Reproducibility boundary

Figures 3, 4G, and 5 downstream metric/plot workflows can be recreated from
bundled, checksummed manuscript-era predictions/intermediates. Figures 5 and
8A-B additionally have fresh end-to-end runners, which retrain models because
the original checkpoints are not bundled; fresh results should not be treated
as an exact recovery of the original checkpoint predictions. Figure 7A-B now has a complete
downstream marker-transfer/overlap/GO/plot runner from exact frozen model
intermediates and raw marker-reference sources, but cannot recreate the original
TransGCN predictions without the missing checkpoints. This alone does not
reproduce all upstream predictions or biological analyses. Figure 4A–B/C and
its gene-subset analysis use included benchmark slices; Figure 4D–E summaries
are recalculated from per-gene recall files, and Figure 4F has a runnable
six-edge-prior ablation. Figure 6's exact eight H5AD inputs and package-relative
all-cell runner are included; full target-Linux execution and comparison to the
frozen manuscript results remain unverified.
Figures 1 and 2 are preserved as editable source layouts. Figure 2A-G can now
be rerun from included prepared h5ads, but the original GSE/author-prepared
inputs and complete original preprocessing provenance are not all available;
the portable outputs are therefore prepared-input reruns, not claimed as
pixel-identical recreations. Figure 2H-L can be regenerated from bundled
precomputed edge matrices. See `../reproducibility/MANUSCRIPT_FIGURE_MAP.tsv`
for exact panel-level status and known gaps.

