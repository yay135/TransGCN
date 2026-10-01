# Manuscript-era prediction inputs

This folder contains the paired truth/prediction outputs and selected intermediate H5ADs needed to rebuild downstream manuscript analyses without rerunning the original external tools. It is analysis input data, not a raw-data archive or a collection of TransGCN model checkpoints.

`DATA_PROVENANCE.csv` is the file-level source catalogue. Each entry records the package-relative destination, the original source path relative to the source workspace, byte size, and SHA-256. `tools/package_manuscript_predictions.py` can re-import files when that source workspace is available. Package destinations and per-figure manifests use package-relative paths, so downstream rebuilds use the bundled files without needing the source workspace.

## Per-figure manifests

| Manifest | Contents | Supplementary Table 1 linkage |
|---|---|---|
| `figure3_manifest.csv` | 98 tissue/platform/tool pairs used for correlation and RMSE: the six baselines and TransGCN use gene-level matrices; PASTA uses the pathway-level matrices used in the manuscript-era Figure 3 table. | `s1_row` points to each Xenium/Visium entry. The seven tissue contexts are also named in `workflows/*.json`. |
| `figure3_recall_gene_manifest.csv` | 98 gene-level pairs for the strict L1000-style recall analysis. PASTA recall is gene-level, unlike its pathway-level Figure 3 correlation/RMSE source. | Same spatial S1 rows as the primary Figure 3 manifest. |
| `figure3_rmse_pathway_manifest.csv` | The 14 pathway-level PASTA pairs explicitly used for the Figure 3 RMSE panel. | Same PASTA spatial S1 rows. |
| `figure4g_manifest.csv` | 98 benchmark truth/prediction pairs plus the prepared spatial H5AD supplying coordinates for each tissue/platform. | `s1_row` points to the corresponding spatial assay; H5AD paths resolve to `data/prepared_tangram/`. |
| `figure5_variance_manifest.csv` | 14 independent TransGCN truth/prediction/MC-variance triplets from the original confidence-export folders. These are deliberately distinct from the Figure 3/4 benchmark TransGCN pairs. | `s1_row` points to the matching spatial assay. |
| `../figure6/inputs/figure6_input_manifest.csv` | Seven colon-cancer Xenium prediction/reference H5ADs used as inputs to the Figure 6 clustering and segmentation analysis. | S1 row 9, FFPE Human Colorectal Cancer Xenium. |

From the package root, rebuild Figure 3 metrics with:

```bash
python analyses/code/figure3/recompute_figure3_metrics.py \
  --manifest analyses/data/manuscript_predictions/figure3_manifest.csv \
  --recall-manifest analyses/data/manuscript_predictions/figure3_recall_gene_manifest.csv \
  --rmse-manifest analyses/data/manuscript_predictions/figure3_rmse_pathway_manifest.csv \
  --root-dir . --output-dir analyses/outputs/figure3_recomputed \
  --hash-inputs
```

The outputs preserve the distinct historical feature choices rather than treating PASTA as a single feature space. Figure 4G and Figure 5 commands are documented in [`../../README.md`](../../README.md). Figure 6's original assay and seven method-prediction H5ADs are indexed and checksummed in [`../figure6/inputs/figure6_input_manifest.csv`](../figure6/inputs/figure6_input_manifest.csv); the package-relative runner and its resource/validation boundary are documented in [`../figure6/README.md`](../figure6/README.md).

The frozen manuscript-era outputs are retained separately under `analyses/code/figure3/`, `analyses/code/figure4/`, and `analyses/code/figure6/`. Rebuilt outputs should be written under `analyses/outputs/` and compared to those frozen references; do not overwrite the references.
