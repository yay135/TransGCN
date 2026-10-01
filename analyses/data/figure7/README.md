# Figure 7A-B frozen model intermediates

These six H5AD files are the exact observed Xenium inputs and TransGCN
prediction matrices used by the manuscript-era Figure 7A-B marker analyses.
The original source copies were in `plot/data_for_confidence_per_gene_xe/` and
are retained here as immutable downstream-analysis inputs:

| Tissue | Observed cells × genes | Predicted cells × genes | Supplementary Table 1 rows |
| --- | ---: | ---: | --- |
| Skin melanoma | 9,422 × 224 | 9,422 × 680 | 13 (GSE72056 reference), 14 (Xenium) |
| Ovarian cancer | 9,541 × 193 | 9,541 × 272 | 17 (Xenium), 25 (GSE165897 reference) |
| Colorectal cancer | 9,258 × 256 | 9,258 × 691 | 9 (Xenium), 26 (GSE132465 reference) |

For every tissue, the observed and predicted files have the same cell IDs and
row order. SHA-256 hashes are in [`SHA256SUMS.txt`](SHA256SUMS.txt); the
repository audit verifies these on each standard audit run.

These are post-inference intermediates, **not raw assay files or model
checkpoints**. They allow the Figure 7A/B label-transfer, marker, overlap,
enrichment, and plotting stages to be rerun without rerunning inference. The
exact original weights and full model training/inference provenance were not
available in the source workspace; consequently, this package cannot claim to
recreate these prediction values from scratch. For the surrounding raw data
catalogue mapping, see [`../../../data/S1_CROSSWALK.tsv`](../../../data/S1_CROSSWALK.tsv)
and Supplementary Table 1 rows 9, 13, 14, 17, 25, and 26.
