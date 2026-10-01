# Workflow metadata

Each JSON file maps a manuscript tissue workflow to its package-local prepared
h5ad inputs and the corresponding Supplementary Table 1 entries. Paths are
relative to this directory. Original assay files, when present locally, are
under `../data/original/`; exact dataset-level source paths and missing-download
notes are in `../data/S1_CROSSWALK.tsv`.

The reusable implementation is in `../core/`. These JSON files are provenance
and path metadata; they do not launch runs or download missing accessions.
