# Bundled input data

`original/` contains the assay source files that were available in the manuscript source workspace. Tissue names use portable underscore slugs. `prepared_tangram/` contains the h5ad files passed to the included tissue workflows, plus source manifests where available.

The complete mapping to manuscript Supplementary Table S1 is [`S1_CROSSWALK.tsv`](S1_CROSSWALK.tsv). Its paths are relative to the package root, one directory above this file. The accession/source URL columns preserve the catalogue references. If a raw source accession was not available locally, the crosswalk says so explicitly; a listed prepared input is not evidence that the full raw accession is bundled.

The original compressed brain scRNA-seq source and its trimmed workflow h5ad are included. The separate 47 GiB untrimmed h5ad intermediate was omitted because none of the packaged workflows consumes it. Marker-reference rows include their locally available original count/annotation files; they are reference inputs, not TransGCN training or test inputs.
