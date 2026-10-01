# Reference manuscript artifacts

These files identify the exact manuscript version this repository is organized to reproduce:

- [`Transgcn - untracked.pdf`](Transgcn%20-%20untracked.pdf) is the manuscript reference.
- [`supplementary_table1.xlsx`](supplementary_table1.xlsx) is the source dataset catalogue used for the package crosswalk.
- [`transgcn_311_environment.yml`](transgcn_311_environment.yml) is the original Linux cloud environment export supplied for the training/test environment.
- [`SHA256SUMS.txt`](SHA256SUMS.txt) records file-integrity hashes.

The runnable package environment is [`../environment.yml`](../environment.yml). It retains the cloud export's Linux package builds and pinned Python/CUDA packages, removes the source machine's absolute Conda prefix, changes the environment name, and adds pinned `igraph`, `leidenalg`, `pyarrow`, `scikit-misc`, and `tangram-sc` dependencies used by the analysis/runtime scripts.

The repository's expanded dataset-to-file mapping is [`../data/S1_CROSSWALK.tsv`](../data/S1_CROSSWALK.tsv). It retains the manuscript catalogue labels and adds package-relative paths, availability, and workflow use.
