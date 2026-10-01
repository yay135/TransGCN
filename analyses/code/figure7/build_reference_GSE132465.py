#!/usr/bin/env python
"""
Build an h5ad file from a dense counts TSV and cell metadata TSV.

Expected input layout for GSE165897:
- counts TSV: first column contains gene names, first row contains cell IDs
- metadata TSV: contains a cell ID column and a cell_subtype column

Example:
    python build_h5ad_from_tsv.py \
        --counts GSE165897_UMIcounts_HGSOC.tsv \
        --metadata GSE165897_cellInfo_HGSOC.tsv \
        --output GSE165897_HGSOC_with_cell_subtype.h5ad
"""

from __future__ import annotations

import argparse
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create an h5ad file from counts and metadata TSV files."
    )
    parser.add_argument(
        "--counts",
        required=True,
        help="Path to the counts TSV. First column must contain gene names.",
    )
    parser.add_argument(
        "--metadata",
        required=True,
        help="Path to the metadata TSV. Must contain the cell column and cell_subtype column.",
    )
    parser.add_argument(
        "--output",
        required=True,
        help="Path to the output h5ad file.",
    )
    parser.add_argument(
        "--cell-column",
        default="Index",
        help="Metadata column containing cell IDs. Default: cell",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=200,
        help="Number of genes to read per chunk from the counts TSV. Default: 200",
    )
    parser.add_argument(
        "--dtype",
        default="int32",
        choices=("int32", "float32"),
        help="Matrix dtype used while loading counts. Default: int32",
    )
    parser.add_argument(
        "--compression",
        default="gzip",
        choices=("gzip", "lzf", "none"),
        help="Compression mode for h5ad output. Default: gzip",
    )
    return parser.parse_args()


def make_unique(values: list[str]) -> list[str]:
    seen: dict[str, int] = {}
    out: list[str] = []
    for value in values:
        count = seen.get(value, 0)
        if count == 0:
            out.append(value)
        else:
            out.append(f"{value}-{count}")
        seen[value] = count + 1
    return out


def read_metadata(metadata_path: Path, cell_column: str) -> pd.DataFrame:
    obs = pd.read_csv(metadata_path, sep="\t")
    if cell_column not in obs.columns:
        raise ValueError(f"Metadata file is missing the '{cell_column}' column.")
    if "Cell_subtype" not in obs.columns:
        raise ValueError("Metadata file is missing the 'Cell_subtype' column.")

    obs = obs.drop_duplicates(subset=cell_column, keep="first").set_index(cell_column)
    obs.index = obs.index.astype(str)
    obs.index.name = None
    return obs


def load_shared_cells(counts_path: Path, obs_index: pd.Index) -> tuple[list[str], list[int]]:
    header = pd.read_csv(counts_path, sep="\t", nrows=0)
    all_columns = header.columns.tolist()
    if not all_columns:
        raise ValueError("Counts file header is empty.")

    count_cells = [str(x) for x in all_columns[1:]]
    shared_cells = [cell for cell in count_cells if cell in obs_index]
    if not shared_cells:
        raise ValueError("No overlapping cell IDs between counts and metadata.")

    col_positions = {cell: idx + 1 for idx, cell in enumerate(count_cells)}
    usecols = [0] + [col_positions[cell] for cell in shared_cells]
    return shared_cells, usecols


def build_sparse_matrix(
    counts_path: Path,
    shared_cells: list[str],
    usecols: list[int],
    chunk_size: int,
    dtype: str,
) -> tuple[sparse.csr_matrix, list[str]]:
    chunk_mats: list[sparse.csr_matrix] = []
    var_names: list[str] = []

    reader = pd.read_csv(
        counts_path,
        sep="\t",
        index_col=0,
        usecols=usecols,
        chunksize=chunk_size,
    )

    for i, chunk in enumerate(reader, start=1):
        if list(chunk.columns) != shared_cells:
            chunk = chunk.loc[:, shared_cells]

        chunk_genes = chunk.index.astype(str).tolist()
        var_names.extend(chunk_genes)
        values = chunk.to_numpy(dtype=np.dtype(dtype), copy=False).T
        chunk_mats.append(sparse.csr_matrix(values))

        if i % 10 == 0:
            print(f"Processed chunk {i}; genes loaded so far: {len(var_names)}")

    if not chunk_mats:
        raise ValueError("No count data were loaded from the counts TSV.")

    matrix = sparse.hstack(chunk_mats, format="csr")
    return matrix, make_unique(var_names)


def main() -> None:
    args = parse_args()

    counts_path = Path(args.counts)
    metadata_path = Path(args.metadata)
    output_path = Path(args.output)

    print(f"Reading metadata from: {metadata_path}")
    obs = read_metadata(metadata_path, args.cell_column)
    print(f"Metadata shape: {obs.shape}")

    print(f"Inspecting counts header from: {counts_path}")
    shared_cells, usecols = load_shared_cells(counts_path, obs.index)
    print(f"Matched {len(shared_cells)} cells between counts and metadata")

    obs = obs.loc[shared_cells].copy()
    obs["Cell_subtype"] = obs["Cell_subtype"].astype(str)

    print("Loading count matrix in chunks...")
    X, var_names = build_sparse_matrix(
        counts_path=counts_path,
        shared_cells=shared_cells,
        usecols=usecols,
        chunk_size=args.chunk_size,
        dtype=args.dtype,
    )

    var = pd.DataFrame(index=pd.Index(var_names, name=None))
    adata = ad.AnnData(X=X, obs=obs, var=var)
    adata.layers["counts"] = adata.X.copy()
    adata.uns["source_dataset"] = counts_path.stem
    adata.uns["counts_file"] = counts_path.name
    adata.uns["metadata_file"] = metadata_path.name

    compression = None if args.compression == "none" else args.compression
    print(f"Writing h5ad to: {output_path}")
    adata.write_h5ad(output_path, compression=compression)

    print(f"Done. AnnData shape: {adata.shape}")
    print(f"Output written to: {output_path}")


if __name__ == "__main__":
    main()
