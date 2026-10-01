#!/usr/bin/env python3
"""Convert GSE72056 revised text matrix to an h5ad file.

The input file is organized with cells in columns. The first three data rows
after the header contain metadata:
  - tumor
  - malignant(1=no,2=yes,0=unresolved)
  - non-malignant cell type (1=T,2=B,3=Macro.4=Endo.,5=CAF;6=NK)

All subsequent rows are treated as genes. The script writes an AnnData object
with:
  - X: gene expression matrix (cells x genes)
  - obs: per-cell metadata including a derived `cell_type` column
  - var: gene names
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse


MALIGNANT_ROW = "malignant(1=no,2=yes,0=unresolved)"
NON_MALIGNANT_ROW = "non-malignant cell type (1=T,2=B,3=Macro.4=Endo.,5=CAF;6=NK)"
TUMOR_ROW = "tumor"

MALIGNANT_CODE_MAP = {
    "0": "Unresolved",
    "1": "Non-malignant",
    "2": "Malignant",
}

NON_MALIGNANT_CODE_MAP = {
    "0": pd.NA,
    "1": "T cell",
    "2": "B cell",
    "3": "Macrophage",
    "4": "Endothelial",
    "5": "CAF",
    "6": "NK cell",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert the GSE72056 revised text matrix into an h5ad file."
    )
    parser.add_argument(
        "--input",
        default="GSE72056_melanoma_single_cell_revised_v2.txt",
        help="Path to the revised GSE72056 text matrix.",
    )
    parser.add_argument(
        "--output",
        default="GSE72056_melanoma_single_cell_revised_v2.h5ad",
        help="Output h5ad path.",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=512,
        help="Number of gene rows to buffer before converting to sparse format.",
    )
    parser.add_argument(
        "--dtype",
        default="float32",
        choices=("float32", "float64"),
        help="Numeric dtype used for the expression matrix.",
    )
    parser.add_argument(
        "--compression",
        default="gzip",
        choices=("gzip", "lzf", "none"),
        help="Compression codec for the output h5ad.",
    )
    return parser.parse_args()


def normalize_code(values: list[str]) -> pd.Series:
    return [value.strip().strip('"') for value in values]


def to_object_string_values(values: list[str | None]) -> list[str | None]:
    series = pd.Series(values, dtype="object")
    series = series.where(pd.notna(series), None)
    return series.tolist()


def build_obs(cell_ids: list[str], tumor_values: list[str], malignant_values: list[str], non_malignant_values: list[str]) -> pd.DataFrame:
    obs = pd.DataFrame(index=pd.Index(cell_ids, name="cell_id"))

    obs["tumor"] = to_object_string_values(normalize_code(tumor_values))
    obs["malignant_code"] = normalize_code(malignant_values)
    obs["malignant_status"] = to_object_string_values(
        obs["malignant_code"].map(MALIGNANT_CODE_MAP).tolist()
    )
    obs["non_malignant_cell_type_code"] = normalize_code(non_malignant_values)
    obs["non_malignant_cell_type"] = to_object_string_values(
        obs["non_malignant_cell_type_code"].map(NON_MALIGNANT_CODE_MAP).tolist()
    )

    obs["cell_type"] = obs["non_malignant_cell_type"].copy()
    malignant_mask = obs["malignant_code"] == "2"
    unresolved_mask = obs["malignant_code"] == "0"
    non_malignant_mask = obs["malignant_code"] == "1"

    obs.loc[malignant_mask, "cell_type"] = "Malignant"
    obs.loc[unresolved_mask, "cell_type"] = "Unresolved"
    obs.loc[non_malignant_mask & obs["cell_type"].isna(), "cell_type"] = "Non-malignant"

    for column in [
        "tumor",
        "malignant_code",
        "malignant_status",
        "non_malignant_cell_type_code",
        "non_malignant_cell_type",
        "cell_type",
    ]:
        obs[column] = to_object_string_values(obs[column].tolist())

    return obs


def append_chunk(chunk_rows: list[list[float]], matrices: list[sparse.csr_matrix], dtype: np.dtype) -> None:
    if not chunk_rows:
        return
    dense_chunk = np.asarray(chunk_rows, dtype=dtype)
    matrices.append(sparse.csr_matrix(dense_chunk))
    chunk_rows.clear()


def read_matrix(input_path: Path, chunk_size: int, dtype_name: str) -> tuple[pd.DataFrame, sparse.csr_matrix, pd.DataFrame]:
    dtype = np.dtype(dtype_name)
    gene_names: list[str] = []
    chunk_rows: list[list[float]] = []
    matrices: list[sparse.csr_matrix] = []

    with input_path.open("r", newline="", encoding="utf-8-sig") as handle:
        reader = csv.reader(handle, delimiter="\t")

        header = next(reader)
        if not header or header[0] != "Cell":
            raise ValueError("Expected first header field to be 'Cell'.")
        cell_ids = header[1:]

        metadata_rows = {}
        for _ in range(3):
            row = next(reader)
            metadata_rows[row[0].strip().strip('"')] = row[1:]

        missing = [name for name in (TUMOR_ROW, MALIGNANT_ROW, NON_MALIGNANT_ROW) if name not in metadata_rows]
        if missing:
            raise ValueError(f"Missing expected metadata rows: {', '.join(missing)}")

        obs = build_obs(
            cell_ids=cell_ids,
            tumor_values=metadata_rows[TUMOR_ROW],
            malignant_values=metadata_rows[MALIGNANT_ROW],
            non_malignant_values=metadata_rows[NON_MALIGNANT_ROW],
        )

        for row in reader:
            if not row:
                continue
            gene_name = row[0].strip()
            if not gene_name:
                continue
            values = row[1:]
            if len(values) != len(cell_ids):
                raise ValueError(
                    f"Row '{gene_name}' has {len(values)} values, expected {len(cell_ids)}."
                )
            gene_names.append(gene_name)
            chunk_rows.append([float(value) for value in values])
            if len(chunk_rows) >= chunk_size:
                append_chunk(chunk_rows, matrices, dtype)

    append_chunk(chunk_rows, matrices, dtype)

    if not matrices:
        raise ValueError("No gene-expression rows were found in the input file.")

    genes_by_cells = sparse.vstack(matrices, format="csr")
    cells_by_genes = genes_by_cells.transpose().tocsr()
    var = pd.DataFrame(index=pd.Index(gene_names, name="gene"))

    return obs, cells_by_genes, var


def main() -> None:
    args = parse_args()
    input_path = Path(args.input).expanduser().resolve()
    output_path = Path(args.output).expanduser().resolve()

    obs, matrix, var = read_matrix(
        input_path=input_path,
        chunk_size=args.chunk_size,
        dtype_name=args.dtype,
    )

    adata = ad.AnnData(X=matrix, obs=obs, var=var)
    adata.var_names_make_unique()
    adata.uns["source_file"] = input_path.name
    adata.uns["cell_type_notes"] = (
        "Derived from malignant and non-malignant metadata rows in "
        "GSE72056_melanoma_single_cell_revised_v2.txt."
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    compression = None if args.compression == "none" else args.compression
    adata.write_h5ad(output_path, compression=compression)

    print(f"Wrote {output_path}")
    print(f"Cells: {adata.n_obs}")
    print(f"Genes: {adata.n_vars}")
    print("obs columns: " + ", ".join(adata.obs.columns))


if __name__ == "__main__":
    main()
