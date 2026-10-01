#!/usr/bin/env python3
"""Prepare downloaded spatial/scRNA inputs for Tangram."""
from __future__ import annotations

import argparse
import gzip
import json
import lzma
import shutil
import tarfile
import zipfile
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
from scipy.io import mmread


def log(msg: str) -> None:
    print(msg, flush=True)


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def make_unique(values):
    seen = {}
    out = []
    for value in [str(v) for v in values]:
        if value not in seen:
            seen[value] = 0
            out.append(value)
        else:
            seen[value] += 1
            out.append(f"{value}-{seen[value]}")
    return out


def decompress_xz(src: Path, dst: Path) -> None:
    if dst.exists() and dst.stat().st_size > 0:
        log(f"exists: {dst}")
        return
    log(f"decompressing {src.name} -> {dst.name}")
    tmp = dst.with_suffix(dst.suffix + ".tmp")
    with lzma.open(src, "rb") as fin, open(tmp, "wb") as fout:
        shutil.copyfileobj(fin, fout, length=1024 * 1024 * 16)
    tmp.replace(dst)


def extract_tar_if_needed(tar_path: Path, dest: Path) -> None:
    marker = dest / "spatial"
    if marker.exists():
        log(f"exists: {marker}")
        return
    log(f"extracting {tar_path.name}")
    with tarfile.open(tar_path, "r:*") as tf:
        tf.extractall(dest)


def read_positions(spatial_dir: Path) -> pd.DataFrame:
    candidates = [spatial_dir / "tissue_positions.csv", spatial_dir / "tissue_positions_list.csv"]
    pos_path = next((p for p in candidates if p.exists()), None)
    if pos_path is None:
        raise FileNotFoundError(f"No tissue_positions*.csv in {spatial_dir}")
    first = pos_path.read_text(errors="ignore").splitlines()[0].lower()
    names = ["barcode", "in_tissue", "array_row", "array_col", "pxl_col_in_fullres", "pxl_row_in_fullres"]
    if "barcode" in first:
        pos = pd.read_csv(pos_path)
    else:
        pos = pd.read_csv(pos_path, header=None, names=names)
    pos["barcode"] = pos["barcode"].astype(str)
    return pos.set_index("barcode")


def prepare_visium(matrix_h5: Path, spatial_tar: Path, out_h5ad: Path, sample_name: str) -> dict:
    if out_h5ad.exists() and out_h5ad.stat().st_size > 0:
        log(f"exists: {out_h5ad}")
        return {"output": str(out_h5ad), "status": "exists"}
    extract_tar_if_needed(spatial_tar, matrix_h5.parent)
    log(f"reading Visium matrix {matrix_h5.name}")
    adata = sc.read_10x_h5(str(matrix_h5))
    adata.var_names_make_unique()
    pos = read_positions(matrix_h5.parent / "spatial")
    obs = adata.obs.join(pos, how="left")
    missing = int(obs["pxl_col_in_fullres"].isna().sum())
    if missing:
        log(f"warning: {missing} Visium barcodes missing spatial coordinates")
    adata.obs = obs
    adata.obsm["spatial"] = obs[["pxl_col_in_fullres", "pxl_row_in_fullres"]].to_numpy(dtype=float)
    adata.obs["sample"] = sample_name
    adata.write_h5ad(out_h5ad, compression="gzip")
    return {"output": str(out_h5ad), "spots": int(adata.n_obs), "genes": int(adata.n_vars), "missing_spatial": missing}


def extract_zip_member(zip_path: Path, member_name: str, dest: Path) -> Path | None:
    ensure_dir(dest)
    with zipfile.ZipFile(zip_path) as zf:
        names = set(zf.namelist())
        if member_name in names:
            member = member_name
        else:
            matches = sorted(
                [n for n in zf.namelist() if n.endswith(member_name)],
                key=lambda n: (n.count("/"), n),
            )
            if not matches:
                return None
            member = matches[0]
        info = zf.getinfo(member)
        out = dest / Path(member).name
        if out.exists() and out.stat().st_size == info.file_size:
            return out
        log(f"extracting {member}")
        with zf.open(member) as fin, open(out, "wb") as fout:
            shutil.copyfileobj(fin, fout, length=1024 * 1024 * 16)
        return out


def prepare_brain_xenium(zip_path: Path, out_h5ad: Path) -> dict:
    if out_h5ad.exists() and out_h5ad.stat().st_size > 0:
        log(f"exists: {out_h5ad}")
        return {"output": str(out_h5ad), "status": "exists"}
    extract_dir = ensure_dir(zip_path.parent / "extracted_for_tangram")
    h5 = extract_zip_member(zip_path, "XE1/filtered_cell_feature_matrix.h5", extract_dir)
    cells = extract_zip_member(zip_path, "XE1/cells.csv.gz", extract_dir)
    if h5 is None or cells is None:
        clustered = extract_zip_member(zip_path, "XE1_xeCell_clustered.h5ad", extract_dir)
        if clustered is None:
            raise FileNotFoundError("Could not find Xenium matrix/cells or clustered h5ad in XE1.zip")
        adata = ad.read_h5ad(clustered)
    else:
        log("reading brain Xenium matrix")
        try:
            adata = sc.read_10x_h5(str(h5))
        except ValueError:
            adata = ad.read_h5ad(h5)
        adata.var_names_make_unique()
        meta = pd.read_csv(cells, compression="gzip")
        id_col = next((c for c in ["cell_id", "cell", "barcode"] if c in meta.columns), meta.columns[0])
        x_col = next((c for c in ["x_centroid", "x_centroid_um", "x_location", "x"] if c in meta.columns), None)
        y_col = next((c for c in ["y_centroid", "y_centroid_um", "y_location", "y"] if c in meta.columns), None)
        if x_col is None or y_col is None:
            raise ValueError(f"No centroid columns found in {cells}: {list(meta.columns)}")
        meta[id_col] = meta[id_col].astype(str)
        meta = meta.set_index(id_col)
        obs = adata.obs.join(meta, how="left")
        adata.obs = obs
        adata.obsm["spatial"] = obs[[x_col, y_col]].to_numpy(dtype=float)
    adata.obs["sample"] = "brain_xenium"
    adata.write_h5ad(out_h5ad, compression="gzip")
    missing = int(np.isnan(adata.obsm["spatial"]).any(axis=1).sum()) if "spatial" in adata.obsm else adata.n_obs
    return {"output": str(out_h5ad), "cells": int(adata.n_obs), "genes": int(adata.n_vars), "missing_spatial": missing}


def read_tsv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, sep="\t", header=None, compression="infer")


def read_parquet_gzip(path: Path, columns=None) -> pd.DataFrame:
    import pyarrow as pa
    import pyarrow.parquet as pq
    with gzip.open(path, "rb") as fin:
        data = fin.read()
    table = pq.read_table(pa.BufferReader(data), columns=columns)
    return table.to_pandas()


def prepare_mtx_dataset(matrix: Path, features: Path, barcodes: Path, out_h5ad: Path, sample_name: str, coord_table: pd.DataFrame | None = None) -> dict:
    if out_h5ad.exists() and out_h5ad.stat().st_size > 0:
        log(f"exists: {out_h5ad}")
        return {"output": str(out_h5ad), "status": "exists"}
    log(f"reading matrix {matrix.name}")
    x = mmread(str(matrix)).tocsr().T
    feat = read_tsv(features)
    bc = read_tsv(barcodes)
    gene_names = feat.iloc[:, 1] if feat.shape[1] > 1 else feat.iloc[:, 0]
    adata = ad.AnnData(X=x)
    adata.obs_names = make_unique(bc.iloc[:, 0].astype(str).tolist())
    adata.var_names = make_unique(gene_names.astype(str).tolist())
    adata.var["gene_id"] = feat.iloc[:, 0].astype(str).values
    adata.obs["sample"] = sample_name
    missing = None
    if coord_table is not None:
        coord_table = coord_table.copy()
        coord_table.index = coord_table.index.astype(str)
        obs = adata.obs.join(coord_table, how="left")
        adata.obs = obs
        adata.obsm["spatial"] = obs[["x", "y"]].to_numpy(dtype=float)
        missing = int(obs[["x", "y"]].isna().any(axis=1).sum())
        log(f"matched spatial coordinates for {adata.n_obs - missing}/{adata.n_obs} cells")
    adata.write_h5ad(out_h5ad, compression="gzip")
    return {"output": str(out_h5ad), "cells": int(adata.n_obs), "genes": int(adata.n_vars), "missing_spatial": missing}


def xenium_coords_from_transcripts(path: Path) -> pd.DataFrame:
    log(f"reading transcript coordinates {path.name}")
    df = read_parquet_gzip(path)
    id_col = next((c for c in ["cell_id", "cell", "barcode"] if c in df.columns), None)
    x_col = next((c for c in ["x_location", "x", "global_x", "x_centroid"] if c in df.columns), None)
    y_col = next((c for c in ["y_location", "y", "global_y", "y_centroid"] if c in df.columns), None)
    if id_col is None or x_col is None or y_col is None:
        raise ValueError(f"Could not infer coordinate columns from {list(df.columns)}")
    df = df[df[id_col].notna() & (df[id_col].astype(str) != "")]
    coords = df.groupby(df[id_col].astype(str))[[x_col, y_col]].mean()
    coords.columns = ["x", "y"]
    return coords


def prepare_brain(root: Path, outdir: Path) -> dict:
    results = {}
    scrna_xz = root / "scRNA-seq" / "brain.h5ad.xz"
    if scrna_xz.exists():
        scrna_out = outdir / "brain_scrna.h5ad"
        decompress_xz(scrna_xz, scrna_out)
        results["brain_scrna"] = {"output": str(scrna_out), "source": str(scrna_xz)}
    results["brain_visium"] = prepare_visium(root / "Visium" / "V1_Human_Brain_Section_1_filtered_feature_bc_matrix.h5", root / "Visium" / "V1_Human_Brain_Section_1_spatial.tar.gz", outdir / "brain_visium.h5ad", "brain_visium")
    results["brain_xenium"] = prepare_brain_xenium(root / "Xenium" / "XE1.zip", outdir / "brain_xenium.h5ad")
    return results


def prepare_prostate(root: Path, outdir: Path) -> dict:
    results = {}
    results["prostate_visium"] = prepare_visium(root / "Visium" / "Visium_FFPE_Human_Normal_Prostate_filtered_feature_bc_matrix.h5", root / "Visium" / "Visium_FFPE_Human_Normal_Prostate_spatial.tar.gz", outdir / "prostate_visium.h5ad", "prostate_visium")
    xen = root / "Xenium"
    coords = xenium_coords_from_transcripts(xen / "GSM9075579_Stamp_X_17_C_transcripts.parquet.gz")
    results["prostate_xenium"] = prepare_mtx_dataset(xen / "GSM9075579_Stamp_X_17_C.mtx.gz", xen / "GSM9075579_Stamp_X_17_C_features.tsv.gz", xen / "GSM9075579_Stamp_X_17_C_barcodes.tsv.gz", outdir / "prostate_xenium.h5ad", "prostate_xenium", coords)
    cos = root / "CosMx"
    qs = cos / "GSM8814980_Stamp_C_15_M.qs.gz"
    results["prostate_cosmx"] = prepare_mtx_dataset(cos / "GSM8814980_Stamp_C_15_M_matrix.mtx.gz", cos / "GSM8814980_Stamp_C_15_M_features.tsv.gz", cos / "GSM8814980_Stamp_C_15_M_barcodes.tsv.gz", outdir / "prostate_cosmx_counts_only.h5ad", "prostate_cosmx", None)
    results["prostate_cosmx"]["note"] = f"Counts prepared without spatial coordinates; install R package qs/read {qs.name} to extract cell metadata."
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--dataset", choices=["brain", "prostate", "auto"], default="auto")
    parser.add_argument("--outdir", type=Path, default=None)
    args = parser.parse_args()
    root = args.root.resolve()
    outdir = ensure_dir((args.outdir or (root / "prepared_tangram")).resolve())
    dataset = args.dataset
    if dataset == "auto":
        lname = root.name.lower()
        dataset = "brain" if "brain" in lname else "prostate" if "prostate" in lname else "brain"
    results = prepare_brain(root, outdir) if dataset == "brain" else prepare_prostate(root, outdir)
    manifest = outdir / "tangram_inputs_manifest.json"
    manifest.write_text(json.dumps(results, indent=2), encoding="utf-8")
    log(f"wrote manifest {manifest}")


if __name__ == "__main__":
    main()
