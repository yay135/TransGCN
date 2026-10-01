#!/usr/bin/env python3
"""Rebuild manuscript Figure 2D-G from the included prepared h5ad assays.

The manuscript-era source clustered one prepared assay for each panel using
Seurat-v3 HVGs, scaling, PCA, a 1,000-cell sample, a kNN graph, Leiden, and UMAP.
This portable version makes all random states explicit and writes the sampled
cell labels/coordinates plus a JSON run record. It uses the package's prepared
inputs because some original GEO/author-supplied inputs are not bundled.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
from importlib import metadata

os.environ.setdefault("MPLBACKEND", "Agg")

import anndata as ad
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc


PACKAGE_ROOT = Path(__file__).resolve().parents[3]
INPUT_ROOT = PACKAGE_ROOT / "data" / "prepared_tangram"
OUTPUT_ROOT = PACKAGE_ROOT / "analyses" / "outputs" / "figure2dg"


PANELS = {
    "D": {
        "name": "Ovarian cancer CosMx",
        "path": "ovarian_cancer/ovarian_scrna_tangram_coords.trim_50000_2000.h5ad",
    },
    "E": {
        "name": "Lung Xenium",
        "path": "lung_normal/lung_xenium.h5ad",
    },
    "F": {
        "name": "Ovarian cancer Visium",
        "path": "ovarian_cancer/ovarian_visium.h5ad",
    },
    "G": {
        "name": "Breast cancer scRNA-seq",
        "path": "breast_cancer/breast_scrna_tangram_coords.trim_50000_2000.h5ad",
    },
}


def sha256(path: Path, block_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(block_size), b""):
            digest.update(block)
    return digest.hexdigest()


def cluster_assay(
    path: Path,
    *,
    seed: int,
    n_hvg: int,
    n_pcs: int,
    n_cluster_cells: int,
    max_input_cells: int | None,
    resolution: float,
) -> tuple[ad.AnnData, dict[str, object]]:
    backed = ad.read_h5ad(path, backed="r")
    original_shape = [int(backed.n_obs), int(backed.n_vars)]
    try:
        if max_input_cells is not None and backed.n_obs > max_input_cells:
            # HDF5 fancy indexing requires monotonic positions; sorting this
            # smoke-only subset has no effect on the subsequent seeded sample.
            selected = np.sort(
                np.random.RandomState(seed).choice(backed.n_obs, max_input_cells, replace=False)
            )
            adata = backed[selected].to_memory()
        else:
            adata = backed.to_memory()
    finally:
        backed.file.close()

    effective_hvg = min(n_hvg, int(adata.n_vars))
    print(f"  Selecting {effective_hvg} Seurat-v3 variable genes", flush=True)
    sc.pp.highly_variable_genes(
        adata,
        flavor="seurat_v3",
        n_top_genes=effective_hvg,
        subset=True,
        check_values=True,
    )
    print("  Scaling and computing PCA", flush=True)
    sc.pp.scale(adata, max_value=10)
    sc.tl.pca(adata, n_comps=n_pcs, svd_solver="arpack", random_state=seed)

    n_take = min(n_cluster_cells, int(adata.n_obs))
    selected = np.random.RandomState(seed).choice(adata.n_obs, n_take, replace=False)
    adata = adata[selected].copy()
    print(f"  Building neighbors/Leiden/UMAP on {n_take} seeded cells", flush=True)
    sc.pp.neighbors(adata, n_pcs=n_pcs, random_state=seed)
    sc.tl.leiden(
        adata,
        resolution=resolution,
        key_added="leiden",
        random_state=seed,
        flavor="leidenalg",
    )
    sc.tl.umap(adata, random_state=seed)
    record: dict[str, object] = {
        "original_shape_cells_genes": original_shape,
        "processed_shape_cells_genes": [int(adata.n_obs), int(adata.n_vars)],
        "selected_hvg_count": int(adata.n_vars),
        "n_cluster_cells": int(adata.n_obs),
        "n_leiden_clusters": int(adata.obs["leiden"].nunique()),
        "hvg_flavor": "seurat_v3",
        "scale_max_value": 10,
        "pca_components": n_pcs,
        "neighbors_n_pcs": n_pcs,
        "leiden_resolution": resolution,
        "random_seed": seed,
    }
    return adata, record


def export_panel(adata: ad.AnnData, panel: str, title: str, output_dir: Path) -> list[str]:
    prefix = f"figure2{panel}"
    csv_name = f"{prefix}_umap_leiden_cells.csv"
    coordinates = np.asarray(adata.obsm["X_umap"])
    table = pd.DataFrame(
        {
            "cell_id": adata.obs_names.astype(str),
            "leiden": adata.obs["leiden"].astype(str).to_numpy(),
            "UMAP1": coordinates[:, 0],
            "UMAP2": coordinates[:, 1],
        }
    )
    table.to_csv(output_dir / csv_name, index=False)

    sc.settings.set_figure_params(figsize=(4, 4), dpi=300, frameon=False)
    sc.pl.umap(adata, color="leiden", legend_loc=None, title=title, show=False)
    figure = plt.gcf()
    png_name = f"{prefix}_umap_leiden.png"
    pdf_name = f"{prefix}_umap_leiden.pdf"
    figure.savefig(output_dir / png_name, dpi=300, bbox_inches="tight")
    figure.savefig(output_dir / pdf_name, bbox_inches="tight")
    plt.close(figure)
    return [csv_name, png_name, pdf_name]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", type=Path, default=INPUT_ROOT)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_ROOT)
    parser.add_argument("--panels", nargs="+", choices=tuple(PANELS), default=list(PANELS))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--n-hvg", type=int, default=2000)
    parser.add_argument("--n-pcs", type=int, default=30)
    parser.add_argument("--n-cluster-cells", type=int, default=1000)
    parser.add_argument("--resolution", type=float, default=0.5)
    parser.add_argument(
        "--max-input-cells",
        type=int,
        default=None,
        help="Optional pre-analysis cell cap for a smoke run; omit for the full prepared assay.",
    )
    parser.add_argument("--hash-inputs", action="store_true", help="SHA-256 hash each h5ad (can take time).")
    args = parser.parse_args()
    if args.n_hvg < 1 or args.n_pcs < 2 or args.n_cluster_cells < 2:
        parser.error("--n-hvg and --n-cluster-cells must be >=1 and --n-pcs must be >=2")
    if args.max_input_cells is not None and args.max_input_cells < 2:
        parser.error("--max-input-cells must be >=2")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    input_records = []
    output_names = []
    for panel in args.panels:
        spec = PANELS[panel]
        path = args.input_root / str(spec["path"])
        if not path.is_file():
            raise FileNotFoundError(f"Missing prepared input for Figure 2{panel}: {path}")
        print(f"Processing Figure 2{panel}: {spec['name']} ({path})", flush=True)
        adata, record = cluster_assay(
            path,
            seed=args.seed,
            n_hvg=args.n_hvg,
            n_pcs=args.n_pcs,
            n_cluster_cells=args.n_cluster_cells,
            max_input_cells=args.max_input_cells,
            resolution=args.resolution,
        )
        panel_outputs = export_panel(adata, panel, str(spec["name"]), args.output_dir)
        output_names.extend(panel_outputs)
        input_record = {
            "panel": f"Figure 2{panel}",
            "dataset": spec["name"],
            "package_relative_path": Path("data/prepared_tangram") / str(spec["path"]),
            "size_bytes": path.stat().st_size,
            **record,
        }
        if args.hash_inputs:
            input_record["sha256"] = sha256(path)
        input_records.append(input_record)
        print(
            f"  cells={record['n_cluster_cells']}; genes={record['selected_hvg_count']}; "
            f"clusters={record['n_leiden_clusters']}",
            flush=True,
        )

    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "command": sys.argv,
        "python": sys.version,
        "platform": platform.platform(),
        "package_versions": {
            package: metadata.version(package)
            for package in ("anndata", "scanpy", "scikit-misc", "numpy", "pandas", "igraph", "leidenalg")
        },
        "seed": args.seed,
        "workflow": "seurat_v3 HVG -> scale(max_value=10) -> PCA -> seeded cell sample -> kNN -> Leiden -> UMAP",
        "input_cap": args.max_input_cells,
        "scope": "prepared-assay-full" if args.max_input_cells is None else "smoke-subset",
        "input_provenance_note": "Uses included prepared Tangram-coordinate h5ads. These replace unavailable original Figure 2 GSE/author-prepared inputs, so this is a reproducible prepared-input rerun, not a claim of bitwise manuscript recreation.",
        "inputs": input_records,
        "outputs": output_names + ["figure2dg_run_manifest.json"],
    }
    manifest_path = args.output_dir / "figure2dg_run_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, default=str) + "\n", encoding="utf-8")
    print(f"Saved Figure 2D-G outputs under {args.output_dir.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
