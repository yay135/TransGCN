#!/usr/bin/env python3
"""Rebuild Figure 6 clustering, spatial segmentation, and composite panels.

The runner consumes the eight H5AD files listed in the package Figure 6 input
manifest, writes all results beneath a new output directory, and records its
inputs, parameters, software versions, and output inventory. The tissue-
segmentation and ARI stages cluster all cells; ``--plot-max-cells`` caps the
Leiden/UMAP input and the cells used for spatial rendering, matching the
historical analysis design.

Examples (from the package root; the launcher activates the pinned Figure 6 environment)::

    bash analyses/run_with_figure6_env.sh python analyses/code/figure6/run_figure6_end_to_end.py \\
      --output-dir outputs/figure6_rebuilt --dry-run
    bash analyses/run_with_figure6_env.sh python analyses/code/figure6/run_figure6_end_to_end.py \\
      --output-dir outputs/figure6_rebuilt --hash-inputs

The full run can require substantial CPU memory. It does not train TransGCN
or recreate the bundled predictions from absent model checkpoints.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import importlib.util
import json
import os
from datetime import datetime, timezone
from pathlib import Path
import platform
import subprocess
import sys
from typing import Any


ROOT = Path(__file__).resolve().parents[3]
REQUIRED_CONDA_ENV = "figure6_windows_stack_linux"
DEFAULT_MANIFEST = ROOT / "analyses" / "data" / "figure6" / "inputs" / "figure6_input_manifest.csv"
REQUIRED_TOOLS = {
    "GraphST", "PASTA", "Seurat", "SpaGE", "stPlus", "Tangram", "TransGCN", "Original Xenium"
}
METHOD_TOOLS = ("GraphST", "Seurat", "SpaGE", "stPlus", "Tangram", "TransGCN")
PANEL_TOOLS = ("SpaGE", "GraphST", "Tangram", "stPlus", "Seurat", "PASTA", "TransGCN", "Original Xenium")
FIGURE6_LABELS = {
    "pred_selected_genes_transgcn_extend_.._GSE205506_Xenium_V1_hColon_Cancer_Base_FFPE_outs.h5ad": "TransGCN",
    "pred_hvgs_graphst.csv.conformed": "GraphST",
    "pred_hvgs_seurat.csv.conformed": "Seurat",
    "pred_hvgs_mnn.csv.conformed": "SpaGE",
    "pred_hvgs_stplus.csv.conformed": "stPlus",
    "pred_hvgs_tangram.csv.conformed": "Tangram",
    "pred_hvgs_pasta.csv.conformed": "PASTA",
    "Xenium_V1_hColon_Cancer_Base_FFPE_outs": "Original Xenium",
    "graphst": "GraphST",
    "pasta": "PASTA",
    "seurat": "Seurat",
    "spage_mnn": "SpaGE",
    "stplus": "stPlus",
    "tangram": "Tangram",
    "transgcn": "TransGCN",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def load_input_manifest(manifest_path: Path, root: Path = ROOT) -> dict[str, Path]:
    """Read and validate the one-to-one Figure 6 tool/input catalogue."""
    manifest_path = manifest_path.resolve()
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Figure 6 input manifest not found: {manifest_path}")
    with manifest_path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"tool", "h5ad", "s1_row", "size_bytes", "sha256"}
        if not reader.fieldnames or not required.issubset(reader.fieldnames):
            raise ValueError(f"Figure 6 manifest must contain columns: {sorted(required)}")
        rows = list(reader)

    inputs: dict[str, Path] = {}
    root = root.resolve()
    for line_number, row in enumerate(rows, 2):
        tool = (row.get("tool") or "").strip()
        relative = (row.get("h5ad") or "").strip()
        try:
            s1_row = int(row.get("s1_row", ""))
        except (TypeError, ValueError) as error:
            raise ValueError(f"Invalid S1 row at {manifest_path.name}:{line_number}") from error
        if not tool or tool in inputs:
            raise ValueError(f"Blank or duplicate Figure 6 tool at {manifest_path.name}:{line_number}: {tool!r}")
        if not relative:
            raise ValueError(f"Blank H5AD path at {manifest_path.name}:{line_number}")
        if s1_row != 9:
            raise ValueError(f"Figure 6 {tool} must map to Supplementary Table 1 row 9, got {s1_row}")
        path = (root / relative).resolve()
        if not path.is_relative_to(root):
            raise ValueError(f"Unsafe Figure 6 input path outside package: {relative}")
        if not path.is_file():
            raise FileNotFoundError(f"Missing Figure 6 input for {tool}: {path}")
        try:
            expected_size = int(row.get("size_bytes", ""))
        except (TypeError, ValueError) as error:
            raise ValueError(f"Invalid Figure 6 input size at {manifest_path.name}:{line_number}") from error
        expected_hash = (row.get("sha256") or "").strip().casefold()
        if expected_size < 0 or path.stat().st_size != expected_size:
            raise ValueError(f"Figure 6 input size does not match the manifest: {relative}")
        if len(expected_hash) != 64 or any(character not in "0123456789abcdef" for character in expected_hash):
            raise ValueError(f"Invalid Figure 6 SHA-256 at {manifest_path.name}:{line_number}")
        inputs[tool] = path

    missing_tools = REQUIRED_TOOLS - inputs.keys()
    extra_tools = inputs.keys() - REQUIRED_TOOLS
    if missing_tools or extra_tools:
        raise ValueError(
            f"Figure 6 manifest tool set mismatch; missing={sorted(missing_tools)}, "
            f"unexpected={sorted(extra_tools)}"
        )
    return inputs


def _ensure_output_dir_is_fresh(output_dir: Path) -> None:
    if output_dir.exists() and (not output_dir.is_dir() or any(output_dir.iterdir())):
        raise FileExistsError(f"Output directory must be new or empty: {output_dir}")


def _module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load analysis module: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _common_genes(paths: list[Path], anndata) -> list[str]:
    common: set[str] | None = None
    for path in paths:
        view = anndata.read_h5ad(path, backed="r")
        names = set(map(str, view.var_names))
        common = names if common is None else common & names
        view.file.close()
    if not common:
        raise ValueError("Figure 6 benchmark inputs have no common genes")
    return sorted(common)


def _versions() -> dict[str, str | None]:
    packages = ("anndata", "scanpy", "numpy", "scipy", "scikit-learn", "matplotlib", "igraph", "leidenalg", "pynndescent", "pandas")
    versions: dict[str, str | None] = {}
    for package in packages:
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    return versions


def _relative_files(directory: Path, hash_outputs: bool = False) -> list[dict[str, Any]]:
    files = []
    for path in sorted(directory.rglob("*")):
        if not path.is_file() or ".numba_cache" in path.parts or path.name == "run_metadata.json":
            continue
        item: dict[str, Any] = {"path": path.relative_to(directory).as_posix(), "size_bytes": path.stat().st_size}
        if hash_outputs:
            item["sha256"] = sha256(path)
        files.append(item)
    return files


def _plot_and_assemble(output_dir: Path) -> None:
    import pandas as pd

    analysis_dir = Path(__file__).resolve().parent
    leiden_dir = output_dir / "leiden_benchmarks"
    tissue_dir = output_dir / "figs_tissue"
    plot_dir = output_dir / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)

    leiden_summary = leiden_dir / "silhouette_summary_with_pasta.csv"
    tissue_summary = tissue_dir / "tissue_segmentation_summary_with_ari_pasta.csv"
    if not leiden_summary.is_file() or not tissue_summary.is_file():
        raise FileNotFoundError("Figure 6 run summaries are missing; clustering and segmentation must finish first")

    leiden_plot = _module("figure6_leiden_plot", analysis_dir / "leiden_bench.py")
    leiden = pd.read_csv(leiden_summary)
    labels = [FIGURE6_LABELS.get(Path(str(name)).stem, str(name)) for name in leiden["file"]]
    leiden_plot.bar_plot(labels, leiden["n_clusters"].tolist(), plot_dir / "n_clusters_bar.png")

    ari_plot = _module("figure6_ari_plot", analysis_dir / "rerun_figure5_6.py")
    ari_plot.plot_figure6_ari(tissue_summary, plot_dir)

    stem_by_tool = {
        "GraphST": "graphst",
        "PASTA": "pasta",
        "Seurat": "seurat",
        "SpaGE": "spage_mnn",
        "stPlus": "stplus",
        "Tangram": "tangram",
        "TransGCN": "transgcn",
        "Original Xenium": "Xenium_V1_hColon_Cancer_Base_FFPE_outs",
    }
    leiden_panels = [f"{stem_by_tool[tool]}__tissue_leiden_umap.png" for tool in PANEL_TOOLS]
    spatial_panels = [f"{stem_by_tool[tool]}__tissue_leiden_spatial.png" for tool in PANEL_TOOLS]
    assemble = analysis_dir / "assemble_figure6.py"
    command = [
        sys.executable, str(assemble),
        "--leiden-dir", str(leiden_dir),
        "--spatial-dir", str(tissue_dir),
        "--cluster-count-plot", str(plot_dir / "n_clusters_bar.png"),
        "--ari-plot", str(plot_dir / "ari_vs_original_xenium.png"),
        "--output", str(plot_dir / "figure6_A_R_with_stats.png"),
        "--umap-panels", *leiden_panels,
        "--spatial-panels", *spatial_panels,
    ]
    subprocess.run(command, cwd=analysis_dir, check=True)


def run_analysis(
    inputs: dict[str, Path],
    output_dir: Path,
    plot_max_cells: int,
    hash_outputs: bool = False,
) -> None:
    """Execute the historical clustering/segmentation settings and plot output."""
    output_dir.mkdir(parents=True, exist_ok=True)
    os.environ["NUMBA_CACHE_DIR"] = str(output_dir / ".numba_cache")
    os.environ.setdefault("MPLBACKEND", "Agg")
    (output_dir / ".numba_cache").mkdir(parents=True, exist_ok=True)

    import anndata as ad
    import pandas as pd
    import scanpy as sc
    from sklearn.metrics import adjusted_rand_score

    analysis_dir = Path(__file__).resolve().parent
    leiden = _module("figure6_leiden", analysis_dir / "leiden_bench.py")
    tissue = _module("figure6_tissue", analysis_dir / "tissue_seg_bench.py")
    leiden.sc.settings.n_jobs = 1
    tissue.sc.settings.n_jobs = 1

    original = [inputs["Original Xenium"]]
    benchmark_methods = [inputs[tool] for tool in METHOD_TOOLS]
    pasta_h5ad = inputs["PASTA"]
    common_genes = _common_genes(benchmark_methods, ad)
    n_pcs = max(2, min(30, len(common_genes) - 1))
    labels = FIGURE6_LABELS
    leiden_dir = output_dir / "leiden_benchmarks"
    tissue_dir = output_dir / "figs_tissue"

    org_leiden, _ = leiden.leiden_plot_and_silhouette(
        original, out_dir=leiden_dir,
        summary_csv=str(leiden_dir / "silhouette_summary.csv"),
        use_rep="X_pca", n_pcs_if_needed=n_pcs, n_neighbors=30,
        resolution=1.0, seed=0, silhouette_max_cells=10_000,
        project_vars=None, tag="original_xe", max_cells=plot_max_cells, f_labs=labels,
    )
    method_leiden, _ = leiden.leiden_plot_and_silhouette(
        benchmark_methods, out_dir=leiden_dir,
        summary_csv=str(leiden_dir / "silhouette_summary.csv"),
        use_rep="X_pca", n_pcs_if_needed=n_pcs, n_neighbors=50,
        resolution=1.0, seed=0, silhouette_max_cells=10_000,
        project_vars=common_genes, tag="imputed_xe", max_cells=plot_max_cells, f_labs=labels,
    )
    pasta_leiden, _ = leiden.leiden_plot_and_silhouette(
        [pasta_h5ad], out_dir=leiden_dir,
        summary_csv=str(leiden_dir / "silhouette_summary.csv"),
        use_rep="X_pca", n_pcs_if_needed=15, n_neighbors=50,
        resolution=1.0, seed=0, silhouette_max_cells=10_000,
        project_vars=None, tag="imputed_xe", max_cells=plot_max_cells, f_labs=labels,
    )

    org_tissue, original_labels = tissue.tissue_segmentation_leiden_batch(
        original, out_dir=tissue_dir,
        summary_csv=str(tissue_dir / "tissue_segmentation_summary.csv"),
        n_neighbors=30, resolution=0.8, use_rep="X_pca", n_pcs_if_needed=n_pcs,
        seed=0, silhouette_max_cells=10_000, max_cells=plot_max_cells,
        project_vars=None, tag="original_xe", return_labels=True, f_labs=labels,
    )
    method_tissue, method_labels = tissue.tissue_segmentation_leiden_batch(
        benchmark_methods, out_dir=tissue_dir,
        summary_csv=str(tissue_dir / "tissue_segmentation_summary.csv"),
        n_neighbors=50, resolution=0.8, use_rep="X_pca", n_pcs_if_needed=n_pcs,
        seed=0, silhouette_max_cells=10_000, max_cells=plot_max_cells,
        project_vars=common_genes, tag="imputed_xe", return_labels=True, f_labs=labels,
    )
    pasta_tissue, pasta_labels = tissue.tissue_segmentation_leiden_batch(
        [pasta_h5ad], out_dir=tissue_dir,
        summary_csv=str(tissue_dir / "tissue_segmentation_summary.csv"),
        n_neighbors=50, resolution=0.8, use_rep="X_pca", n_pcs_if_needed=15,
        seed=0, silhouette_max_cells=10_000, max_cells=plot_max_cells,
        project_vars=None, tag="imputed_xe", return_labels=True, f_labs=labels,
    )

    reference_labels = original_labels[0]
    ari_values = []
    for current in [*method_labels, *pasta_labels]:
        cells = sorted(set(reference_labels) & set(current))
        if not cells:
            raise ValueError("No overlapping cell identifiers for Figure 6 ARI comparison")
        ari_values.append(adjusted_rand_score(
            [current[cell] for cell in cells], [reference_labels[cell] for cell in cells]
        ))

    all_leiden_methods = pd.concat([method_leiden, pasta_leiden], ignore_index=True)
    all_tissue_methods = pd.concat([method_tissue, pasta_tissue], ignore_index=True)
    all_tissue_methods = all_tissue_methods.copy()
    all_tissue_methods["ARI"] = ari_values
    all_leiden = pd.concat([org_leiden, all_leiden_methods], ignore_index=True)
    all_leiden.to_csv(leiden_dir / "silhouette_summary_with_pasta.csv", index=False)
    all_tissue_methods.to_csv(tissue_dir / "tissue_segmentation_summary_with_ari_pasta.csv", index=False)

    _plot_and_assemble(output_dir)
    metadata_path = output_dir / "run_metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata["status"] = "complete"
    metadata["finished_utc"] = utc_now()
    metadata["outputs"] = _relative_files(output_dir, hash_outputs=hash_outputs)
    write_json(metadata_path, metadata)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--output-dir", type=Path, required=True, help="New or empty run directory")
    parser.add_argument(
        "--plot-max-cells", type=int, default=10_000,
        help="Maximum cells in Leiden/UMAP analysis and spatial rendering; tissue clustering/ARI still use all cells",
    )
    parser.add_argument("--hash-inputs", action="store_true", help="SHA-256 all eight H5AD inputs")
    parser.add_argument("--hash-outputs", action="store_true", help="SHA-256 generated result files")
    parser.add_argument("--dry-run", action="store_true", help="Validate and print the run plan without clustering")
    return parser.parse_args(argv)


def require_figure6_environment() -> None:
    """Prevent accidental Figure 6 runs under the general analysis environment."""
    prefix = os.environ.get("CONDA_PREFIX", "")
    if Path(prefix).name != REQUIRED_CONDA_ENV:
        detected = prefix or "no active Conda environment"
        raise SystemExit(
            f"Figure 6 requires the dedicated Conda environment '{REQUIRED_CONDA_ENV}'; "
            f"detected: {detected}. Launch via "
            "'bash analyses/run_with_figure6_env.sh python "
            "analyses/code/figure6/run_figure6_end_to_end.py ...'."
        )


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    require_figure6_environment()
    if args.plot_max_cells < 1:
        raise ValueError("--plot-max-cells must be positive")
    manifest = args.input_manifest.expanduser().resolve()
    if not manifest.is_relative_to(ROOT):
        raise ValueError(f"Input manifest must be within the package so its provenance is portable: {manifest}")
    output_dir = args.output_dir.expanduser()
    output_dir = output_dir.resolve() if output_dir.is_absolute() else (ROOT / output_dir).resolve()
    if not output_dir.is_relative_to(ROOT):
        raise ValueError(f"Output directory must be within the package: {output_dir}")
    _ensure_output_dir_is_fresh(output_dir)
    inputs = load_input_manifest(manifest)
    with manifest.open(encoding="utf-8-sig", newline="") as handle:
        input_hashes = {
            row["tool"].strip(): row["sha256"].strip().casefold()
            for row in csv.DictReader(handle)
        }
    input_records = []
    for tool, path in inputs.items():
        item: dict[str, Any] = {
            "tool": tool,
            "path": path.relative_to(ROOT).as_posix(),
            "size_bytes": path.stat().st_size,
            "s1_row": 9,
        }
        if args.hash_inputs:
            actual_hash = sha256(path)
            if actual_hash != input_hashes[tool]:
                raise ValueError(f"Figure 6 input SHA-256 does not match the manifest: {item['path']}")
            item["sha256"] = actual_hash
        input_records.append(item)
    plan = {
        "analysis": "Figure 6 colon Xenium clustering and spatial segmentation",
        "manifest": manifest.relative_to(ROOT).as_posix(),
        "output_dir": str(output_dir),
        "inputs": input_records,
        "parameters": {
            "seed": 0,
            "leiden_resolution": 1.0,
            "spatial_resolution": 0.8,
            "leiden_neighbors_original": 30,
            "leiden_neighbors_imputed": 50,
            "spatial_neighbors_original": 30,
            "spatial_neighbors_imputed": 50,
            "plot_max_cells": args.plot_max_cells,
            "leiden_umap_max_cells": args.plot_max_cells,
            "spatial_clustering_uses_all_cells": True,
        },
    }
    if args.dry_run:
        print(json.dumps(plan, indent=2))
        return 0

    output_dir.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(ROOT))
    try:
        from reproducibility.source_manifest import build_source_manifest

        source_fingerprint = build_source_manifest(ROOT)
    except Exception:
        source_fingerprint = None
    metadata: dict[str, Any] = {
        **plan,
        "status": "running",
        "started_utc": utc_now(),
        "finished_utc": None,
        "python": sys.version,
        "platform": platform.platform(),
        "software_versions": _versions(),
        "source_tree_sha256": source_fingerprint.get("tree_sha256") if source_fingerprint else None,
        "command": [sys.executable, str(Path(__file__).resolve()), *(argv if argv is not None else sys.argv[1:])],
        "outputs": [],
    }
    metadata_path = output_dir / "run_metadata.json"
    write_json(metadata_path, metadata)
    try:
        run_analysis(inputs, output_dir, args.plot_max_cells, args.hash_outputs)
    except Exception as error:
        metadata["status"] = "failed"
        metadata["finished_utc"] = utc_now()
        metadata["error"] = f"{type(error).__name__}: {error}"
        write_json(metadata_path, metadata)
        raise
    print(f"Figure 6 panels, tables, and run record saved under {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
