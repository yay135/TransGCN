#!/usr/bin/env python3
"""Call matched Xenium/scRNA-seq markers and run GO enrichment for Figure 7B.

Marker calling, cell-label transfer, and thresholds are reused from
compare_scrna_marker_overlap.py (the Figure 7A validation workflow). This
driver writes source-specific marker lists/backgrounds, then calls the paired
clusterProfiler R script to perform GO over-representation analysis.
"""

from __future__ import annotations

import importlib.util
import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd

try:
    from .figure7_inputs import (
        DEFAULT_REFERENCE_ROOT,
        INTERMEDIATE_ROOT,
        PACKAGE_ROOT,
        analyses_r_environment,
        resolve_datasets,
    )
except ImportError:  # direct execution from the package script directory
    from figure7_inputs import (
        DEFAULT_REFERENCE_ROOT,
        INTERMEDIATE_ROOT,
        PACKAGE_ROOT,
        analyses_r_environment,
        resolve_datasets,
    )


HERE = Path(__file__).resolve().parent
DEFAULT_OUTPUT_DIR = PACKAGE_ROOT / "analyses" / "outputs" / "figure7" / "figure7b"
R_SCRIPT = HERE / "go_enrichment_7b.R"


def load_figure7a_helpers():
    """Import the existing Figure 7A implementation without changing it."""
    source = HERE / "compare_scrna_marker_overlap.py"
    spec = importlib.util.spec_from_file_location("figure7a_marker_helpers", source)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load reusable Figure 7A code: {source}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def find_rscript(explicit_path: str | None) -> str:
    """Find Rscript even when Windows exposes it only as a PowerShell alias."""
    if explicit_path:
        candidate = Path(explicit_path).expanduser()
        if candidate.is_file():
            return str(candidate.resolve())
        resolved = shutil.which(explicit_path)
        if resolved:
            return resolved
        raise FileNotFoundError(f"The supplied Rscript path was not found: {explicit_path}")

    for name in ("Rscript", "Rscript.exe"):
        resolved = shutil.which(name)
        if resolved:
            return resolved

    candidates: list[Path] = []
    r_home = os.environ.get("R_HOME")
    if r_home:
        candidates.extend([Path(r_home) / "bin" / "Rscript", Path(r_home) / "bin" / "Rscript.exe"])

    if os.name == "nt":
        roots = []
        local_app_data = os.environ.get("LOCALAPPDATA")
        program_files = os.environ.get("ProgramFiles")
        if local_app_data:
            roots.append(Path(local_app_data) / "Programs" / "R")
        if program_files:
            roots.append(Path(program_files) / "R")
        for root in roots:
            if root.is_dir():
                for version_dir in sorted(root.glob("R-*"), reverse=True):
                    candidates.extend(
                        [
                            version_dir / "bin" / "Rscript.exe",
                            version_dir / "bin" / "x64" / "Rscript.exe",
                        ]
                    )

    for candidate in candidates:
        if candidate.is_file():
            return str(candidate.resolve())
    raise FileNotFoundError(
        "Could not locate Rscript. Add it to PATH or provide its full path with --rscript."
    )


def process_dataset(item: dict, helpers) -> tuple[list[dict], list[dict], dict]:
    """Return three marker lists and their source-specific tested universes."""
    print(f"\n=== {item['tissue']} ===", flush=True)
    ref = helpers.canonicalize(ad.read_h5ad(item["reference"]))
    observed = helpers.canonicalize(ad.read_h5ad(item["observed"]))
    imputed = helpers.canonicalize(ad.read_h5ad(item["imputed"]))

    if item["label"] not in ref.obs:
        raise KeyError(f"{item['tissue']}: reference lacks label {item['label']!r}")
    valid_ref = ref.obs[item["label"]].notna() & ref.obs[item["label"]].astype(str).ne("")
    ref = ref[valid_ref].copy()
    ref_labels = ref.obs[item["label"]].astype(str).to_numpy()

    shared_cells = observed.obs_names.intersection(imputed.obs_names)
    if len(shared_cells) == 0:
        raise ValueError(f"{item['tissue']}: no matched cells in observed and imputed matrices")
    observed = observed[shared_cells].copy()
    imputed = imputed[shared_cells].copy()

    observed_genes = list(observed.var_names.astype(str))
    imputed_genes = list(imputed.var_names.astype(str))
    ref_genes = list(ref.var_names.astype(str))
    ref_pos = {gene: i for i, gene in enumerate(ref_genes)}
    obs_pos = {gene: i for i, gene in enumerate(observed_genes)}
    transfer_genes = sorted(set(observed_genes).intersection(ref_genes))
    if len(transfer_genes) < 30:
        raise ValueError(f"{item['tissue']}: only {len(transfer_genes)} shared label-transfer genes")

    ref_transfer = helpers.reference_expression(ref)[:, [ref_pos[g] for g in transfer_genes]]
    obs_transfer = helpers.normalize_log_counts(
        observed.X[:, [obs_pos[g] for g in transfer_genes]]
    )
    spatial_labels, confidence = helpers.transfer_cell_labels(
        ref_transfer, ref_labels, obs_transfer, transfer_genes
    )
    label_by_cell = pd.Series(spatial_labels, index=observed.obs_names)
    imputed_labels = label_by_cell.reindex(imputed.obs_names).to_numpy(dtype=str)

    # Match Figure 7A's reference-gene restriction: the scRNA reference is
    # tested only for genes that are available in the imputed output.
    imputed_universe = sorted(set(imputed_genes))
    ref_test_genes = sorted(set(imputed_universe).intersection(ref_genes))
    ref_matrix = helpers.reference_expression(ref)[:, [ref_pos[g] for g in ref_test_genes]]
    ref_markers = helpers.call_positive_markers(ref_matrix, ref_labels, ref_test_genes, item["tissue"])

    observed_universe = sorted(set(observed_genes))
    observed_matrix = helpers.normalize_log_counts(
        observed.X[:, [obs_pos[g] for g in observed_universe]]
    )
    observed_markers = helpers.call_positive_markers(
        observed_matrix, spatial_labels, observed_universe, item["tissue"]
    )

    imp_pos = {gene: i for i, gene in enumerate(imputed_genes)}
    imputed_matrix = imputed.X[:, [imp_pos[g] for g in imputed_universe]]
    imputed_markers = helpers.call_positive_markers(
        imputed_matrix, imputed_labels, imputed_universe, item["tissue"]
    )

    marker_rows: list[dict] = []
    universe_rows: list[dict] = []
    sources = {
        "Original_Xenium": (observed_markers, observed_universe),
        "Imputed_Xenium": (imputed_markers, imputed_universe),
        "scRNAseq": (ref_markers, ref_test_genes),
    }
    cell_types = sorted(set(ref_markers) | set(observed_markers) | set(imputed_markers))
    for source, (markers_by_type, universe) in sources.items():
        for gene in universe:
            universe_rows.append(
                {"tissue": item["tissue"], "cell_type": "__ALL_TESTED__", "source": source, "gene": gene}
            )
        for cell_type in cell_types:
            for gene in sorted(markers_by_type.get(cell_type, set())):
                marker_rows.append(
                    {"tissue": item["tissue"], "cell_type": cell_type, "source": source, "gene": gene}
                )

    summary = {
        "tissue": item["tissue"],
        "n_matched_spatial_cells": len(shared_cells),
        "n_label_transfer_genes": len(transfer_genes),
        "n_cell_types": len(np.unique(spatial_labels)),
        "median_label_vote": float(np.median(confidence)),
        "n_original_universe_genes": len(observed_universe),
        "n_imputed_universe_genes": len(imputed_universe),
        "n_scrna_universe_genes": len(ref_test_genes),
    }
    print(
        f"Cells={len(shared_cells):,}; original genes={len(observed_universe):,}; "
        f"imputed genes={len(imputed_universe):,}; shared cell types={len(cell_types)}",
        flush=True,
    )
    return marker_rows, universe_rows, summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--reuse-marker-lists",
        action="store_true",
        help="Reuse marker_gene_lists.csv and gene_universes.csv if already generated.",
    )
    parser.add_argument(
        "--rscript",
        help="Optional full path to Rscript (useful if Rscript is not on PATH).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=4,
        help="Number of parallel GO workers (default: 4; use 1 for serial execution).",
    )
    parser.add_argument("--reference-dir", type=Path, default=DEFAULT_REFERENCE_ROOT)
    parser.add_argument("--intermediate-dir", type=Path, default=INTERMEDIATE_ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--tissues", nargs="+", choices=("skin_melanoma", "ovarian_cancer", "colorectal_cancer"))
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be at least 1")
    if not R_SCRIPT.is_file():
        raise FileNotFoundError(f"Missing GO worker script: {R_SCRIPT}")
    output_dir = args.output_dir.expanduser().resolve()
    helpers = load_figure7a_helpers()
    datasets = resolve_datasets(args.reference_dir, args.intermediate_dir, args.tissues)
    missing = [path for item in datasets for path in (item["reference"], item["observed"], item["imputed"]) if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing Figure 7B input H5AD(s):\n" + "\n".join(map(str, missing)))
    if output_dir.exists() and any(output_dir.iterdir()) and not args.reuse_marker_lists:
        raise FileExistsError(f"Figure 7B output directory must be new or empty; pass --reuse-marker-lists only for an intentional resume: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    marker_path = output_dir / "marker_gene_lists.csv"
    universe_path = output_dir / "gene_universes.csv"
    if args.reuse_marker_lists:
        if not marker_path.is_file() or not universe_path.is_file():
            raise FileNotFoundError(
                "Cannot reuse marker lists: expected both "
                f"{marker_path} and {universe_path}. Run without --reuse-marker-lists first."
            )
        print(f"Reusing existing marker lists: {marker_path}", flush=True)
    else:
        all_markers: list[dict] = []
        all_universes: list[dict] = []
        summaries: list[dict] = []
        for item in datasets:
            marker_rows, universe_rows, summary = process_dataset(item, helpers)
            all_markers.extend(marker_rows)
            all_universes.extend(universe_rows)
            summaries.append(summary)
        pd.DataFrame(all_markers, columns=["tissue", "cell_type", "source", "gene"]).to_csv(marker_path, index=False)
        pd.DataFrame(all_universes, columns=["tissue", "cell_type", "source", "gene"]).to_csv(universe_path, index=False)
        pd.DataFrame(summaries).to_csv(output_dir / "input_summary.csv", index=False)
        print(f"Saved marker lists: {marker_path}", flush=True)

    rscript = find_rscript(args.rscript)
    r_environment = os.environ.copy()
    r_environment.update(analyses_r_environment())
    subprocess.run(
        [rscript, str(R_SCRIPT), str(output_dir), str(args.workers)],
        cwd=HERE,
        env=r_environment,
        check=True,
    )
    print(f"\nGO comparison complete. Results: {output_dir}", flush=True)


if __name__ == "__main__":
    main()
