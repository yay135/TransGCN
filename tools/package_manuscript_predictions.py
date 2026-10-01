#!/usr/bin/env python3
"""Package manuscript-era prediction matrices and Figure 6 AnnData inputs.

This is a curation-time importer for the author's original workspace layout.
It copies the paired prediction/truth matrices used by Figures 3/4G, the
gene-level PASTA recall pairs and pathway-level PASTA Figure 3 pairs, the
independent Figure 5 confidence-export triplets, and seven colon-Xenium
AnnData inputs used by Figure 6. The normal package workflows do not depend
on the source workspace after this import completes.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
from pathlib import Path
import shutil
import sys
from typing import Iterable


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE_ROOT = PACKAGE_ROOT.parent
PREDICTION_ROOT = Path("analyses/data/manuscript_predictions")
FIGURE6_ROOT = Path("analyses/data/figure6/inputs")
FIGURE4G_SOURCE_MANIFEST = Path("analyses/code/figure4/knn_distance_bench_current/bench_manifest.csv")

TISSUES = {
    "brain_normal": {"source": "brain normal", "label": "brain normal", "plot_dir": "Brain_Normal", "data_slug": "brain", "xenium_s1": 21, "visium_s1": 20},
    "breast_cancer": {"source": "breast cancer", "label": "breast cancer", "plot_dir": "Human_Breast_Cancer", "data_slug": "breast", "xenium_s1": 11, "visium_s1": 12},
    "colon_cancer": {"source": "colon cancer", "label": "colon cancer", "plot_dir": "GSE205506", "data_slug": "colon", "xenium_s1": 9, "visium_s1": 8},
    "lung_normal": {"source": "lung normal", "label": "lung normal", "plot_dir": "GSE227136", "data_slug": "lung", "xenium_s1": 5, "visium_s1": 6},
    "ovarian_cancer": {"source": "ovarian cancer", "label": "ovarian cancer", "plot_dir": "Human_Ovarian_Cancer_yeh", "data_slug": "ovarian", "xenium_s1": 17, "visium_s1": 18},
    "prostate_normal": {"source": "prostate normal", "label": "prostate normal", "plot_dir": "Prostate_Normal", "data_slug": "prostate", "xenium_s1": 23, "visium_s1": 24},
    "skin_cancer": {"source": "skin cancer", "label": "skin cancer", "plot_dir": "GSE72056", "data_slug": "skin", "xenium_s1": 14, "visium_s1": 15},
}
PLATFORMS = {
    "xenium": {"label": "Xenium", "source_prefix": "results_", "figure5_source": "data_for_confidence_per_gene_xe"},
    "visium": {"label": "Visium HD", "source_prefix": "results_visium_", "figure5_source": "data_for_confidence_per_gene_vi"},
}
METHODS = {
    "graphst": {"label": "GraphST", "prediction": "X_pred_masked_graphst.csv", "truth": "X_true_masked_graphst.csv"},
    "pasta": {"label": "PASTA", "prediction": "X_pred_masked_pasta.csv", "truth": "X_true_masked_pasta.csv"},
    "seurat": {"label": "Seurat", "prediction": "X_pred_masked_seurat.csv", "truth": "X_true_masked_seurat.csv"},
    "spage_mnn": {"label": "SpaGE", "prediction": "X_pred_masked_mnn.csv", "truth": "X_true_masked_mnn.csv"},
    "stplus": {"label": "stPlus", "prediction": "X_pred_stplus.csv", "truth": "X_true_stplus.csv"},
    "tangram": {"label": "Tangram", "prediction": "X_pred_masked_tangram.csv", "truth": "X_true_masked_tangram.csv"},
}
PLOT_DIR_NAMES = {"xenium": "data_for_confidence_per_gene_xe", "visium": "data_for_confidence_per_gene_vi"}
SOURCE_TOOL_KEYS = {
    "graphst": "GraphST",
    "pasta": "PASTA",
    "seurat": "Seurat",
    "spage_mnn": "SpaGE",
    "stplus": "stPlus",
    "tangram": "Tangram",
    "transgcn": "TransGCN",
}
FIGURE6_H5ADS = {
    "graphst": ("plot/knn_distance_bench/other/results_graphst/pred_hvgs_graphst.csv.conformed.h5ad", "graphst.h5ad"),
    "pasta": ("plot/knn_distance_bench/other/results_pasta/pred_hvgs_pasta.csv.conformed.h5ad", "pasta.h5ad"),
    "seurat": ("plot/knn_distance_bench/other/results_seurat/pred_hvgs_seurat.csv.conformed.h5ad", "seurat.h5ad"),
    "spage_mnn": ("plot/knn_distance_bench/other/results_spage_mnn/pred_hvgs_mnn.csv.conformed.h5ad", "spage_mnn.h5ad"),
    "stplus": ("plot/knn_distance_bench/other/results_stplus/pred_hvgs_stplus.csv.conformed.h5ad", "stplus.h5ad"),
    "tangram": ("plot/knn_distance_bench/other/results_tangram/pred_hvgs_tangram.csv.conformed.h5ad", "tangram.h5ad"),
    "transgcn": (
        "plot/knn_distance_bench/transgcn/results_transg_multi_edge/"
        "pred_selected_genes_transgcn_extend_.._GSE205506_Xenium_V1_hColon_Cancer_Base_FFPE_outs.h5ad.h5ad",
        "transgcn.h5ad",
    ),
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def one_match(folder: Path, pattern: str, description: str) -> Path:
    matches = sorted(path for path in folder.glob(pattern) if path.is_file())
    if len(matches) != 1:
        raise FileNotFoundError(f"Expected one {description} matching {pattern!r} under {folder}; found {len(matches)}")
    return matches[0]


def source_file(source_root: Path, relative: str) -> Path:
    path = (source_root / relative).resolve()
    if not path.is_relative_to(source_root):
        raise ValueError(f"Source path escapes source root: {relative}")
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def bundle_file(
    source: Path,
    target_relative: Path,
    source_root: Path,
    package_root: Path,
    dry_run: bool,
    refresh_existing: bool,
) -> dict[str, object]:
    target = (package_root / target_relative).resolve()
    if not target.is_relative_to(package_root):
        raise ValueError(f"Target path escapes package root: {target_relative}")
    source_hash = "" if dry_run else sha256(source)
    if target.exists():
        expected_hash = source_hash or sha256(source)
        if not target.is_file() or target.stat().st_size != source.stat().st_size or sha256(target) != expected_hash:
            if not refresh_existing:
                raise FileExistsError(f"Refusing to overwrite a different packaged file: {target}")
            if not dry_run:
                shutil.copy2(source, target)
                if sha256(target) != expected_hash:
                    raise IOError(f"Refreshed file failed SHA-256 verification: {target}")
    elif not dry_run:
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        if sha256(target) != source_hash:
            raise IOError(f"Copied file failed SHA-256 verification: {target}")
    try:
        source_relative = source.relative_to(source_root).as_posix()
    except ValueError:
        source_relative = str(source)
    return {
        "package_path": target_relative.as_posix(),
        "source_path": source_relative,
        "size_bytes": source.stat().st_size,
        "sha256": source_hash,
    }


def write_csv(path: Path, columns: list[str], rows: Iterable[dict[str, object]], dry_run: bool) -> None:
    if dry_run:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def load_figure4g_source_manifest(package_root: Path, source_root: Path) -> dict[tuple[str, str, str], dict[str, str]]:
    manifest_path = package_root / FIGURE4G_SOURCE_MANIFEST
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing source run manifest: {manifest_path}")
    tissue_key = {str(item["label"]): workflow for workflow, item in TISSUES.items()}
    tool_key = {value: key for key, value in SOURCE_TOOL_KEYS.items()}
    required = {"tissue", "platform", "tool", "true_csv", "pred_csv"}
    rows: dict[tuple[str, str, str], dict[str, str]] = {}
    with manifest_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames or not required.issubset(reader.fieldnames):
            raise ValueError(f"Source Figure 4G manifest lacks columns: {sorted(required)}")
        for row in reader:
            workflow = tissue_key.get((row.get("tissue") or "").strip().lower())
            platform_raw = (row.get("platform") or "").strip().lower()
            platform = "xenium" if platform_raw == "xenium" else "visium" if platform_raw in {"visium", "visium hd"} else None
            tool = tool_key.get((row.get("tool") or "").strip())
            if workflow is None or platform is None or tool is None:
                raise ValueError(f"Unrecognized source Figure 4G row: {row}")
            key = (workflow, platform, tool)
            if key in rows:
                raise ValueError(f"Duplicate source Figure 4G run: {key}")
            source_file(source_root, row["true_csv"])
            source_file(source_root, row["pred_csv"])
            rows[key] = row
    expected = {(workflow, platform, tool) for workflow in TISSUES for platform in PLATFORMS for tool in (*METHODS, "transgcn")}
    missing = expected.difference(rows)
    extra = set(rows).difference(expected)
    if missing or extra:
        raise ValueError(f"Source Figure 4G manifest coverage mismatch: missing={sorted(missing)} extra={sorted(extra)}")
    return rows


def import_files(source_root: Path, package_root: Path, dry_run: bool, refresh_existing: bool) -> list[dict[str, object]]:
    records: list[dict[str, object]] = []
    figure3_rows: list[dict[str, object]] = []
    figure3_recall_rows: list[dict[str, object]] = []
    pathway_rows: list[dict[str, object]] = []
    figure4_rows: list[dict[str, object]] = []
    figure5_rows: list[dict[str, object]] = []
    figure6_rows: list[dict[str, object]] = []

    source_runs = load_figure4g_source_manifest(package_root, source_root)
    for workflow, tissue in TISSUES.items():
        for platform_key, platform in PLATFORMS.items():
            plot_dir = source_root / "plot" / PLOT_DIR_NAMES[platform_key] / tissue["plot_dir"]
            s1_row = tissue[f"{platform_key}_s1"]
            spatial_path = Path("data/prepared_tangram") / workflow / f"{tissue['data_slug']}_{platform_key}.h5ad"
            for method, method_info in METHODS.items():
                source_run = source_runs[(workflow, platform_key, method)]
                source_truth = source_file(source_root, source_run["true_csv"])
                source_prediction = source_file(source_root, source_run["pred_csv"])
                target_dir = PREDICTION_ROOT / workflow / platform_key / method
                truth_record = bundle_file(source_truth, target_dir / "truth.csv", source_root, package_root, dry_run, refresh_existing)
                prediction_record = bundle_file(source_prediction, target_dir / "prediction.csv", source_root, package_root, dry_run, refresh_existing)
                records.extend((truth_record, prediction_record))
                base = {
                    "workflow": workflow,
                    "tissue": tissue["label"],
                    "platform": platform["label"],
                    "s1_row": s1_row,
                    "model": method_info["label"],
                    "feature_type": "gene",
                    "true_csv": truth_record["package_path"],
                    "pred_csv": prediction_record["package_path"],
                }
                figure3_recall_rows.append(base.copy())
                if method != "pasta":
                    figure3_rows.append(base.copy())
                figure4_rows.append({
                    "workflow": workflow,
                    "tissue": tissue["label"],
                    "platform": platform["label"],
                    "s1_row": s1_row,
                    "tool": method_info["label"],
                    "spatial_h5ad": spatial_path.as_posix(),
                    "true_csv": truth_record["package_path"],
                    "pred_csv": prediction_record["package_path"],
                })

            source_run = source_runs[(workflow, platform_key, "transgcn")]
            true_path = source_file(source_root, source_run["true_csv"])
            pred_path = source_file(source_root, source_run["pred_csv"])
            variance_path = one_match(plot_dir, "X_pred_variance_masked_transgcn*.csv", f"TransGCN variance for {workflow}/{platform_key}")
            trans_dir = PREDICTION_ROOT / workflow / platform_key / "transgcn"
            truth_record = bundle_file(true_path, trans_dir / "truth.csv", source_root, package_root, dry_run, refresh_existing)
            prediction_record = bundle_file(pred_path, trans_dir / "prediction.csv", source_root, package_root, dry_run, refresh_existing)
            variance_record = bundle_file(
                variance_path,
                PREDICTION_ROOT / workflow / platform_key / "transgcn_figure5" / "variance.csv",
                source_root,
                package_root,
                dry_run,
                refresh_existing,
            )
            records.extend((truth_record, prediction_record, variance_record))
            base = {
                "workflow": workflow,
                "tissue": tissue["label"],
                "platform": platform["label"],
                "s1_row": s1_row,
                "model": "TransGCN",
                "feature_type": "gene",
                "true_csv": truth_record["package_path"],
                "pred_csv": prediction_record["package_path"],
            }
            figure3_rows.append(base.copy())
            figure3_recall_rows.append(base.copy())
            figure4_rows.append({
                "workflow": workflow,
                "tissue": tissue["label"],
                "platform": platform["label"],
                "s1_row": s1_row,
                "tool": "TransGCN",
                "spatial_h5ad": spatial_path.as_posix(),
                "true_csv": truth_record["package_path"],
                "pred_csv": prediction_record["package_path"],
            })
            # Figure 5 was originally calculated from its own confidence-export
            # folder. Those truth/prediction matrices need not be the same as
            # the benchmark-run matrices used for Figures 3/4, so preserve the
            # exact three-file input set used by rerun_figure5_6.py.
            figure5_truth = one_match(plot_dir, "X_true_masked_transgcn*.csv", f"Figure 5 truth for {workflow}/{platform_key}")
            figure5_prediction = one_match(plot_dir, "X_pred_masked_transgcn*.csv", f"Figure 5 prediction for {workflow}/{platform_key}")
            figure5_dir = PREDICTION_ROOT / workflow / platform_key / "transgcn_figure5"
            figure5_truth_record = bundle_file(figure5_truth, figure5_dir / "truth.csv", source_root, package_root, dry_run, refresh_existing)
            figure5_prediction_record = bundle_file(figure5_prediction, figure5_dir / "prediction.csv", source_root, package_root, dry_run, refresh_existing)
            records.extend((figure5_truth_record, figure5_prediction_record))
            figure5_rows.append({
                "workflow": workflow,
                "tissue": tissue["label"],
                "platform": platform_key,
                "s1_row": s1_row,
                "truth_csv": figure5_truth_record["package_path"],
                "pred_csv": figure5_prediction_record["package_path"],
                "variance_csv": variance_record["package_path"],
            })

            pathway_dir = source_root / tissue["source"] / ("_results_pasta" if platform_key == "xenium" else "_results_visium_pasta")
            pathway_truth = source_file(source_root, (pathway_dir / "X_true_masked_pathway_pasta.csv").relative_to(source_root).as_posix())
            pathway_prediction = source_file(source_root, (pathway_dir / "X_pred_masked_pathway_pasta.csv").relative_to(source_root).as_posix())
            pathway_target = PREDICTION_ROOT / workflow / platform_key / "pasta_pathway"
            pathway_truth_record = bundle_file(pathway_truth, pathway_target / "truth.csv", source_root, package_root, dry_run, refresh_existing)
            pathway_prediction_record = bundle_file(pathway_prediction, pathway_target / "prediction.csv", source_root, package_root, dry_run, refresh_existing)
            records.extend((pathway_truth_record, pathway_prediction_record))
            pathway_record = {
                "workflow": workflow,
                "tissue": tissue["label"],
                "platform": platform["label"],
                "s1_row": s1_row,
                "model": "PASTA",
                "feature_type": "pathway",
                "true_csv": pathway_truth_record["package_path"],
                "pred_csv": pathway_prediction_record["package_path"],
            }
            pathway_rows.append(pathway_record.copy())
            figure3_rows.append(pathway_record.copy())

    for tool, (source_relative, filename) in FIGURE6_H5ADS.items():
        source = source_file(source_root, source_relative)
        record = bundle_file(source, FIGURE6_ROOT / filename, source_root, package_root, dry_run, refresh_existing)
        records.append(record)
        figure6_rows.append({
            "tool": "TransGCN" if tool == "transgcn" else METHODS[tool]["label"],
            "h5ad": record["package_path"],
            "s1_row": 9,
        })

    write_csv(
        package_root / PREDICTION_ROOT / "figure3_manifest.csv",
        ["workflow", "tissue", "platform", "s1_row", "model", "feature_type", "true_csv", "pred_csv"],
        figure3_rows,
        dry_run,
    )
    write_csv(
        package_root / PREDICTION_ROOT / "figure3_recall_gene_manifest.csv",
        ["workflow", "tissue", "platform", "s1_row", "model", "feature_type", "true_csv", "pred_csv"],
        figure3_recall_rows,
        dry_run,
    )
    write_csv(
        package_root / PREDICTION_ROOT / "figure3_rmse_pathway_manifest.csv",
        ["workflow", "tissue", "platform", "s1_row", "model", "feature_type", "true_csv", "pred_csv"],
        pathway_rows,
        dry_run,
    )
    write_csv(
        package_root / PREDICTION_ROOT / "figure4g_manifest.csv",
        ["workflow", "tissue", "platform", "s1_row", "tool", "spatial_h5ad", "true_csv", "pred_csv"],
        figure4_rows,
        dry_run,
    )
    write_csv(
        package_root / PREDICTION_ROOT / "figure5_variance_manifest.csv",
        ["workflow", "tissue", "platform", "s1_row", "truth_csv", "pred_csv", "variance_csv"],
        figure5_rows,
        dry_run,
    )
    write_csv(
        package_root / FIGURE6_ROOT / "figure6_input_manifest.csv",
        ["tool", "h5ad", "s1_row"],
        figure6_rows,
        dry_run,
    )
    write_csv(
        package_root / PREDICTION_ROOT / "DATA_PROVENANCE.csv",
        ["package_path", "source_path", "size_bytes", "sha256"],
        records,
        dry_run,
    )
    return records


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, default=DEFAULT_SOURCE_ROOT, help="Author-workspace root containing the original tissue folders and plot exports.")
    parser.add_argument("--package-root", type=Path, default=PACKAGE_ROOT)
    parser.add_argument("--dry-run", action="store_true", help="Validate the source inventory and report planned bytes without copying.")
    parser.add_argument("--refresh-existing", action="store_true", help="Replace differing files at the exact package paths owned by this importer.")
    args = parser.parse_args()
    source_root = args.source_root.expanduser().resolve()
    package_root = args.package_root.expanduser().resolve()
    if not source_root.is_dir() or not package_root.is_dir():
        parser.error("--source-root and --package-root must be existing directories")
    records = import_files(source_root, package_root, args.dry_run, args.refresh_existing)
    total_bytes = sum(int(record["size_bytes"]) for record in records)
    state = "validated" if args.dry_run else "packaged and SHA-256 verified"
    print(f"{state}: {len(records)} files, {total_bytes:,} bytes; package root={package_root}")
    if args.dry_run:
        print("Run without --dry-run to copy the listed matrix and Figure 6 inputs.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
