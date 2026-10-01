#!/usr/bin/env python3
"""Audit the package's manuscript references, S1 links, and workflow inputs."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import sys
from typing import Any


ROOT = Path(__file__).resolve().parents[1]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def audit_checkpoint_inventory(
    root: Path,
    errors: list[str],
    checked: list[dict[str, str]],
    verify_prediction_hashes: bool = False,
) -> None:
    """Validate the portable checkpoint provenance index without requiring external weights."""
    relative_inventory = "reproducibility/CHECKPOINT_INVENTORY.tsv"
    inventory_path = root / relative_inventory
    required_columns = {
        "workflow",
        "platform",
        "run_directory_from_parent_workspace",
        "source_model_path_from_parent_workspace",
        "model_size_bytes",
        "model_sha256",
        "source_edge_index_path_from_parent_workspace",
        "edge_index_size_bytes",
        "edge_index_sha256",
        "source_prediction_path_from_parent_workspace",
        "source_prediction_size_bytes",
        "source_prediction_sha256",
        "package_prediction_path_relative_to_upload",
        "package_prediction_sha256",
        "prediction_hash_match",
        "tissue_level_log_path_from_parent_workspace",
        "copied_into_upload",
    }
    expected_workflows = {
        "brain_normal", "breast_cancer", "colon_cancer", "lung_normal",
        "ovarian_cancer", "prostate_normal", "skin_cancer",
    }
    expected_platforms = {"Xenium", "Visium"}
    if not inventory_path.is_file():
        errors.append(f"Missing checkpoint provenance inventory: {relative_inventory}")
        return

    seen: set[tuple[str, str]] = set()
    observed: set[tuple[str, str]] = set()
    with inventory_path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        if not reader.fieldnames or not required_columns.issubset(reader.fieldnames):
            missing = sorted(required_columns.difference(reader.fieldnames or []))
            errors.append(f"Checkpoint inventory is missing required columns: {missing}")
            return
        for line_number, row in enumerate(reader, start=2):
            workflow = (row.get("workflow") or "").strip()
            platform_name = (row.get("platform") or "").strip()
            key = (workflow, platform_name)
            observed.add(key)
            if key in seen:
                errors.append(f"Duplicate checkpoint inventory entry at line {line_number}: {key}")
            seen.add(key)
            if workflow not in expected_workflows or platform_name not in expected_platforms:
                errors.append(f"Unexpected checkpoint workflow/platform at line {line_number}: {key}")

            for column in (
                "run_directory_from_parent_workspace",
                "source_model_path_from_parent_workspace",
                "source_edge_index_path_from_parent_workspace",
                "source_prediction_path_from_parent_workspace",
                "tissue_level_log_path_from_parent_workspace",
            ):
                raw = (row.get(column) or "").strip()
                source_path = PurePosixPath(raw)
                if not raw or source_path.is_absolute() or ".." in source_path.parts:
                    errors.append(f"Unsafe or empty {column} at checkpoint inventory line {line_number}")
            for column in ("model_size_bytes", "edge_index_size_bytes", "source_prediction_size_bytes"):
                try:
                    if int(row.get(column, "")) < 1:
                        raise ValueError
                except ValueError:
                    errors.append(f"Invalid {column} at checkpoint inventory line {line_number}")
            if not re.fullmatch(r"[0-9a-fA-F]{64}", (row.get("model_sha256") or "")):
                errors.append(f"Invalid model_sha256 at checkpoint inventory line {line_number}")
            for column in ("edge_index_sha256", "source_prediction_sha256", "package_prediction_sha256"):
                if not re.fullmatch(r"[0-9a-fA-F]{64}", (row.get(column) or "")):
                    errors.append(f"Invalid {column} at checkpoint inventory line {line_number}")
            if (row.get("source_prediction_sha256") or "").casefold() != (row.get("package_prediction_sha256") or "").casefold():
                errors.append(f"Source/package prediction digests disagree at checkpoint inventory line {line_number}")
            if (row.get("prediction_hash_match") or "").strip().casefold() != "true":
                errors.append(f"Checkpoint prediction hash match is not recorded true at line {line_number}")
            if (row.get("copied_into_upload") or "").strip().casefold() != "false":
                errors.append(f"Checkpoint inventory must state weights are not bundled at line {line_number}")

            prediction_relative = (row.get("package_prediction_path_relative_to_upload") or "").strip()
            prediction_path = PurePosixPath(prediction_relative)
            prediction_file = root.joinpath(*prediction_path.parts)
            if prediction_path.is_absolute() or ".." in prediction_path.parts or not prediction_file.is_file():
                errors.append(f"Missing or unsafe packaged prediction path at checkpoint inventory line {line_number}: {prediction_relative}")
            else:
                if prediction_file.stat().st_size != int(row.get("source_prediction_size_bytes", "0")):
                    errors.append(f"Packaged prediction size differs from its source record at checkpoint inventory line {line_number}: {prediction_relative}")
                record = {
                    "workflow": workflow,
                    "platform": platform_name,
                    "external_model_sha256": (row.get("model_sha256") or "").strip(),
                    "external_edge_index_sha256": (row.get("edge_index_sha256") or "").strip(),
                    "source_prediction_sha256": (row.get("source_prediction_sha256") or "").strip(),
                    "package_prediction": prediction_relative,
                }
                if verify_prediction_hashes:
                    actual_prediction_hash = sha256(prediction_file)
                    if actual_prediction_hash.casefold() != (row.get("package_prediction_sha256") or "").casefold():
                        errors.append(f"Packaged prediction checksum mismatch at checkpoint inventory line {line_number}: {prediction_relative}")
                    record["verified_package_prediction_sha256"] = actual_prediction_hash
                checked.append(record)

    expected = {(workflow, platform_name) for workflow in expected_workflows for platform_name in expected_platforms}
    if observed != expected:
        missing = sorted(expected.difference(observed))
        extra = sorted(observed.difference(expected))
        errors.append(f"Checkpoint inventory coverage mismatch; missing={missing}, extra={extra}")


def audit(
    verify_edges: bool = False,
    verify_manuscript_data: bool = False,
    verify_figure6: bool = False,
    verify_checkpoint_predictions: bool = False,
) -> tuple[list[str], list[str], dict[str, Any]]:
    errors: list[str] = []
    warnings: list[str] = []
    checked: dict[str, Any] = {
        "reference_files": [],
        "edge_files": [],
        "workflow_inputs": [],
        "crosswalk_paths": [],
        "crosswalk_rows": [],
        "figure_panels": [],
        "figure_s1_rows": [],
        "reproducibility_assets": [],
        "dependency_profiles": [],
        "panel_run_index": [],
        "benchmark_methods": [],
        "figure7_files": [],
        "figure6_input_files": [],
        "manuscript_prediction_files": [],
        "manuscript_manifests": [],
        "checkpoint_inventory": [],
    }

    checksum_file = ROOT / "reference" / "SHA256SUMS.txt"
    if not checksum_file.is_file():
        errors.append(f"Missing reference checksums: {checksum_file.relative_to(ROOT)}")
    else:
        for line_number, line in enumerate(checksum_file.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            parts = line.split(maxsplit=1)
            if len(parts) != 2 or not re.fullmatch(r"[0-9a-fA-F]{64}", parts[0]):
                errors.append(f"Malformed checksum line {line_number} in reference/SHA256SUMS.txt")
                continue
            relative = parts[1].lstrip("* ")
            path = ROOT / "reference" / relative
            if not path.is_file():
                errors.append(f"Missing referenced source file: reference/{relative}")
                continue
            actual = sha256(path)
            checked["reference_files"].append({"path": f"reference/{relative}", "sha256": actual})
            if actual.casefold() != parts[0].casefold():
                errors.append(f"Checksum mismatch: reference/{relative}")

    if not (ROOT / "reference" / "transgcn_311_environment.yml").is_file():
        errors.append("Missing original cloud environment export: reference/transgcn_311_environment.yml")

    figure7_root = ROOT / "analyses" / "data" / "figure7"
    figure7_manifest = figure7_root / "SHA256SUMS.txt"
    if not (figure7_root / "README.md").is_file():
        errors.append("Missing Figure 7 input provenance: analyses/data/figure7/README.md")
    if not (figure7_root / "VALIDATION.md").is_file():
        errors.append("Missing Figure 7 validation boundary: analyses/data/figure7/VALIDATION.md")
    if not figure7_manifest.is_file():
        errors.append("Missing Figure 7 H5AD checksums: analyses/data/figure7/SHA256SUMS.txt")
    else:
        for line_number, line in enumerate(figure7_manifest.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            parts = line.split(maxsplit=1)
            if len(parts) != 2 or not re.fullmatch(r"[0-9a-fA-F]{64}", parts[0]):
                errors.append(f"Malformed checksum line {line_number} in analyses/data/figure7/SHA256SUMS.txt")
                continue
            relative = parts[1].lstrip("* ")
            target = (figure7_root / relative).resolve()
            if not target.is_relative_to(figure7_root.resolve()) or not target.is_file():
                errors.append(f"Missing or unsafe Figure 7 checksum path: {relative}")
                continue
            actual = sha256(target)
            checked["figure7_files"].append({"path": f"analyses/data/figure7/{relative}", "sha256": actual})
            if actual.casefold() != parts[0].casefold():
                errors.append(f"Checksum mismatch: analyses/data/figure7/{relative}")

    edge_manifest = ROOT / "SHA256SUMS.txt"
    if not edge_manifest.is_file():
        errors.append("Missing edge checksum manifest: SHA256SUMS.txt")
    else:
        for line_number, line in enumerate(edge_manifest.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            parts = line.split(maxsplit=1)
            if len(parts) != 2 or not re.fullmatch(r"[0-9a-fA-F]{64}", parts[0]):
                errors.append(f"Malformed edge checksum line {line_number} in SHA256SUMS.txt")
                continue
            relative = parts[1].lstrip("* ")
            path = (ROOT / relative).resolve()
            if not path.is_relative_to(ROOT) or not path.is_file():
                errors.append(f"Missing or unsafe edge checksum path: {relative}")
                continue
            edge_record = {"path": relative, "expected_sha256": parts[0].casefold(), "checksum_verified": False}
            if verify_edges:
                actual = sha256(path)
                edge_record["sha256"] = actual
                edge_record["checksum_verified"] = True
                if actual.casefold() != parts[0].casefold():
                    errors.append(f"Checksum mismatch: {relative}")
            checked["edge_files"].append(edge_record)

    crosswalk_path = ROOT / "data" / "S1_CROSSWALK.tsv"
    s1_rows: set[int] = set()
    if not crosswalk_path.is_file():
        errors.append("Missing data/S1_CROSSWALK.tsv")
    else:
        with crosswalk_path.open(encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle, delimiter="\t")
            expected = {"S1_row", "Dataset_name", "Bundled_original_files_or_edge_resources", "Prepared_workflow_input"}
            if not reader.fieldnames or not expected.issubset(reader.fieldnames):
                errors.append("S1 crosswalk is missing required catalogue columns")
            else:
                for line_number, row in enumerate(reader, 2):
                    raw_row_id = (row.get("S1_row") or "").strip()
                    try:
                        row_id = int(raw_row_id)
                    except ValueError:
                        errors.append(f"S1 crosswalk line {line_number} has an invalid row ID: {raw_row_id!r}")
                        row_id = None
                    if row_id is not None:
                        if row_id in s1_rows:
                            errors.append(f"Duplicate S1 row ID in crosswalk: {row_id}")
                        s1_rows.add(row_id)
                        checked["crosswalk_rows"].append(row_id)
                    for column in ("Bundled_original_files_or_edge_resources", "Prepared_workflow_input"):
                        for raw_path in (row.get(column) or "").split(";"):
                            relative = raw_path.strip().rstrip("/")
                            if not relative:
                                continue
                            target = ROOT / relative
                            checked["crosswalk_paths"].append(relative)
                            if not target.exists():
                                errors.append(f"S1 row {row.get('S1_row')} points to missing path: {relative}")

    workflow_files = sorted((ROOT / "workflows").glob("*.json"))
    if not workflow_files:
        errors.append("No workflow JSON files found")
    for path in workflow_files:
        try:
            config = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            errors.append(f"Cannot read {path.relative_to(ROOT)}: {error}")
            continue
        for key, relative in config.get("prepared_inputs", {}).items():
            target = (path.parent / relative).resolve()
            item = {"workflow": path.stem, "input": key, "path": target.relative_to(ROOT).as_posix() if target.is_relative_to(ROOT) else str(target)}
            checked["workflow_inputs"].append(item)
            if not target.is_file():
                errors.append(f"Workflow {path.stem} {key} input missing: {item['path']}")

    prediction_root = ROOT / "analyses" / "data" / "manuscript_predictions"
    provenance_path = prediction_root / "DATA_PROVENANCE.csv"
    if not provenance_path.is_file():
        errors.append("Missing manuscript-prediction provenance: analyses/data/manuscript_predictions/DATA_PROVENANCE.csv")
    else:
        with provenance_path.open(encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            required_provenance = {"package_path", "source_path", "size_bytes", "sha256"}
            if not reader.fieldnames or not required_provenance.issubset(reader.fieldnames):
                errors.append("Manuscript-prediction provenance is missing required columns")
            else:
                seen_paths: set[str] = set()
                for line_number, row in enumerate(reader, 2):
                    relative = (row.get("package_path") or "").strip()
                    source_path = (row.get("source_path") or "").strip()
                    if not relative or relative in seen_paths:
                        errors.append(f"Blank or duplicate package path in DATA_PROVENANCE.csv line {line_number}: {relative!r}")
                        continue
                    seen_paths.add(relative)
                    if not source_path:
                        errors.append(f"Blank source path in DATA_PROVENANCE.csv line {line_number}: {relative}")
                    expected_hash = (row.get("sha256") or "").strip().casefold()
                    if not re.fullmatch(r"[0-9a-f]{64}", expected_hash):
                        errors.append(f"Invalid SHA-256 value in DATA_PROVENANCE.csv line {line_number}: {relative}")
                    target = (ROOT / relative).resolve()
                    if not target.is_relative_to(ROOT) or not target.is_file():
                        errors.append(f"Missing or unsafe manuscript-prediction path: {relative}")
                        continue
                    try:
                        expected_size = int(row["size_bytes"])
                    except (KeyError, TypeError, ValueError):
                        errors.append(f"Invalid byte size in DATA_PROVENANCE.csv line {line_number}: {relative}")
                        continue
                    record = {
                        "path": relative,
                        "size_bytes": target.stat().st_size,
                        "sha256_verified": False,
                    }
                    if target.stat().st_size != expected_size:
                        errors.append(f"Size mismatch for manuscript-prediction input: {relative}")
                    if verify_manuscript_data:
                        actual_hash = sha256(target)
                        record["sha256"] = actual_hash
                        record["sha256_verified"] = True
                        if not re.fullmatch(r"[0-9a-f]{64}", expected_hash) or actual_hash != expected_hash:
                            errors.append(f"Checksum mismatch for manuscript-prediction input: {relative}")
                    checked["manuscript_prediction_files"].append(record)
                if len(seen_paths) != 273:
                    errors.append(
                        f"Unexpected manuscript-prediction provenance row count: expected 273, got {len(seen_paths)}"
                    )

    manifest_specs = (
        ("analyses/data/manuscript_predictions/figure3_manifest.csv", 98, ("tissue", "platform", "model", "feature_type", "s1_row", "true_csv", "pred_csv"), ("true_csv", "pred_csv"), ("tissue", "platform", "model")),
        ("analyses/data/manuscript_predictions/figure3_recall_gene_manifest.csv", 98, ("tissue", "platform", "model", "feature_type", "s1_row", "true_csv", "pred_csv"), ("true_csv", "pred_csv"), ("tissue", "platform", "model")),
        ("analyses/data/manuscript_predictions/figure3_rmse_pathway_manifest.csv", 14, ("tissue", "platform", "model", "feature_type", "s1_row", "true_csv", "pred_csv"), ("true_csv", "pred_csv"), ("tissue", "platform", "model")),
        ("analyses/data/manuscript_predictions/figure4g_manifest.csv", 98, ("tissue", "platform", "tool", "s1_row", "spatial_h5ad", "true_csv", "pred_csv"), ("spatial_h5ad", "true_csv", "pred_csv"), ("tissue", "platform", "tool")),
        ("analyses/data/manuscript_predictions/figure5_variance_manifest.csv", 14, ("workflow", "platform", "s1_row", "truth_csv", "pred_csv", "variance_csv"), ("truth_csv", "pred_csv", "variance_csv"), ("workflow", "platform")),
        ("analyses/data/figure6/inputs/figure6_input_manifest.csv", 8, ("tool", "h5ad", "s1_row", "size_bytes", "sha256"), ("h5ad",), ("tool",)),
    )
    for relative_manifest, expected_count, required_columns, path_columns, key_columns in manifest_specs:
        manifest_path = ROOT / relative_manifest
        if not manifest_path.is_file():
            errors.append(f"Missing manuscript input manifest: {relative_manifest}")
            continue
        with manifest_path.open(encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            if not reader.fieldnames or not set(required_columns).issubset(reader.fieldnames):
                errors.append(f"Manifest is missing required columns: {relative_manifest}")
                continue
            rows = list(reader)
        keys = [tuple((row.get(column) or "").strip() for column in key_columns) for row in rows]
        if len(rows) != expected_count:
            errors.append(f"Unexpected row count in {relative_manifest}: expected {expected_count}, got {len(rows)}")
        if len(set(keys)) != len(keys) or any(not all(key) for key in keys):
            errors.append(f"Blank or duplicate key in {relative_manifest}")
        for line_number, row in enumerate(rows, 2):
            for column in path_columns:
                raw = (row.get(column) or "").strip()
                target = (ROOT / raw).resolve() if raw else ROOT
                if not raw or not target.is_relative_to(ROOT) or not target.is_file():
                    errors.append(f"Missing or unsafe {column} in {relative_manifest} line {line_number}: {raw!r}")
                    continue
                if relative_manifest == "analyses/data/figure6/inputs/figure6_input_manifest.csv" and column == "h5ad":
                    try:
                        expected_size = int(row["size_bytes"])
                    except (KeyError, TypeError, ValueError):
                        errors.append(f"Invalid size_bytes in {relative_manifest} line {line_number}")
                        continue
                    expected_hash = (row.get("sha256") or "").strip().casefold()
                    if expected_size != target.stat().st_size:
                        errors.append(f"Size mismatch for Figure 6 input: {raw}")
                    if not re.fullmatch(r"[0-9a-f]{64}", expected_hash):
                        errors.append(f"Invalid SHA-256 in {relative_manifest} line {line_number}: {raw}")
                    file_record = {
                        "path": raw,
                        "size_bytes": target.stat().st_size,
                        "expected_sha256": expected_hash,
                        "sha256_verified": False,
                    }
                    if verify_figure6:
                        actual_hash = sha256(target)
                        file_record["sha256"] = actual_hash
                        file_record["sha256_verified"] = True
                        if actual_hash != expected_hash:
                            errors.append(f"Checksum mismatch for Figure 6 input: {raw}")
                    checked["figure6_input_files"].append(file_record)
            if "s1_row" in row:
                try:
                    row_id = int(row["s1_row"])
                except (TypeError, ValueError):
                    errors.append(f"Invalid S1 row in {relative_manifest} line {line_number}")
                else:
                    if row_id not in s1_rows:
                        errors.append(f"{relative_manifest} references unknown S1 row {row_id}")
        checked["manuscript_manifests"].append({"path": relative_manifest, "rows": len(rows)})

    map_path = ROOT / "reproducibility" / "MANUSCRIPT_FIGURE_MAP.tsv"
    required_columns = {"figure_panel", "manuscript_content", "S1_dataset_connection", "inputs_in_repository", "analysis_recipe", "reproduction_state"}
    mapped_panels: set[str] = set()
    if not map_path.is_file():
        errors.append("Missing reproducibility/MANUSCRIPT_FIGURE_MAP.tsv")
    else:
        with map_path.open(encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle, delimiter="\t")
            if not reader.fieldnames or not required_columns.issubset(reader.fieldnames):
                errors.append("Manuscript figure map is missing required columns")
            else:
                seen: set[str] = set()
                figures: set[int] = set()
                for row in reader:
                    panel = (row.get("figure_panel") or "").strip()
                    if not panel:
                        errors.append("Manuscript figure map contains a blank panel identifier")
                        continue
                    if panel in seen:
                        errors.append(f"Duplicate panel entry: {panel}")
                    seen.add(panel)
                    mapped_panels.add(panel)
                    match = re.match(r"Figure\s+(\d+)", panel)
                    if match:
                        figures.add(int(match.group(1)))
                    for column in required_columns:
                        if not (row.get(column) or "").strip():
                            errors.append(f"{panel} has an empty {column} field")
                    checked["figure_panels"].append(panel)
                    connection = row.get("S1_dataset_connection") or ""
                    panel_row_ids: set[int] = set()
                    for reference in re.finditer(r"\brows?\s+([0-9][0-9\s,&and-]*)", connection, flags=re.IGNORECASE):
                        for token in re.finditer(r"(\d+)\s*(?:-\s*(\d+))?", reference.group(1)):
                            first = int(token.group(1))
                            last = int(token.group(2) or first)
                            if last < first:
                                errors.append(f"{panel} has a descending S1 row range: {token.group(0)}")
                                continue
                            panel_row_ids.update(range(first, last + 1))
                    missing_s1_rows = panel_row_ids.difference(s1_rows)
                    if missing_s1_rows:
                        errors.append(f"{panel} references S1 row(s) absent from data/S1_CROSSWALK.tsv: {sorted(missing_s1_rows)}")
                    checked["figure_s1_rows"].append({"panel": panel, "rows": sorted(panel_row_ids)})
                missing_figures = set(range(1, 9)).difference(figures)
                if missing_figures:
                    errors.append(f"Figure map has no entries for figure(s): {sorted(missing_figures)}")

    profile_path = ROOT / "reproducibility" / "DEPENDENCY_PROFILES.tsv"
    profile_columns = {"profile_id", "dependency_sources", "version_status", "external_requirements"}
    profile_ids: set[str] = set()
    if not profile_path.is_file():
        errors.append("Missing reproducibility/DEPENDENCY_PROFILES.tsv")
    else:
        with profile_path.open(encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle, delimiter="\t")
            if not reader.fieldnames or not profile_columns.issubset(reader.fieldnames):
                errors.append("Dependency profile table is missing required columns")
            else:
                for line_number, row in enumerate(reader, 2):
                    profile_id = (row.get("profile_id") or "").strip()
                    if not profile_id or profile_id in profile_ids:
                        errors.append(f"Blank or duplicate dependency profile at line {line_number}: {profile_id!r}")
                        continue
                    profile_ids.add(profile_id)
                    for column in profile_columns:
                        if not (row.get(column) or "").strip():
                            errors.append(f"Dependency profile {profile_id} has an empty {column} field")
                    for raw_path in (row.get("dependency_sources") or "").split(";"):
                        relative = raw_path.strip()
                        if not relative or relative.casefold() == "none":
                            continue
                        target = (ROOT / relative).resolve()
                        if not target.is_relative_to(ROOT) or not target.is_file():
                            errors.append(f"Dependency profile {profile_id} points to missing/unsafe source: {relative}")
                    checked["dependency_profiles"].append(profile_id)

    index_path = ROOT / "reproducibility" / "PANEL_RUN_INDEX.tsv"
    index_columns = {
        "figure_panel", "dependency_profile", "script_paths", "rebuild_command",
        "upstream_reproduction_boundary", "primary_outputs", "validation_record",
    }
    indexed_panels: set[str] = set()
    if not index_path.is_file():
        errors.append("Missing reproducibility/PANEL_RUN_INDEX.tsv")
    else:
        with index_path.open(encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle, delimiter="\t")
            if not reader.fieldnames or not index_columns.issubset(reader.fieldnames):
                errors.append("Panel run index is missing required columns")
            else:
                for line_number, row in enumerate(reader, 2):
                    panel = (row.get("figure_panel") or "").strip()
                    if not panel or panel in indexed_panels:
                        errors.append(f"Blank or duplicate panel run-index entry at line {line_number}: {panel!r}")
                        continue
                    indexed_panels.add(panel)
                    for column in index_columns:
                        if not (row.get(column) or "").strip():
                            errors.append(f"Panel run-index entry {panel} has an empty {column} field")
                    profile_id = (row.get("dependency_profile") or "").strip()
                    if profile_id not in profile_ids:
                        errors.append(f"{panel} references unknown dependency profile: {profile_id}")
                    for raw_path in (row.get("script_paths") or "").split(";"):
                        relative = raw_path.strip()
                        target = (ROOT / relative).resolve() if relative else ROOT
                        if not relative or not target.is_relative_to(ROOT) or not target.is_file():
                            errors.append(f"{panel} references missing/unsafe code or source file: {relative!r}")
                    checked["panel_run_index"].append({"panel": panel, "dependency_profile": profile_id})
        if indexed_panels != mapped_panels:
            errors.append(
                "Panel run index and manuscript figure map differ: "
                f"missing_index={sorted(mapped_panels - indexed_panels)}; "
                f"missing_map={sorted(indexed_panels - mapped_panels)}"
            )

    benchmark_index_path = ROOT / "benchmark" / "BENCHMARK_RUN_INDEX.tsv"
    benchmark_columns = {
        "method", "runner_path", "implementation_source_paths", "dependency_profile",
        "one_pair_command", "launcher_settings", "primary_outputs", "manuscript_connections",
        "reproduction_boundary", "license_or_source_note",
    }
    indexed_methods: set[str] = set()
    if not benchmark_index_path.is_file():
        errors.append("Missing benchmark/BENCHMARK_RUN_INDEX.tsv")
    else:
        with benchmark_index_path.open(encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle, delimiter="\t")
            if not reader.fieldnames or not benchmark_columns.issubset(reader.fieldnames):
                errors.append("Benchmark run index is missing required columns")
            else:
                for line_number, row in enumerate(reader, 2):
                    method = (row.get("method") or "").strip()
                    if not method or method in indexed_methods:
                        errors.append(f"Blank or duplicate benchmark method at line {line_number}: {method!r}")
                        continue
                    indexed_methods.add(method)
                    for column in benchmark_columns:
                        if not (row.get(column) or "").strip():
                            errors.append(f"Benchmark index row {method} has an empty {column} field")
                    profile_id = (row.get("dependency_profile") or "").strip()
                    if profile_id not in profile_ids:
                        errors.append(f"Benchmark {method} references unknown dependency profile: {profile_id}")
                    raw_paths = [row.get("runner_path") or ""]
                    raw_paths.extend((row.get("implementation_source_paths") or "").split(";"))
                    for raw_path in raw_paths:
                        relative = raw_path.strip()
                        target = (ROOT / relative).resolve() if relative else ROOT
                        if not relative or not target.is_relative_to(ROOT) or not target.is_file():
                            errors.append(f"Benchmark {method} references missing/unsafe source file: {relative!r}")
                    checked["benchmark_methods"].append(method)
        expected_methods = {"GraphST", "PASTA", "Seurat", "SpaGE", "stPlus", "Tangram"}
        if indexed_methods != expected_methods:
            errors.append(
                "Benchmark index does not cover exactly the six included baselines: "
                f"missing={sorted(expected_methods - indexed_methods)}; extra={sorted(indexed_methods - expected_methods)}"
            )
        for manifest_relative, method_column in (
            ("analyses/data/manuscript_predictions/figure3_manifest.csv", "model"),
            ("analyses/data/manuscript_predictions/figure4g_manifest.csv", "tool"),
        ):
            manifest_path = ROOT / manifest_relative
            if not manifest_path.is_file():
                continue
            with manifest_path.open(encoding="utf-8-sig", newline="") as handle:
                reader = csv.DictReader(handle)
                if not reader.fieldnames or method_column not in reader.fieldnames:
                    errors.append(f"Cannot verify benchmark names against {manifest_relative}: missing {method_column}")
                    continue
                manifest_methods = {(row.get(method_column) or "").strip() for row in reader}
            missing_methods = indexed_methods.difference(manifest_methods)
            if missing_methods:
                errors.append(f"Benchmark index methods absent from {manifest_relative}: {sorted(missing_methods)}")

    if not (ROOT / "environment.yml").is_file():
        errors.append("Missing pinned environment.yml")
    else:
        environment_text = (ROOT / "environment.yml").read_text(encoding="utf-8")
        if "name: transgcn311_repro" not in environment_text:
            errors.append("environment.yml is missing the documented environment name transgcn311_repro")
        if re.search(r"^prefix:", environment_text, flags=re.MULTILINE):
            errors.append("environment.yml contains a host-specific Conda prefix")
        required_python_packages = {
            "igraph==1.0.0": "graph tooling",
            "leidenalg==0.12.0": "Leiden clustering",
            "pyarrow==25.0.0": "Parquet input support",
            "scikit-misc==0.5.2": "Seurat-v3 highly variable genes",
            "tangram-sc==1.0.4": "Tangram benchmark support",
        }
        for requirement, purpose in required_python_packages.items():
            if requirement not in environment_text:
                errors.append(f"environment.yml is missing pinned {requirement} required for {purpose}")
    r_environment = ROOT / "environment-r.yml"
    if not r_environment.is_file():
        errors.append("Missing pinned environment-r.yml for the Linux R runtime")
    else:
        r_environment_text = r_environment.read_text(encoding="utf-8")
        if "r-base=4.4.1" not in r_environment_text:
            errors.append("environment-r.yml must pin R 4.4.1 to match the checked-in renv locks")
        if "  - conda-forge" not in r_environment_text:
            errors.append("environment-r.yml must use conda-forge for the isolated Linux R runtime")
    r_setup = ROOT / "setup_r_runtime.sh"
    if not r_setup.is_file():
        errors.append("Missing setup_r_runtime.sh for the Linux R runtime")
    else:
        r_setup_text = r_setup.read_text(encoding="utf-8")
        if "environment-r.yml" not in r_setup_text or "CONDA_CHANNEL_PRIORITY=strict" not in r_setup_text:
            errors.append("setup_r_runtime.sh must install environment-r.yml with strict channel priority")
    makevars_site = ROOT / "reproducibility" / "Makevars.site"
    if not makevars_site.is_file():
        errors.append("Missing reproducibility/Makevars.site for the locked Arrow C++20 dependency")
    else:
        makevars_text = makevars_site.read_text(encoding="utf-8")
        required_makevars = (
            "CXX20 = x86_64-conda-linux-gnu-c++ -fPIC",
            "CXX20STD = -std=gnu++20",
            "CPPFLAGS += -I$(TRANSGCN_R_PREFIX)/include/freetype2",
        )
        if any(setting not in makevars_text for setting in required_makevars):
            errors.append("reproducibility/Makevars.site must expose the pinned C++20/PIC compiler and Conda FreeType headers")
    if r_setup.is_file():
        r_setup_text = r_setup.read_text(encoding="utf-8")
        if "LIBARROW_BINARY=linux-x86_64" not in r_setup_text or "LIBARROW_BUILD=false" not in r_setup_text:
            errors.append("setup_r_runtime.sh must select Arrow's pinned Linux x86_64 library without source-build fallback")
    analysis_requirements = ROOT / "analyses" / "requirements.txt"
    if not analysis_requirements.is_file():
        errors.append("Missing analyses/requirements.txt")
    elif "scikit-misc==0.5.2" not in analysis_requirements.read_text(encoding="utf-8"):
        errors.append("analyses/requirements.txt is missing pinned scikit-misc required by Seurat-v3 HVGs")

    audit_checkpoint_inventory(ROOT, errors, checked["checkpoint_inventory"], verify_checkpoint_predictions)

    required_assets = (
        "environment-r.yml",
        "setup_r_runtime.sh",
        "reproducibility/Makevars.site",
        "analyses/code/figure2/rebuild_figure2_abc.py",
        "analyses/code/figure2/rebuild_figure2_dg.py",
        "analyses/code/figure2/replot_figure2_inverse_rmad.py",
        "analyses/tests/test_figure2_abc_metrics.py",
        "analyses/tests/test_figure2_dg_smoke.py",
        "analyses/tests/test_figure2_network_metrics.py",
        "analyses/code/figure3/recompute_figure3_metrics.py",
        "analyses/data/manuscript_predictions/README.md",
        "analyses/data/manuscript_predictions/DATA_PROVENANCE.csv",
        "analyses/data/manuscript_predictions/figure3_manifest.csv",
        "analyses/data/manuscript_predictions/figure3_recall_gene_manifest.csv",
        "analyses/data/manuscript_predictions/figure3_rmse_pathway_manifest.csv",
        "analyses/tests/test_figure3_metrics.py",
        "analyses/code/figure4/build_knn_distance_bench.py",
        "analyses/data/manuscript_predictions/figure4g_manifest.csv",
        "analyses/tests/test_figure4g_builder.py",
        "analyses/code/figure5/build_figure5_variance_metrics.py",
        "analyses/data/manuscript_predictions/figure5_variance_manifest.csv",
        "analyses/code/figure5/run_figure5_end_to_end.py",
        "analyses/tests/test_figure5_variance_metrics.py",
        "analyses/tests/test_source_manifest.py",
        "analyses/code/figure6/rerun_figure5_6.py",
        "analyses/code/figure6/run_figure6_end_to_end.py",
        "analyses/code/figure6/assemble_figure6.py",
        "analyses/data/figure6/inputs/figure6_input_manifest.csv",
        "analyses/data/figure6/README.md",
        "analyses/tests/test_figure6_runner.py",
        "analyses/code/figure7/rebuild_tissue_networks.py",
        "analyses/code/figure7/run_figure7_end_to_end.py",
        "analyses/code/figure7/compare_scrna_marker_overlap.py",
        "analyses/code/figure7/run_7b_go_marker_comparison.py",
        "analyses/code/figure7/go_enrichment_7b.R",
        "analyses/code/figure7/build_marker_reference_h5ads.py",
        "analyses/data/figure7/README.md",
        "analyses/data/figure7/VALIDATION.md",
        "analyses/data/figure7/SHA256SUMS.txt",
        "analyses/tests/test_figure7c_networks.py",
        "analyses/tests/test_figure7ab_pipeline.py",
        "analyses/code/figure8/sensitivity_common.py",
        "analyses/code/figure8/run_masking_sensitivity.py",
        "analyses/code/figure8/run_neighborhood_sensitivity.py",
        "analyses/code/figure8/assemble_figure8.py",
        "analyses/code/figure8/run_figure8_end_to_end.py",
        "analyses/tests/test_figure8_sensitivity.py",
        "reproducibility/source_manifest.py",
        "reproducibility/run_transgcn.py",
        "analyses/requirements.txt",
        "benchmark/BENCHMARK_RUN_INDEX.tsv",
        "benchmark/run_study_benchmarks.py",
        "benchmark/tests/test_run_study_benchmarks.py",
        "benchmark/README.md",
        "reproducibility/MANUSCRIPT_FIGURE_MAP.tsv",
        "reproducibility/PANEL_RUN_INDEX.tsv",
        "reproducibility/DEPENDENCY_PROFILES.tsv",
        "reproducibility/CHECKPOINT_INVENTORY.tsv",
        "tools/tests/test_checkpoint_inventory.py",
        "benchmark/BENCHMARK_RUN_INDEX.tsv",
        "tools/package_manuscript_predictions.py",
    )
    figure_map_text = (ROOT / "reproducibility" / "MANUSCRIPT_FIGURE_MAP.tsv").read_text(encoding="utf-8") if (ROOT / "reproducibility" / "MANUSCRIPT_FIGURE_MAP.tsv").is_file() else ""
    for relative in required_assets:
        checked["reproducibility_assets"].append(relative)
        if not (ROOT / relative).is_file():
            errors.append(f"Missing required reproducibility asset: {relative}")
        if relative.startswith(("analyses/code/figure2/", "analyses/code/figure3/recompute_figure3_metrics.py", "analyses/code/figure4/build_knn_distance_bench.py", "analyses/code/figure5/", "analyses/code/figure6/", "analyses/code/figure7/rebuild_tissue_networks.py", "analyses/code/figure7/run_figure7_end_to_end.py", "analyses/code/figure8/run_figure8_end_to_end.py", "analyses/code/figure8/assemble_figure8.py")) and Path(relative).name not in figure_map_text:
            errors.append(f"Figure map does not reference portable analysis asset: {relative}")
    if not (ROOT / "reference" / "Transgcn - untracked.pdf").is_file():
        errors.append("Missing reference manuscript PDF")
    if not (ROOT / "reference" / "supplementary_table1.xlsx").is_file():
        errors.append("Missing source Supplementary Table 1 workbook")
    if len(workflow_files) < 7:
        warnings.append(f"Found {len(workflow_files)} tissue workflow configs; expected seven manuscript contexts")
    return errors, warnings, checked


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json-out", type=Path, help="Optional path for a machine-readable audit report.")
    parser.add_argument("--verify-edge-checksums", action="store_true", help="Hash the bundled edge matrices (about 8 GB total) and compare with SHA256SUMS.txt.")
    parser.add_argument(
        "--verify-manuscript-data-checksums",
        action="store_true",
        help="Hash every bundled manuscript prediction/intermediate input (about 6.5 GB) against DATA_PROVENANCE.csv.",
    )
    parser.add_argument(
        "--verify-figure6-checksums",
        action="store_true",
        help="Hash the eight Figure 6 source/prediction H5ADs (about 1.7 GB) against their input manifest.",
    )
    parser.add_argument(
        "--verify-checkpoint-prediction-checksums",
        action="store_true",
        help="Hash the 14 bundled TransGCN prediction CSVs (about 1.26 GB) against the source-workspace digests in CHECKPOINT_INVENTORY.tsv.",
    )
    args = parser.parse_args()
    errors, warnings, checked = audit(
        verify_edges=args.verify_edge_checksums,
        verify_manuscript_data=args.verify_manuscript_data_checksums,
        verify_figure6=args.verify_figure6_checksums,
        verify_checkpoint_predictions=args.verify_checkpoint_prediction_checksums,
    )
    report = {
        "package_root": ".",
        "package_root_basis": "directory containing tools/validate_reproducibility.py",
        "status": "fail" if errors else ("pass_with_warnings" if warnings else "pass"),
        "error_count": len(errors),
        "warning_count": len(warnings),
        "errors": errors,
        "warnings": warnings,
        "checked": checked,
    }
    print(json.dumps(report, indent=2))
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
