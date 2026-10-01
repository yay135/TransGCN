"""Shared package paths and provenance helpers for Figure 8 sensitivity runs."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import sys
from typing import Any


ROOT = Path(__file__).resolve().parents[3]
WORKFLOWS = ROOT / "workflows"
TISSUE_SLUGS = {
    "brain_normal": "brain",
    "breast_cancer": "breast",
    "colon_cancer": "colon",
    "lung_normal": "lung",
    "ovarian_cancer": "ovarian",
    "prostate_normal": "prostate",
    "skin_cancer": "skin",
}
PLATFORM_LABELS = {"xenium": "Xenium", "visium": "Visium HD"}


def workflow_names() -> list[str]:
    return sorted(path.stem for path in WORKFLOWS.glob("*.json"))


def load_workflow(workflow: str) -> tuple[dict[str, Any], Path]:
    if workflow not in workflow_names():
        raise ValueError(f"Unknown workflow {workflow!r}; choose from {workflow_names()}.")
    path = WORKFLOWS / f"{workflow}.json"
    return json.loads(path.read_text(encoding="utf-8")), path


def spatial_input(workflow: str, platform: str) -> Path:
    if platform not in {"xenium", "visium"}:
        raise ValueError("platform must be 'xenium' or 'visium'.")
    config, _ = load_workflow(workflow)
    path = (WORKFLOWS / config["prepared_inputs"][platform]).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Prepared spatial input is missing: {path}")
    return path


def tissue_slug(workflow: str) -> str:
    return TISSUE_SLUGS.get(workflow, workflow)


def tissue_label(workflow: str) -> str:
    """Return the lowercase manuscript label used by the frozen Figure 8B table."""
    return workflow.replace("_", " ").lower()


def display_path(path: Path) -> str:
    resolved = path.resolve()
    try:
        return resolved.relative_to(ROOT).as_posix()
    except ValueError:
        return str(resolved)


def file_record(path: Path, hash_file: bool = False) -> dict[str, Any]:
    resolved = path.resolve()
    record: dict[str, Any] = {
        "path": display_path(resolved),
        "size_bytes": resolved.stat().st_size,
    }
    if hash_file:
        digest = hashlib.sha256()
        with resolved.open("rb") as handle:
            for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
                digest.update(chunk)
        record["sha256"] = digest.hexdigest()
    return record


def write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def runtime_record() -> dict[str, Any]:
    record: dict[str, Any] = {
        "python": sys.version,
        "platform": platform.platform(),
        "machine": platform.machine(),
    }
    try:
        import numpy as np

        record["numpy"] = np.__version__
    except Exception as error:  # pragma: no cover - defensive metadata only
        record["numpy_error"] = f"{type(error).__name__}: {error}"
    try:
        import torch

        record["torch"] = torch.__version__
        record["torch_cuda_runtime"] = torch.version.cuda
        record["cuda_available"] = bool(torch.cuda.is_available())
        if torch.cuda.is_available():
            record["cuda_devices"] = [
                torch.cuda.get_device_name(index)
                for index in range(torch.cuda.device_count())
            ]
    except Exception as error:  # pragma: no cover - defensive metadata only
        record["torch_error"] = f"{type(error).__name__}: {error}"
    return record


def resolve_model_directory(model_dir: Path) -> Path:
    """Accept a benchmark artifact folder or its reproducibility run folder."""
    candidate = model_dir.expanduser().resolve()
    metadata_path = candidate if candidate.name == "run_metadata.json" else candidate / "run_metadata.json"
    if metadata_path.is_file() and not (candidate / "spatial_set_transformer.pt").is_file():
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        artifact = metadata.get("model_artifact_dir")
        if not artifact:
            raise FileNotFoundError(
                f"{metadata_path} does not record a successful model_artifact_dir."
            )
        artifact_path = Path(artifact)
        candidate = artifact_path if artifact_path.is_absolute() else (ROOT / artifact_path).resolve()
    if not candidate.is_dir():
        raise FileNotFoundError(f"Model artifact directory does not exist: {candidate}")
    return candidate


def one_model_file(model_dir: Path, name: str, pattern: str | None = None) -> Path:
    if name in {"spatial_set_transformer.pt", "gene_edge_index.pt"}:
        matches = [model_dir / name] if (model_dir / name).is_file() else []
    else:
        matches = sorted(model_dir.glob(pattern or name))
    if len(matches) != 1:
        raise FileNotFoundError(
            f"Expected exactly one {name} in {model_dir}; found {len(matches)}."
        )
    return matches[0].resolve()


def resolve_model_files(model_dir: Path) -> tuple[Path, dict[str, Path]]:
    resolved_dir = resolve_model_directory(model_dir)
    files = {
        "model": one_model_file(resolved_dir, "spatial_set_transformer.pt"),
        "predictor": one_model_file(resolved_dir, "predictor", "*.predictor.h5ad"),
        "predicted": one_model_file(resolved_dir, "predicted", "*.predicted.h5ad"),
        "edge": one_model_file(resolved_dir, "gene_edge_index.pt"),
    }
    return resolved_dir, files


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")
