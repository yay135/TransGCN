"""Build a deterministic SHA-256 snapshot of code and study configuration."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
SOURCE_DIRECTORIES = (
    "core",
    "preprocess",
    "reproducibility",
    "workflows",
    "experiments",
    "benchmark",
    "analyses/code",
    "tools",
)
SOURCE_SUFFIXES = {".py", ".r", ".sh", ".json", ".yml", ".yaml", ".toml"}
SOURCE_FILES = (
    "README.md",
    "environment.yml",
    "environment-r.yml",
    "setup_linux.sh",
    "setup_r_runtime.sh",
    "reproducibility/Makevars.site",
    "reference/transgcn_311_environment.yml",
    "data/S1_CROSSWALK.tsv",
    "reproducibility/MANUSCRIPT_FIGURE_MAP.tsv",
    "reproducibility/PANEL_RUN_INDEX.tsv",
    "reproducibility/DEPENDENCY_PROFILES.tsv",
    "reproducibility/VALIDATION_RECORD.md",
    "reproducibility/README.md",
    "analyses/README.md",
    "analyses/environment-figure6-windows-stack.yml",
    "analyses/requirements.txt",
    "analyses/R-packages.txt",
    "analyses/renv.lock",
    "analyses/.Rprofile",
    "analyses/renv/activate.R",
    "analyses/renv/settings.json",
    "analyses/code/figure7/marker_gene_celltype_increase.csv",
    "benchmark/README.md",
    "benchmark/R-packages.txt",
    "benchmark/BENCHMARK_RUN_INDEX.tsv",
    "benchmark/renv.lock",
    "benchmark/.Rprofile",
    "benchmark/renv/activate.R",
    "benchmark/renv/settings.json",
)
EXCLUDED_PARTS = {".git", ".conda", ".venv", "__pycache__", "outputs", "runs", "tmp"}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_source_manifest(root: Path = PACKAGE_ROOT) -> dict[str, Any]:
    """Hash reproducibility-critical source/config files without hashing datasets."""
    root = root.resolve()
    candidates: set[Path] = set()
    for relative in SOURCE_FILES:
        path = root / relative
        if path.is_file():
            candidates.add(path)

    for relative in SOURCE_DIRECTORIES:
        directory = root / relative
        if not directory.is_dir():
            continue
        for path in directory.rglob("*"):
            relative_parts = path.relative_to(root).parts
            if (
                path.is_file()
                and path.suffix.lower() in SOURCE_SUFFIXES
                and not EXCLUDED_PARTS.intersection(relative_parts)
            ):
                candidates.add(path)

    entries = []
    for path in sorted(candidates, key=lambda item: item.relative_to(root).as_posix()):
        resolved = path.resolve()
        if not resolved.is_relative_to(root):
            raise ValueError(f"Source file resolves outside package root: {path}")
        entries.append(
            {
                "path": resolved.relative_to(root).as_posix(),
                "size_bytes": resolved.stat().st_size,
                "sha256": _sha256(resolved),
            }
        )

    tree_digest = hashlib.sha256()
    for entry in entries:
        tree_digest.update(f"{entry['path']}\t{entry['sha256']}\n".encode("utf-8"))
    return {
        "algorithm": "sha256",
        "file_count": len(entries),
        "tree_sha256": tree_digest.hexdigest(),
        "files": entries,
    }
