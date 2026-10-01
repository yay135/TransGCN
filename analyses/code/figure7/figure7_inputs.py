"""Shared package-relative input registry for Figures 7A and 7B."""

from __future__ import annotations

from pathlib import Path


PACKAGE_ROOT = Path(__file__).resolve().parents[3]
INTERMEDIATE_ROOT = PACKAGE_ROOT / "analyses" / "data" / "figure7" / "manuscript_intermediates"
DEFAULT_REFERENCE_ROOT = PACKAGE_ROOT / "analyses" / "outputs" / "figure7" / "reference_h5ads"

DATASET_SPECS = (
    {
        "tissue": "skin_melanoma",
        "reference_filename": "GSE72056_reference.h5ad",
        "label": "cell_type",
        "intermediate_directory": "skin_melanoma",
        "catalogue_rows": [13, 14],
        "reference_source_files": [
            "data/original/marker_references/GSE72056/GSE72056_melanoma_single_cell_revised_v2.txt"
        ],
    },
    {
        "tissue": "ovarian_cancer",
        "reference_filename": "GSE165897_reference.h5ad",
        "label": "cell_subtype",
        "intermediate_directory": "ovarian_cancer",
        "catalogue_rows": [17, 25],
        "reference_source_files": [
            "data/original/marker_references/GSE165897/GSE165897_UMIcounts_HGSOC.tsv",
            "data/original/marker_references/GSE165897/GSE165897_cellInfo_HGSOC.tsv",
        ],
    },
    {
        "tissue": "colorectal_cancer",
        "reference_filename": "GSE132465_reference.h5ad",
        "label": "Cell_subtype",
        "intermediate_directory": "colorectal_cancer",
        "catalogue_rows": [9, 26],
        "reference_source_files": [
            "data/original/marker_references/GSE132465/GSE132465_GEO_processed_CRC_10X_raw_UMI_count_matrix.txt",
            "data/original/marker_references/GSE132465/GSE132465_GEO_processed_CRC_10X_cell_annotation.txt",
        ],
    },
)


def resolve_datasets(
    reference_dir: Path | None = None,
    intermediate_root: Path | None = None,
    tissues: list[str] | None = None,
    package_root: Path = PACKAGE_ROOT,
) -> list[dict]:
    """Resolve the six frozen model H5ADs and freshly prepared scRNA references."""
    package_root = package_root.resolve()
    reference_dir = (reference_dir or DEFAULT_REFERENCE_ROOT).resolve()
    intermediate_root = (intermediate_root or INTERMEDIATE_ROOT).resolve()
    selected = set(tissues) if tissues else {item["tissue"] for item in DATASET_SPECS}
    unknown = selected.difference(item["tissue"] for item in DATASET_SPECS)
    if unknown:
        raise ValueError(f"Unknown Figure 7 tissue(s): {sorted(unknown)}")

    datasets = []
    for spec in DATASET_SPECS:
        if spec["tissue"] not in selected:
            continue
        directory = intermediate_root / spec["intermediate_directory"]
        item = dict(spec)
        item["reference"] = reference_dir / spec["reference_filename"]
        item["observed"] = directory / "observed_xenium.h5ad"
        item["imputed"] = directory / "imputed_transgcn.h5ad"
        item["reference_sources"] = [package_root / path for path in spec["reference_source_files"]]
        datasets.append(item)
    return datasets


def package_relative(path: Path, package_root: Path = PACKAGE_ROOT) -> str:
    resolved = path.resolve()
    try:
        return resolved.relative_to(package_root.resolve()).as_posix()
    except ValueError:
        return str(resolved)


def analyses_r_environment(package_root: Path = PACKAGE_ROOT) -> dict[str, str]:
    """Select the analyses renv project for R processes launched from nested paths."""
    project = (package_root / "analyses").resolve()
    return {
        "RENV_PROJECT": str(project),
        "R_PROFILE_USER": str(project / ".Rprofile"),
    }
