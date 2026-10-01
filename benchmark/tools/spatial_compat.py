from __future__ import annotations

import numpy as np
import pandas as pd


COORD_CANDIDATES = (
    ("x_coord", "y_coord"),
    ("spatial_x", "spatial_y"),
    ("x_centroid", "y_centroid"),
    ("pxl_col_in_fullres", "pxl_row_in_fullres"),
)

SAMPLE_CANDIDATES = (
    "sample",
    "library_id",
    "slide",
    "section",
    "fov",
    "field_of_view",
    "batch",
    "study",
    "tissue",
    "tissue_simple",
)


def _candidate_coords(adata):
    for x_col, y_col in COORD_CANDIDATES:
        if x_col in adata.obs and y_col in adata.obs:
            yield f"obs['{x_col}'], obs['{y_col}']", np.asarray(adata.obs[[x_col, y_col]], dtype=float)
    if "spatial" in adata.obsm:
        yield "obsm['spatial']", np.asarray(adata.obsm["spatial"][:, :2], dtype=float)


def spatial_valid_mask(coords):
    return np.isfinite(coords).all(axis=1)


def find_spatial_coords(adata, label: str = "AnnData", require_complete: bool = True):
    first_error = None
    first_candidate = None

    for source, coords in _candidate_coords(adata):
        if first_candidate is None:
            first_candidate = (source, coords)
        if coords.shape != (adata.n_obs, 2):
            first_error = f"{label} {source} has shape {coords.shape}, expected ({adata.n_obs}, 2)."
            continue
        missing = ~spatial_valid_mask(coords)
        if missing.any():
            first_error = f"{label} {source} has {int(missing.sum())} rows with missing/non-finite coordinates."
            continue
        return source, coords

    if first_candidate is not None and not require_complete:
        return first_candidate

    if first_error is not None:
        raise ValueError(first_error)

    raise ValueError(
        f"{label} has no spatial coordinates. Expected obs['x_coord']/obs['y_coord'] "
        "or a known fallback coordinate pair plus obsm['spatial']."
    )


def ensure_spatial_format(adata, label: str = "AnnData", write: bool = True):
    """Require or create the pipeline-standard x_coord/y_coord/obsm['spatial'] fields."""
    source, coords = find_spatial_coords(adata, label=label, require_complete=True)

    if write:
        adata.obs["x_coord"] = coords[:, 0]
        adata.obs["y_coord"] = coords[:, 1]
        adata.obsm["spatial"] = coords.astype(np.float32)

    return source, coords


def drop_invalid_spatial_rows(adata, label: str = "AnnData"):
    """Return an AnnData with invalid spatial-coordinate rows removed, then standardize coordinates."""
    source, coords = find_spatial_coords(adata, label=label, require_complete=False)
    if coords.shape != (adata.n_obs, 2):
        raise ValueError(f"{label} {source} has shape {coords.shape}, expected ({adata.n_obs}, 2).")

    valid = spatial_valid_mask(coords)
    n_bad = int((~valid).sum())
    if n_bad:
        print(f"{label}: dropping {n_bad} rows with missing/non-finite spatial coordinates from {source}", flush=True)
        adata = adata[valid, :].copy()
        coords = coords[valid]

    adata.obs["x_coord"] = coords[:, 0]
    adata.obs["y_coord"] = coords[:, 1]
    adata.obsm["spatial"] = coords.astype(np.float32)
    return adata, source


def ensure_sample_groups(adata, label: str = "AnnData", sample_key: str | None = None, write: bool = True):
    """Require or infer obs['sample'] so spatial neighborhoods do not cross samples."""
    source = None

    if sample_key:
        keys = [key.strip() for key in sample_key.split(",") if key.strip()]
        missing = [key for key in keys if key not in adata.obs]
        if missing:
            raise ValueError(f"{label} is missing requested sample_key columns: {missing}")
        parts = [adata.obs[key].astype(object).where(adata.obs[key].notna(), "missing").astype(str) for key in keys]
        groups = parts[0]
        for part in parts[1:]:
            groups = groups + "_" + part
        source = "obs[" + ", ".join(repr(key) for key in keys) + "]"
    elif "sample" in adata.obs and adata.obs["sample"].nunique(dropna=False) > 0:
        groups = adata.obs["sample"].astype(object).where(adata.obs["sample"].notna(), "missing").astype(str)
        source = "obs['sample']"
    else:
        groups = None
        for key in SAMPLE_CANDIDATES:
            if key in adata.obs and adata.obs[key].nunique(dropna=False) > 1:
                groups = adata.obs[key].astype(object).where(adata.obs[key].notna(), "missing").astype(str)
                source = f"obs['{key}']"
                break
        if groups is None:
            groups = pd.Series("sample_1", index=adata.obs_names, dtype=object)
            source = "single fallback sample"

    groups = pd.Series(groups, index=adata.obs_names, dtype=object).where(pd.notna(groups), "missing").astype(str)
    if write:
        adata.obs["sample"] = groups.to_numpy(dtype=object)

    counts = groups.value_counts(dropna=False)
    if counts.empty:
        raise ValueError(f"{label} has no rows for sample grouping.")

    print(
        f"{label}: sample groups from {source}; n_groups={len(counts)}; "
        f"min={int(counts.min())}; max={int(counts.max())}",
        flush=True,
    )
    return source, groups
