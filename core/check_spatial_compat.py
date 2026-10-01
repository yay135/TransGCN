import argparse
from pathlib import Path

import anndata as ad

from spatial_compat import ensure_sample_groups, ensure_spatial_format, find_spatial_coords, spatial_valid_mask

try:
    ad.settings.allow_write_nullable_strings = True
except AttributeError:
    pass


parser = argparse.ArgumentParser(description="Check/fix AnnData spatial coordinate compatibility.")
parser.add_argument("h5ad", nargs="+", help="One or more h5ad files to check.")
parser.add_argument("--fix", action="store_true", help="Write x_coord/y_coord and obsm['spatial'] back to each file.")
parser.add_argument("--drop-missing", action="store_true", help="With --fix, drop rows with missing/non-finite coordinates.")
parser.add_argument("--sample-key", "--sample_key", default=None, help="Optional obs column or comma-separated columns used to write obs['sample'].")
args = parser.parse_args()

for h5ad in args.h5ad:
    path = Path(h5ad)
    adata = ad.read_h5ad(path)
    if args.fix and args.drop_missing:
        source, coords = find_spatial_coords(adata, label=str(path), require_complete=False)
        valid = spatial_valid_mask(coords)
        if not valid.all():
            adata = adata[valid, :].copy()
            coords = coords[valid]
        adata.obs["x_coord"] = coords[:, 0]
        adata.obs["y_coord"] = coords[:, 1]
        adata.obsm["spatial"] = coords.astype("float32")
    else:
        source, coords = ensure_spatial_format(adata, label=str(path), write=args.fix)
    sample_source, groups = ensure_sample_groups(adata, label=str(path), sample_key=args.sample_key, write=args.fix)
    print(f"OK {path}: {adata.n_obs} rows, spatial_source={source}, sample_source={sample_source}")
    if args.fix:
        adata.write_h5ad(path, compression="gzip")
        print(f"fixed {path}: wrote obs['x_coord'], obs['y_coord'], obs['sample'], obsm['spatial']")
