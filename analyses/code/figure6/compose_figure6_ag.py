"""Compose Figure 6 Leiden/UMAP clustering results.

By default this includes the newly generated PASTA panel immediately before
TransGCN. Use
``--without-pasta`` to reproduce the original A-G composite.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from compose_figure6_grid import compose_grid


PANELS = (
    ("A", "pred_hvgs_mnn.csv.conformed__tissue_leiden_umap.png"),
    ("B", "pred_hvgs_graphst.csv.conformed__tissue_leiden_umap.png"),
    ("C", "pred_hvgs_tangram.csv.conformed__tissue_leiden_umap.png"),
    ("D", "pred_hvgs_stplus.csv.conformed__tissue_leiden_umap.png"),
    ("E", "pred_hvgs_seurat.csv.conformed__tissue_leiden_umap.png"),
    ("F", "pred_selected_genes_transgcn_extend_.._GSE205506_Xenium_V1_hColon_Cancer_Base_FFPE_outs.h5ad__tissue_leiden_umap.png"),
    ("G", "Xenium_V1_hColon_Cancer_Base_FFPE_outs__tissue_leiden_umap.png"),
)
PASTA_PANEL = ("F", "pred_hvgs_pasta.csv.conformed__tissue_leiden_umap.png")
PANELS_WITH_PASTA = (
    *PANELS[:5],
    PASTA_PANEL,
    ("G", PANELS[5][1]),
    ("H", PANELS[6][1]),
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path,
                        default=Path(__file__).resolve().parent / "leiden_benchmarks",
                        help="Directory containing the UMAP panel PNGs")
    parser.add_argument("--output", type=Path,
                        default=None,
                        help="Output composite PNG")
    parser.add_argument("--without-pasta", action="store_true",
                        help="Exclude PASTA and reproduce the original A-G composite")
    parser.add_argument("--columns", type=int, default=4)
    parser.add_argument("--gutter", type=int, default=24)
    parser.add_argument("--label-size", type=int, default=68)
    args = parser.parse_args()
    panels = PANELS if args.without_pasta else PANELS_WITH_PASTA
    output = args.output or (Path(__file__).resolve().parent /
                             ("figure6_A_G_leiden_umap.png" if args.without_pasta
                              else "figure6_A_H_leiden_umap.png"))
    compose_grid(panels, args.input_dir, output, columns=args.columns,
                 gutter=args.gutter, label_size=args.label_size)


if __name__ == "__main__":
    main()
