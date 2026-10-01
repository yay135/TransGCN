"""Assemble Figure 6 with continuous A-R labels, including statistics."""

from __future__ import annotations

import argparse
import os
import tempfile
from pathlib import Path

from PIL import Image, ImageDraw

from compose_figure6_ag import PANELS_WITH_PASTA
from compose_figure6_grid import _load_font
from compose_figure6_io import PANELS_WITH_PASTA as SPATIAL_PANELS_WITH_PASTA


PLOT_DIR = Path(__file__).resolve().parent


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--leiden-dir",
        type=Path,
        default=PLOT_DIR / "leiden_benchmarks",
        help="Directory containing the UMAP panel images and cluster plot",
    )
    parser.add_argument(
        "--spatial-dir",
        type=Path,
        default=PLOT_DIR / "figs_tissue",
        help="Directory containing the spatial panel images and ARI plot",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PLOT_DIR / "figure6_A_R_with_stats.png",
        help="Final assembled Figure 6 PNG",
    )
    parser.add_argument(
        "--ari-plot",
        type=Path,
        default=None,
        help="Optional regenerated ARI panel; defaults to spatial-dir/ari_vs_original_xenium.png",
    )
    parser.add_argument(
        "--cluster-count-plot",
        type=Path,
        default=None,
        help="Optional regenerated cluster-count panel; defaults to leiden-dir/n_clusters_bar.png",
    )
    parser.add_argument(
        "--umap-panels", nargs=8, default=[filename for _, filename in PANELS_WITH_PASTA],
        metavar="PNG", help="Eight UMAP panel filenames in manuscript order",
    )
    parser.add_argument(
        "--spatial-panels", nargs=8, default=[filename for _, filename in SPATIAL_PANELS_WITH_PASTA],
        metavar="PNG", help="Eight spatial panel filenames in manuscript order",
    )
    parser.add_argument("--gutter", type=int, default=24)
    args = parser.parse_args()

    umap_files = args.umap_panels
    spatial_files = args.spatial_panels
    rows = [
        [(label, args.leiden_dir / filename) for label, filename in zip("ABCD", umap_files[:4])],
        [
            *[(label, args.leiden_dir / filename) for label, filename in zip("EFGH", umap_files[4:])],
            ("I", args.cluster_count_plot or args.leiden_dir / "n_clusters_bar.png"),
        ],
        [(label, args.spatial_dir / filename) for label, filename in zip("JKLM", spatial_files[:4])],
        [
            *[(label, args.spatial_dir / filename) for label, filename in zip("NOPQ", spatial_files[4:])],
            ("R", args.ari_plot or args.spatial_dir / "ari_vs_original_xenium.png"),
        ],
    ]

    paths = [path for row in rows for _, path in row]
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing Figure 6 input(s):\n" + "\n".join(missing))

    images = [[(label, Image.open(path).convert("RGB")) for label, path in row] for row in rows]
    cell_width = max(image.width for row in images for _, image in row)
    cell_height = max(image.height for row in images for _, image in row)
    columns = max(len(row) for row in images)
    canvas_width = columns * cell_width + (columns + 1) * args.gutter
    canvas_height = len(images) * cell_height + (len(images) + 1) * args.gutter
    canvas = Image.new("RGB", (canvas_width, canvas_height), "white")
    draw = ImageDraw.Draw(canvas)
    font = _load_font(68)

    for row_index, row in enumerate(images):
        row_width = len(row) * cell_width + (len(row) + 1) * args.gutter
        x0 = (canvas_width - row_width) // 2 + args.gutter
        y = args.gutter + row_index * (cell_height + args.gutter)
        for column, (label, image) in enumerate(row):
            x = x0 + column * (cell_width + args.gutter)
            canvas.paste(
                image,
                (x + (cell_width - image.width) // 2,
                 y + (cell_height - image.height) // 2),
            )
            draw.text((x + 16, y + 12), label, fill="black", font=font)

    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(
        prefix=f"{output.stem}.", suffix=".png", dir=str(output.parent)
    )
    os.close(fd)
    try:
        canvas.save(temporary_name, format="PNG", dpi=(300, 300), optimize=True)
        os.replace(temporary_name, str(output))
    finally:
        if os.path.exists(temporary_name):
            os.unlink(temporary_name)
    print(f"Saved {output} ({canvas.width}x{canvas.height}px)")


if __name__ == "__main__":
    main()
