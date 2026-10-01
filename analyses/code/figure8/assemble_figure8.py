#!/usr/bin/env python3
"""Assemble the separately reproducible Figure 8A and 8B plots as a manuscript figure."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.image as mpimg


def compose(masking_plot: Path, neighborhood_plot: Path, output_stem: Path) -> tuple[Path, Path]:
    masking_path = masking_plot.expanduser().resolve()
    neighborhood_path = neighborhood_plot.expanduser().resolve()
    for path in (masking_path, neighborhood_path):
        if not path.is_file():
            raise FileNotFoundError(f"Figure 8 panel image is missing: {path}")

    masking = mpimg.imread(masking_path)
    neighborhood = mpimg.imread(neighborhood_path)
    if masking.ndim not in (2, 3) or neighborhood.ndim not in (2, 3):
        raise ValueError("Figure 8 panel inputs must be readable raster images.")
    masking_ratio = masking.shape[1] / masking.shape[0]
    neighborhood_ratio = neighborhood.shape[1] / neighborhood.shape[0]
    if abs(masking_ratio - neighborhood_ratio) > 0.02:
        raise ValueError(
            "Figure 8A and 8B images have incompatible aspect ratios: "
            f"{masking_ratio:.3f} vs {neighborhood_ratio:.3f}."
        )

    output = output_stem.expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    png_path = output.with_suffix(".png")
    pdf_path = output.with_suffix(".pdf")
    figure = plt.figure(figsize=(7.45, 10.3), facecolor="white")
    axes = (
        figure.add_axes((0.045, 0.515, 0.945, 0.47)),
        figure.add_axes((0.045, 0.025, 0.945, 0.47)),
    )
    for axis, image in zip(axes, (masking, neighborhood)):
        axis.imshow(image)
        axis.set_axis_off()
    figure.text(0.008, 0.982, "A", ha="left", va="top", fontsize=15, fontweight="bold")
    figure.text(0.008, 0.492, "B", ha="left", va="top", fontsize=15, fontweight="bold")
    figure.savefig(png_path, dpi=300, facecolor="white")
    figure.savefig(pdf_path, facecolor="white")
    plt.close(figure)
    return png_path, pdf_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--masking-plot", required=True, type=Path)
    parser.add_argument("--neighborhood-plot", required=True, type=Path)
    parser.add_argument("--output-stem", required=True, type=Path)
    args = parser.parse_args(argv)
    png_path, pdf_path = compose(args.masking_plot, args.neighborhood_plot, args.output_stem)
    print(f"Saved assembled Figure 8 PNG: {png_path}")
    print(f"Saved assembled Figure 8 PDF: {pdf_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
