"""Rebuild Figure 4D-E from the included per-gene recall outputs.

The recall tables are produced by the Figure 3 benchmark-metric analysis. This
script summarizes TransGCN recall at the three manuscript thresholds and
renders one heatmap for each spatial platform.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


ANALYSES_ROOT = Path(__file__).resolve().parents[2]
TISSUE_ORDER = (
    "All tissues",
    "Ovarian Cancer",
    "Lung Normal",
    "Colon Cancer",
    "Breast Cancer",
    "Skin Cancer",
    "Prostate Normal",
    "Brain Normal",
)
THRESHOLDS = (0.60, 0.90, 0.95)
PLATFORMS = {
    "xenium": "Xenium",
    "visium": "Visium HD",
}


def summarize_platform(path: Path, platform: str) -> pd.DataFrame:
    values = pd.read_csv(path)
    required = {"tissue", "model", "gene", "recall"}
    missing = required.difference(values.columns)
    if missing:
        raise ValueError(f"{path} is missing required columns: {sorted(missing)}")

    transgcn = values.loc[values["model"].astype(str).str.casefold() == "transgcn"].copy()
    if transgcn.empty:
        raise ValueError(f"No TransGCN rows found in {path}")
    transgcn["recall"] = pd.to_numeric(transgcn["recall"], errors="coerce")
    transgcn = transgcn.dropna(subset=["tissue", "gene", "recall"])

    observed = set(transgcn["tissue"].astype(str))
    missing_tissues = set(TISSUE_ORDER).difference(observed)
    if missing_tissues:
        raise ValueError(f"{path} is missing tissue summaries: {sorted(missing_tissues)}")

    rows: list[dict[str, object]] = []
    for tissue in TISSUE_ORDER:
        tissue_values = transgcn.loc[transgcn["tissue"].astype(str) == tissue, "recall"]
        if tissue_values.empty:
            raise ValueError(f"No TransGCN recall values for {tissue} in {path}")
        row: dict[str, object] = {"platform": platform, "tissue": tissue, "n_genes": len(tissue_values)}
        for threshold in THRESHOLDS:
            row[f"above_{threshold:.2f}"] = float((tissue_values > threshold).mean() * 100)
        rows.append(row)
    return pd.DataFrame(rows)


def plot_platform(summary: pd.DataFrame, platform: str, output_dir: Path) -> None:
    import matplotlib.pyplot as plt

    columns = [f"above_{threshold:.2f}" for threshold in THRESHOLDS]
    matrix = summary.set_index("tissue").loc[list(TISSUE_ORDER), columns].to_numpy()

    fig, ax = plt.subplots(figsize=(4.5, 5.1), constrained_layout=True)
    image = ax.imshow(matrix, cmap="Blues", vmin=0, vmax=100, aspect="auto")
    ax.set_xticks(np.arange(len(THRESHOLDS)), [f"> {t:.2f}" for t in THRESHOLDS], rotation=35, ha="right")
    ax.set_yticks(np.arange(len(TISSUE_ORDER)), TISSUE_ORDER)
    ax.set_xlabel("Recall threshold")
    ax.set_ylabel("Tissue")
    ax.set_title(f"Gene recall distribution by tissue ({platform})\n% genes above recall thresholds")
    ax.set_xticks(np.arange(-0.5, len(THRESHOLDS), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(TISSUE_ORDER), 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=2)
    ax.tick_params(which="minor", bottom=False, left=False)
    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            color = "white" if matrix[row, column] >= 55 else "#202020"
            ax.text(column, row, f"{matrix[row, column]:.0f}%", ha="center", va="center", color=color)
    colorbar = fig.colorbar(image, ax=ax, fraction=0.055, pad=0.04)
    colorbar.set_label("% genes")

    stem = f"figure4{'d' if platform == 'Xenium' else 'e'}_{platform.casefold().replace(' ', '_')}"
    fig.savefig(output_dir / f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(output_dir / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--recall-dir",
        type=Path,
        default=ANALYSES_ROOT / "code" / "figure3",
        help="Figure 3 directory containing the per-gene recall results.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=ANALYSES_ROOT / "outputs" / "figure4de",
        help="Directory for Figure 4D-E plots and summary CSV.",
    )
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    outputs = []
    for key, label in PLATFORMS.items():
        input_path = args.recall_dir / f"{key}_recall_results" / "recall_values.csv"
        if not input_path.is_file():
            raise FileNotFoundError(f"Required per-gene recall file not found: {input_path}")
        summary = summarize_platform(input_path, label)
        outputs.append(summary)
        plot_platform(summary, label, args.out_dir)

    combined = pd.concat(outputs, ignore_index=True)
    combined.to_csv(args.out_dir / "figure4de_recall_thresholds.csv", index=False)
    print(f"Saved Figure 4D-E outputs to {args.out_dir.resolve()}")


if __name__ == "__main__":
    main()
