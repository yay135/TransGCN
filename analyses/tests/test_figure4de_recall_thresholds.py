"""Regression test: Figure 4D-E recall labels from bundled per-gene results."""

from pathlib import Path
import unittest

from analyses.code.figure4.plot_figure4de_recall_thresholds import (
    PLATFORMS,
    TISSUE_ORDER,
    summarize_platform,
)


ANALYSES_DIR = Path(__file__).resolve().parents[1]
EXPECTED_ROUNDED = {
    "xenium": [
        [78, 48, 35], [78, 56, 42], [97, 67, 57], [77, 54, 42],
        [93, 67, 50], [81, 48, 38], [53, 21, 12], [90, 69, 45],
    ],
    "visium": [
        [64, 29, 19], [72, 32, 23], [78, 47, 32], [71, 36, 24],
        [79, 44, 31], [66, 31, 21], [44, 12, 6], [49, 18, 12],
    ],
}


class Figure4RecallThresholdTests(unittest.TestCase):
    def test_bundled_per_gene_values_reproduce_manuscript_heatmap_labels(self) -> None:
        for platform_key, platform_label in PLATFORMS.items():
            with self.subTest(platform=platform_key):
                source = ANALYSES_DIR / "code" / "figure3" / f"{platform_key}_recall_results" / "recall_values.csv"
                summary = summarize_platform(source, platform_label)
                self.assertEqual(summary["tissue"].tolist(), list(TISSUE_ORDER))
                observed = summary[["above_0.60", "above_0.90", "above_0.95"]].round().astype(int).values.tolist()
                self.assertEqual(observed, EXPECTED_ROUNDED[platform_key])


if __name__ == "__main__":
    unittest.main()
