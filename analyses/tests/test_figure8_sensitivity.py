"""Synthetic regression tests for manuscript Figure 8 sensitivity analyses."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from PIL import Image

from analyses.code.figure8.assemble_figure8 import compose
from analyses.code.figure8.run_masking_sensitivity import (
    DEFAULT_LEVELS,
    prepare_masked_input,
    validate_levels,
)
from analyses.code.figure8.run_neighborhood_sensitivity import (
    pairwise_gene_correlations,
    score_pair,
)
from analyses.code.figure8.sensitivity_common import resolve_model_files, tissue_label


class Figure8SensitivityTests(unittest.TestCase):
    def test_tissue_labels_match_frozen_manuscript_summary_convention(self) -> None:
        self.assertEqual(tissue_label("brain_normal"), "brain normal")
        self.assertEqual(tissue_label("ovarian_cancer"), "ovarian cancer")

    def test_masking_levels_match_manuscript_and_reject_non_percent_layouts(self) -> None:
        self.assertEqual([pct for _, pct in validate_levels(list(DEFAULT_LEVELS))], [10, 20, 30, 50])
        with self.assertRaises(ValueError):
            validate_levels([0.1, 0.2, 0.2])
        with self.assertRaises(ValueError):
            validate_levels([0.125])

    def test_masked_genes_are_nested_and_replaced_by_original_column_means(self) -> None:
        expression = np.array(
            [[1, 10, 100, 1000], [2, 20, 200, 2000], [3, 30, 300, 3000]],
            dtype=np.float32,
        )
        spatial = ad.AnnData(
            X=expression.copy(),
            obs=pd.DataFrame(index=["c1", "c2", "c3"]),
            var=pd.DataFrame(index=["A", "B", "C", "D"]),
        )
        permutation = np.array([2, 0, 3, 1])
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            names_25 = prepare_masked_input(
                spatial, ["a", "b", "c", "d"], 0.25, permutation,
                root / "masked_25.h5ad",
            )
            names_50 = prepare_masked_input(
                spatial, ["a", "b", "c", "d"], 0.50, permutation,
                root / "masked_50.h5ad",
            )
            masked_50 = ad.read_h5ad(root / "masked_50.h5ad")

        self.assertEqual(names_25, ["c"])
        self.assertEqual(names_50, ["c", "a"])
        self.assertAlmostEqual(float(masked_50.X[:, 2].mean()), float(expression[:, 2].mean()))
        self.assertAlmostEqual(float(masked_50.X[:, 0].mean()), float(expression[:, 0].mean()))
        np.testing.assert_array_equal(spatial.X, expression)  # source object was not mutated

    def test_neighborhood_metrics_use_per_gene_rmse_and_matched_gene_rank(self) -> None:
        rng = np.random.default_rng(31)
        truth = rng.normal(size=(80, 4))
        prediction = truth + rng.normal(scale=0.15, size=truth.shape)
        correlations = pairwise_gene_correlations(truth, prediction)
        self.assertTrue(np.all(np.diag(correlations) > 0.95))
        summary, per_gene = score_pair(truth, prediction, [f"g{i}" for i in range(4)])
        self.assertEqual(summary["n_cells_common"], 80)
        self.assertEqual(summary["n_genes_scored"], 4)
        self.assertEqual(len(per_gene), 4)
        self.assertTrue(0 <= summary["per_gene_recall"] <= 1)
        expected_nrmse = np.median(
            [np.sqrt(np.mean((prediction[:, j] - truth[:, j]) ** 2)) / np.std(truth[:, j]) for j in range(4)]
        )
        self.assertAlmostEqual(summary["normalized_rmse"], float(expected_nrmse))

    def test_run_metadata_resolves_model_artifact_folder(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            run_dir = root / "recorded_run"
            artifact_dir = run_dir / "benchmark"
            artifact_dir.mkdir(parents=True)
            for name in (
                "spatial_set_transformer.pt",
                "gene_edge_index.pt",
                "assay.predictor.h5ad",
                "assay.predicted.h5ad",
            ):
                (artifact_dir / name).write_bytes(b"synthetic")
            (run_dir / "run_metadata.json").write_text(
                json.dumps({"model_artifact_dir": str(artifact_dir)}), encoding="utf-8"
            )
            resolved, files = resolve_model_files(run_dir)

        self.assertEqual(resolved, artifact_dir.resolve())
        self.assertEqual(Path(files["model"]).name, "spatial_set_transformer.pt")
        self.assertEqual(Path(files["edge"]).name, "gene_edge_index.pt")

    def test_figure8_panels_assemble_to_png_and_pdf(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            panel_a = root / "panel_a.png"
            panel_b = root / "panel_b.png"
            Image.new("RGB", (120, 80), "white").save(panel_a)
            Image.new("RGB", (120, 80), "lightgray").save(panel_b)
            png_path, pdf_path = compose(panel_a, panel_b, root / "figure8")
            self.assertTrue(png_path.is_file())
            self.assertTrue(pdf_path.is_file())
            with Image.open(png_path) as composed:
                self.assertGreater(composed.width, composed.height / 2)


if __name__ == "__main__":
    unittest.main()
