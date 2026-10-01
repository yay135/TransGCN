"""Synthetic end-to-end checks for the Figure 4G metric builder."""

import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import anndata as ad
import numpy as np
import pandas as pd

from analyses.code.figure4.build_knn_distance_bench import main, make_knn_table, per_cell_correlations


class Figure4KnnBuilderTests(unittest.TestCase):
    def test_per_cell_correlation_handles_positive_negative_and_constant_vectors(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            truth = pd.DataFrame(
                [[1, 2, 3], [1, 2, 3], [4, 4, 4]],
                index=["c0", "c1", "c2"],
                columns=["g0", "g1", "g2"],
            )
            prediction = pd.DataFrame(
                [[2, 4, 6], [3, 2, 1], [1, 3, 8]],
                index=truth.index,
                columns=truth.columns,
            )
            truth_path = root / "truth.csv"
            prediction_path = root / "prediction.csv"
            truth.to_csv(truth_path)
            prediction.to_csv(prediction_path)

            observed = per_cell_correlations(truth_path, prediction_path).set_index("cell_id")

            self.assertAlmostEqual(observed.loc["c0", "per_cell_correlation"], 1.0)
            self.assertAlmostEqual(observed.loc["c1", "per_cell_correlation"], -1.0)
            self.assertTrue(np.isnan(observed.loc["c2", "per_cell_correlation"]))

    def test_knn_distance_excludes_the_query_cell(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            spatial_path = Path(temp_dir) / "spatial.h5ad"
            spatial = ad.AnnData(X=np.zeros((4, 1), dtype=np.float32))
            spatial.obs_names = ["c0", "c1", "c2", "c3"]
            spatial.obsm["spatial"] = np.array([[0, 0], [3, 0], [0, 4], [10, 0]])
            spatial.write_h5ad(spatial_path)

            distances, coordinate_source, invalid_count = make_knn_table(
                spatial_path, {"c0", "c1", "c2", "c3"}, k=1
            )

            self.assertEqual(coordinate_source, 'obsm["spatial"]')
            self.assertEqual(invalid_count, 0)
            observed = distances.set_index("cell_id")["median_knn_distance"]
            np.testing.assert_allclose(observed.loc[["c0", "c1", "c2", "c3"]], [3, 3, 4, 7])

    def test_cli_writes_metrics_and_execution_record_from_a_run_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            spatial = ad.AnnData(X=np.zeros((4, 1), dtype=np.float32))
            spatial.obs_names = ["c0", "c1", "c2", "c3"]
            spatial.obsm["spatial"] = np.array([[0, 0], [3, 0], [0, 4], [10, 0]])
            spatial.write_h5ad(root / "spatial.h5ad")
            truth = pd.DataFrame(
                [[1, 2, 3], [1, 2, 3], [1, 4, 2], [5, 2, 3]],
                index=["c0", "c1", "c2", "c3"],
                columns=["g0", "g1", "g2"],
            )
            prediction = truth.copy()
            prediction.loc["c1"] = [3, 2, 1]
            truth.to_csv(root / "truth.csv")
            prediction.to_csv(root / "prediction.csv")
            pd.DataFrame([{
                "tissue": "synthetic",
                "platform": "Xenium",
                "tool": "Example",
                "spatial_h5ad": "spatial.h5ad",
                "true_csv": "truth.csv",
                "pred_csv": "prediction.csv",
            }]).to_csv(root / "runs.csv", index=False)
            output = root / "output"

            with patch.object(sys, "argv", [
                "build_knn_distance_bench.py",
                "--manifest", str(root / "runs.csv"),
                "--root-dir", str(root),
                "--output-dir", str(output),
                "--k", "1",
            ]):
                self.assertEqual(main(), 0)

            results = pd.read_csv(output / "per_cell_knn_performance.csv")
            self.assertEqual(len(results), 4)
            self.assertTrue((output / "bench_manifest.csv").is_file())
            record = (output / "figure4g_run_manifest.json").read_text(encoding="utf-8")
            self.assertIn('"distance_metric": "euclidean"', record)
            self.assertIn('"k": 1', record)


if __name__ == "__main__":
    unittest.main()
