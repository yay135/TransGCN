"""Regression checks for the Figure 3 metric formulas and output layout."""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from analyses.code.figure3.recompute_figure3_metrics import (
    add_all_tissue_recall_rows,
    main,
    pairwise_feature_correlations,
    per_feature_metrics,
)


class Figure3MetricTests(unittest.TestCase):
    def test_all_tissues_recall_rows_are_mean_of_per_tissue_gene_scores(self) -> None:
        values = pd.DataFrame(
            {
                "platform": ["Xenium", "Xenium"],
                "tissue": ["Brain Normal", "Skin Cancer"],
                "model": ["PASTA", "PASTA"],
                "gene": ["g1", "g1"],
                "recall": [0.2, 0.6],
            }
        )
        result = add_all_tissue_recall_rows(values, {("Xenium", "PASTA")})
        aggregate = result.loc[result["tissue"] == "All tissues"]
        self.assertEqual(len(aggregate), 1)
        self.assertAlmostEqual(float(aggregate.iloc[0]["recall"]), 0.4)

    def test_pairwise_feature_correlations_match_pearson_for_finite_data(self) -> None:
        truth = np.array([[1, 4], [2, 2], [3, 1], [4, 3]], dtype=float)
        prediction = np.array([[1, 3], [2, 2], [3, 4], [8, 1]], dtype=float)
        observed = pairwise_feature_correlations(truth, prediction)
        expected = np.corrcoef(truth.T, prediction.T)[:2, 2:]
        np.testing.assert_allclose(observed, expected)

    def test_metrics_use_best_75_percent_for_correlation_and_population_sd(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            truth = pd.DataFrame(
                {"g1": [0, 1, 2, 3], "g2": [3, 2, 1, 0]},
                index=["c0", "c1", "c2", "c3"],
            )
            prediction = pd.DataFrame(
                {"g1": [0, 1, 2, 30], "g2": [3, 2, 1, -20]},
                index=truth.index,
            )
            truth_path = root / "truth.csv"
            prediction_path = root / "prediction.csv"
            truth.to_csv(truth_path)
            prediction.to_csv(prediction_path)

            metrics, n_cells = per_feature_metrics(truth_path, prediction_path, max_rows=4)
            observed = metrics.set_index("gene")

            self.assertEqual(n_cells, 4)
            self.assertAlmostEqual(observed.loc["g1", "corr"], 1.0)
            self.assertAlmostEqual(observed.loc["g2", "corr"], 1.0)
            self.assertAlmostEqual(observed.loc["g1", "true_sd"], np.std([0, 1, 2, 3], ddof=0))
            self.assertAlmostEqual(observed.loc["g1", "rmse"], 13.5)

    def test_cli_emits_plotter_compatible_tables_and_provenance(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            truth = pd.DataFrame(
                {"g1": [0, 1, 2, 3], "g2": [3, 2, 1, 0]},
                index=["c0", "c1", "c2", "c3"],
            )
            prediction = truth.copy()
            prediction.loc["c3", "g1"] = 30
            prediction.loc["c3", "g2"] = -20
            truth.to_csv(root / "truth.csv")
            prediction.to_csv(root / "prediction.csv")
            pd.DataFrame([{
                "tissue": "lung_normal",
                "platform": "Visium HD",
                "model": "GraphST",
                "feature_type": "gene",
                "true_csv": "truth.csv",
                "pred_csv": "prediction.csv",
            }]).to_csv(root / "runs.csv", index=False)
            output = root / "metrics"

            with patch.object(sys, "argv", [
                "recompute_figure3_metrics.py",
                "--manifest", str(root / "runs.csv"),
                "--root-dir", str(root),
                "--output-dir", str(output),
                "--max-rows", "4",
            ]):
                self.assertEqual(main(), 0)

            correlation_path = output / "visium_results" / "per_gene_correlation_values.csv"
            recall_path = output / "visium_recall_results" / "recall_values.csv"
            rmse_path = output / "visium_rmse_results" / "rmse_summary.csv"
            self.assertEqual(list(pd.read_csv(correlation_path).columns), ["tissue", "model", "gene", "level", "corr"])
            self.assertEqual(list(pd.read_csv(recall_path).columns), ["tissue", "model", "gene", "recall"])
            self.assertEqual(len(pd.read_csv(rmse_path)), 1)
            self.assertEqual(pd.read_csv(correlation_path).loc[0, "model"], "Graph ST")
            run_record = json.loads((output / "figure3_run_manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(run_record["max_rows"], 4)
            self.assertEqual(run_record["runs"][0]["n_aligned_cells"], 4)
            self.assertIn("strictly below", run_record["recall_definition"])

    def test_cli_can_use_gene_outputs_for_correlation_and_pathways_for_pasta_rmse(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            cells = [f"c{i}" for i in range(6)]
            gene_truth = pd.DataFrame(
                {"g1": [0, 1, 2, 3, 4, 5], "g2": [5, 3, 4, 2, 1, 0]}, index=cells
            )
            gene_prediction = gene_truth.copy()
            gene_prediction["g1"] = [0, 2, 1, 4, 3, 5]
            pathway_truth = pd.DataFrame(
                {"p1": [0, 1, 2, 3, 4, 5], "p2": [1, 3, 2, 5, 4, 6]}, index=cells
            )
            pathway_prediction = pathway_truth.copy()
            pathway_prediction["p1"] = [5, 4, 3, 2, 1, 0]
            gene_truth.to_csv(root / "gene_truth.csv")
            gene_prediction.to_csv(root / "gene_prediction.csv")
            pathway_truth.to_csv(root / "pathway_truth.csv")
            pathway_prediction.to_csv(root / "pathway_prediction.csv")
            pd.DataFrame([{
                "tissue": "lung_normal",
                "platform": "Visium HD",
                "model": "PASTA",
                "feature_type": "gene",
                "true_csv": "gene_truth.csv",
                "pred_csv": "gene_prediction.csv",
            }]).to_csv(root / "runs.csv", index=False)
            pd.DataFrame([{
                "tissue": "lung_normal",
                "platform": "Visium HD",
                "model": "PASTA",
                "feature_type": "pathway",
                "true_csv": "pathway_truth.csv",
                "pred_csv": "pathway_prediction.csv",
            }]).to_csv(root / "rmse_runs.csv", index=False)
            recall_truth = pd.DataFrame(
                {"r1": [0, 1, 2, 3, 4, 5], "r2": [5, 4, 3, 2, 1, 0]}, index=cells
            )
            recall_prediction = recall_truth.copy()
            recall_prediction["r1"] = [1, 0, 3, 2, 5, 4]
            recall_truth.to_csv(root / "recall_truth.csv")
            recall_prediction.to_csv(root / "recall_prediction.csv")
            pd.DataFrame([{
                "tissue": "lung_normal",
                "platform": "Visium HD",
                "model": "PASTA",
                "feature_type": "gene",
                "true_csv": "recall_truth.csv",
                "pred_csv": "recall_prediction.csv",
            }]).to_csv(root / "recall_runs.csv", index=False)
            output = root / "metrics"

            with patch.object(sys, "argv", [
                "recompute_figure3_metrics.py",
                "--manifest", str(root / "runs.csv"),
                "--rmse-manifest", str(root / "rmse_runs.csv"),
                "--recall-manifest", str(root / "recall_runs.csv"),
                "--root-dir", str(root),
                "--output-dir", str(output),
                "--max-rows", "6",
            ]):
                self.assertEqual(main(), 0)

            correlation = pd.read_csv(output / "visium_results" / "per_gene_correlation_values.csv")
            recall = pd.read_csv(output / "visium_recall_results" / "recall_values.csv")
            rmse = pd.read_csv(output / "visium_rmse_results" / "rmse_summary.csv")
            features = pd.read_csv(output / "visium_metrics" / "per_feature_metrics.csv")
            record = json.loads((output / "figure3_run_manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(set(correlation["gene"]), {"g1", "g2"})
            self.assertEqual(set(recall["gene"]), {"r1", "r2"})
            self.assertEqual(set(rmse["feature_type"]), {"pathway"})
            self.assertEqual(set(features["feature_type"]), {"gene", "pathway"})
            self.assertEqual(sum(run["metric_role"] == "rmse_override" for run in record["runs"]), 1)
            self.assertEqual(sum(run["metric_role"] == "recall_override" for run in record["runs"]), 1)
            self.assertEqual(record["rmse_override_index"], str(root / "rmse_runs.csv"))
            self.assertEqual(record["recall_override_index"], str(root / "recall_runs.csv"))


if __name__ == "__main__":
    unittest.main()
