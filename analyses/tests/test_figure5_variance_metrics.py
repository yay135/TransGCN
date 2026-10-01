"""Synthetic tests for the Figure 5 MC-dropout uncertainty aggregation."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from analyses.code.figure5.build_figure5_variance_metrics import (
    aggregate,
    compute_gene_summary,
    main,
    read_run_records,
)


class Figure5VarianceTests(unittest.TestCase):
    def test_per_gene_correlation_and_minmax_mean_variance(self) -> None:
        rng = np.random.default_rng(11)
        truth = rng.normal(size=(40, 3))
        prediction = truth + rng.normal(scale=0.05, size=truth.shape)
        variance = np.tile(np.array([10.0, 20.0, 30.0]), (40, 1))
        variance[0, 1] = np.nan

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            index = [f"cell_{i}" for i in range(len(truth))]
            columns = ["gene_a", "gene_b", "gene_c"]
            pd.DataFrame(truth, index=index, columns=columns).to_csv(root / "truth.csv")
            pd.DataFrame(prediction, index=index, columns=columns).to_csv(root / "prediction.csv")
            pd.DataFrame(variance, index=index, columns=columns).to_csv(root / "variance.csv")
            summary, _, counts = compute_gene_summary(
                root / "truth.csv", root / "prediction.csv", root / "variance.csv", "Brain Normal"
            )

        self.assertEqual(counts, {"common_cells": 40, "common_genes": 3, "genes_scored": 3})
        self.assertEqual(summary["gene"].tolist(), columns)
        np.testing.assert_allclose(summary["avg_gene_confidence"], [0.0, 0.5, 1.0])
        self.assertTrue((summary["gene_corr"] > 0.99).all())

    def test_run_discovery_requires_successful_variance_enabled_six_edge_lsgo_runs(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            run_dir = root / "brain_xenium"
            artifact_dir = run_dir / "benchmark"
            artifact_dir.mkdir(parents=True)
            metadata = {
                "workflow": "brain_normal",
                "platform": "xenium",
                "mode": "LSGO",
                "edge_set": "all",
                "output_variance": True,
                "return_code": 0,
                "model_artifact_dir": str(artifact_dir),
            }
            (run_dir / "run_metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
            records = read_run_records(root, ["brain_normal"], ["xenium"])

        self.assertEqual(records[("brain_normal", "xenium")]["_artifact_dir"], artifact_dir.resolve())

    def test_run_discovery_rejects_ambiguous_duplicate_workflow_runs(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for index in range(2):
                run_dir = root / f"run_{index}"
                artifact_dir = run_dir / "benchmark"
                artifact_dir.mkdir(parents=True)
                metadata = {
                    "workflow": "brain_normal",
                    "platform": "xenium",
                    "mode": "LSGO",
                    "edge_set": "all",
                    "output_variance": True,
                    "return_code": 0,
                    "model_artifact_dir": str(artifact_dir),
                }
                (run_dir / "run_metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
            with self.assertRaises(ValueError):
                read_run_records(root, ["brain_normal"], ["xenium"])

    def test_aggregate_writes_figure_table_plot_and_provenance(self) -> None:
        rng = np.random.default_rng(14)
        truth = rng.normal(size=(40, 3))
        prediction = truth + rng.normal(scale=0.05, size=truth.shape)
        variance = np.tile(np.array([1.0, 2.0, 4.0]), (40, 1))

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            artifact_dir = root / "benchmark"
            artifact_dir.mkdir()
            run_metadata = root / "run_metadata.json"
            run_metadata.write_text("{}\n", encoding="utf-8")
            index = [f"cell_{i}" for i in range(len(truth))]
            columns = ["gene_a", "gene_b", "gene_c"]
            pd.DataFrame(truth, index=index, columns=columns).to_csv(
                artifact_dir / "X_true_masked_transgcn_test.csv"
            )
            pd.DataFrame(prediction, index=index, columns=columns).to_csv(
                artifact_dir / "X_pred_masked_transgcn_test.csv"
            )
            pd.DataFrame(variance, index=index, columns=columns).to_csv(
                artifact_dir / "X_pred_variance_masked_transgcn_test.csv"
            )

            result = aggregate(
                {
                    ("brain_normal", "xenium"): {
                        "_metadata_path": run_metadata,
                        "_artifact_dir": artifact_dir,
                    }
                },
                ["brain_normal"],
                ["xenium"],
                root / "figure5",
                hash_inputs=False,
            )

            output_dir = root / "figure5"
            table = pd.read_csv(output_dir / "gene_corr_variance_by_tissue_xe.csv")
            saved_record = json.loads((output_dir / "figure5_variance_run_metadata.json").read_text(encoding="utf-8"))
            self.assertEqual(set(table["tissue"]), {"Brain Normal", "All tissues"})
            self.assertEqual(len(table), 6)
            self.assertTrue((output_dir / "confidence_performance_xe.png").is_file())
            self.assertEqual(result["status"], "complete")
            self.assertLessEqual(result["started_utc"], result["finished_utc"])
            self.assertEqual(saved_record["inputs"][0]["common_cells"], 40)
            self.assertEqual(
                saved_record["outputs"]["xenium"]["summary"]["size_bytes"],
                (output_dir / "gene_corr_variance_by_tissue_xe.csv").stat().st_size,
            )

    def test_cli_rebuilds_figure5_from_frozen_prediction_variance_manifest(self) -> None:
        rng = np.random.default_rng(22)
        index = [f"cell_{i}" for i in range(40)]
        columns = ["gene_a", "gene_b", "gene_c"]
        truth = pd.DataFrame(rng.normal(size=(40, 3)), index=index, columns=columns)
        prediction = truth + 0.1
        variance = pd.DataFrame(np.tile([1.0, 2.0, 4.0], (40, 1)), index=index, columns=columns)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            truth.to_csv(root / "truth.csv")
            prediction.to_csv(root / "prediction.csv")
            variance.to_csv(root / "variance.csv")
            pd.DataFrame([{
                "workflow": "brain_normal",
                "platform": "xenium",
                "s1_row": 21,
                "truth_csv": "truth.csv",
                "pred_csv": "prediction.csv",
                "variance_csv": "variance.csv",
            }]).to_csv(root / "manifest.csv", index=False)
            output = root / "figure5"
            with patch.object(sys, "argv", [
                "build_figure5_variance_metrics.py",
                "--manifest", str(root / "manifest.csv"),
                "--root-dir", str(root),
                "--output-dir", str(output),
                "--workflows", "brain_normal",
                "--platforms", "xenium",
            ]):
                self.assertEqual(main(), 0)

            record = json.loads((output / "figure5_variance_run_metadata.json").read_text(encoding="utf-8"))
            table = pd.read_csv(output / "gene_corr_variance_by_tissue_xe.csv")
            self.assertEqual(record["input_index"], str((root / "manifest.csv").resolve()))
            self.assertEqual(record["inputs"][0]["input_source"], "frozen manuscript-era prediction outputs")
            self.assertEqual(record["inputs"][0]["s1_row"], "21")
            self.assertEqual(set(table["tissue"]), {"Brain Normal", "All tissues"})


if __name__ == "__main__":
    unittest.main()
