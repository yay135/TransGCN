from __future__ import annotations

import csv
from pathlib import Path
import tempfile
import unittest

from benchmark.run_study_benchmarks import BASELINE_OUTPUTS, write_prediction_manifests


class StudyBenchmarkManifestTests(unittest.TestCase):
    def _build_inputs(self, root: Path, include_transgcn: bool) -> tuple[list[dict[str, object]], Path]:
        output_root = root / "study-output"
        pair_dir = output_root / "pairs" / "lung_normal_xenium"
        for method, (subdir, truth_name, prediction_name) in BASELINE_OUTPUTS.items():
            method_dir = pair_dir / "baselines" / subdir
            method_dir.mkdir(parents=True, exist_ok=True)
            (method_dir / truth_name).write_text("cell,gene\nc1,1\n", encoding="utf-8")
            (method_dir / prediction_name).write_text("cell,gene\nc1,1\n", encoding="utf-8")
        if include_transgcn:
            transgcn_dir = pair_dir / "transgcn" / "nested-run"
            transgcn_dir.mkdir(parents=True, exist_ok=True)
            truth_name = "X_true_masked_transgcn_extend__tmp_spatial.h5ad.csv"
            (transgcn_dir / truth_name).write_text("cell,gene\nc1,1\n", encoding="utf-8")
            (transgcn_dir / truth_name.replace("X_true_", "X_pred_", 1)).write_text("cell,gene\nc1,1\n", encoding="utf-8")
            (transgcn_dir / truth_name.replace("X_true_masked_", "X_pred_variance_masked_", 1)).write_text("cell,gene\nc1,0.1\n", encoding="utf-8")
        job = {
            "workflow": "lung_normal",
            "tissue": "lung normal",
            "platform": "Xenium",
            "s1_row": 5,
            "spatial_h5ad": "data/prepared_tangram/lung_normal/lung_xenium.h5ad",
            "output_dir": str(pair_dir),
        }
        return [job], output_root

    def test_baseline_manifest_contains_six_gene_level_methods(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            jobs, output_root = self._build_inputs(Path(temp_dir), include_transgcn=False)
            manifests = write_prediction_manifests(jobs, output_root, include_transgcn=False, output_variance=False)
            with Path(manifests["figure3_all_gene"]).open(encoding="utf-8", newline="") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(len(rows), 6)
            self.assertEqual({row["feature_type"] for row in rows}, {"gene"})
            self.assertNotIn("TransGCN", {row["model"] for row in rows})

    def test_full_manifest_includes_transgcn_and_mc_variance(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            jobs, output_root = self._build_inputs(Path(temp_dir), include_transgcn=True)
            manifests = write_prediction_manifests(jobs, output_root, include_transgcn=True, output_variance=True)
            with Path(manifests["figure3_all_gene"]).open(encoding="utf-8", newline="") as handle:
                figure3_rows = list(csv.DictReader(handle))
            with Path(manifests["figure5_transgcn_variance"]).open(encoding="utf-8", newline="") as handle:
                figure5_rows = list(csv.DictReader(handle))
            self.assertEqual(len(figure3_rows), 7)
            transgcn = next(row for row in figure3_rows if row["model"] == "TransGCN")
            self.assertTrue(Path(transgcn["true_csv"]).is_file())
            self.assertEqual(len(figure5_rows), 1)
            self.assertTrue(Path(figure5_rows[0]["variance_csv"]).is_file())


if __name__ == "__main__":
    unittest.main()
