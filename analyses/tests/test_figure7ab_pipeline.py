"""Regression checks for Figure 7A-B inputs and pipeline wiring."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse

from analyses.code.figure7 import compare_scrna_marker_overlap as marker_analysis
from analyses.code.figure7 import figure7_inputs
from analyses.code.figure7 import run_figure7_end_to_end as runner
from analyses.code.figure7 import build_reference_GSE72056 as skin_reference_builder


class Figure7ABPipelineTests(unittest.TestCase):
    def test_r_processes_select_the_analyses_renv_project(self) -> None:
        project = (figure7_inputs.PACKAGE_ROOT / "analyses").resolve()
        self.assertEqual(
            figure7_inputs.analyses_r_environment(),
            {
                "RENV_PROJECT": str(project),
                "R_PROFILE_USER": str(project / ".Rprofile"),
            },
        )

    def test_r_runtime_report_launches_under_the_analyses_renv_profile(self) -> None:
        fake_result = SimpleNamespace(returncode=0, stdout="R=4.4.1\n", stderr="")
        with patch.object(runner.subprocess, "run", return_value=fake_result) as launch:
            report = runner.r_runtime_report("Rscript")

        arguments = launch.call_args
        self.assertEqual(arguments.kwargs["cwd"], runner.HERE)
        self.assertEqual(
            {key: arguments.kwargs["env"][key] for key in figure7_inputs.analyses_r_environment()},
            figure7_inputs.analyses_r_environment(),
        )
        self.assertIn("BiocVersion", arguments.args[0][2])
        self.assertEqual(report["return_code"], 0)

    def test_native_thread_pools_are_capped_and_go_workers_are_recorded(self) -> None:
        self.assertEqual(
            runner.thread_environment(blas_threads=1, workers=4),
            {
                "OPENBLAS_NUM_THREADS": "1",
                "OMP_NUM_THREADS": "1",
                "MKL_NUM_THREADS": "1",
                "NUMEXPR_NUM_THREADS": "1",
                "LOKY_MAX_CPU_COUNT": "4",
            },
        )

    def test_rscript_discovery_uses_r_home_when_not_on_path(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            r_home = Path(temporary)
            candidate = r_home / "bin" / "Rscript.exe"
            candidate.parent.mkdir()
            candidate.write_text("", encoding="utf-8")
            with patch.dict("os.environ", {"R_HOME": str(r_home)}), patch.object(
                runner.shutil, "which", return_value=None
            ):
                self.assertEqual(runner.find_rscript(None), str(candidate.resolve()))

    def test_packaged_observed_and_imputed_pairs_have_expected_axes(self) -> None:
        expected = {
            "skin_melanoma": ((9422, 224), (9422, 680)),
            "ovarian_cancer": ((9541, 193), (9541, 272)),
            "colorectal_cancer": ((9258, 256), (9258, 691)),
        }
        for item in figure7_inputs.resolve_datasets():
            with self.subTest(tissue=item["tissue"]):
                observed = ad.read_h5ad(item["observed"])
                imputed = ad.read_h5ad(item["imputed"])
                self.assertEqual(observed.shape, expected[item["tissue"]][0])
                self.assertEqual(imputed.shape, expected[item["tissue"]][1])
                self.assertTrue(observed.obs_names.equals(imputed.obs_names))

    def test_positive_marker_rule_uses_direction_and_effect_size(self) -> None:
        labels = np.asarray(["A"] * 30 + ["B"] * 30)
        matrix = sparse.csr_matrix(
            np.column_stack(
                [np.r_[np.full(30, 5.0), np.zeros(30)], np.zeros(60)]
            )
        )
        result = marker_analysis.call_positive_markers(matrix, labels, ["UP", "FLAT"], "synthetic")
        self.assertIn("UP", result["A"])
        self.assertNotIn("UP", result["B"])
        self.assertNotIn("FLAT", result["A"])

    def test_skin_reference_metadata_assignment_preserves_cell_id_alignment(self) -> None:
        obs = skin_reference_builder.build_obs(
            cell_ids=["cell-A", "cell-B"],
            tumor_values=["Tumor 1", "Tumor 2"],
            malignant_values=["2", "1"],
            non_malignant_values=["0", "1"],
        )
        self.assertEqual(obs["tumor"].tolist(), ["Tumor 1", "Tumor 2"])
        self.assertEqual(obs["cell_type"].tolist(), ["Malignant", "T cell"])
        self.assertFalse(obs["tumor"].isna().any())

    def test_pipeline_plan_contains_reference_analysis_go_and_plot_stages(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            commands, inputs = runner.build_plan(
                output_dir=Path(temporary) / "figure7_run",
                reference_dir=None,
                intermediate_dir=figure7_inputs.INTERMEDIATE_ROOT,
                tissues=["skin_melanoma"],
                workers=1,
                rscript="Rscript",
                formats=["png"],
                hash_inputs=False,
                hash_outputs=False,
            )
        self.assertEqual(
            [stage["name"] for stage in commands],
            [
                "build_marker_references",
                "figure7a_markers_and_overlap",
                "figure7a_plot",
                "figure7b_marker_go_analysis",
                "figure7b_plot",
            ],
        )
        self.assertEqual(len(inputs), 4)
        self.assertEqual(figure7_inputs.DATASET_SPECS[0]["catalogue_rows"], [13, 14])

    def test_frozen_figure7b_table_has_captioned_120_paired_comparisons(self) -> None:
        source = (
            figure7_inputs.PACKAGE_ROOT
            / "analyses" / "code" / "figure7"
            / "go_marker_comparison_7B_rank_auc_v2"
            / "go_term_recovery_vs_scrna.csv"
        )
        table = pd.read_csv(source)
        paired = table.pivot_table(
            index=["tissue", "cell_type", "ontology"],
            columns="spatial_source",
            values="scRNA_term_recall",
            aggfunc="first",
        ).dropna(subset=["Original_Xenium", "Imputed_Xenium"])
        self.assertEqual(len(paired), 120)


if __name__ == "__main__":
    unittest.main()
