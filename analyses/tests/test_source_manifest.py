"""Tests for the source/config fingerprint stored with reproducibility runs."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from reproducibility.source_manifest import PACKAGE_ROOT, build_source_manifest


class SourceManifestTests(unittest.TestCase):
    def test_package_snapshot_includes_manuscript_and_benchmark_indexes(self) -> None:
        manifest = build_source_manifest()
        paths = {item["path"] for item in manifest["files"]}
        self.assertTrue(
            {
                "environment-r.yml",
                "setup_r_runtime.sh",
                "reproducibility/Makevars.site",
                "reproducibility/PANEL_RUN_INDEX.tsv",
                "reproducibility/DEPENDENCY_PROFILES.tsv",
                "benchmark/BENCHMARK_RUN_INDEX.tsv",
                "benchmark/run_study_benchmarks.py",
                "analyses/renv.lock",
                "analyses/.Rprofile",
                "analyses/renv/activate.R",
                "benchmark/renv.lock",
                "benchmark/.Rprofile",
                "benchmark/renv/activate.R",
            }.issubset(paths)
        )

    def test_manifest_is_sorted_stable_and_changes_when_source_changes(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "core").mkdir()
            (root / "core" / "model.py").write_text("MODEL = 1\n", encoding="utf-8")
            (root / "workflows").mkdir()
            (root / "workflows" / "brain.json").write_text("{}\n", encoding="utf-8")
            (root / "workflows" / "ignored.csv").write_text("data\n", encoding="utf-8")

            first = build_source_manifest(root)
            second = build_source_manifest(root)
            self.assertEqual(first, second)
            self.assertEqual([item["path"] for item in first["files"]], ["core/model.py", "workflows/brain.json"])
            self.assertEqual(first["file_count"], 2)

            (root / "core" / "model.py").write_text("MODEL = 2\n", encoding="utf-8")
            changed = build_source_manifest(root)
            self.assertNotEqual(first["tree_sha256"], changed["tree_sha256"])

    def test_legacy_figure4g_metadata_marks_external_paths_as_archival(self) -> None:
        metadata = json.loads(
            (
                PACKAGE_ROOT
                / "analyses/code/figure4/knn_distance_bench_current/bench_metadata.json"
            ).read_text(encoding="utf-8")
        )
        self.assertIsNone(metadata["project_root"])
        self.assertIn("archival provenance only", metadata["path_note"])
        self.assertIn("not bundled", metadata["path_note"])

    def test_r_lockfiles_cover_direct_package_inventories(self) -> None:
        for project in ("analyses", "benchmark"):
            with self.subTest(project=project):
                lock = json.loads((PACKAGE_ROOT / project / "renv.lock").read_text(encoding="utf-8-sig"))
                direct_packages = {
                    line.strip()
                    for line in (PACKAGE_ROOT / project / "R-packages.txt")
                    .read_text(encoding="utf-8-sig")
                    .splitlines()
                    if line.strip() and not line.lstrip().startswith("#")
                }
                self.assertTrue(direct_packages.issubset(lock["Packages"]))
                self.assertEqual(lock["R"]["Version"], "4.4.1")
                self.assertEqual(lock["Bioconductor"]["Version"], "3.20")


if __name__ == "__main__":
    unittest.main()
