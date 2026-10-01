"""Manifest and preflight tests for the package-relative Figure 6 runner."""

from __future__ import annotations

import csv
from datetime import datetime, timedelta
import hashlib
import tempfile
import unittest
from pathlib import Path

from analyses.code.figure6.run_figure6_end_to_end import (
    REQUIRED_TOOLS,
    load_input_manifest,
    utc_now,
)


class Figure6RunnerTests(unittest.TestCase):
    def test_utc_timestamp_is_timezone_aware(self) -> None:
        timestamp = datetime.fromisoformat(utc_now())
        self.assertEqual(timestamp.utcoffset(), timedelta(0))

    def _write_fixture(self, root: Path, tools: set[str] | None = None) -> Path:
        selected = sorted(tools if tools is not None else REQUIRED_TOOLS)
        manifest = root / "analyses" / "data" / "figure6" / "inputs" / "figure6_input_manifest.csv"
        manifest.parent.mkdir(parents=True)
        rows = []
        for index, tool in enumerate(selected):
            relative = f"fixture/{index}.h5ad"
            target = root / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            contents = b"fixture"
            target.write_bytes(contents)
            rows.append({
                "tool": tool,
                "h5ad": relative,
                "s1_row": "9",
                "size_bytes": str(len(contents)),
                "sha256": hashlib.sha256(contents).hexdigest(),
            })
        with manifest.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=("tool", "h5ad", "s1_row", "size_bytes", "sha256"))
            writer.writeheader()
            writer.writerows(rows)
        return manifest

    def test_accepts_eight_unique_inputs_and_resolves_package_paths(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            manifest = self._write_fixture(root)
            inputs = load_input_manifest(manifest, root)
            self.assertEqual(set(inputs), REQUIRED_TOOLS)
            self.assertTrue(all(path.is_file() for path in inputs.values()))

    def test_rejects_missing_tool(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            manifest = self._write_fixture(root, REQUIRED_TOOLS - {"PASTA"})
            with self.assertRaisesRegex(ValueError, "tool set mismatch"):
                load_input_manifest(manifest, root)

    def test_rejects_path_escape(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            manifest = self._write_fixture(root)
            text = manifest.read_text(encoding="utf-8")
            manifest.write_text(text.replace("fixture/0.h5ad", "../outside.h5ad"), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Unsafe Figure 6 input path"):
                load_input_manifest(manifest, root)

    def test_rejects_mislinked_supplementary_table_row(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            manifest = self._write_fixture(root)
            text = manifest.read_text(encoding="utf-8")
            manifest.write_text(text.replace(",9,7,", ",8,7,", 1), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "map to Supplementary Table 1 row 9"):
                load_input_manifest(manifest, root)


if __name__ == "__main__":
    unittest.main()
