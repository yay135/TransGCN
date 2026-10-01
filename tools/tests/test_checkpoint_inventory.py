from __future__ import annotations

import csv
import hashlib
from pathlib import Path
import tempfile
import unittest

from tools.validate_reproducibility import audit_checkpoint_inventory


WORKFLOWS = (
    "brain_normal",
    "breast_cancer",
    "colon_cancer",
    "lung_normal",
    "ovarian_cancer",
    "prostate_normal",
    "skin_cancer",
)
PLATFORMS = ("Xenium", "Visium")
FIELDS = (
    "workflow",
    "platform",
    "run_directory_from_parent_workspace",
    "source_model_path_from_parent_workspace",
    "model_size_bytes",
    "model_sha256",
    "source_edge_index_path_from_parent_workspace",
    "edge_index_size_bytes",
    "edge_index_sha256",
    "source_prediction_path_from_parent_workspace",
    "source_prediction_size_bytes",
    "source_prediction_sha256",
    "package_prediction_path_relative_to_upload",
    "package_prediction_sha256",
    "prediction_hash_match",
    "tissue_level_log_path_from_parent_workspace",
    "copied_into_upload",
)


class CheckpointInventoryTests(unittest.TestCase):
    def write_fixture(
        self,
        root: Path,
        *,
        corrupt_source_hash: bool = False,
        corrupt_package_hash: bool = False,
    ) -> None:
        inventory = root / "reproducibility" / "CHECKPOINT_INVENTORY.tsv"
        inventory.parent.mkdir(parents=True)
        prediction_bytes = b"fixture prediction\n"
        prediction_hash = hashlib.sha256(prediction_bytes).hexdigest()
        rows = []
        for workflow in WORKFLOWS:
            for platform in PLATFORMS:
                package_relative = (
                    f"analyses/data/manuscript_predictions/{workflow}/"
                    f"{platform.lower()}/transgcn/prediction.csv"
                )
                prediction_path = root / package_relative
                prediction_path.parent.mkdir(parents=True, exist_ok=True)
                prediction_path.write_bytes(prediction_bytes)
                rows.append({
                    "workflow": workflow,
                    "platform": platform,
                    "run_directory_from_parent_workspace": f"{workflow}/{platform}/run",
                    "source_model_path_from_parent_workspace": f"{workflow}/{platform}/run/spatial_set_transformer.pt",
                    "model_size_bytes": "1",
                    "model_sha256": "a" * 64,
                    "source_edge_index_path_from_parent_workspace": f"{workflow}/{platform}/run/gene_edge_index.pt",
                    "edge_index_size_bytes": "1",
                    "edge_index_sha256": "b" * 64,
                    "source_prediction_path_from_parent_workspace": f"{workflow}/{platform}/run/prediction.csv",
                    "source_prediction_size_bytes": str(len(prediction_bytes)),
                    "source_prediction_sha256": "c" * 64 if corrupt_source_hash and workflow == WORKFLOWS[0] and platform == PLATFORMS[0] else prediction_hash,
                    "package_prediction_path_relative_to_upload": package_relative,
                    "package_prediction_sha256": "d" * 64 if corrupt_package_hash and workflow == WORKFLOWS[0] and platform == PLATFORMS[0] else prediction_hash,
                    "prediction_hash_match": "true",
                    "tissue_level_log_path_from_parent_workspace": f"logs/{workflow}.log",
                    "copied_into_upload": "false",
                })
        with inventory.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=FIELDS, delimiter="\t", lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)

    def test_inventory_audits_all_source_prediction_pairs(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.write_fixture(root)
            errors: list[str] = []
            checked: list[dict[str, str]] = []
            audit_checkpoint_inventory(root, errors, checked, verify_prediction_hashes=True)
            self.assertEqual(errors, [])
            self.assertEqual(len(checked), 14)
            self.assertTrue(all("verified_package_prediction_sha256" in row for row in checked))

    def test_inventory_rejects_a_source_package_digest_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.write_fixture(root, corrupt_source_hash=True)
            errors: list[str] = []
            checked: list[dict[str, str]] = []
            audit_checkpoint_inventory(root, errors, checked, verify_prediction_hashes=True)
            self.assertTrue(any("Source/package prediction digests disagree" in error for error in errors))

    def test_inventory_rehash_detects_a_tampered_package_digest(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.write_fixture(root, corrupt_package_hash=True)
            errors: list[str] = []
            checked: list[dict[str, str]] = []
            audit_checkpoint_inventory(root, errors, checked, verify_prediction_hashes=True)
            self.assertTrue(any("Packaged prediction checksum mismatch" in error for error in errors))


if __name__ == "__main__":
    unittest.main()
