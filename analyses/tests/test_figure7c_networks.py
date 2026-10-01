"""Synthetic end-to-end checks for the Figure 7C network workflow."""

from __future__ import annotations

import gzip
import json
import tempfile
import unittest
import uuid
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd

from analyses.code.figure7.plot_tissue_network_overlap import (
    add_missing_union_rows,
    clean_numeric,
    plot_bubble,
    portable_scrna_path,
    source_slug,
)
from analyses.code.figure7 import run_figure7c_end_to_end as figure7c_runner
from analyses.code.figure7.rebuild_tissue_networks import main, select_edges, write_edges


class Figure7CNetworkTests(unittest.TestCase):
    def test_end_to_end_plan_contains_source_inputs_and_both_pipeline_stages(self) -> None:
        args = figure7c_runner.parse_args(
            [
                "--output-dir",
                f"analyses/outputs/figure7c_plan_test_{uuid.uuid4().hex}",
                "--tissues",
                "brain normal",
                "--metrics",
                "covariance",
                "--dry-run",
            ]
        )
        plan = figure7c_runner.build_plan(args)
        paths = {item["path"] for item in plan["inputs"]}

        self.assertEqual(plan["tissues"], ["brain normal"])
        self.assertEqual(plan["metrics"], ["covariance"])
        self.assertEqual(
            [stage["name"] for stage in plan["stages"]],
            ["rebuild_networks_and_statistics", "plot_manuscript_panels"],
        )
        self.assertIn("workflows/brain_normal.json", paths)
        self.assertIn("data/prepared_tangram/brain_normal/brain_scrna_tangram_coords.trim_50000_2000.h5ad", paths)
        self.assertIn("edges/HOMO_SAPIENS.tsv_cov.npy.gz", paths)
        self.assertIn("edges/human_logcounts.csv_cov.npy.gz", paths)

    def test_old_absolute_scRNA_path_is_written_as_an_s1_package_path(self) -> None:
        path = portable_scrna_path(
            "brain normal",
            r"E:\steven\transgcn\brain normal\prepared_tangram\brain_scrna_tangram_coords.trim_50000_2000.h5ad",
        )
        self.assertEqual(
            path,
            "data/prepared_tangram/brain_normal/brain_scrna_tangram_coords.trim_50000_2000.h5ad",
        )

    def test_legacy_hpca_label_still_generates_union_rows(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            network_dir = Path(temporary)
            tissue_edges = {("a", "b"), ("b", "c")}
            bulk_edges = {
                "HOMO_SAPIENS.tsv": {("a", "b"), ("a", "c")},
                "human_logcounts.csv": {("b", "c")},
            }
            rows = []
            for prefix_name, edges in bulk_edges.items():
                prefix = network_dir / f"colon cancer_covariance_{source_slug(prefix_name)}"
                write_edges(prefix.with_name(prefix.name + "_tissue_edges.csv"), tissue_edges)
                write_edges(prefix.with_name(prefix.name + "_bulk_edges_same_genes.csv"), edges)
                rows.append(
                    {
                        "tissue": "colon cancer",
                        "bulk_source": "HOMO SAPIENS" if prefix_name.startswith("HOMO") else "Human logcounts",
                        "bulk_prefix": prefix_name,
                        "metric": "covariance",
                        "common_genes": 3,
                        "universe_pairs": 3,
                        "tissue_edges": len(tissue_edges),
                        "bulk_edges_same_gene_universe": len(edges),
                        "overlap_edges": len(tissue_edges & edges),
                        "union_edges": len(tissue_edges | edges),
                        "jaccard": len(tissue_edges & edges) / len(tissue_edges | edges),
                        "expected_overlap_random": len(tissue_edges) * len(edges) / 3,
                        "fold_enrichment": len(tissue_edges & edges) / (len(tissue_edges) * len(edges) / 3),
                        "hypergeom_p": 0.1,
                        "hypergeom_fdr_bh": 0.1,
                        "bulk_candidate_nonzero_pairs": len(edges),
                    }
                )
            with_union = add_missing_union_rows(pd.DataFrame(rows), network_dir)
            self.assertEqual(len(with_union), 3)
            union = with_union.loc[with_union["bulk_source"] == "Union"].iloc[0]
            self.assertEqual(union["bulk_edges_same_gene_universe"], 3)
            self.assertEqual(union["overlap_edges"], 2)
            self.assertEqual(set(clean_numeric(with_union.copy())["bulk_source"]), {"Refinebio", "HPCA", "Union"})

    def test_covariance_edge_selection_uses_absolute_upper_triangle_quantile(self) -> None:
        matrix = np.array(
            [
                [0.0, 0.1, -0.2, 0.3],
                [0.1, 0.0, 0.4, 0.5],
                [-0.2, 0.4, 0.0, 0.6],
                [0.3, 0.5, 0.6, 0.0],
            ]
        )
        edges, quantile, threshold, candidates = select_edges(
            matrix, ["a", "b", "c", "d"], "covariance", 0.5, 0.4, 0.05, 0.2
        )
        self.assertEqual(candidates, 6)
        self.assertAlmostEqual(quantile, 0.35)
        self.assertAlmostEqual(threshold, quantile)  # covariance does not use the correlation floor
        self.assertEqual(len(edges), 3)

    def test_cli_rebuilds_source_and_union_summaries_reproducibly(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "workflows").mkdir()
            assay_path = root / "data" / "prepared_tangram" / "synthetic" / "scrna.h5ad"
            assay_path.parent.mkdir(parents=True)
            rng = np.random.default_rng(17)
            expression = rng.uniform(0.1, 4.0, size=(48, 6)).astype(np.float32)
            ad.AnnData(
                X=expression,
                obs=pd.DataFrame(index=[f"cell_{i}" for i in range(len(expression))]),
                var=pd.DataFrame(index=[f"gene_{i}" for i in range(expression.shape[1])]),
            ).write_h5ad(assay_path)
            (root / "workflows" / "synthetic.json").write_text(
                json.dumps(
                    {
                        "name": "synthetic tissue",
                        "prepared_inputs": {"scrna": "../data/prepared_tangram/synthetic/scrna.h5ad"},
                    }
                ),
                encoding="utf-8",
            )
            edges_dir = root / "edges"
            edges_dir.mkdir()
            genes = [f"gene_{i}" for i in range(6)]
            for prefix, offset in (("HOMO_SAPIENS.tsv", 0.0), ("human_logcounts.csv", 0.03)):
                (edges_dir / f"{prefix}_genes.txt").write_text("\n".join(genes) + "\n", encoding="utf-8")
                matrix = np.zeros((6, 6), dtype=np.float32)
                upper_values = np.linspace(0.05 + offset, 0.9 + offset, 15)
                matrix[np.triu_indices(6, k=1)] = upper_values
                matrix += matrix.T
                for suffix in ("_cor.npy.gz", "_cov.npy.gz", "_ratio_MAD_inv.npy.gz"):
                    with gzip.open(edges_dir / f"{prefix}{suffix}", "wb") as handle:
                        np.save(handle, matrix, allow_pickle=False)

            output_a = root / "run_a"
            output_b = root / "run_b"
            common = [
                "--package-root", str(root),
                "--bulk-prefixes", "edges/HOMO_SAPIENS.tsv", "edges/human_logcounts.csv",
                "--gene-name-cache", "",
                "--metrics", "covariance",
                "--max-cells", "32",
                "--max-genes", "6",
                "--min-expression-fraction", "0",
            ]
            self.assertEqual(main([*common, "--out-dir", str(output_a)]), 0)
            self.assertEqual(main([*common, "--out-dir", str(output_b)]), 0)

            first = pd.read_csv(output_a / "tissue_bulk_network_overlap_summary.csv")
            second = pd.read_csv(output_b / "tissue_bulk_network_overlap_summary.csv")
            pd.testing.assert_frame_equal(first, second)
            self.assertEqual(len(first), 3)
            self.assertEqual(set(first["bulk_source"]), {"HOMO SAPIENS", "HPCA", "Union"})
            self.assertTrue((first["universe_pairs"] == 15).all())
            self.assertTrue(first["hypergeom_p"].between(0, 1).all())
            self.assertTrue((output_a / "run_metadata.json").is_file())
            self.assertTrue(first["scrna_h5ad"].str.startswith("data/prepared_tangram/").all())
            plot_dir = output_a / "plots"
            plot_dir.mkdir()
            prepared = clean_numeric(first.copy())
            plot_bubble(prepared[prepared["bulk_source"] == "Union"].copy(), plot_dir / "figure7c.png")
            self.assertTrue((plot_dir / "figure7c.png").is_file())
            self.assertTrue((plot_dir / "figure7c.pdf").is_file())

            wrapped_output = root / "wrapped_run"
            self.assertEqual(
                figure7c_runner.main(
                    [
                        "--package-root", str(root),
                        "--output-dir", str(wrapped_output),
                        "--bulk-prefixes", "edges/HOMO_SAPIENS.tsv", "edges/human_logcounts.csv",
                        "--gene-name-cache", "",
                        "--metrics", "covariance",
                        "--max-cells", "32",
                        "--max-genes", "6",
                        "--min-expression-fraction", "0",
                        "--tissues", "synthetic tissue",
                        "--hash-inputs",
                        "--hash-outputs",
                    ]
                ),
                0,
            )
            run_record = json.loads((wrapped_output / "run_record.json").read_text(encoding="utf-8"))
            self.assertEqual(run_record["status"], "complete")
            self.assertEqual([stage["status"] for stage in run_record["stages"]], ["complete", "complete"])
            self.assertEqual(
                [stage["name"] for stage in run_record["stage_plan"]],
                ["rebuild_networks_and_statistics", "plot_manuscript_panels"],
            )
            self.assertTrue(all("sha256" in item for item in run_record["inputs"]))
            self.assertTrue(run_record["outputs"])
            self.assertTrue(all("sha256" in item for item in run_record["outputs"]))
            self.assertTrue((wrapped_output / "networks" / "tissue_bulk_network_overlap_summary.csv").is_file())
            self.assertTrue((wrapped_output / "plots" / "bulk_tissue_network_overlap_bubble.png").is_file())
            self.assertTrue((wrapped_output / "logs" / "01_rebuild_networks_and_statistics.log").is_file())
            self.assertTrue((wrapped_output / "logs" / "02_plot_manuscript_panels.log").is_file())


if __name__ == "__main__":
    unittest.main()
