"""Small synthetic integration test of the Figure 2D-G clustering path."""

import tempfile
import unittest
from pathlib import Path
import os


RUN_SLOW_SCANPY_SMOKE = os.environ.get("TRANSGCN_RUN_SLOW_TESTS") == "1"


@unittest.skipUnless(
    RUN_SLOW_SCANPY_SMOKE,
    "Set TRANSGCN_RUN_SLOW_TESTS=1 to run the optional Scanpy/UMAP integration smoke test.",
)
class Figure2ClusteringSmokeTests(unittest.TestCase):
    def test_seeded_pipeline_emits_cluster_and_umap_artifacts(self) -> None:
        import anndata as ad
        import numpy as np
        from scipy import sparse

        from analyses.code.figure2.rebuild_figure2_dg import cluster_assay, export_panel

        rng = np.random.default_rng(12)
        counts = sparse.csr_matrix(rng.poisson(2.0, size=(160, 60)).astype(np.float32))
        adata = ad.AnnData(X=counts)
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            input_path = root / "synthetic.h5ad"
            adata.write_h5ad(input_path)
            clustered, record = cluster_assay(
                input_path,
                seed=0,
                n_hvg=40,
                n_pcs=10,
                n_cluster_cells=80,
                max_input_cells=120,
                resolution=0.5,
            )
            outputs = export_panel(clustered, "E", "Synthetic Xenium", root)

            self.assertEqual(clustered.n_obs, 80)
            self.assertIn("leiden", clustered.obs)
            self.assertEqual(clustered.obsm["X_umap"].shape, (80, 2))
            self.assertEqual(record["n_cluster_cells"], 80)
            self.assertTrue(all((root / name).is_file() for name in outputs))


if __name__ == "__main__":
    unittest.main()
