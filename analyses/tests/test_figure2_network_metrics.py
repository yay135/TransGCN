"""Small deterministic checks for Figure 2 weighted graph helpers."""

import unittest
import tempfile
from pathlib import Path
import random

import igraph as ig
import numpy as np

from analyses.code.figure2.replot_figure2_inverse_rmad import (
    communities,
    draw_network,
    edge_weights,
    graph_from_edges,
    graph_summary,
    selected_edges,
)


class Figure2NetworkTests(unittest.TestCase):
    def test_thresholded_edges_preserve_absolute_matrix_weights(self) -> None:
        matrix = np.array(
            [[0.0, -0.8, 0.2], [-0.8, 0.0, 1.7], [0.2, 1.7, 0.0]],
            dtype=np.float32,
        )
        encoded = selected_edges(matrix, 0.7)
        np.testing.assert_array_equal(encoded, [1, 5])
        weights = edge_weights(matrix, encoded, 3)
        np.testing.assert_allclose(weights, [0.8, 1.7])
        graph = graph_from_edges(encoded, 3, weights)
        self.assertEqual(graph.ecount(), 2)
        np.testing.assert_allclose(graph.es["weight"], [0.8, 1.7])

    def test_weighted_summary_excludes_isolates(self) -> None:
        encoded = np.array([1, 2, 6], dtype=np.int64)  # triangle 0--1--2, vertex 3 isolated
        weights = np.array([0.8, 0.9, 1.7], dtype=np.float32)
        clusters, average_size = graph_summary(encoded, 4, weights)
        self.assertEqual(clusters, 1)
        self.assertEqual(average_size, 3.0)
        membership = communities(graph_from_edges(encoded, 4, weights))
        self.assertEqual(membership.shape, (4,))

    def test_fixed_threshold_network_render_uses_weighted_fr_layout(self) -> None:
        encoded = np.array([1, 2, 6], dtype=np.int64)
        weights = np.array([0.8, 0.9, 1.7], dtype=np.float32)
        ig.set_random_number_generator(random.Random(4))
        with tempfile.TemporaryDirectory() as temp_dir:
            output = Path(temp_dir) / "network.png"
            draw_network(encoded, 4, weights, "Synthetic", output, min_weighted_degree=1.0)
            self.assertTrue(output.is_file())
            self.assertGreater(output.stat().st_size, 0)


if __name__ == "__main__":
    unittest.main()
