"""Unit checks for the streamed Figure 2A-C expression summaries."""

import unittest

import numpy as np
from scipy import sparse

from analyses.code.figure2.rebuild_figure2_abc import chunk_sums, cell_detection_counts


class Figure2MetricTests(unittest.TestCase):
    def test_sparse_spatial_chunk_applies_legacy_log1p_and_detection(self) -> None:
        matrix = sparse.csr_matrix(np.array([[0, 2, 1], [3, 0, 0]], dtype=float))
        expression_sum, detected_sum = chunk_sums(matrix, legacy_log1p=True)
        np.testing.assert_allclose(expression_sum, [np.log1p(3), np.log1p(2), np.log1p(1)])
        np.testing.assert_array_equal(detected_sum, [1, 1, 1])
        np.testing.assert_array_equal(cell_detection_counts(matrix), [2, 1])

    def test_dense_prelogged_chunk_is_not_transformed_again(self) -> None:
        matrix = np.array([[0, 0.7], [1.4, 0]], dtype=float)
        expression_sum, detected_sum = chunk_sums(matrix, legacy_log1p=False)
        np.testing.assert_allclose(expression_sum, [1.4, 0.7])
        np.testing.assert_array_equal(detected_sum, [1, 1])


if __name__ == "__main__":
    unittest.main()
