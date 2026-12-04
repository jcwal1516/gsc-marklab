"""The shared inactive-feature rule, with the same cases and answers as the Rust copy."""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "workers/python"))
from marklab_worker_support.standardization import inactive_mask, scatter_rows  # noqa: E402

# Same table as crates/marklab-prediction/src/standardization.rs.
CASES = [
    ("exactly constant", [3.0, 3.0, 3.0], True),
    ("spread 1e-13 at magnitude 1", [1.0, 1.0 + 1e-13], True),
    ("spread 1e-11 at magnitude 1", [1.0, 1.0 + 1e-11], False),
    ("spread 1e-6 at magnitude 1e9", [1e9, 1e9 + 1e-6], True),
    ("spread 1e-2 at magnitude 1e9", [1e9, 1e9 + 1e-2], False),
    ("all zeros", [0.0, 0.0, 0.0], True),
    ("relative spread 0.5 at magnitude 1e-100", [1e-100, 1.5e-100], False),
    ("exactly constant at magnitude 1e-100", [1e-100, 1e-100, 1e-100], True),
    ("relative spread 1e-13 at magnitude 1e-100", [1e-100, 1e-100 * (1.0 + 1e-13)], True),
]


class InactiveRuleTest(unittest.TestCase):
    def test_threshold_table(self):
        for label, values, expected in CASES:
            with self.subTest(label):
                values = np.asarray(values)
                self.assertIs(bool(inactive_mask(values, values.mean())), expected)

    def test_only_observed_entries_count_and_columns_are_independent(self):
        values = np.asarray([[1.0, 5.0], [1.0, np.nan], [1.0, 6.0], [7.0, 5.0]])
        observed = np.asarray([[True, True], [True, False], [True, True], [False, True]])
        centre = np.asarray([1.0, 16.0 / 3.0])
        np.testing.assert_array_equal(inactive_mask(values, centre, observed), [True, False])
        self.assertFalse(inactive_mask(np.asarray([1.0, np.inf]), np.inf))

    def test_scatter_rows_zero_fills_inactive_rows(self):
        rows = scatter_rows(np.asarray([[1.0, 2.0], [3.0, 4.0]]), [True, False, True])
        np.testing.assert_array_equal(rows, [[1.0, 2.0], [0.0, 0.0], [3.0, 4.0]])


if __name__ == "__main__":
    unittest.main()
