import unittest

from worker_loading import load_worker

WORKER = "marklab_gudhi_alpha_persistence_worker"


class AlphaEulerCurveTest(unittest.TestCase):
    def test_threshold_does_not_include_a_later_nearby_filtration_event(self):
        worker = load_worker(WORKER)
        raw = [
            ((0,), 0.0),
            ((1,), 0.0),
            ((0, 1), 5.0e-15),
        ]
        request = {
            "maximum_dimension": 1,
            "euler_thresholds_alpha_squared": [0.0, 5.0e-15],
        }

        result = worker.euler_curve(raw, request)

        self.assertEqual(result["values"], [2, 1])
        self.assertEqual(result["simplex_counts_by_threshold"], [[2, 0], [2, 1]])


if __name__ == "__main__":
    unittest.main()
