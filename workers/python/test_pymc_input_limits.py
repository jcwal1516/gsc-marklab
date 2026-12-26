import importlib
import json
import unittest
from unittest import mock

from marklab_worker_support import (
    beta_binomial_slide_hierarchy,
    conditional_mark,
    inhomogeneous_poisson,
    normal_models,
    protocol,
    student_t_hierarchy,
)
from test_bayes_request_bounds import (
    FIXED_BLOCKS,
    LOCK,
    LONGEST_NAME,
    LONGEST_NUMBER,
    WORKER,
    answer,
    encoded,
    student_t_request,
)

# test_bayes_request_bounds.py checks these limits against the largest request Rust sends.
SHARED_LIMITS = {
    "arbitrary_window_ipp_spatial_ppc": inhomogeneous_poisson.INPUT_LIMIT,
    "beta_binomial_group_gender_slide_hierarchy": beta_binomial_slide_hierarchy.INPUT_LIMIT,
    "conditional_multitype_mark": conditional_mark.SINGLE_INPUT_LIMIT,
    "hierarchical": normal_models.HIERARCHY_INPUT_LIMIT,
    "inhomogeneous_poisson": inhomogeneous_poisson.INPUT_LIMIT,
    "replicated_conditional_multitype_mark": conditional_mark.REPLICATED_INPUT_LIMIT,
    "student_t_hierarchy": student_t_hierarchy.INPUT_LIMIT,
}


class PymcInputLimitTest(unittest.TestCase):
    def assert_reads_with(self, worker, limit):
        read = mock.Mock(side_effect=RuntimeError("read"))
        with (
            mock.patch.object(worker, "read_request", read, create=True),
            mock.patch.object(protocol, "read_request", read),
            self.assertRaisesRegex(RuntimeError, "read"),
        ):
            worker.main()
        read.assert_called_once_with(limit)

    def test_workers_read_with_the_limit_of_their_request_contract(self):
        for name, limit in SHARED_LIMITS.items():
            with self.subTest(worker=name):
                worker = importlib.import_module(f"marklab_pymc_{name}_worker")
                self.assert_reads_with(worker, limit)

    def test_strauss_reads_the_largest_request_rust_sends(self):
        strauss = importlib.import_module("marklab_scipy_strauss_pseudolikelihood_worker")
        # Both tables hold every point; together they have at most 100,000 rows.
        points, rows = 10_000, 100_000
        numbers = dict.fromkeys(("x_um", "y_um", "weight_um2", "response"), LONGEST_NUMBER)
        numbers |= {"neighbor_count": points, "block": 3}
        event = {"node_id": f"event:{LONGEST_NAME}", "node_kind": "observed", **numbers}
        dummy = {"node_id": "dummy:99999:99999", "node_kind": "dummy", **numbers}
        largest = FIXED_BLOCKS + 2 * points * encoded(event) + (rows - 2 * points) * encoded(dummy)
        self.assertGreater(largest, 16 * protocol.MIB)
        self.assertLessEqual(largest, strauss.INPUT_LIMIT)
        self.assert_reads_with(strauss, strauss.INPUT_LIMIT)

    def test_strauss_applies_the_identifier_rule_to_the_point_id_itself(self):
        strauss = importlib.import_module("marklab_scipy_strauss_pseudolikelihood_worker")

        def table(point_id):
            shared = {"x_um": 1.0, "y_um": 1.0, "weight_um2": 2.0, "neighbor_count": 0, "block": 0}
            return {
                "grid_x": 1,
                "grid_y": 1,
                "cell_area_um2": 4.0,
                "weight_sum_um2": 4.0,
                "observed_nodes": 1,
                "dummy_nodes": 1,
                "neighbor_visits": 1,
                "rows": [
                    {"node_id": point_id, "node_kind": "observed", "response": 0.5, **shared},
                    {"node_id": "dummy:0:0", "node_kind": "dummy", "response": 0.0, **shared},
                ],
            }

        self.assertEqual(len(LONGEST_NAME.encode()), 255)
        strauss.resolution(table(f"event:{LONGEST_NAME}"), "table")
        for refused in (f"event:{LONGEST_NAME}x", "event:", "event: a", "event:a\n", "", 7):
            with (
                self.subTest(node_id=refused),
                self.assertRaisesRegex(protocol.ContractError, "node identity"),
            ):
                strauss.resolution(table(refused), "table")

    def test_student_t_validates_the_most_observations_rust_accepts(self):
        worker = importlib.import_module("marklab_pymc_student_t_hierarchy_worker")
        request = student_t_request()
        request["patients"] = [
            {"patient_id": f"p{index:05}", "observations": [LONGEST_NUMBER] * 2}
            for index in range(50_000)
        ]
        request["resources"]["maximum_observations"] = 100_000
        self.assertGreater(len(json.dumps(request)), 2 * protocol.MIB)
        with (
            mock.patch.object(protocol, "worker_digests", return_value=(LOCK, WORKER)),
            mock.patch.object(worker, "fit", return_value={}) as fit,
        ):
            answer(worker.main, request)
        self.assertEqual(sum(map(len, fit.call_args.args[0]["patient_values"])), 100_000)


if __name__ == "__main__":
    unittest.main()
