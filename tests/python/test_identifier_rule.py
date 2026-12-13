"""The Python identifier predicate agrees with ``marklab_core::is_valid_identifier``."""

import importlib.util
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "workers/python"))
from marklab_worker_support.protocol import ContractError, identifier, is_identifier

CASES = ROOT / "tests/fixtures/identifier_rule_cases.json"

# Code points where Python's str.strip() and Rust's str::trim disagree, or that only one of them
# treats as whitespace. Each answer follows the Rust rule: a value that starts or ends with a
# White_Space or Cc code point is invalid, and a Cc code point anywhere is invalid.
EDGE_CASES = [
    ("\x1ccell", False, "U+001C is Cc; Python strips it but Rust does not trim it"),
    ("cell\x1f", False, "U+001F is Cc; Python strips it but Rust does not trim it"),
    ("ce\x1cll", False, "interior U+001C is still a control character"),
    ("\x85cell", False, "U+0085 is both Cc and White_Space"),
    ("cell\x9f", False, "U+009F is Cc but not White_Space"),
    ("\xa0cell", False, "leading U+00A0 is White_Space"),
    ("ce\xa0ll", True, "interior U+00A0 is neither Cc nor at an end"),
    ("cell ", False, "trailing U+2028 is White_Space"),
    ("　cell", False, "leading U+3000 is White_Space"),
    ("ce　ll", True, "interior U+3000 is allowed"),
    ("​cell", True, "U+200B is Cf, not White_Space, so neither trims it"),
    ("᠎cell", True, "U+180E left White_Space in Unicode 6.3"),
    ("　", False, "whitespace alone is blank"),
    ("\ud800", False, "a lone surrogate has no UTF-8 form and no Rust string holds one"),
]


class IdentifierRuleTests(unittest.TestCase):
    def assert_rule(self, value, valid, why):
        with self.subTest(value=value, why=why):
            self.assertIs(is_identifier(value), valid)
            if valid:
                self.assertEqual(identifier(value, "id"), value)
            else:
                with self.assertRaisesRegex(
                    ContractError,
                    "^id must be a nonempty identifier of at most 255 bytes without surrounding "
                    "whitespace or control characters$",
                ):
                    identifier(value, "id")

    def test_shared_fixture_matches_rust(self):
        cases = json.loads(CASES.read_text(encoding="utf-8"))
        self.assertTrue(cases)
        for case in cases:
            self.assert_rule(case["value"], case["valid"], case["why"])

    def test_code_points_where_python_strip_differs_from_rust_trim(self):
        for value, valid, why in EDGE_CASES:
            self.assert_rule(value, valid, why)

    def test_non_strings_are_rejected(self):
        for value in (None, 7, b"cell", ["cell"]):
            self.assertFalse(is_identifier(value))

    def test_psis_loo_worker_checks_the_held_out_unit_kind_with_the_rule(self):
        spec = importlib.util.spec_from_file_location(
            "psis_loo_worker", ROOT / "workers/python/marklab_arviz_psis_loo_worker.py"
        )
        worker = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(worker)
        digest = "0" * 64

        def request(heldout_unit):
            return {
                "format": "marklab.pymc_worker_request",
                "version": 1,
                "backend": {
                    "name": "arviz",
                    "version": worker.BACKEND_VERSION,
                    "python_version": worker.versions.PYTHON,
                    "environment_lock_sha256": digest,
                    "worker_sha256": digest,
                },
                "model_name": "model",
                "likelihood_target": "y",
                "data_identity_sha256": digest,
                "preprocessing_identity_sha256": digest,
                "heldout_unit": heldout_unit,
                "unit_ids": ["a", "b"],
                "chains": 2,
                "draws_per_chain": 100,
                "relative_efficiency": 1.0,
                "log_likelihood": [-1.0] * 400,
                "resources": {
                    "maximum_log_likelihood_values": 400,
                    "maximum_output_bytes": 1_048_576,
                    "timeout_seconds": 60,
                },
            }

        self.assertEqual(worker.validate(request("patient"), digest, digest)["chains"], 2)
        # str.strip() leaves a trailing control character in place; the rule does not.
        with self.assertRaisesRegex(ContractError, "^heldout_unit must be a nonempty identifier"):
            worker.validate(request("patient\x01"), digest, digest)


if __name__ == "__main__":
    unittest.main()
