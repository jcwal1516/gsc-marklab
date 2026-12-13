"""Observable contracts for the production paired-feature workflow."""

import copy
import sys
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import jax

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "workers/python"))
from marklab_worker_support import joint_embedding as joint
from marklab_worker_support.protocol import ContractError


def fixture():
    rng = np.random.default_rng(19)
    rows, groups = [], []
    for group in range(24):
        latent = rng.normal(size=2)
        for row in range(1 + group % 3):
            a, b = latent + 0.1 * rng.normal(size=2)
            rows.append(
                {
                    "id": f"r{group:02}-{row}",
                    "group_id": f"plot{group:02}",
                    "first": [a, b, a + b],
                    "second": [2 * b, a - b, a],
                }
            )
        groups.append(
            {
                "group_id": f"plot{group:02}",
                "outer_fold": group % 3,
                "inner_fold": (group // 3) % 2,
                "target": float(latent[0]),
            }
        )
    return {
        "views": {
            name: {
                "name": name,
                "feature_names": ["a", "b", "c"],
                "provenance": {"example": "paired environmental measurements"},
            }
            for name in ("first", "second")
        },
        "rows": rows,
        "settings": {"dimensions": 2, "seed": 7, "maximum_iterations": 1000},
        "evaluation": {
            "groups": groups,
            "outer_folds": 3,
            "inner_folds": 2,
            "ridge_penalties": [0.01, 1.0],
            "target_name": "response",
            "target_unit": "a.u.",
        },
    }


class JointEmbeddingTests(unittest.TestCase):
    def test_weighted_loss_and_ridge_against_numerical_oracles(self):
        first = np.array([[-1.0, -1.0], [-1.0, 1.0], [1.0, -1.0], [1.0, 1.0]])
        second, weights = first / 2, np.array([0.1, 0.2, 0.3, 0.4])
        parameters = np.r_[np.eye(2).ravel(), np.eye(2).ravel()]
        variance = np.mean(1 - np.sqrt(np.array([0.84, 0.96, 0.21, 0.24]) + 1e-4))
        expected = 25 * (0.25 + variance) + 0.0068
        self.assertAlmostEqual(
            float(joint.loss(parameters, first, second, weights, 2)), expected
        )
        direction = np.arange(8) / 10
        derivative = (
            jax.grad(joint.loss)(parameters, first, second, weights, 2) @ direction
        )
        difference = (
            joint.loss(parameters + 1e-5 * direction, first, second, weights, 2)
            - joint.loss(parameters - 1e-5 * direction, first, second, weights, 2)
        ) / 2e-5
        np.testing.assert_allclose(derivative, difference, rtol=1e-6, atol=1e-7)
        # A wide feature matrix: compare the SVD solution with an independent primal solve.
        rng = np.random.default_rng(2)
        train, test, target = (
            rng.normal(size=(6, 12)),
            rng.normal(size=(3, 12)),
            rng.normal(size=6),
        )
        expected = target.mean() + test @ np.linalg.solve(
            train.T @ train + 0.3 * np.eye(12), train.T @ (target - target.mean())
        )
        np.testing.assert_allclose(
            joint._ridge_scaled(train, test, target, 0.3), expected, atol=1e-12
        )
        # Unit-trace kernels of affine-related views have analytic n/(n+alpha) shrinkage.
        train, test = np.arange(-4.0, 5.0)[:, None], np.array([[-2.5], [6.0]])
        for weight in (0.0, 0.25, 1.0):
            actual, _ = joint._predict(
                "linear_kernel_fusion",
                {"first": train, "second": 2 * train + 10},
                {"first": test, "second": 2 * test + 10},
                7 + 3 * train[:, 0],
                0.5,
                weight,
            )
            np.testing.assert_allclose(actual, 7 + 3 * test[:, 0] * 9 / 9.5, atol=1e-12)

    def test_ridge_without_an_active_feature_is_the_training_mean(self):
        # Columns constant on the training groups leave only the intercept-only null model,
        # as before the inactive-feature rule, and every column is reported inactive.
        train = np.column_stack([np.full(9, 2.5), np.full(9, -1.0)])
        test = np.array([[0.0, 7.0], [3.0, -1.0]])
        target = 7 + 3 * np.arange(9.0)
        for name, weight in (("first", None), ("linear_kernel_fusion", 0.25)):
            actual, inactive = joint._predict(
                name,
                {"first": train, "second": 3 * train},
                {"first": test, "second": 3 * test},
                target,
                0.1,
                weight,
            )
            np.testing.assert_array_equal(actual, [target.mean()] * 2)
            self.assertTrue(all(mask.all() for mask in inactive.values()), name)

    def test_fit_transform_reusable_and_group_balanced(self):
        spec = fixture()
        spec.pop("evaluation")
        fitted = joint.run("fit", spec)
        transformed = joint.run(
            "transform", {"views": spec["views"], "rows": spec["rows"]}, fitted
        )
        self.assertEqual(len(transformed["rows"]), len(spec["rows"]))
        self.assertEqual(len(transformed["groups"]), 24)
        self.assertGreater(fitted["diagnostics"]["minimum_standard_deviation"], 0.8)
        # Replicating every row of one group must not increase that group's influence.
        repeated = copy.deepcopy(spec)
        for row in spec["rows"]:
            if row["group_id"] == "plot00":
                repeated["rows"].append({**row, "id": row["id"] + "-copy"})
        duplicate_fit = joint.run("fit", repeated)
        duplicate_transform = joint.run(
            "transform", {"views": spec["views"], "rows": spec["rows"]}, duplicate_fit
        )
        before = np.array([row["joint"] for row in transformed["rows"]])
        after = np.array([row["joint"] for row in duplicate_transform["rows"]])
        # Coordinates have rotation freedom; compare their Gram matrices.
        np.testing.assert_allclose(
            before @ before.T, after @ after.T, rtol=2e-3, atol=2e-3
        )
        reordered = copy.deepcopy(spec)
        reordered["rows"].reverse()
        self.assertEqual(fitted, joint.run("fit", reordered))

    def test_evaluation_excludes_heldout_groups(self):
        spec = fixture()
        evaluated = joint.run("evaluate", spec)
        changed = copy.deepcopy(spec)
        for group in changed["evaluation"]["groups"]:
            if group["outer_fold"] == 0:
                group["target"] += 1000
        altered = joint.run("evaluate", changed)
        self.assertEqual(evaluated["folds"][0], altered["folds"][0])
        for model, other in zip(evaluated["models"], altered["models"], strict=True):
            for row, changed_row in zip(
                model["predictions"], other["predictions"], strict=True
            ):
                if row["outer_fold"] == 0:
                    self.assertEqual(row["predicted"], changed_row["predicted"])
        shared = next(
            model for model in evaluated["models"] if model["name"] == "joint"
        )
        self.assertLess(shared["rmse"], 0.3)

        # Held-out feature values must not alter training normalization or projection weights.
        data = joint._data(spec)
        indices = np.flatnonzero(data["membership"] % 3 != 0)
        settings = joint._settings(spec["settings"])
        before, _ = joint.fit_model(data, indices, settings, 7)
        data["first"][data["membership"] % 3 == 0] += 1000
        after, _ = joint.fit_model(data, indices, settings, 7)
        self.assertEqual(before, after)

    def test_feature_constant_on_fold_training_rows_matches_its_removal(self):
        spec = fixture()
        extended = copy.deepcopy(spec)
        extended["views"]["first"]["feature_names"] = ["a", "b", "c", "d"]
        fold_of = {g["group_id"]: g["outer_fold"] for g in spec["evaluation"]["groups"]}
        for index, row in enumerate(extended["rows"]):
            # d is 0.25 on every row of outer-fold 1 and 2 groups and varies in fold 0.
            row["first"] = [*row["first"], 0.25 if fold_of[row["group_id"]] else float(index)]
        with_d, without = joint.run("evaluate", extended), joint.run("evaluate", spec)
        fold, expected = with_d["folds"][0], without["folds"][0]
        self.assertEqual(fold["diagnostics"].pop("inactive_features"), {"first": ["d"]})
        # Preserve the relative accuracy of the fits, including near-zero losses.
        close = dict(rtol=1e-9, atol=0.0)
        for key, value in fold["diagnostics"].items():
            np.testing.assert_allclose(value, expected["diagnostics"][key], **close, err_msg=key)
        uses_first = {"first", "concatenated", "augmented", "linear_kernel_fusion"}
        for name, selection in fold["selections"].items():
            report = selection.pop("inactive_features", None)
            self.assertEqual(report, {"first": ["d"]} if name in uses_first else None, name)
            other = expected["selections"][name]
            self.assertEqual(
                (selection["ridge_penalty"], selection["first_kernel_weight"]),
                (other["ridge_penalty"], other["first_kernel_weight"]),
                name,
            )
            np.testing.assert_allclose(selection["inner_rmse"], other["inner_rmse"], **close)
        for model, other in zip(with_d["models"], without["models"], strict=True):
            for row, other_row in zip(model["predictions"], other["predictions"], strict=True):
                if row["outer_fold"] == 0:
                    np.testing.assert_allclose(row["predicted"], other_row["predicted"], **close)
        self.assertNotIn("inactive_features", with_d["folds"][1]["diagnostics"])

        # A fit on rows where d is constant zeroes its weights; held-out d values are ignored.
        training = copy.deepcopy(extended)
        training.pop("evaluation")
        for row in training["rows"]:
            row["first"][3] = 0.25
        reference = copy.deepcopy(spec)
        reference.pop("evaluation")
        fitted, fitted_reference = joint.run("fit", training), joint.run("fit", reference)
        self.assertEqual(fitted["diagnostics"].pop("inactive_features"), {"first": ["d"]})
        for key, value in fitted["diagnostics"].items():
            np.testing.assert_allclose(
                value, fitted_reference["diagnostics"][key], **close, err_msg=key
            )
        weights = fitted["model"]["projections"]["first"]["weights"]
        self.assertEqual(weights[3], [0.0, 0.0])
        np.testing.assert_allclose(
            weights[:3], fitted_reference["model"]["projections"]["first"]["weights"], **close
        )
        # A wider input also crosses the matrix-kernel width boundary on Apple Accelerate.
        wide = copy.deepcopy(reference)
        constants = [f"constant_{i}" for i in range(29)]
        wide["views"]["first"]["feature_names"].extend(constants)
        for row in wide["rows"]:
            row["first"].extend([0.25] * len(constants))
        widened = joint.run("fit", wide)
        np.testing.assert_allclose(
            widened["diagnostics"]["final_loss"],
            fitted_reference["diagnostics"]["final_loss"],
            **close,
        )
        # Held-out rows carry varying d values; they standardize to zero and change nothing.
        transformed = joint.run(
            "transform", {"views": extended["views"], "rows": extended["rows"]}, fitted
        )
        transformed_reference = joint.run(
            "transform", {"views": spec["views"], "rows": spec["rows"]}, fitted_reference
        )
        for row, other in zip(transformed["rows"], transformed_reference["rows"], strict=True):
            for side in ("first", "second", "joint"):
                np.testing.assert_allclose(row[side], other[side], rtol=1e-9, atol=1e-12)

        constant = copy.deepcopy(reference)
        for row in constant["rows"]:
            row["first"] = [1.0, 2.0, 3.0]
        with self.assertRaisesRegex(ContractError, "fewer varying features"):
            joint.run("fit", constant)

    def test_invalid_pairing_models_and_budgets_are_rejected(self):
        base = fixture()
        base.pop("evaluation")
        mutations = [
            lambda spec: spec["rows"].append(spec["rows"][0]),
            lambda spec: spec["rows"][0]["first"].pop(),
            lambda spec: spec["rows"][0]["second"].__setitem__(0, float("nan")),
            lambda spec: spec["settings"].__setitem__("dimensions", True),
            lambda spec: spec.__setitem__("limits", {"maximum_work_units": 1}),
            lambda spec: spec.__setitem__("limits", {"maximum_memory_mib": 1}),
            lambda spec: spec["settings"].__setitem__("maximum_iterations", 10),
            lambda spec: [row.__setitem__("first", [1, 1, 1]) for row in spec["rows"]],
        ]
        for mutate in mutations:
            spec = copy.deepcopy(base)
            mutate(spec)
            with self.subTest(spec=spec["settings"]), self.assertRaises(ContractError):
                joint.run("fit", spec)
        with mock.patch.object(
            joint, "fit_model", side_effect=AssertionError("must preflight")
        ):
            spec = copy.deepcopy(base)
            spec["limits"] = {"maximum_work_units": 1}
            with self.assertRaises(ContractError):
                joint.run("fit", spec)
        fitted = joint.run("fit", base)
        bad_model = copy.deepcopy(fitted)
        bad_model["model"]["projections"]["first"]["scale"][0] = 0
        data = {"views": base["views"], "rows": base["rows"]}
        with self.assertRaises(ContractError):
            joint.run("transform", data, bad_model)
        data = copy.deepcopy(data)
        data["views"]["first"]["feature_names"].reverse()
        with self.assertRaises(ContractError):
            joint.run("transform", data, fitted)

        large = {
            "views": base["views"],
            "rows": [{**base["rows"][0], "id": f"{i:0255d}"} for i in range(10000)],
        }
        with mock.patch.object(
            joint, "_embed", side_effect=AssertionError("must preflight")
        ):
            with self.assertRaisesRegex(ContractError, "output exceeds"):
                joint.run("transform", large, fitted)

        for mutation in ("duplicate_group", "empty_fold"):
            bad = fixture()
            records = bad["evaluation"]["groups"]
            if mutation == "duplicate_group":
                records[1] = records[0]
            else:
                for record in records:
                    record["inner_fold"] = 0
            with self.subTest(mutation=mutation), self.assertRaises(ContractError):
                joint.run("evaluate", bad)


if __name__ == "__main__":
    unittest.main()
