#!/usr/bin/env python3
"""Synthetic paired-representation pilot, not a Marklab CLI or tissue validation.

Run with the existing worker environment:
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 workers/python/.venv/bin/python \
      examples/joint_embedding_pilot.py --out runs/joint-embedding-pilot.json

Three fixed datasets each have 120 patients, four paired regions per patient and
24/20 features. Three outer and two inner patient folds evaluate ridge prediction
of shared, view-private and unrelated outcomes. Representation hyperparameters are
fixed; scaling and projection fitting are repeated inside every training split.
The linear kernel-fusion baseline follows the documented centered unit-trace
kernels, implemented here in NumPy; it does not execute the Rust CLI.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import scipy

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "workers/python"))
from marklab_scipy_cell_patch_complementarity_worker import fit_predict  # noqa: E402
from marklab_worker_support.factor_models import minimize_lbfgs  # noqa: E402

jax.config.update("jax_enable_x64", True)

SEEDS = (17, 29, 43)
ALPHAS = (0.01, 0.1, 1.0, 10.0, 100.0)
WEIGHTS = (0.0, 0.25, 0.5, 0.75, 1.0)
DIMENSIONS = 3
MODELS = (
    "first", "second", "concatenated", "joint", "augmented", "shuffled_joint",
    "linear_kernel_fusion", "training_mean",
)


def vicreg_loss(parameters, first, second, dimensions):
    """Mean agreement, mean variance hinge, and summed off-diagonal covariance."""
    split = first.shape[1] * dimensions
    left = first @ parameters[:split].reshape(first.shape[1], dimensions)
    right = second @ parameters[split:].reshape(second.shape[1], dimensions)
    agreement = jnp.mean((left - right) ** 2)
    variance = 0.0
    covariance = 0.0
    for values in (left, right):
        centered = values - jnp.mean(values, axis=0)
        cov = centered.T @ centered / (values.shape[0] - 1)
        variance += jnp.mean(jax.nn.relu(1 - jnp.sqrt(jnp.diag(cov) + 1e-4))) / 2
        off_diagonal = cov - jnp.diag(jnp.diag(cov))
        covariance += jnp.sum(off_diagonal**2) / dimensions
    return 25 * agreement + 25 * variance + covariance


VALUE_GRADIENT = jax.jit(jax.value_and_grad(vicreg_loss), static_argnums=(3,))


def projection_features(
    first, second, training, testing, seed, *, shuffled=False, dimensions=DIMENSIONS
):
    """Fit only training patients; return patient means in this fit's coordinate system."""
    normalized = []
    for values in (first, second):
        train = values[training].reshape(-1, values.shape[-1])
        mean, scale = train.mean(axis=0), train.std(axis=0)
        scale = np.where(scale > 1e-14, scale, 1.0)
        normalized.append(
            ((values[training] - mean) / scale, (values[testing] - mean) / scale)
        )
    left = normalized[0][0].reshape(-1, first.shape[-1])
    right_regions = normalized[1][0]
    if shuffled:
        # Shuffle whole patients, retaining each patient's four-region block.
        order = np.random.default_rng(seed + 10_000).permutation(len(training))
        right_regions = right_regions[order]
    right = right_regions.reshape(-1, second.shape[-1])
    initial = np.random.default_rng(seed).normal(
        0, 0.1, (first.shape[-1] + second.shape[-1]) * dimensions
    )

    def objective(parameters):
        value, gradient = VALUE_GRADIENT(parameters, left, right, dimensions)
        return float(value), np.asarray(gradient)

    initial_loss, fit = minimize_lbfgs(
        objective, initial, maximum_iterations=1000, ftol=1e-9, gtol=1e-5,
        failure="joint representation did not converge",
    )
    split = first.shape[-1] * dimensions
    first_weights = fit.x[:split].reshape(first.shape[-1], dimensions)
    second_weights = fit.x[split:].reshape(second.shape[-1], dimensions)
    train_left, test_left = [array @ first_weights for array in normalized[0]]
    train_right, test_right = [array @ second_weights for array in normalized[1]]
    train = ((train_left + train_right) / 2).mean(axis=1)
    test = ((test_left + test_right) / 2).mean(axis=1)
    diagnostics = {
        "initial_loss": initial_loss,
        "final_loss": float(fit.fun),
        "iterations": int(fit.nit),
        "training_minimum_coordinate_sd": float(
            min(
                train_left.reshape(-1, dimensions).std(axis=0, ddof=1).min(),
                train_right.reshape(-1, dimensions).std(axis=0, ddof=1).min(),
            )
        ),
        "heldout_pair_mse": float(np.mean((test_left - test_right) ** 2)),
    }
    return train, test, diagnostics


def feature_sets(first, second, training, testing, seed):
    pooled_first, pooled_second = first.mean(axis=1), second.mean(axis=1)
    concatenated = np.column_stack((pooled_first, pooled_second))
    result = {
        name: (values[training], values[testing])
        for name, values in (
            ("first", pooled_first), ("second", pooled_second), ("concatenated", concatenated)
        )
    }
    joint_train, joint_test, diagnostics = projection_features(
        first, second, training, testing, seed
    )
    result["joint"] = (joint_train, joint_test)
    result["augmented"] = (
        np.column_stack((concatenated[training], joint_train)),
        np.column_stack((concatenated[testing], joint_test)),
    )
    shuffled_train, shuffled_test, shuffled_diagnostics = projection_features(
        first, second, training, testing, seed, shuffled=True
    )
    result["shuffled_joint"] = (shuffled_train, shuffled_test)
    return result, {"paired": diagnostics, "shuffled": shuffled_diagnostics}


def kernel_predict(features, target, alpha, weight):
    """Primal equivalent of centered, unit-mean-diagonal linear kernel ridge."""
    train_blocks, test_blocks = [], []
    for name, fraction in (("first", weight), ("second", 1 - weight)):
        train, test = features[name]
        mean, scale = train.mean(axis=0), train.std(axis=0)
        scale = np.where(scale > 1e-14, scale, 1.0)
        train, test = (train - mean) / scale, (test - mean) / scale
        trace = np.mean(np.sum(train**2, axis=1))
        factor = np.sqrt(fraction / trace) if trace > 1e-14 else 0.0
        train_blocks.append(factor * train)
        test_blocks.append(factor * test)
    train, test = np.column_stack(train_blocks), np.column_stack(test_blocks)
    center = target.mean()
    coefficients = np.linalg.solve(
        train.T @ train + alpha * np.eye(train.shape[1]), train.T @ (target - center)
    )
    return center + test @ coefficients


def synthetic_data(seed):
    """Shared latent signal plus private factors and measurement noise; no tissue model."""
    rng = np.random.default_rng(seed)
    patients, regions = 120, 4
    shared = rng.normal(size=(patients, 1, 3)) + 0.4 * rng.normal(size=(patients, regions, 3))
    private = [
        rng.normal(size=(patients, 1, 3)) + 0.4 * rng.normal(size=(patients, regions, 3))
        for _ in range(2)
    ]
    views = []
    for dimension, specific in zip((24, 20), private, strict=True):
        values = (
            shared @ rng.normal(size=(3, dimension)) / np.sqrt(3)
            + specific @ rng.normal(size=(3, dimension)) / np.sqrt(3)
            + rng.normal(size=(patients, regions, dimension))
        )
        views.append(values)
    shared_target = shared.mean(axis=1) @ np.array([1.0, -0.5, 0.5])
    private_target = private[0].mean(axis=1) @ np.array([1.0, -0.5, 0.5])
    targets = {
        "shared_signal": shared_target + 0.4 * rng.normal(size=patients),
        "first_view_private_signal": private_target + 0.4 * rng.normal(size=patients),
        "unrelated_outcome": rng.normal(size=patients),
    }
    order = rng.permutation(patients)
    outer, inner = np.empty(patients, dtype=int), np.empty(patients, dtype=int)
    outer[order], inner[order] = np.arange(patients) % 3, (np.arange(patients) // 3) % 2
    return *views, targets, outer, inner


def evaluate(seed):
    first, second, targets, outer, inner = synthetic_data(seed)
    predictions = {
        outcome: {model: np.empty(len(outer)) for model in MODELS} for outcome in targets
    }
    folds = []
    for fold in range(3):
        training, testing = np.flatnonzero(outer != fold), np.flatnonzero(outer == fold)
        inner_data = []
        for inner_fold in range(2):
            fit_rows = np.flatnonzero((outer != fold) & (inner != inner_fold))
            validation = np.flatnonzero((outer != fold) & (inner == inner_fold))
            features, _ = feature_sets(
                first, second, fit_rows, validation, seed * 100 + fold * 10 + inner_fold
            )
            inner_data.append((fit_rows, validation, features))
        features, diagnostics = feature_sets(
            first, second, training, testing, seed * 100 + fold * 10 + 2
        )
        selections = {}
        for outcome, target in targets.items():
            selections[outcome] = {}
            for model in MODELS:
                if model == "training_mean":
                    predictions[outcome][model][testing] = target[training].mean()
                    continue
                candidates = [
                    (alpha, weight)
                    for alpha in ALPHAS
                    for weight in (WEIGHTS if model == "linear_kernel_fusion" else (None,))
                ]
                scores = []
                for alpha, weight in candidates:
                    residuals = []
                    for fit_rows, validation, inner_features in inner_data:
                        if model == "linear_kernel_fusion":
                            prediction = kernel_predict(
                                inner_features, target[fit_rows], alpha, weight
                            )
                        else:
                            train_x, test_x = inner_features[model]
                            prediction = fit_predict(train_x, target[fit_rows], test_x, alpha)
                        residuals.extend(prediction - target[validation])
                    scores.append(float(np.mean(np.square(residuals))))
                best = int(np.argmin(scores))
                alpha, weight = candidates[best]
                if model == "linear_kernel_fusion":
                    prediction = kernel_predict(features, target[training], alpha, weight)
                else:
                    train_x, test_x = features[model]
                    prediction = fit_predict(train_x, target[training], test_x, alpha)
                predictions[outcome][model][testing] = prediction
                selections[outcome][model] = {"alpha": alpha, "first_kernel_weight": weight}
            print(f"seed={seed} outer_fold={fold} outcome={outcome} complete", flush=True)
        folds.append({"outer_fold": fold, "diagnostics": diagnostics, "selections": selections})
    outcomes = {}
    for outcome, target in targets.items():
        outcomes[outcome] = {
            "observed": target.tolist(),
            "models": {
                model: {
                    "rmse": float(np.sqrt(np.mean((prediction - target)**2))),
                    "mae": float(np.mean(np.abs(prediction - target))),
                    "predictions": prediction.tolist(),
                }
                for model, prediction in predictions[outcome].items()
            },
        }
    return {"seed": seed, "outer_folds": outer.tolist(), "folds": folds, "outcomes": outcomes}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="New synthetic result JSON file")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("output already exists; choose a new path")
    result = {
        "data": "synthetic_only",
        "patients_per_replicate": 120,
        "regions_per_patient": 4,
        "feature_dimensions": [24, 20],
        "representation_dimensions": DIMENSIONS,
        "seeds": SEEDS,
        "loss_weights": {"agreement": 25, "variance": 25, "covariance": 1},
        "ridge_alphas": ALPHAS,
        "kernel_weights": WEIGHTS,
        "split_policy": "three_outer_two_inner_patient_folds_with_refitted_representations",
        "kernel_baseline": "NumPy linear-kernel reference; Rust CLI not executed",
        "versions": {
            "python": sys.version.split()[0], "numpy": np.__version__,
            "scipy": scipy.__version__, "jax": jax.__version__,
        },
        "replicates": [evaluate(seed) for seed in SEEDS],
    }
    # Serialization checks every reported value before creating the result file.
    encoded = json.dumps(result, indent=2, allow_nan=False) + "\n"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as stream:
        stream.write(encoded)
    print(f"Saved synthetic pilot to {args.out}", flush=True)


if __name__ == "__main__":
    main()
