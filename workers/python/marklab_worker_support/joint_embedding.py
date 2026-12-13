"""Group-balanced linear VICReg for explicitly paired numeric observations.

This module is called by the joint-embedding worker. It fits two projections, not
an image encoder, a spatial correspondence model, or a probability distribution.
"""

from __future__ import annotations

import json
from collections import Counter

import jax
import jax.numpy as jnp
import numpy as np
from scipy import linalg

from .factor_models import minimize_lbfgs
from .protocol import ContractError, fields, identifier, integer, number, obj
from .standardization import inactive_mask, inactive_names

jax.config.update("jax_enable_x64", True)

SIDES = ("first", "second")
MODELS = (*SIDES, "concatenated", "joint", "augmented", "linear_kernel_fusion", "mean")
DEFAULT_SETTINGS = {"dimensions": 8, "seed": 0, "maximum_iterations": 1000}
DEFAULT_LIMITS = {"maximum_memory_mib": 512, "maximum_work_units": 50_000_000_000}
MAX_VALUES = 1_000_000
MAX_PARAMETERS = 65_536


def _views(value):
    obj(value, set(SIDES), "views")
    for side in SIDES:
        view = obj(value[side], {"name", "feature_names", "provenance"}, f"views.{side}")
        identifier(view["name"], "view name")
        names = view["feature_names"]
        if not isinstance(names, list) or not 1 <= len(names) <= 4096:
            raise ContractError("each view requires 1 to 4096 named features")
        for name in names:
            identifier(name, "feature name")
        if len(set(names)) != len(names):
            raise ContractError("feature names within a view must be unique")
        if not isinstance(view["provenance"], dict):
            raise ContractError("view provenance must be an object describing feature preparation")
        try:
            json.dumps(view["provenance"], allow_nan=False)
        except (ValueError, TypeError) as error:
            raise ContractError("view provenance must be finite JSON") from error
    if value["first"]["name"] == value["second"]["name"]:
        raise ContractError("the two view names must be distinct")
    return value


def _settings(value):
    fields(value, set(), set(DEFAULT_SETTINGS), "settings")
    result = DEFAULT_SETTINGS | value
    integer(result["dimensions"], "dimensions", 1, 32)
    integer(result["seed"], "seed", 0, 2**32 - 1)
    integer(result["maximum_iterations"], "maximum_iterations", 10, 5000)
    return result


def _data(spec):
    views = _views(spec["views"])
    rows = spec["rows"]
    if not isinstance(rows, list) or not 1 <= len(rows) <= 100_000:
        raise ContractError("rows must contain 1 to 100000 paired observations")
    columns = sum(len(views[side]["feature_names"]) for side in SIDES)
    if len(rows) * columns > MAX_VALUES:
        raise ContractError("paired input exceeds one million numeric values")
    ids = set()
    for row in rows:
        obj(row, {"id", "group_id", *SIDES}, "row")
        row_id = identifier(row["id"], "row id")
        if row_id in ids:
            raise ContractError("row IDs must be unique")
        ids.add(row_id)
        identifier(row["group_id"], "group_id")
        for side in SIDES:
            values = row[side]
            if not isinstance(values, list) or len(values) != len(views[side]["feature_names"]):
                raise ContractError(
                    "each row must have both complete views in declared feature order"
                )
            for value in values:
                number(value, "feature", -1e100, 1e100)
    rows = sorted(rows, key=lambda row: row["id"])
    groups = sorted({row["group_id"] for row in rows})
    if len(groups) > 10_000:
        raise ContractError("at most 10000 independent groups are supported")
    indices = {group: index for index, group in enumerate(groups)}
    return {
        "views": views,
        "rows": rows,
        "groups": groups,
        "membership": np.array([indices[row["group_id"]] for row in rows]),
        **{side: np.array([row[side] for row in rows], dtype=float) for side in SIDES},
    }


def _evaluation(value, groups, dimensions):
    obj(
        value,
        {"groups", "outer_folds", "inner_folds", "ridge_penalties", "target_name", "target_unit"},
        "evaluation",
    )
    identifier(value["target_name"], "target_name")
    identifier(value["target_unit"], "target_unit")
    outer_count = integer(value["outer_folds"], "outer_folds", 2, 10)
    inner_count = integer(value["inner_folds"], "inner_folds", 2, 10)
    penalties = value["ridge_penalties"]
    if not isinstance(penalties, list) or not 1 <= len(penalties) <= 16:
        raise ContractError("declare 1 to 16 positive ridge penalties")
    for penalty in penalties:
        number(penalty, "ridge penalty", 1e-8, 1e8)
    if penalties != sorted(set(penalties)):
        raise ContractError("ridge penalties must be unique and increasing")
    records = value["groups"]
    if not isinstance(records, list) or len(records) != len(groups):
        raise ContractError("evaluation must declare each independent group exactly once")
    by_id = {}
    for record in records:
        obj(record, {"group_id", "target", "outer_fold", "inner_fold"}, "evaluation group")
        group = identifier(record["group_id"], "group_id")
        if group in by_id:
            raise ContractError("evaluation groups must be unique")
        number(record["target"], "target", -1e100, 1e100)
        integer(record["outer_fold"], "outer_fold", 0, outer_count - 1)
        integer(record["inner_fold"], "inner_fold", 0, inner_count - 1)
        by_id[group] = record
    if set(by_id) != set(groups):
        raise ContractError("evaluation groups must exactly match the paired rows")
    outer = np.array([by_id[group]["outer_fold"] for group in groups])
    inner = np.array([by_id[group]["inner_fold"] for group in groups])
    splits = []
    for fold in range(outer_count):
        train, test = np.flatnonzero(outer != fold), np.flatnonzero(outer == fold)
        if not len(test):
            raise ContractError("every outer fold must have held-out groups")
        nested = []
        for inner_fold in range(inner_count):
            fit = np.flatnonzero((outer != fold) & (inner != inner_fold))
            validation = np.flatnonzero((outer != fold) & (inner == inner_fold))
            if len(fit) < max(4, dimensions + 1) or not len(validation):
                raise ContractError(
                    "each inner split needs validation groups and at least "
                    "max(4, dimensions+1) training groups"
                )
            nested.append((fit, validation))
        splits.append((train, test, nested))
    return np.array([by_id[group]["target"] for group in groups]), outer, splits


def _resources(data, settings, limits, fits, penalties=0, transform=False):
    fields(limits, set(), set(DEFAULT_LIMITS), "limits")
    limits = DEFAULT_LIMITS | limits
    memory = integer(limits["maximum_memory_mib"], "maximum_memory_mib", 1, 4096) * 1024**2
    work_limit = integer(limits["maximum_work_units"], "maximum_work_units", 1, 2_000_000_000_000)
    n, groups = len(data["rows"]), len(data["groups"])
    p = data["first"].shape[1] + data["second"].shape[1]
    d = settings["dimensions"]
    if p * d > MAX_PARAMETERS:
        raise ContractError("projections exceed 65536 parameters; reduce dimensions or features")
    if not transform and groups < max(4, d + 1):
        raise ContractError("fitting requires at least max(4, dimensions+1) independent groups")
    # Numeric arrays and L-BFGS history with a 128 MiB allowance for the Python/JAX runtime.
    # This is an admission estimate, not an OS-enforced resident-memory limit.
    estimate = 128 * 1024**2 + 8 * (
        16 * n * p + 64 * p * d + 32 * n * d + 12 * min(groups, p + d) ** 2
    )
    # Bound the result before building row dictionaries or serializing large arrays.
    output_bytes = 8192 + len(json.dumps(data["views"], ensure_ascii=True).encode())
    if transform:
        output_bytes += sum(
            6 * (len(row["id"].encode()) + len(row["group_id"].encode())) + 96 * d + 96
            for row in data["rows"]
        )
        output_bytes += sum(6 * len(group.encode()) + 32 * d + 64 for group in data["groups"])
    elif penalties:
        output_bytes += (
            len(MODELS) * sum(6 * len(group.encode()) + 256 for group in data["groups"])
            + fits * 4096
        )
    else:
        output_bytes += 32 * p * d + 96 * p
    if output_bytes > 16 * 1024**2:
        raise ContractError("estimated output exceeds 16 MiB; transform fewer rows per call")
    estimate += 4 * output_bytes
    calls = 20 * settings["maximum_iterations"] + 1
    work = n * p * d if transform else fits * calls * (4 * n * p * d + 8 * n * d * d + 40 * p * d)
    work += (
        fits * penalties * 12 * (groups * (p + d) * min(groups, p + d) + min(groups, p + d) ** 3)
    )
    if estimate > memory or work > work_limit:
        raise ContractError(
            f"joint embedding exceeds resource limits: estimated bytes={estimate}, "
            f"work units={work}"
        )
    return {
        "estimated_memory_bytes": estimate,
        "estimated_work_units": work,
        "estimated_output_bytes": output_bytes,
        "limits": limits,
    }


def _weights(membership):
    counts = Counter(membership.tolist())
    return np.array([1 / (len(counts) * counts[group]) for group in membership])


def _standardize(values, weights):
    # Rescaling first keeps weighted moments finite for very small or large physical units.
    # A feature is active unless the shared rule finds it constant about its weighted mean.
    magnitude = np.maximum(np.max(np.abs(values), axis=0), np.finfo(float).tiny)
    # Reduce each feature over contiguous rows. A matrix product can change its
    # summation order when unrelated, inactive columns change the matrix width.
    scaled = np.divide(values.T, magnitude[:, None], order="C")
    mean_scaled = np.sum(scaled * weights, axis=1)
    scaled -= mean_scaled[:, None]
    np.square(scaled, out=scaled)
    sd_scaled = np.sqrt(np.sum(scaled * weights, axis=1))
    mean = mean_scaled * magnitude
    active = ~inactive_mask(values, mean)
    scale = np.where(active, sd_scaled * magnitude, 1.0)
    standardized = (values - mean) / scale
    standardized[:, ~active] = 0
    return standardized, {"mean": mean.tolist(), "scale": scale.tolist(), "active": active.tolist()}


def loss(parameters, first, second, weights, dimensions):
    """VICReg with group-balanced population moments and fixed 25/25/1 weights."""
    split = first.shape[1] * dimensions
    left = first @ parameters[:split].reshape(first.shape[1], dimensions)
    right = second @ parameters[split:].reshape(second.shape[1], dimensions)
    agreement = jnp.sum(weights * jnp.mean((left - right) ** 2, axis=1))
    variance, covariance = 0.0, 0.0
    for values in (left, right):
        centered = values - weights @ values
        cov = centered.T @ (weights[:, None] * centered)
        variance += jnp.mean(jax.nn.relu(1 - jnp.sqrt(jnp.diag(cov) + 1e-4))) / 2
        covariance += jnp.sum((cov - jnp.diag(jnp.diag(cov))) ** 2) / dimensions
    return 25 * agreement + 25 * variance + covariance


_VALUE_GRADIENT = jax.jit(jax.value_and_grad(loss), static_argnums=(4,))


def fit_model(data, row_indices, settings, seed):
    membership = data["membership"][row_indices]
    weights = _weights(membership)
    projections, arrays, inactive = {}, [], {}
    d = settings["dimensions"]
    for side in SIDES:
        array, projection = _standardize(data[side][row_indices], weights)
        if sum(projection["active"]) < d:
            raise ContractError(
                f"{side}: fewer varying features than requested dimensions in training split"
            )
        # Inactive features are left out of the fit; their weights are reported as zero.
        active = np.array(projection["active"])
        if not active.all():
            array = array[:, active]
            inactive[side] = inactive_names(data["views"][side]["feature_names"], ~active)
        arrays.append(array)
        projections[side] = projection
    parameter_count = sum(array.shape[1] for array in arrays) * d
    initial = np.random.default_rng(seed).normal(0, 0.1, parameter_count)
    calls = 0

    def objective(parameters):
        nonlocal calls
        calls += 1
        if calls > 20 * settings["maximum_iterations"] + 1:
            raise ContractError(
                "representation optimizer exhausted its objective-evaluation budget"
            )
        value, gradient = _VALUE_GRADIENT(parameters, *arrays, weights, d)
        value, gradient = float(value), np.asarray(gradient)
        if not np.isfinite(value) or not np.isfinite(gradient).all():
            raise ContractError("representation objective or gradient is non-finite")
        return value, gradient

    initial_loss, fitted = minimize_lbfgs(
        objective,
        initial,
        maximum_iterations=settings["maximum_iterations"],
        ftol=1e-9,
        gtol=1e-5,
        failure="joint-embedding optimization did not converge",
    )
    # Fold sizes can all differ. Do not retain one compiled executable per split.
    _VALUE_GRADIENT.clear_cache()
    offset, minimum_sd, minimum_eigenvalue = 0, float("inf"), float("inf")
    for side, array in zip(SIDES, arrays, strict=True):
        size = array.shape[1] * d
        matrix = fitted.x[offset : offset + size].reshape(array.shape[1], d).copy()
        active = np.array(projections[side]["active"])
        weights_full = np.zeros((len(active), d))
        weights_full[active] = matrix
        projections[side]["weights"] = weights_full.tolist()
        offset += size
        embedded = array @ matrix
        centered = embedded - weights @ embedded
        covariance = centered.T @ (weights[:, None] * centered)
        minimum_sd = min(minimum_sd, float(np.sqrt(np.diag(covariance)).min()))
        minimum_eigenvalue = min(minimum_eigenvalue, float(np.linalg.eigvalsh(covariance).min()))
    if minimum_sd < 0.1 or minimum_eigenvalue < 1e-8:
        raise ContractError(
            "learned representation collapsed or is rank deficient; "
            "reduce dimensions or revise paired views"
        )
    model = {
        "format": "marklab.linear_joint_embedding",
        "version": 1,
        "views": data["views"],
        "settings": settings,
        "projections": projections,
        "weighting": "equal_groups_equal_rows_within_group",
    }
    diagnostics = {
        "training_rows": len(row_indices),
        "training_groups": len(set(membership.tolist())),
        "initial_loss": initial_loss,
        "final_loss": float(fitted.fun),
        "iterations": int(fitted.nit),
        "objective_evaluations": calls,
        "minimum_standard_deviation": minimum_sd,
        "minimum_covariance_eigenvalue": minimum_eigenvalue,
    }
    if inactive:
        diagnostics["inactive_features"] = inactive
    return model, diagnostics


def _validate_model(result, views):
    if (
        not isinstance(result, dict)
        or result.get("format") != "marklab.joint_embedding_fit"
        or type(result.get("version")) is not int
        or result.get("version") != 1
    ):
        raise ContractError("model must be a version-one joint-embedding fit result")
    model = obj(
        result.get("model"),
        {"format", "version", "views", "settings", "projections", "weighting"},
        "model",
    )
    if (
        model["format"] != "marklab.linear_joint_embedding"
        or type(model["version"]) is not int
        or model["version"] != 1
    ):
        raise ContractError("unsupported joint-embedding model format or version")
    if _views(model["views"]) != views:
        raise ContractError("model and input feature names, order, view names or provenance differ")
    if model["weighting"] != "equal_groups_equal_rows_within_group":
        raise ContractError("unsupported model weighting")
    settings = _settings(obj(model["settings"], set(DEFAULT_SETTINGS), "model.settings"))
    d = settings["dimensions"]
    obj(model["projections"], set(SIDES), "projections")
    if sum(len(views[s]["feature_names"]) for s in SIDES) * d > MAX_PARAMETERS:
        raise ContractError("model exceeds parameter limit")
    for side in SIDES:
        projection = obj(
            model["projections"][side], {"mean", "scale", "active", "weights"}, "projection"
        )
        p = len(views[side]["feature_names"])
        for field in ("mean", "scale", "active", "weights"):
            if not isinstance(projection[field], list) or len(projection[field]) != p:
                raise ContractError("model projection dimensions differ from feature schema")
        for value in projection["mean"]:
            number(value, "model mean", -1e100, 1e100)
        for value in projection["scale"]:
            if number(value, "model scale", 0, 1e100) <= 0:
                raise ContractError("model scales must be strictly positive")
        if (
            any(type(value) is not bool for value in projection["active"])
            or sum(projection["active"]) < d
        ):
            raise ContractError("model active-feature mask is invalid")
        for row, active in zip(projection["weights"], projection["active"], strict=True):
            if not isinstance(row, list) or len(row) != d:
                raise ContractError("model weight dimensions differ")
            for value in row:
                number(value, "projection coefficient", -1e100, 1e100)
                if not active and value != 0:
                    raise ContractError("inactive feature weights must be zero")
    return model


def _embed(data, model, indices):
    outputs = []
    for side in SIDES:
        projection = model["projections"][side]
        active = np.array(projection["active"])
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            if active.all():
                values = (data[side][indices] - projection["mean"]) / projection["scale"]
                embedded = values @ np.array(projection["weights"])
            else:
                # Inactive features standardize to zero: leave them out of the product.
                values = (
                    data[side][indices][:, active] - np.array(projection["mean"])[active]
                ) / np.array(projection["scale"])[active]
                embedded = values @ np.array(projection["weights"])[active]
        if not np.isfinite(embedded).all():
            raise ContractError("transformed representation is non-finite")
        outputs.append(embedded)
    return outputs[0], outputs[1], (outputs[0] + outputs[1]) / 2


def _pool(values, membership, groups):
    # Equal row means within each explicitly independent group.
    lookup = {group: index for index, group in enumerate(groups)}
    local = np.array([lookup[group] for group in membership])
    result = np.zeros((len(groups), values.shape[1]))
    np.add.at(result, local, values)
    return result / np.bincount(local, minlength=len(groups))[:, None]


def _features(data, groups, model):
    indices = np.flatnonzero(np.isin(data["membership"], groups))
    membership = data["membership"][indices]
    result = {side: _pool(data[side][indices], membership, groups) for side in SIDES}
    result["concatenated"] = np.column_stack([result[side] for side in SIDES])
    result["joint"] = _pool(_embed(data, model, indices)[2], membership, groups)
    result["augmented"] = np.column_stack((result["concatenated"], result["joint"]))
    return result


def _ridge_scaled(train, test, target, alpha):
    center = target.mean()
    # Original + shared features are linearly dependent by construction. SVD avoids
    # squaring their condition number, including with very small ridge penalties.
    left, singular, right = linalg.svd(train, full_matrices=False, check_finite=True)
    coefficients = right.T @ ((singular / (singular**2 + alpha)) * (left.T @ (target - center)))
    return center + test @ coefficients


def _predict(name, training, testing, target, alpha, weight=None):
    """Ridge prediction from training-standardized blocks; inactive columns are left out.

    With no active column the prediction is the intercept-only null model, the training mean.
    Returns the predictions and each block's inactive-column mask.
    """
    names = SIDES if name == "linear_kernel_fusion" else (name,)
    train_blocks, test_blocks, inactive = [], [], {}
    for side in names:
        train, test = training[side], testing[side]
        normalized, scaling = _standardize(train, np.full(len(train), 1 / len(train)))
        active = np.array(scaling["active"], dtype=bool)
        inactive[side] = ~active
        if active.all():
            transformed = (test - scaling["mean"]) / scaling["scale"]
        else:
            normalized = normalized[:, active]
            transformed = (test[:, active] - np.array(scaling["mean"])[active]) / np.array(
                scaling["scale"]
            )[active]
        if weight is not None:
            fraction = weight if side == "first" else 1 - weight
            trace = np.mean(np.sum(normalized**2, axis=1))
            factor = np.sqrt(fraction / trace) if trace > 1e-14 else 0
            normalized, transformed = factor * normalized, factor * transformed
        train_blocks.append(normalized)
        test_blocks.append(transformed)
    if all(mask.all() for mask in inactive.values()):
        return np.full(len(test_blocks[0]), target.mean()), inactive
    prediction = _ridge_scaled(
        np.column_stack(train_blocks), np.column_stack(test_blocks), target, alpha
    )
    if not np.isfinite(prediction).all():
        raise ContractError("ridge predictions are non-finite")
    return prediction, inactive


def _inactive_report(inactive, views, dimensions):
    """Name the inactive columns of each block: view features, then ``joint_<k>``."""
    names = {side: views[side]["feature_names"] for side in SIDES}
    names["joint"] = [f"joint_{k}" for k in range(dimensions)]
    layout = {
        "first": ("first",),
        "second": ("second",),
        "concatenated": SIDES,
        "joint": ("joint",),
        "augmented": (*SIDES, "joint"),
    }
    report = {}
    for block, mask in inactive.items():
        offset = 0
        for part in layout[block]:
            width = len(names[part])
            flags = mask[offset : offset + width]
            offset += width
            if flags.any():
                report[part] = inactive_names(names[part], flags)
    return report


def _evaluate(data, settings, design, targets, outer, splits):
    predictions = {name: np.empty(len(targets)) for name in MODELS}
    folds = []
    for fold, (training, testing, nested) in enumerate(splits):
        # Retain only inner predictions, not every fitted representation or feature matrix.
        scores = {name: {} for name in MODELS if name != "mean"}
        for inner_fold, (fit, validation) in enumerate(nested):
            indices = np.flatnonzero(np.isin(data["membership"], fit))
            model, _ = fit_model(data, indices, settings, settings["seed"] + fold * 11 + inner_fold)
            train_features, test_features = (
                _features(data, fit, model),
                _features(data, validation, model),
            )
            for name in scores:
                for alpha in design["ridge_penalties"]:
                    for weight in (
                        (0.0, 0.25, 0.5, 0.75, 1.0) if name == "linear_kernel_fusion" else (None,)
                    ):
                        predicted, _ = _predict(
                            name, train_features, test_features, targets[fit], alpha, weight
                        )
                        error = float(np.sum((predicted - targets[validation]) ** 2))
                        scores[name][alpha, weight] = scores[name].get((alpha, weight), 0) + error
        indices = np.flatnonzero(np.isin(data["membership"], training))
        model, diagnostics = fit_model(data, indices, settings, settings["seed"] + fold * 11 + 10)
        train_features, test_features = (
            _features(data, training, model),
            _features(data, testing, model),
        )
        selections = {}
        for name, errors in scores.items():
            # Candidate insertion order gives deterministic lower-alpha, then lower-weight ties.
            alpha, weight = min(errors, key=errors.get)
            predictions[name][testing], inactive = _predict(
                name, train_features, test_features, targets[training], alpha, weight
            )
            selections[name] = {
                "ridge_penalty": alpha,
                "first_kernel_weight": weight,
                "inner_rmse": float(np.sqrt(errors[alpha, weight] / len(training))),
            }
            report = _inactive_report(inactive, data["views"], settings["dimensions"])
            if report:
                selections[name]["inactive_features"] = report
        predictions["mean"][testing] = targets[training].mean()
        folds.append(
            {
                "outer_fold": fold,
                "training_groups": len(training),
                "test_groups": len(testing),
                "diagnostics": diagnostics,
                "selections": selections,
            }
        )
    return {
        "target_name": design["target_name"],
        "target_unit": design["target_unit"],
        "split_policy": "nested_independent_groups_with_refitted_scaling_and_representation",
        "settings": settings,
        "folds": folds,
        "models": [
            {
                "name": name,
                "rmse": float(np.sqrt(np.mean((values - targets) ** 2))),
                "mae": float(np.mean(np.abs(values - targets))),
                "predictions": [
                    {
                        "group_id": group,
                        "outer_fold": int(outer[i]),
                        "observed": float(targets[i]),
                        "predicted": float(values[i]),
                    }
                    for i, group in enumerate(data["groups"])
                ],
            }
            for name, values in predictions.items()
        ],
    }


def run(action, spec, model_result=None):
    """Complete a fit, transform, or grouped evaluation before returning finite JSON."""
    if action not in ("fit", "transform", "evaluate"):
        raise ContractError("unknown joint-embedding action")
    required = {"views", "rows"} | ({"evaluation"} if action == "evaluate" else set())
    optional = {"limits"} | ({"settings"} if action != "transform" else set())
    fields(spec, required, optional, "input")
    data = _data(spec)
    settings = _settings(spec.get("settings", {}))
    if action == "transform":
        model = _validate_model(model_result, data["views"])
        settings = model["settings"]
        resources = _resources(data, settings, spec.get("limits", {}), 0, transform=True)
        indices = np.arange(len(data["rows"]))
        first, second, shared = _embed(data, model, indices)
        group_vectors = _pool(shared, data["membership"], np.arange(len(data["groups"])))
        result = {
            "views": data["views"],
            "dimensions": settings["dimensions"],
            "rows": [
                {
                    "id": row["id"],
                    "group_id": row["group_id"],
                    "first": first[i].tolist(),
                    "second": second[i].tolist(),
                    "joint": shared[i].tolist(),
                }
                for i, row in enumerate(data["rows"])
            ],
            "groups": [
                {"group_id": group, "joint": group_vectors[i].tolist()}
                for i, group in enumerate(data["groups"])
            ],
        }
    elif action == "fit":
        resources = _resources(data, settings, spec.get("limits", {}), 1)
        model, diagnostics = fit_model(
            data, np.arange(len(data["rows"])), settings, settings["seed"]
        )
        result = {"model": model, "diagnostics": diagnostics}
    else:
        targets, outer, splits = _evaluation(
            spec["evaluation"], data["groups"], settings["dimensions"]
        )
        fits = len(splits) * (len(splits[0][2]) + 1)
        resources = _resources(
            data, settings, spec.get("limits", {}), fits, len(spec["evaluation"]["ridge_penalties"])
        )
        result = _evaluate(data, settings, spec["evaluation"], targets, outer, splits)
    result = {
        "format": f"marklab.joint_embedding_{action}",
        "version": 1,
        "claim_status": "research_only",
        "resources": resources,
        **result,
    }
    try:
        json.dumps(result, allow_nan=False)
    except (ValueError, TypeError) as error:
        raise ContractError("joint-embedding result is non-finite") from error
    return result
