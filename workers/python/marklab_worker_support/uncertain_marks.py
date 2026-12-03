"""Forward classification-uncertainty propagation into conditional mark pseudoposteriors.

Classifier fields are external distributions, never likelihoods or inferred labels.
The spatial module does not feed back into them. Every sampled label configuration
gets its own neighborhood counts and a normalized Laplace approximation before mixing.
"""

from __future__ import annotations

import json

import numpy as np
from scipy import linalg, sparse
from scipy.optimize import brentq, minimize
from scipy.spatial import cKDTree
from scipy.special import logsumexp, ndtr

from .conditional_mark import distinct_pairs, potential_design
from .protocol import ContractError, integer, number, obj


def _fields(value, required, optional, name):
    if (
        not isinstance(value, dict)
        or not required <= value.keys()
        or value.keys() - required - optional
    ):
        raise ContractError(f"{name}: missing or unknown fields")
    return value


def _name(value, name):
    if (
        not isinstance(value, str)
        or not value
        or value.strip() != value
        or len(value.encode()) > 256
    ):
        raise ContractError(f"{name} must be a nonempty identifier within 256 bytes")
    return value


def prepare(spec):
    _fields(
        spec,
        {"pattern_id", "type_ids", "radius_um", "points", "classifier", "probability_draws"},
        {"settings", "limits"},
        "input",
    )
    _name(spec["pattern_id"], "pattern_id")
    types = spec["type_ids"]
    if not isinstance(types, list) or not 2 <= len(types) <= 16:
        raise ContractError("declare 2 to 16 types; the first type is the model reference")
    for value in types:
        _name(value, "type_id")
    if len(set(types)) != len(types):
        raise ContractError("type IDs must be unique")
    radius = number(spec["radius_um"], "radius_um", 0, 1e100)
    if radius <= 0 or radius * radius == 0:
        raise ContractError("radius_um and its square must be strictly positive")
    points = spec["points"]
    if not isinstance(points, list) or not 2 <= len(points) <= 2048:
        raise ContractError("one field must contain 2 to 2048 points")
    for row in points:
        obj(row, {"point_id", "x_um", "y_um"}, "point")
        _name(row["point_id"], "point_id")
        number(row["x_um"], "x_um", -1e100, 1e100)
        number(row["y_um"], "y_um", -1e100, 1e100)
    points = sorted(points, key=lambda row: row["point_id"])
    ids = [row["point_id"] for row in points]
    if len(set(ids)) != len(ids):
        raise ContractError("point IDs must be unique")
    classifier = obj(
        spec["classifier"], {"method", "calibration_status", "provenance"}, "classifier"
    )
    if classifier["method"] not in ("single", "ensemble", "mc_dropout"):
        raise ContractError("classifier method must be single, ensemble or mc_dropout")
    if classifier["calibration_status"] not in ("unverified", "externally_calibrated"):
        raise ContractError("declare calibration_status as unverified or externally_calibrated")
    if not isinstance(classifier["provenance"], dict):
        raise ContractError("classifier provenance must describe the supplied probability source")
    try:
        provenance_bytes = json.dumps(classifier["provenance"], allow_nan=False).encode()
    except (TypeError, ValueError) as error:
        raise ContractError("classifier provenance must be finite JSON") from error
    if len(provenance_bytes) > 64 * 1024:
        raise ContractError("classifier provenance exceeds 64 KiB")
    draws = spec["probability_draws"]
    if not isinstance(draws, list) or not 1 <= len(draws) <= 32:
        raise ContractError("supply 1 to 32 coherent classifier fields")
    if classifier["method"] == "single" and len(draws) != 1:
        raise ContractError("single classifier requires exactly one probability field")
    if len(draws) * len(points) * len(types) > 1_000_000:
        raise ContractError("probability input exceeds one million values")
    for draw in draws:
        obj(draw, {"draw_id", "weight", "rows"}, "probability draw")
        _name(draw["draw_id"], "draw_id")
        if number(draw["weight"], "draw weight", 0, 1) <= 0:
            raise ContractError("draw weights must be positive")
    draws = sorted(draws, key=lambda draw: draw["draw_id"])
    if len({draw["draw_id"] for draw in draws}) != len(draws):
        raise ContractError("classifier draw IDs must be unique")
    weights = np.array([draw["weight"] for draw in draws], dtype=float)
    if abs(weights.sum() - 1) > 1e-6:
        raise ContractError("classifier draw weights must sum to one")
    weights /= weights.sum()
    probabilities = []
    for draw in draws:
        rows = draw["rows"]
        if not isinstance(rows, list) or len(rows) != len(points):
            raise ContractError("every classifier draw must contain every point exactly once")
        mapping = {}
        for row in rows:
            obj(row, {"point_id", "probabilities"}, "probability row")
            point = _name(row["point_id"], "probability point_id")
            if point in mapping:
                raise ContractError("repeated point in classifier draw")
            values = row["probabilities"]
            if not isinstance(values, list) or len(values) != len(types):
                raise ContractError("a full probability vector is required for each point")
            for value in values:
                number(value, "class probability", 0, 1)
            if abs(sum(values) - 1) > 1e-6:
                raise ContractError("class probabilities must sum to one")
            mapping[point] = values
        if set(mapping) != set(ids):
            raise ContractError("classifier point identities differ from the spatial pattern")
        values = np.asarray([mapping[point] for point in ids], dtype=float)
        probabilities.append(values / values.sum(axis=1, keepdims=True))
    settings = {
        "label_samples_per_draw": min(32, 128 // len(draws)),
        "seed": 0,
        "intercept_prior_sd": 2.0,
        "interaction_prior_sd": 0.5,
        "maximum_iterations": 100,
    }
    _fields(spec.get("settings", {}), set(), set(settings), "settings")
    settings.update(spec.get("settings", {}))
    samples = integer(settings["label_samples_per_draw"], "label_samples_per_draw", 1, 128)
    if samples * len(draws) > 128:
        raise ContractError("at most 128 complete label realizations are supported")
    integer(settings["seed"], "seed", 0, 2**32 - 1)
    integer(settings["maximum_iterations"], "maximum_iterations", 5, 1000)
    for name in ("intercept_prior_sd", "interaction_prior_sd"):
        number(settings[name], name, 0.05, 5)
    limits = {
        "maximum_edges": 100_000,
        "maximum_memory_mib": 512,
        "maximum_work_units": 50_000_000_000,
    }
    _fields(spec.get("limits", {}), set(), set(limits), "limits")
    limits.update(spec.get("limits", {}))
    integer(limits["maximum_edges"], "maximum_edges", 1, 200_000)
    integer(limits["maximum_memory_mib"], "maximum_memory_mib", 1, 4096)
    integer(limits["maximum_work_units"], "maximum_work_units", 1, 1_000_000_000_000)
    n, k, m = len(points), len(types), samples * len(draws)
    parameters = k - 1 + k * (k + 1) // 2 - 1
    work = (
        (m + 1) * settings["maximum_iterations"] * (6 * n * k * parameters**2 + 8 * parameters**3)
    )
    memory = 128 * 1024**2 + 8 * (
        8 * n * k * parameters + 4 * m * parameters**2 + n * k * len(draws) + n * m
    )
    memory += limits["maximum_edges"] * 64
    if work > limits["maximum_work_units"] or memory > limits["maximum_memory_mib"] * 1024**2:
        raise ContractError(f"resource limits exceeded: estimated work={work}, bytes={memory}")
    # Count before materializing edges; radius queries include each point itself.
    tree = cKDTree(np.array([[row["x_um"], row["y_um"]] for row in points]))
    directed = int(tree.count_neighbors(tree, radius)) - n
    if directed > 2 * limits["maximum_edges"]:
        raise ContractError("radius graph exceeds maximum_edges")
    pairs = tree.query_pairs(radius, output_type="ndarray")
    adjacency = sparse.coo_matrix(
        (
            np.ones(2 * len(pairs)),
            (np.r_[pairs[:, 0], pairs[:, 1]], np.r_[pairs[:, 1], pairs[:, 0]]),
        ),
        shape=(n, n),
    ).tocsr()
    return {
        "points": points,
        "types": types,
        "probabilities": np.array(probabilities),
        "weights": weights,
        "draw_ids": [draw["draw_id"] for draw in draws],
        "adjacency": adjacency,
        "settings": settings,
        "resources": {
            "estimated_work_units": work,
            "estimated_memory_bytes": memory,
            "limits": limits,
        },
    }


def spatial_design(labels, adjacency, types):
    """Use the existing symmetric-potential parameterization; recompute counts for these labels."""
    counts = adjacency @ np.eye(types)[labels]
    potential = potential_design(types)
    intercept = np.broadcast_to(np.eye(types)[:, 1:], (len(labels), types, types - 1))
    neighbors = np.einsum("nl,pkl->nkp", counts, potential)
    return np.concatenate((intercept, neighbors), axis=2)


def objective(parameters, design, labels, precision):
    logits = design @ parameters
    normalizer = logsumexp(logits, axis=1)
    probabilities = np.exp(logits - normalizer[:, None])
    residual = probabilities.copy()
    residual[np.arange(len(labels)), labels] -= 1
    value = float(
        np.sum(normalizer - logits[np.arange(len(labels)), labels])
        + 0.5 * np.dot(precision, parameters**2)
    )
    gradient = np.einsum("nk,nkp->p", residual, design) + precision * parameters
    return value, gradient


def hessian(parameters, design, precision):
    logits = design @ parameters
    probabilities = np.exp(logits - logsumexp(logits, axis=1, keepdims=True))
    mean_design = np.einsum("nk,nkp->np", probabilities, design)
    flat = design.reshape(-1, design.shape[2])
    result = flat.T @ (probabilities.ravel()[:, None] * flat) - mean_design.T @ mean_design
    result += np.diag(precision)
    return (result + result.T) / 2


def fit_labels(labels, adjacency, types, settings):
    design = spatial_design(labels, adjacency, types)
    precision = np.r_[
        np.full(types - 1, settings["intercept_prior_sd"] ** -2),
        np.full(design.shape[2] - types + 1, settings["interaction_prior_sd"] ** -2),
    ]
    gradient_tolerance = 1e-6
    maximum_iterations = settings["maximum_iterations"]
    result = minimize(
        objective,
        np.zeros(len(precision)),
        args=(design, labels, precision),
        jac=True,
        hess=lambda theta, *_: hessian(theta, design, precision),
        method="trust-exact",
        options={"gtol": gradient_tolerance, "maxiter": maximum_iterations},
    )
    parameters, value, gradient = result.x, result.fun, result.jac
    iterations = int(result.nit)
    if result.status == 2 and iterations + 2 <= maximum_iterations:
        # Predicted improvement can round to zero near the mode. SciPy omits the
        # stalled trial from nit, so charge both that trial and one Newton step.
        parameters = parameters - linalg.solve(result.hess, gradient, assume_a="pos")
        value, gradient = objective(parameters, design, labels, precision)
        iterations += 2
    elif not result.success:
        raise ContractError(f"conditional mark MAP did not converge: {result.message}")
    gradient_norm = float(np.linalg.norm(gradient))
    if not (
        np.isfinite(parameters).all() and np.isfinite(value) and gradient_norm < gradient_tolerance
    ):
        raise ContractError("conditional mark MAP did not converge to a finite stationary point")
    curvature = hessian(parameters, design, precision)
    eigenvalues = np.linalg.eigvalsh(curvature)
    if (
        not np.isfinite(curvature).all()
        or eigenvalues[0] <= 0
        or eigenvalues[-1] / eigenvalues[0] > 1e12
    ):
        raise ContractError("conditional mark curvature is singular or ill-conditioned")
    covariance = linalg.cho_solve(linalg.cho_factor(curvature), np.eye(len(precision)))
    if not np.isfinite(covariance).all():
        raise ContractError("conditional mark covariance is non-finite")
    return {
        "mean": parameters,
        "covariance": covariance,
        "iterations": iterations,
        "gradient_norm": gradient_norm,
    }


def mixture_summary(means, variances, weights):
    means, variances, weights = map(np.asarray, (means, variances, weights))
    if not np.isfinite(means).all() or not np.isfinite(variances).all() or np.any(variances <= 0):
        raise ContractError("non-finite or nonpositive affinity variance")
    mean = float(weights @ means)
    within = float(weights @ variances)
    between = float(weights @ (means - mean) ** 2)
    sd = np.sqrt(variances)
    lower, upper = float(np.min(means - 10 * sd)), float(np.max(means + 10 * sd))

    def quantile(p):
        return float(
            brentq(lambda value: float(weights @ ndtr((value - means) / sd)) - p, lower, upper)
        )

    return {
        "mean": mean,
        "within_spatial_variance": within,
        "between_label_variance": between,
        "total_variance": within + between,
        "interval_lower": quantile(0.025),
        "interval_upper": quantile(0.975),
        "probability_positive": float(weights @ ndtr(means / sd)),
    }


def _affinities(fits, weights, types):
    design = potential_design(len(types))
    rows = []
    for left, right in distinct_pairs(len(types)):
        contrast = np.r_[
            np.zeros(len(types) - 1),
            design[:, left, right] - 0.5 * (design[:, left, left] + design[:, right, right]),
        ]
        means = [float(contrast @ fit["mean"]) for fit in fits]
        variances = [float(contrast @ fit["covariance"] @ contrast) for fit in fits]
        rows.append(
            {
                "type_a": types[left],
                "type_b": types[right],
                **mixture_summary(means, variances, weights),
            }
        )
    return rows


def _coexistence_probabilities(probabilities, weights, pairs):
    """Accumulate the probability of seeing both types, even when both are rare."""
    left, right = np.asarray(pairs).T
    shape = (len(weights), len(pairs))
    neither = np.ones(shape)
    only_left = np.zeros(shape)
    only_right = np.zeros(shape)
    both = np.zeros(shape)
    for point in probabilities.transpose(1, 0, 2):
        pa, pb = point[:, left], point[:, right]
        both += only_left * pb + only_right * pa
        only_left = only_left * (1 - pb) + neither * pa
        only_right = only_right * (1 - pa) + neither * pb
        neither *= np.maximum(1 - pa - pb, 0)
    return np.clip(weights @ both, 0, 1)


def run(spec):
    data = prepare(spec)
    probabilities, weights = data["probabilities"], data["weights"]
    adjacency, types, settings = data["adjacency"], data["types"], data["settings"]
    samples = settings["label_samples_per_draw"]
    cache, fit_weights, draw_keys = {}, {}, []
    for draw_index, (field, weight) in enumerate(zip(probabilities, weights, strict=True)):
        # A draw supplies one coherent probability field for ALL points in each realization.
        rng = np.random.default_rng([settings["seed"], draw_index])
        cumulative = np.cumsum(field, axis=1)
        cumulative[:, -1] = 1
        keys = []
        for _ in range(samples):
            labels = np.sum(rng.random((len(field), 1)) >= cumulative, axis=1).astype(np.uint8)
            key = labels.tobytes()
            if key not in cache:
                cache[key] = fit_labels(labels, adjacency, len(types), settings)
            fit_weights[key] = fit_weights.get(key, 0) + weight / samples
            keys.append(key)
        draw_keys.append(keys)
    fits = [cache[key] for key in fit_weights]
    mixture_weights = np.array(list(fit_weights.values()))
    mixture_weights /= mixture_weights.sum()
    affinities = _affinities(fits, mixture_weights, types)
    design = potential_design(len(types))
    pairs = distinct_pairs(len(types))
    coexistence = _coexistence_probabilities(probabilities, weights, pairs)
    for effect, (a, b), coexist in zip(affinities, pairs, coexistence, strict=True):
        contrast = np.r_[
            np.zeros(len(types) - 1), design[:, a, b] - 0.5 * (design[:, a, a] + design[:, b, b])
        ]
        sampling_variance = 0.0
        for weight, field, keys in zip(weights, probabilities, draw_keys, strict=True):
            means = np.array([contrast @ cache[key]["mean"] for key in keys])
            if samples > 1:
                sampling_variance += weight**2 * means.var(ddof=1) / samples
            elif np.any((field > 0) & (field < 1)):
                sampling_variance = None
                break
        effect["label_monte_carlo_se_mean"] = (
            None if sampling_variance is None else float(np.sqrt(sampling_variance))
        )
        effect["type_coexistence_probability"] = float(coexist)
    baseline_labels = np.argmax(np.einsum("d,dnk->nk", weights, probabilities), axis=1).astype(
        np.uint8
    )
    baseline = cache.get(baseline_labels.tobytes())
    if baseline is None:
        baseline = fit_labels(baseline_labels, adjacency, len(types), settings)
    counts = probabilities.sum(axis=1)
    expected = weights @ counts
    conditional_variance = weights @ np.sum(probabilities * (1 - probabilities), axis=1)
    between = weights @ (counts - expected) ** 2
    pair_mass = sum(
        weight * (field.T @ (adjacency @ field))
        for weight, field in zip(weights, probabilities, strict=True)
    )
    composition = [
        {
            "type_id": name,
            "expected_count": float(expected[k]),
            "expected_proportion": float(expected[k] / len(data["points"])),
            "conditional_label_variance": float(conditional_variance[k]),
            "classifier_draw_variance": float(between[k]),
            "total_count_variance": float(conditional_variance[k] + between[k]),
        }
        for k, name in enumerate(types)
    ]
    result = {
        "format": "marklab.uncertain_mark_interactions",
        "version": 1,
        "claim_status": "research_only_uncertain_mark_pseudolikelihood",
        "fit_state": "approximate_only",
        "pattern_id": spec["pattern_id"],
        "point_count": len(data["points"]),
        "type_ids": types,
        "radius_um": spec["radius_um"],
        "undirected_edges": adjacency.nnz // 2,
        "classifier": spec["classifier"],
        "classifier_draw_ids": data["draw_ids"],
        "classifier_draw_weights": weights.tolist(),
        "settings": settings,
        "label_realizations": len(probabilities) * samples,
        "distinct_label_fields": len(fits),
        "model": "fixed_location_symmetric_conditional_mark_pseudolikelihood",
        "propagation": "external_classifier_distribution_without_spatial_feedback",
        "posterior_approximation": "finite_mixture_of_normalized_laplace_fits",
        "interaction_support": "observed_radius_graph" if adjacency.nnz else "prior_only_no_edges",
        "composition": composition,
        "soft_pairs": {
            "expected_directed_pair_mass": pair_mass.tolist(),
            "expected_same_type_fraction": float(np.trace(pair_mass) / adjacency.nnz)
            if adjacency.nnz
            else None,
        },
        "pair_affinities": affinities,
        "hard_label_baseline": {
            "assignment": "argmax_mean_probability_first_type_breaks_ties",
            "class_counts": np.bincount(baseline_labels, minlength=len(types)).tolist(),
            "pair_affinities": _affinities([baseline], [1.0], types),
        },
        "diagnostics": {
            "maximum_iterations": max(fit["iterations"] for fit in [*fits, baseline]),
            "maximum_gradient_norm": max(fit["gradient_norm"] for fit in [*fits, baseline]),
        },
        "resources": data["resources"],
    }
    json.dumps(result, allow_nan=False)
    return result
