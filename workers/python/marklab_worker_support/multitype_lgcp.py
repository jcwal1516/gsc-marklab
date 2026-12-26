"""Every backend fits the same patient-replicated log-Gaussian Cox process on exact quadrature
windows. For type ``t`` at quadrature node ``n`` of pattern ``s`` belonging to patient ``p``::

    log mu[t, n] = intercept[t] + group_effect[t] * group[p] + covariate_effect[t] * x[n]
                   + patient_effect[p, t] + pattern_effect[s, t] + latent[t, n] + log w[n]
    count[n, t] ~ Poisson(mu[t, n])

Pattern effects are centred within each patient and latent fields within each pattern, which
identifies the intercepts. The PyMC fixed-kernel request is the source contract; the PyMC
inferred-kernel request wraps it.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from . import versions
from .arbitrary_window import distance_blocks, node_count_check
from .nuts_contract import nuts_sampling
from .posterior import summary
from .protocol import (
    BACKEND_KEYS,
    ContractError,
    envelope,
    exact,
    identities,
    integer,
    number,
    obj,
    sha256_digest,
)
from .pymc_request import validate_policy

FIXED_KERNEL_REQUEST_FORMAT = "marklab.pymc_replicated_arbitrary_window_multitype_lgcp_request"
INFERRED_KERNEL_REQUEST_FORMAT = (
    "marklab.pymc_replicated_arbitrary_window_multitype_lgcp_inferred_kernel_request"
)


def validate_fixed_kernel_request(request: Any, lock_sha: str, worker_sha: str) -> dict[str, Any]:
    request = envelope(
        request,
        {
            "format",
            "version",
            "backend",
            "input_sha256",
            "reference_group",
            "comparison_group",
            "type_ids",
            "reference_type",
            "patients",
            "patterns",
            "nodes",
            "node_type_counts",
            "cholesky",
            "priors",
            "sampling",
            "diagnostic_policy",
            "resources",
        },
        FIXED_KERNEL_REQUEST_FORMAT,
        ("pymc", versions.PYMC, lock_sha, worker_sha),
    )
    input_sha = sha256_digest(request["input_sha256"], "input_sha256")
    types = identities(request["type_ids"], "type_ids", 3, 8)
    exact(request["reference_type"], types[0], "reference_type")
    patients = request["patients"]
    patterns = request["patterns"]
    nodes = request["nodes"]
    counts = request["node_type_counts"]
    if not all(isinstance(rows, list) for rows in (patients, patterns, nodes, counts)):
        raise ContractError("hierarchy rows are invalid")
    patient_ids = [row["patient_id"] for row in patients]
    pattern_ids = [row["pattern_id"] for row in patterns]
    if patient_ids != sorted(set(patient_ids)) or pattern_ids != sorted(set(pattern_ids)):
        raise ContractError("patient or pattern identities are not canonical")
    last_patient = len(patients) - 1
    last_pattern = len(patterns) - 1
    patient_groups = np.asarray(
        [integer(row["group_index"], "patient.group_index", 0, 1) for row in patients],
        dtype=np.float64,
    )
    if set(patient_groups.tolist()) != {0.0, 1.0}:
        raise ContractError("both groups are required")
    pattern_patients = np.asarray(
        [
            integer(row["patient_index"], "pattern.patient_index", 0, last_patient)
            for row in patterns
        ],
        dtype=np.int64,
    )
    node_patterns = np.asarray(
        [integer(row["pattern_index"], "node.pattern_index", 0, last_pattern) for row in nodes],
        dtype=np.int64,
    )
    node_patients = np.asarray(
        [integer(row["patient_index"], "node.patient_index", 0, last_patient) for row in nodes],
        dtype=np.int64,
    )
    if np.any(node_patients != pattern_patients[node_patterns]):
        raise ContractError("node hierarchy differs")
    weights = np.asarray([number(row["weight_um2"], "node.weight") for row in nodes])
    covariate = np.asarray([number(row["covariate"], "node.covariate") for row in nodes])
    if np.any(weights <= 0.0):
        raise ContractError("node weights must be positive")
    if len(counts) != len(nodes) * len(types):
        raise ContractError("node-type table is incomplete")
    node_index = np.empty(len(counts), dtype=np.int64)
    type_index = np.empty(len(counts), dtype=np.int64)
    observed = np.empty(len(counts), dtype=np.int64)
    for index, row in enumerate(counts):
        row = obj(row, {"node_index", "type_index", "count"}, f"counts[{index}]")
        node_index[index] = integer(row["node_index"], "count.node_index", 0, len(nodes) - 1)
        type_index[index] = integer(row["type_index"], "count.type_index", 0, len(types) - 1)
        observed[index] = integer(row["count"], "count", 0, 2**63 - 1)
        exact(node_index[index], index // len(types), "count node order")
        exact(type_index[index], index % len(types), "count type order")
    for pattern_index, pattern in enumerate(patterns):
        selected_nodes = node_patterns == pattern_index
        if int(selected_nodes.sum()) != int(pattern["node_count"]):
            raise ContractError("pattern node count differs")
        selected_rows = selected_nodes[node_index]
        if int(observed[selected_rows].sum()) != int(pattern["event_count"]):
            raise ContractError("pattern event count differs")
        weight_total = float(weights[selected_nodes].sum())
        area = number(pattern["window_area_um2"], "pattern.area")
        tolerance = 1e-10 * max(1.0, abs(float(pattern["window_area_um2"])))
        if abs(weight_total - area) > tolerance:
            raise ContractError("pattern weights do not conserve area")
    dimension = len(nodes)
    cholesky = np.asarray(
        [number(value, "cholesky[]") for value in request["cholesky"]], dtype=np.float64
    )
    if cholesky.size != dimension * dimension:
        raise ContractError("Cholesky dimensions differ")
    cholesky = cholesky.reshape(dimension, dimension)
    if np.max(np.abs(np.triu(cholesky, 1))) > 1e-14 or np.any(np.diag(cholesky) <= 0.0):
        raise ContractError("physical block Cholesky is invalid")
    priors = obj(
        request["priors"],
        {
            "intercept_mean",
            "intercept_sd",
            "group_effect_sd",
            "covariate_effect_sd",
            "patient_sd_scale",
            "pattern_sd_scale",
            "field_amplitude",
            "field_length_scale_um",
            "jitter",
        },
        "priors",
    )
    prior = {name: number(value, f"priors.{name}") for name, value in priors.items()}
    if min(value for name, value in prior.items() if name != "intercept_mean") <= 0.0:
        raise ContractError("prior scales must be positive")
    sampling = nuts_sampling(request["sampling"], "sampling")
    policy = validate_policy(request["diagnostic_policy"])
    resources = obj(
        request["resources"],
        {
            "maximum_patients",
            "maximum_patterns",
            "maximum_types",
            "maximum_nodes_per_pattern",
            "maximum_total_nodes",
            "maximum_total_node_type_rows",
            "maximum_total_events",
            "maximum_draw_node_type_work",
            "draw_node_type_work",
            "timeout_seconds",
        },
        "resources",
    )
    work = sampling["chains"] * sampling["draws"] * len(counts)
    exact(resources["draw_node_type_work"], work, "resources.draw_work")
    maximum_nodes_per_pattern = integer(
        resources["maximum_nodes_per_pattern"], "resources.nodes_per_pattern", 4, 36
    )
    # The ceilings are validated lazily, in this order, as the original contract did.
    if (
        len(patients) > integer(resources["maximum_patients"], "resources.patients", 8, 32)
        or len(patterns) > integer(resources["maximum_patterns"], "resources.patterns", 16, 64)
        or len(types) > integer(resources["maximum_types"], "resources.types", 3, 8)
        or any(int(pattern["node_count"]) > maximum_nodes_per_pattern for pattern in patterns)
        or len(nodes) > integer(resources["maximum_total_nodes"], "resources.nodes", 64, 512)
        or len(counts)
        > integer(resources["maximum_total_node_type_rows"], "resources.rows", 1, 4096)
        or int(observed.sum())
        > integer(resources["maximum_total_events"], "resources.events", 1, 2**63 - 1)
        or work > integer(resources["maximum_draw_node_type_work"], "resources.work", 1, 2**63 - 1)
    ):
        raise ContractError("resource ceiling exceeded")
    integer(resources["timeout_seconds"], "resources.timeout", 1, 3_600)
    return {
        "request": request,
        "input_sha": input_sha,
        "types": types,
        "patient_ids": patient_ids,
        "pattern_ids": pattern_ids,
        "patient_groups": patient_groups,
        "pattern_patients": pattern_patients,
        "node_patterns": node_patterns,
        "node_patients": node_patients,
        "weights": weights,
        "covariate": covariate,
        "node_index": node_index,
        "type_index": type_index,
        "observed": observed,
        "cholesky": cholesky,
        "priors": prior,
        **sampling,
        "policy": policy,
    }


def positive(value: Any, path: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ContractError(f"{path} must be numeric")
    result = float(value)
    if not math.isfinite(result) or result <= 0.0:
        raise ContractError(f"{path} must be finite and positive")
    return result


def validate_inferred_kernel_request(
    request: Any, lock_sha: str, worker_sha: str, source_worker_sha: str
) -> tuple[dict[str, Any], dict[str, Any]]:
    """``worker_sha`` identifies the PyMC inferred-kernel worker and ``source_worker_sha`` the PyMC
    fixed-kernel worker. The fixed-kernel field amplitude and length scale become the half-normal
    prior scales of the inferred kernel.
    """
    request = envelope(
        request,
        {
            "format",
            "version",
            "backend",
            "source_backend",
            "source_request_sha256",
            "source_request",
            "kernel_priors",
            "resources",
        },
        INFERRED_KERNEL_REQUEST_FORMAT,
        ("pymc", versions.PYMC, lock_sha, worker_sha),
    )
    source_backend = obj(request["source_backend"], BACKEND_KEYS, "source_backend")
    exact(source_backend, request["source_request"]["backend"], "source backend")
    source_sha = sha256_digest(request["source_request_sha256"], "source request digest")
    config = validate_fixed_kernel_request(request["source_request"], lock_sha, source_worker_sha)
    priors = obj(
        request["kernel_priors"],
        {"field_amplitude_scale", "field_length_scale_scale_um", "jitter"},
        "kernel_priors",
    )
    amplitude = positive(priors["field_amplitude_scale"], "amplitude scale")
    length = positive(priors["field_length_scale_scale_um"], "length scale")
    jitter = positive(priors["jitter"], "jitter")
    exact(config["priors"]["field_amplitude"], amplitude, "source amplitude reference")
    exact(config["priors"]["field_length_scale_um"], length, "source length reference")
    exact(config["priors"]["jitter"], jitter, "source jitter")
    resources = obj(
        request["resources"],
        {"maximum_kernel_cube_work", "kernel_cube_work", "maximum_tree_depth", "timeout_seconds"},
        "resources",
    )
    sizes = np.bincount(config["node_patterns"], minlength=len(config["pattern_ids"]))
    work = int(np.sum(sizes.astype(object) ** 3))
    exact(resources["kernel_cube_work"], work, "kernel cube work")
    if work > int(resources["maximum_kernel_cube_work"]):
        raise ContractError("kernel cube work exceeds maximum")
    depth = resources["maximum_tree_depth"]
    if isinstance(depth, bool) or not isinstance(depth, int) or not 10 <= depth <= 14:
        raise ContractError("maximum tree depth is outside [10, 14]")
    integer(resources["timeout_seconds"], "resources.timeout", 1, 3_600)
    config.update(
        {
            "outer_request": request,
            "source_request_sha256": source_sha,
            "amplitude_scale": amplitude,
            "length_scale": length,
            "kernel_jitter": jitter,
            "kernel_cube_work": work,
            "maximum_tree_depth": depth,
        }
    )
    return request, config


def pattern_distances(config: dict[str, Any]) -> list[tuple[np.ndarray, np.ndarray]]:
    return distance_blocks(
        config["request"]["nodes"], config["node_patterns"], len(config["pattern_ids"])
    )


def center_patterns_within_patients(pattern_raw: np.ndarray, config: dict[str, Any]) -> None:
    for patient in range(len(config["patient_ids"])):
        selected = config["pattern_patients"] == patient
        pattern_raw[:, selected, :] -= pattern_raw[:, selected, :].mean(axis=1, keepdims=True)


def hierarchy_effect_draws(
    config: dict[str, Any],
    patient_sd: np.ndarray,
    patient_raw: np.ndarray,
    pattern_sd: np.ndarray,
    pattern_raw: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    patient_effect = patient_sd[:, None, :] * patient_raw
    pattern_centered = pattern_raw.copy()
    center_patterns_within_patients(pattern_centered, config)
    pattern_effect = pattern_sd[:, None, :] * pattern_centered
    return patient_effect, pattern_effect


def fixed_kernel_latent_draws(config: dict[str, Any], field_raw: np.ndarray) -> np.ndarray:
    latent = np.einsum("dkn,mn->dkm", field_raw, config["cholesky"])
    for pattern in range(len(config["pattern_ids"])):
        selected = config["node_patterns"] == pattern
        latent[:, :, selected] -= latent[:, :, selected].mean(axis=2, keepdims=True)
    return latent


def log_expected_counts(
    config: dict[str, Any],
    draws: dict[str, np.ndarray],
    patient_effect: np.ndarray,
    pattern_effect: np.ndarray,
    latent: np.ndarray,
) -> np.ndarray:
    """Shape ``(draw, type, node)``."""
    node_groups = config["patient_groups"][config["node_patients"]]
    node_patient_effect = np.transpose(patient_effect[:, config["node_patients"], :], (0, 2, 1))
    node_pattern_effect = np.transpose(pattern_effect[:, config["node_patterns"], :], (0, 2, 1))
    return (
        draws["intercept"][:, :, None]
        + draws["group_effect"][:, :, None] * node_groups[None, None, :]
        + draws["covariate_effect"][:, :, None] * config["covariate"][None, None, :]
        + node_patient_effect
        + node_pattern_effect
        + latent
        + np.log(config["weights"])[None, None, :]
    )


def expected_count_rows(config: dict[str, Any], log_expected: np.ndarray) -> np.ndarray:
    """Expected counts in node-type row order from ``log_expected_counts``."""
    return np.exp(log_expected)[:, config["type_index"], config["node_index"]]


def summarize(values: Any, chains: int) -> dict[str, float]:
    return summary(values, dtype=np.float64, chains=chains)


def type_rows(config: dict[str, Any], flat: dict[str, np.ndarray]) -> list[dict[str, Any]]:
    return [
        {
            "type_id": identity,
            "intercept": summarize(flat["intercept"][:, index], config["chains"]),
            "group_effect": summarize(flat["group_effect"][:, index], config["chains"]),
            "covariate_effect": summarize(flat["covariate_effect"][:, index], config["chains"]),
            "patient_sd": summarize(flat["patient_sd"][:, index], config["chains"]),
            "pattern_sd": summarize(flat["pattern_sd"][:, index], config["chains"]),
        }
        for index, identity in enumerate(config["types"])
    ]


def group_effect_differences(
    config: dict[str, Any], group_effect: np.ndarray
) -> list[dict[str, Any]]:
    types = config["types"]
    return [
        {
            "type_a": types[left],
            "type_b": types[right],
            "difference": summarize(
                group_effect[:, left] - group_effect[:, right], config["chains"]
            ),
        }
        for left in range(len(types))
        for right in range(left + 1, len(types))
    ]


def owner_type_effects(
    owner_ids: list[str], types: list[str], effect: np.ndarray, chains: int
) -> list[dict[str, Any]]:
    return [
        {
            "owner_id": owner,
            "type_id": identity,
            "effect": summarize(effect[:, owner_index, type_index], chains),
        }
        for owner_index, owner in enumerate(owner_ids)
        for type_index, identity in enumerate(types)
    ]


def node_type_rows(
    config: dict[str, Any], latent: np.ndarray, expected: np.ndarray
) -> list[dict[str, Any]]:
    nodes = config["request"]["nodes"]
    rows = []
    pairs = zip(config["node_index"], config["type_index"], strict=True)
    for row, (node, type_index) in enumerate(pairs):
        rows.append(
            {
                "pattern_id": nodes[int(node)]["pattern_id"],
                "node_id": nodes[int(node)]["node_id"],
                "type_id": config["types"][int(type_index)],
                "latent_effect": summarize(latent[:, int(type_index), int(node)], config["chains"]),
                "expected_count": summarize(expected[:, row], config["chains"]),
            }
        )
    return rows


def pattern_type_predictive(config: dict[str, Any], replicated: np.ndarray) -> list[dict[str, Any]]:
    predictive = []
    row_patterns = config["node_patterns"][config["node_index"]]
    for pattern_index, pattern_id in enumerate(config["pattern_ids"]):
        for type_index, type_id in enumerate(config["types"]):
            selected = (row_patterns == pattern_index) & (config["type_index"] == type_index)
            check = node_count_check(config["observed"][selected], replicated[:, selected])
            predictive.append({"pattern_id": pattern_id, "type_id": type_id, **check})
    return predictive


def posterior_sections(
    config: dict[str, Any],
    flat: dict[str, np.ndarray],
    patient_effect: np.ndarray,
    pattern_effect: np.ndarray,
    latent: np.ndarray,
    expected: np.ndarray,
) -> dict[str, list[dict[str, Any]]]:
    """All arrays are draw-major."""
    types, chains = config["types"], config["chains"]
    return {
        "type_posteriors": type_rows(config, flat),
        "group_effect_differences": group_effect_differences(config, flat["group_effect"]),
        "patient_type_effects": owner_type_effects(
            config["patient_ids"], types, patient_effect, chains
        ),
        "pattern_type_effects": owner_type_effects(
            config["pattern_ids"], types, pattern_effect, chains
        ),
        "node_type_posteriors": node_type_rows(config, latent, expected),
    }


def centering_constraints_hold(
    config: dict[str, Any], pattern_effect: np.ndarray, latent: np.ndarray
) -> bool:
    patterns_centered = all(
        np.max(np.abs(pattern_effect[:, config["pattern_patients"] == patient, :].sum(axis=1)))
        < 1e-10
        for patient in range(len(config["patient_ids"]))
    )
    return patterns_centered and all(
        np.max(np.abs(latent[:, :, config["node_patterns"] == pattern].sum(axis=2))) < 1e-10
        for pattern in range(len(config["pattern_ids"]))
    )


def moment_check(
    component: str,
    values: np.ndarray,
    expected_mean: float,
    expected_sd: float,
    maximum_mean_error_sd: float,
    maximum_relative_sd_error: float,
) -> dict[str, Any]:
    flat = np.asarray(values, dtype=np.float64).reshape(-1)
    observed_mean = float(flat.mean())
    observed_sd = float(flat.std(ddof=1))
    mean_error_sd = abs(observed_mean - expected_mean) / expected_sd
    relative_sd_error = abs(observed_sd - expected_sd) / expected_sd
    return {
        "component": component,
        "expected_mean": expected_mean,
        "observed_mean": observed_mean,
        "mean_error_sd": mean_error_sd,
        "expected_sd": expected_sd,
        "observed_sd": observed_sd,
        "relative_sd_error": relative_sd_error,
        "passes": bool(
            mean_error_sd <= maximum_mean_error_sd
            and relative_sd_error <= maximum_relative_sd_error
        ),
    }
