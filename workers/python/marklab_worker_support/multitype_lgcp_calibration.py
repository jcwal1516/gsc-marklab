from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import numpy as np

from . import versions
from .multitype_lgcp import expected_count_rows, moment_check
from .protocol import (
    ContractError,
    backend_identity,
    envelope,
    exact,
    integer,
    number,
    obj,
    sha256_digest,
)

REQUEST_KEYS = frozenset(
    {
        "format",
        "version",
        "backend",
        "numpy_version",
        "source_request_sha256",
        "source_request",
        "calibration",
        "resources",
    }
)
HALF_NORMAL_MEAN = math.sqrt(2.0 / math.pi)
HALF_NORMAL_SD = math.sqrt(1.0 - 2.0 / math.pi)


def validate_request(
    request: Any,
    request_format: str,
    lock_sha: str,
    worker_sha: str,
    validate_source: Callable[[Any], dict[str, Any]],
    field_threshold: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """``field_threshold`` names the worker's latent-field tolerance. The ``resources`` block is
    left to the caller.
    """
    request = envelope(
        request,
        REQUEST_KEYS,
        request_format,
        ("numpy", versions.NUMPY, lock_sha, worker_sha),
    )
    exact(request["numpy_version"], versions.NUMPY, "request.numpy_version")
    source_sha = sha256_digest(request["source_request_sha256"], "request.source_request_sha256")
    config = validate_source(request["source_request"])
    thresholds = (
        "maximum_mean_error_sd",
        "maximum_relative_sd_error",
        field_threshold,
        "maximum_poisson_residual_mean",
        "maximum_poisson_residual_second_moment_error",
    )
    calibration = obj(request["calibration"], {"replicates", *thresholds}, "calibration")
    config["replicates"] = integer(calibration["replicates"], "replicates", 1024, 65536)
    for name in thresholds:
        config[name] = number(calibration[name], f"calibration.{name}", 1e-12, 1.0)
    config["source_request_sha256"] = source_sha
    return request, config


def check_work(resources: dict[str, Any], config: dict[str, Any], bytes_per_node: int) -> None:
    replicates = config["replicates"]
    types = len(config["types"])
    nodes = len(config["weights"])
    rows = len(config["observed"])
    exact(resources["node_type_rows"], rows, "resources.node_type_rows")
    work = replicates * rows
    exact(resources["simulation_node_type_work"], work, "resources.simulation_node_type_work")
    maximum_work = integer(
        resources["maximum_simulation_node_type_work"],
        "resources.maximum_simulation_node_type_work",
        1,
        10**12,
    )
    if work > maximum_work:
        raise ContractError("simulation-work ceiling exceeded")
    groups = len(config["patient_ids"]) + len(config["pattern_ids"])
    estimated_bytes = (
        replicates * types * nodes * bytes_per_node
        + replicates * types * groups * 32
        + 384 * 1024**2
    )
    exact(resources["estimated_working_bytes"], estimated_bytes, "resources.estimated_bytes")
    maximum_bytes = integer(
        resources["maximum_working_bytes"], "resources.maximum_working_bytes", 1, 8 * 1024**3
    )
    if estimated_bytes > maximum_bytes:
        raise ContractError("working-byte ceiling exceeded")


def hierarchy_prior_draws(
    rng: np.random.Generator, priors: dict[str, float], replicates: int, types: int
) -> dict[str, np.ndarray]:
    shape = (replicates, types)
    return {
        "intercept": rng.normal(priors["intercept_mean"], priors["intercept_sd"], shape),
        "group_effect": rng.normal(0.0, priors["group_effect_sd"], shape),
        "covariate_effect": rng.normal(0.0, priors["covariate_effect_sd"], shape),
        "patient_sd": np.abs(rng.normal(0.0, priors["patient_sd_scale"], shape)),
        "pattern_sd": np.abs(rng.normal(0.0, priors["pattern_sd_scale"], shape)),
    }


def poisson_oracle(
    config: dict[str, Any], rng: np.random.Generator, log_expected: np.ndarray
) -> dict[str, Any]:
    """The residuals ``(y - mu) / sqrt(mu)`` should have mean zero and second moment one."""
    expected = expected_count_rows(config, log_expected)
    if not np.isfinite(expected).all() or np.any(expected <= 0.0):
        raise ContractError("prior generator produced non-finite intensities")
    observed = rng.poisson(expected)
    residual = (observed - expected) / np.sqrt(expected)
    residual_mean = float(residual.mean())
    residual_second = float(np.square(residual).mean())
    return {
        "standardized_residual_count": int(residual.size),
        "standardized_residual_mean": residual_mean,
        "standardized_residual_second_moment": residual_second,
        "passes": bool(
            abs(residual_mean) <= config["maximum_poisson_residual_mean"]
            and abs(residual_second - 1.0) <= config["maximum_poisson_residual_second_moment_error"]
        ),
    }


def prior_moment_check(
    config: dict[str, Any], component: str, values: np.ndarray, mean: float, sd: float
) -> dict[str, Any]:
    return moment_check(
        component,
        values,
        mean,
        sd,
        config["maximum_mean_error_sd"],
        config["maximum_relative_sd_error"],
    )


def hierarchy_moment_checks(
    config: dict[str, Any], draws: dict[str, np.ndarray]
) -> list[dict[str, Any]]:
    priors = config["priors"]
    return [
        prior_moment_check(
            config,
            "intercept",
            draws["intercept"],
            priors["intercept_mean"],
            priors["intercept_sd"],
        ),
        prior_moment_check(
            config, "group_effect", draws["group_effect"], 0.0, priors["group_effect_sd"]
        ),
        prior_moment_check(
            config,
            "covariate_effect",
            draws["covariate_effect"],
            0.0,
            priors["covariate_effect_sd"],
        ),
        prior_moment_check(
            config,
            "patient_sd",
            draws["patient_sd"],
            priors["patient_sd_scale"] * HALF_NORMAL_MEAN,
            priors["patient_sd_scale"] * HALF_NORMAL_SD,
        ),
        prior_moment_check(
            config,
            "pattern_sd",
            draws["pattern_sd"],
            priors["pattern_sd_scale"] * HALF_NORMAL_MEAN,
            priors["pattern_sd_scale"] * HALF_NORMAL_SD,
        ),
    ]


def result(
    result_format: str,
    config: dict[str, Any],
    request_sha: str,
    lock_sha: str,
    worker_sha: str,
    moments: list[dict[str, Any]],
    field_oracle: dict[str, Any],
    poisson: dict[str, Any],
) -> dict[str, Any]:
    complete = (
        all(row["passes"] for row in moments) and field_oracle["passes"] and poisson["passes"]
    )
    return {
        "format": result_format,
        "version": 1,
        "backend": backend_identity("numpy", np.__version__, lock_sha, worker_sha),
        "numpy_version": np.__version__,
        "input_sha256": config["input_sha"],
        "request_sha256": request_sha,
        "source_request_sha256": config["source_request_sha256"],
        "fit_state": "complete" if complete else "nonconverged",
        "moment_checks": moments,
        "field_oracle": field_oracle,
        "poisson_oracle": poisson,
    }
