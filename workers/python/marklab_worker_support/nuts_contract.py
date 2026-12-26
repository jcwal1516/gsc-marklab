from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from .protocol import MIB, ContractError, integer, number, obj

SAMPLING_KEYS = {"chains", "tune_per_chain", "draws_per_chain", "target_accept", "seed"}
RESOURCE_KEYS = {
    "maximum_observations",
    "maximum_total_iterations",
    "maximum_output_bytes",
    "timeout_seconds",
}
UNBOUNDED_COUNT = 2**63 - 1
CONVERGENCE_LIMITS = {
    "maximum_r_hat": 1.01,
    "minimum_bulk_ess": 400.0,
    "minimum_tail_ess": 400.0,
    "minimum_ebfmi": 0.3,
    "maximum_divergences": 0,
    "maximum_tree_depth_hits": 0,
}
"""Equals Rust's ``DiagnosticPolicy::default``, for models whose request carries no policy."""
POLICY_KEYS = {*CONVERGENCE_LIMITS, "prior_predictive_draws", "maximum_tree_depth"}


def nuts_sampling(value: Any, path: str, *, bounded_target_accept: bool = True) -> dict[str, Any]:
    sampling = obj(value, SAMPLING_KEYS, path)
    chains = integer(sampling["chains"], f"{path}.chains", 2, 8)
    tune = integer(sampling["tune_per_chain"], f"{path}.tune_per_chain", 100, 100_000)
    draws = integer(sampling["draws_per_chain"], f"{path}.draws_per_chain", 100, 100_000)
    target_accept = number(sampling["target_accept"], f"{path}.target_accept")
    if bounded_target_accept and not 0.5 <= target_accept < 1.0:
        raise ContractError(f"{path}.target_accept must be in [0.5, 1)")
    seed = integer(sampling["seed"], f"{path}.seed", 0, 2**64 - 1)
    return {
        "chains": chains,
        "tune": tune,
        "draws": draws,
        "target_accept": target_accept,
        "seed": seed,
    }


def nuts_resources(
    value: Any,
    path: str,
    *,
    observations: int,
    iterations: int,
    observation_ceiling: int = 100_000,
    output_ceiling: int = MIB,
) -> int:
    resources = obj(value, RESOURCE_KEYS, path)
    maximum_observations = integer(
        resources["maximum_observations"],
        f"{path}.maximum_observations",
        1,
        observation_ceiling,
    )
    maximum_iterations = integer(
        resources["maximum_total_iterations"], f"{path}.maximum_total_iterations", 1, 800_000
    )
    maximum_output_bytes = integer(
        resources["maximum_output_bytes"], f"{path}.maximum_output_bytes", 1, output_ceiling
    )
    integer(resources["timeout_seconds"], f"{path}.timeout_seconds", 1, 3_600)
    if observations > maximum_observations:
        raise ContractError("observation count exceeds the request resource limit")
    if iterations > maximum_iterations:
        raise ContractError("sampling iterations exceed the request resource limit")
    return maximum_output_bytes


def nuts_policy(
    value: Any,
    path: str,
    *,
    prior_draw_range: tuple[int, int] = (100, 10_000),
    count_ceiling: int,
    check_thresholds: bool = True,
) -> dict[str, Any]:
    policy = obj(value, POLICY_KEYS, path)
    low, high = prior_draw_range
    config = {
        "prior_draws": integer(
            policy["prior_predictive_draws"], f"{path}.prior_predictive_draws", low, high
        ),
        **policy_thresholds(policy, path, count_ceiling),
        "maximum_tree_depth": integer(
            policy["maximum_tree_depth"], f"{path}.maximum_tree_depth", 1, 32
        ),
    }
    if check_thresholds and (
        config["maximum_r_hat"] < 1.0
        or config["minimum_bulk_ess"] <= 0.0
        or config["minimum_tail_ess"] <= 0.0
        or config["minimum_ebfmi"] <= 0.0
    ):
        raise ContractError("diagnostic thresholds must be positive and R-hat must be at least one")
    return config


def policy_thresholds(
    policy: dict[str, Any], path: str, count_ceiling: int = UNBOUNDED_COUNT
) -> dict[str, Any]:
    """The six convergence limits of a policy block."""
    limits = ("maximum_r_hat", "minimum_bulk_ess", "minimum_tail_ess", "minimum_ebfmi")
    counts = ("maximum_divergences", "maximum_tree_depth_hits")
    return {
        **{name: number(policy[name], f"{path}.{name}") for name in limits},
        **{name: integer(policy[name], f"{path}.{name}", 0, count_ceiling) for name in counts},
    }


def pymc_nuts_diagnostics(posterior: Any, monitored: Sequence[str]) -> dict[str, Any]:
    # Imported here so request contracts do not pay for importing ArviZ.
    from .diagnostics import mcse_extremes, pymc_sampler_diagnostics, rank_convergence

    r_hat, ess_bulk, ess_tail = rank_convergence(posterior, monitored)
    mcse_mean, mcse_sd = mcse_extremes(posterior, monitored)
    ebfmi, divergences, depth_hits = pymc_sampler_diagnostics(posterior["sample_stats"])
    return {
        "r_hat": r_hat,
        "ess_bulk": ess_bulk,
        "ess_tail": ess_tail,
        "mcse_mean": mcse_mean,
        "mcse_sd": mcse_sd,
        "minimum_ebfmi": ebfmi,
        "divergences": divergences,
        "max_tree_depth_hits": depth_hits,
    }


def convergence_passes(config: dict[str, Any], diagnostics: dict[str, Any]) -> bool:
    return (
        diagnostics["r_hat"] <= config["maximum_r_hat"]
        and diagnostics["ess_bulk"] >= config["minimum_bulk_ess"]
        and diagnostics["ess_tail"] >= config["minimum_tail_ess"]
        and diagnostics["minimum_ebfmi"] >= config["minimum_ebfmi"]
        and diagnostics["divergences"] <= config["maximum_divergences"]
        and diagnostics["max_tree_depth_hits"] <= config["maximum_tree_depth_hits"]
    )


def sampling_record(config: dict[str, Any]) -> dict[str, int]:
    return {
        "chains": config["chains"],
        "tune_per_chain": config["tune"],
        "draws_per_chain": config["draws"],
        "completed_draws": config["chains"] * config["draws"],
    }


def fit_summary(
    convergence: dict[str, Any],
    config: dict[str, Any],
    prior_finite: bool,
    posterior_finite: bool,
    constraints: bool,
    *,
    policy: dict[str, Any] | None = None,
    identifiable: bool = True,
) -> dict[str, Any]:
    """``policy`` holds the convergence limits when ``config`` does not. ``identifiable`` is
    reported but does not decide the fit state.
    """
    complete = (
        prior_finite
        and posterior_finite
        and constraints
        and convergence_passes(config if policy is None else policy, convergence)
    )
    return {
        "fit_state": "complete" if complete else "nonconverged",
        "sampling": sampling_record(config),
        "diagnostics": {
            "prior_predictive_finite": prior_finite,
            "posterior_finite": posterior_finite,
            **convergence,
            "constraints_valid": constraints,
            "identifiability_checks_passed": identifiable,
        },
    }
