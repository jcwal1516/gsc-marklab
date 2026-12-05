"""Simulation-based calibration (SBC) driver of the NumPyro SBC workers.

``calibrate`` runs the replicates from a worker's model pieces: replicate ``index`` draws the
truth from the prior and simulates data with ``simulate(config, rng)``, ``rng`` seeded by
``seed_for(seed, "simulate", index)``; refits the data with ``fit(config, data, seed_for(seed,
"fit", index))``; holds the fit to the diagnostic policy; and records ``ranks(config, samples,
truth, data, index)``. A fit that misses the policy, or an exception, makes the replicate a
failure. ``result`` assembles the result.

The beta-binomial, Dirichlet-multinomial, and Student-t workers refit PyMC source contracts and
also share the request contract (a PyMC source request plus ``calibration`` and ``resources``
blocks), the dense-mass NUTS fit, and the output; they answer through ``serve``.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable
from types import ModuleType
from typing import Any

import jax
import numpy as np
import numpyro
from numpyro.infer import NUTS

from .numpyro_nuts import nuts_diagnostics, run_chains, validate_source_request
from .protocol import (
    MIB,
    ContractError,
    backend_identity,
    exact,
    integer,
    number,
    obj,
    read_request,
    require_versions,
    sha256_hex,
    worker_digests,
    write_result,
)
from .sbc import calibration_passes, rank_and_coverage, rank_summary

Simulate = Callable[[dict[str, Any], np.random.Generator], tuple[dict[str, Any], Any]]
"""``simulate(config, rng)``: the replicate's true values by name and its simulated data."""
Fit = Callable[[dict[str, Any], Any, int], tuple[Any, dict[str, Any]]]
"""``fit(config, data, seed)``: the posterior samples and the convergence diagnostics."""
Ranks = Callable[[dict[str, Any], Any, dict[str, Any], Any, int], dict[str, Any]]
"""``ranks(config, samples, truth, data, index)``: the replicate's truth, rank, and coverage
fields."""

CALIBRATION_KEYS = frozenset(
    {
        "replicates",
        "rank_bins",
        "interval_probability",
        "maximum_tree_depth",
        "minimum_rank_uniformity_p_value",
        "minimum_coverage",
        "maximum_coverage",
    }
)


def total_trials(config: dict[str, Any]) -> int:
    """Binomial trials simulated per replicate."""
    return int(np.asarray(config["trials"]).sum())


def validate_request(
    request: Any,
    request_format: str,
    lock_sha: str,
    worker_sha: str,
    source_contract: ModuleType,
    *,
    simulated_resource: str = "maximum_simulated_trials",
    simulated_limit: int = 200_000_000,
    simulated_per_replicate: Callable[[dict[str, Any]], int] = total_trials,
) -> dict[str, Any]:
    """Validate an SBC request and return the source configuration extended for SBC.

    ``resources[simulated_resource]`` (at most ``simulated_limit``) bounds the number of
    simulated units over all replicates, ``replicates * simulated_per_replicate(config)``.
    """
    request, config, _ = validate_source_request(
        request,
        request_format,
        lock_sha,
        worker_sha,
        source_contract,
        extra_keys={"calibration", "resources"},
    )
    calibration = obj(request["calibration"], CALIBRATION_KEYS, "calibration")
    config.update(
        {
            "replicates": integer(calibration["replicates"], "calibration.replicates", 20, 100),
            "rank_bins": integer(calibration["rank_bins"], "calibration.rank_bins", 2, 100),
            "maximum_tree_depth": integer(
                calibration["maximum_tree_depth"], "calibration.maximum_tree_depth", 10, 16
            ),
            "minimum_rank_p": number(
                calibration["minimum_rank_uniformity_p_value"], "calibration.rank_p"
            ),
            "minimum_coverage": number(
                calibration["minimum_coverage"], "calibration.minimum_coverage"
            ),
            "maximum_coverage": number(
                calibration["maximum_coverage"], "calibration.maximum_coverage"
            ),
        }
    )
    exact(number(calibration["interval_probability"], "calibration.interval"), 0.9, "interval")
    resources = obj(
        request["resources"],
        {
            "maximum_replicates",
            simulated_resource,
            "maximum_total_iterations",
            "maximum_output_bytes",
            "timeout_seconds",
        },
        "resources",
    )
    replicates = config["replicates"]
    iterations = replicates * config["chains"] * (config["tune"] + config["draws"])
    if (
        replicates > integer(resources["maximum_replicates"], "resources.replicates", 1, 100)
        or replicates * simulated_per_replicate(config)
        > integer(
            resources[simulated_resource], f"resources.{simulated_resource}", 1, simulated_limit
        )
        or iterations
        > integer(resources["maximum_total_iterations"], "resources.iterations", 1, 1_000_000)
    ):
        raise ContractError("SBC resources exceeded")
    config["maximum_output_bytes"] = integer(
        resources["maximum_output_bytes"], "resources.output", 1, 2 * 1_048_576
    )
    return config


def nuts_kernel(model: Callable[..., None], config: dict[str, Any]) -> NUTS:
    """The dense-mass NUTS kernel reused by every replicate."""
    return NUTS(
        model,
        target_accept_prob=config["target_accept"],
        max_tree_depth=config["maximum_tree_depth"],
        dense_mass=True,
    )


def sample_replicate(
    kernel: NUTS,
    config: dict[str, Any],
    rng_key: Any,
    names: list[str],
    arguments: dict[str, Any],
    derive: Callable[[dict[str, np.ndarray]], dict[str, np.ndarray]] | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Fit one simulated data set; return float64 samples by chain and their convergence.

    ``derive`` maps the samples to derived quantities that join (or replace) the sampled sites
    before the convergence of ``names`` is summarized (without MCSE).
    """
    sampler, samples = run_chains(kernel, config, rng_key, arguments)
    if derive is not None:
        samples = {**samples, **derive(samples)}
    extra = sampler.get_extra_fields(group_by_chain=True)
    return samples, nuts_diagnostics(samples, names, extra, config["maximum_tree_depth"])


def failure_reason(diagnostics: dict[str, Any]) -> str:
    """The failure reason of a replicate whose fit misses the diagnostic policy."""
    return (
        f"diagnostics_failed:r_hat={diagnostics['r_hat']:.17g},"
        f"bulk={diagnostics['ess_bulk']:.17g},"
        f"tail={diagnostics['ess_tail']:.17g},"
        f"ebfmi={diagnostics['minimum_ebfmi']:.17g},"
        f"divergences={diagnostics['divergences']},"
        f"depth_hits={diagnostics['max_tree_depth_hits']}"
    )


def diagnostics_failure(diagnostics: dict[str, Any], config: dict[str, Any]) -> str | None:
    """The failure reason when a replicate's fit misses the policy in ``config``, else None."""
    if (
        diagnostics["r_hat"] <= config["maximum_r_hat"]
        and diagnostics["ess_bulk"] >= config["minimum_bulk_ess"]
        and diagnostics["ess_tail"] >= config["minimum_tail_ess"]
        and diagnostics["minimum_ebfmi"] >= config["minimum_ebfmi"]
        and diagnostics["divergences"] <= config["maximum_divergences"]
        and diagnostics["max_tree_depth_hits"] <= config["maximum_tree_depth_hits"]
    ):
        return None
    return failure_reason(diagnostics)


def run_replicates(
    count: int, replicate: Callable[[int], dict[str, Any] | str]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Run ``replicate`` for each index; a returned string or a raised exception is a failure."""
    completed: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    for index in range(count):
        try:
            outcome = replicate(index)
        except Exception as error:
            failures.append(
                {"replicate": index, "reason": f"{type(error).__name__}:{str(error)[:400]}"}
            )
            continue
        if isinstance(outcome, str):
            failures.append({"replicate": index, "reason": outcome})
        else:
            completed.append(outcome)
    return completed, failures


def calibrate(
    config: dict[str, Any],
    seed_for: Callable[..., int],
    simulate: Simulate,
    fit: Fit,
    ranks: Ranks,
    failure: Callable[[dict[str, Any]], str | None] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Run the ``config["replicates"]`` SBC replicates; return the completed rows and failures.

    Replicate ``index`` draws its truth and data with ``simulate(config, rng)``, ``rng`` seeded
    by ``seed_for(config["seed"], "simulate", index)``, and refits the data with ``fit(config,
    data, seed_for(config["seed"], "fit", index))``. ``failure(diagnostics)``, by default
    ``diagnostics_failure`` under the policy in ``config``, names a fit that misses the policy.
    A completed row holds the index, ``ranks(config, samples, truth, data, index)``, and the
    diagnostics.
    """

    def replicate(index: int) -> dict[str, Any] | str:
        rng = np.random.default_rng(seed_for(config["seed"], "simulate", index))
        truth, data = simulate(config, rng)
        samples, diagnostics = fit(config, data, seed_for(config["seed"], "fit", index))
        reason = (
            diagnostics_failure(diagnostics, config) if failure is None else failure(diagnostics)
        )
        if reason is not None:
            return reason
        return {"replicate": index, **ranks(config, samples, truth, data, index), **diagnostics}

    return run_replicates(config["replicates"], replicate)


def scalar_ranks(truth: dict[str, Any], draws: dict[str, Any]) -> dict[str, Any]:
    """``true_<name>``, ``<name>_rank``, and ``<name>_covered`` of each named draw array."""
    row: dict[str, Any] = {}
    for name, values in draws.items():
        row[f"true_{name}"] = truth[name]
        row[f"{name}_rank"], row[f"{name}_covered"] = rank_and_coverage(values, truth[name])
    return row


def summarize(
    names: Iterable[str], completed: list[dict[str, Any]], config: dict[str, Any]
) -> dict[str, dict[str, Any]]:
    """Rank and coverage summaries of the scalar quantities ``names``."""
    total_draws = config["chains"] * config["draws"]
    return {
        name: rank_summary(
            [row[f"{name}_rank"] for row in completed],
            [row[f"{name}_covered"] for row in completed],
            total_draws,
            config["rank_bins"],
        )
        for name in names
    }


def result(
    result_format: str,
    raw: bytes,
    lock_sha: str,
    worker_sha: str,
    config: dict[str, Any],
    completed: list[dict[str, Any]],
    failures: list[dict[str, Any]],
    diagnostics: Any,
    summaries: Iterable[dict[str, Any]],
    **fields: Any,
) -> dict[str, Any]:
    """The SBC result; ``summaries`` are the rank summaries the calibration policy covers and
    ``fields`` are the worker's further result fields."""
    passes = calibration_passes(
        summaries,
        failures,
        config["minimum_rank_p"],
        config["minimum_coverage"],
        config["maximum_coverage"],
    )
    return {
        "format": result_format,
        "version": 1,
        "backend": backend_identity("numpyro", numpyro.__version__, lock_sha, worker_sha),
        "jax_version": jax.__version__,
        "request_sha256": sha256_hex(raw),
        "fit_state": "complete" if passes else "nonconverged",
        "replicates": completed,
        "failures": failures,
        "diagnostics": diagnostics,
        **fields,
    }


def answer(
    worker_file: str,
    validate: Callable[[Any, str, str], dict[str, Any]],
    run: Callable[[dict[str, Any]], tuple[list[dict[str, Any]], list[dict[str, Any]]]],
    parameters: Iterable[str],
    result_format: str,
) -> None:
    """Answer one SBC request of at most 2 MiB whose ranks are of the scalar ``parameters``.

    ``validate(request, lock, worker)`` returns the configuration and ``run(config)`` the
    completed replicates and the failures.
    """
    require_versions(numpyro=numpyro.__version__, jax=jax.__version__)
    lock_sha, worker_sha = worker_digests(worker_file)
    raw = read_request(2 * MIB)
    config = validate(json.loads(raw), lock_sha, worker_sha)
    completed, failures = run(config)
    diagnostics = summarize(parameters, completed, config)
    output = result(
        result_format,
        raw,
        lock_sha,
        worker_sha,
        config,
        completed,
        failures,
        diagnostics,
        diagnostics.values(),
    )
    write_result(output, max_bytes=config["maximum_output_bytes"], newline=False)


def serve(
    worker_file: str,
    request_format: str,
    result_format: str,
    source_contract: ModuleType,
    model: Callable[..., None],
    monitored: list[str],
    seed_for: Callable[..., int],
    simulate: Simulate,
    ranks: Ranks,
    rank_summaries: Callable[[list[dict[str, Any]], dict[str, Any]], dict[str, Any]],
    *,
    derive: Callable[[dict[str, np.ndarray]], dict[str, np.ndarray]] | None = None,
    **validation: Any,
) -> None:
    """Answer one SBC request of a worker that refits a PyMC source contract.

    ``simulate`` returns the truth and the keyword arguments of ``model``, which one dense-mass
    NUTS kernel refits; the fit converges when the ``monitored`` sites do, ``derive`` as in
    ``sample_replicate``. ``rank_summaries(completed, config)`` returns the rank summaries by
    quantity, a list of summaries for a vector quantity, and the calibration policy covers each
    summary. ``validation`` goes to ``validate_request``.
    """
    require_versions(numpyro=numpyro.__version__, jax=jax.__version__)
    lock_sha, worker_sha = worker_digests(worker_file)
    raw = read_request(2 * MIB)
    config = validate_request(
        json.loads(raw), request_format, lock_sha, worker_sha, source_contract, **validation
    )
    kernel = nuts_kernel(model, config)

    def fit(
        config: dict[str, Any], arguments: dict[str, Any], seed: int
    ) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        key = jax.random.PRNGKey(seed)
        return sample_replicate(kernel, config, key, monitored, arguments, derive)

    completed, failures = calibrate(config, seed_for, simulate, fit, ranks)
    diagnostics = rank_summaries(completed, config)
    summaries = [
        summary
        for value in diagnostics.values()
        for summary in (value if isinstance(value, list) else [value])
    ]
    output = result(
        result_format,
        raw,
        lock_sha,
        worker_sha,
        config,
        completed,
        failures,
        diagnostics,
        summaries,
    )
    write_result(output, max_bytes=config["maximum_output_bytes"], newline=False)
