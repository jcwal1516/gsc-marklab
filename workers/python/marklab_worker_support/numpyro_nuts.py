"""Import only after enabling JAX 64-bit mode; the workers do so before importing NumPyro."""

from __future__ import annotations

import json
from collections.abc import Callable, Collection, Sequence
from pathlib import Path
from types import ModuleType
from typing import Any

import arviz as az
import jax
import jax.numpy as jnp
import numpy as np
import numpyro
from numpyro.infer import MCMC, NUTS, Predictive

from .diagnostics import (
    divergence_count,
    mcse_extremes,
    minimum_ebfmi,
    rank_convergence,
    tree_depth_hits,
)
from .nuts_contract import fit_summary
from .protocol import (
    MIB,
    backend_identity,
    numpyro_envelope,
    read_request,
    require_versions,
    sha256_digest,
    sha256_hex,
    worker_digests,
    write_result,
)

EXTRA_FIELDS = ("diverging", "num_steps", "energy")


def run_chains(
    kernel: NUTS, config: dict[str, Any], rng_key: Any, arguments: dict[str, Any] | None = None
) -> tuple[MCMC, dict[str, np.ndarray]]:
    sampler = MCMC(
        kernel,
        num_warmup=config["tune"],
        num_samples=config["draws"],
        num_chains=config["chains"],
        chain_method="sequential",
        progress_bar=False,
    )
    sampler.run(rng_key, **(arguments or {}), extra_fields=EXTRA_FIELDS)
    samples = {
        name: np.asarray(value, dtype=np.float64)
        for name, value in sampler.get_samples(group_by_chain=True).items()
    }
    return sampler, samples


def sample_nuts(
    model: Callable[..., None],
    config: dict[str, Any],
    maximum_tree_depth: int,
    seed: int,
    arguments: dict[str, Any] | None = None,
    *,
    dense_mass: bool = False,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    kernel = NUTS(
        model,
        target_accept_prob=config["target_accept"],
        max_tree_depth=maximum_tree_depth,
        dense_mass=dense_mass,
    )
    sampler, samples = run_chains(kernel, config, jax.random.PRNGKey(seed), arguments)
    return samples, sampler.get_extra_fields(group_by_chain=True)


def nuts_diagnostics(
    samples: dict[str, np.ndarray],
    names: Sequence[str],
    extra: dict[str, Any],
    maximum_tree_depth: int,
    *,
    mcse: bool = False,
) -> dict[str, Any]:
    posterior = az.from_dict({"posterior": {name: samples[name] for name in names}})
    r_hat, bulk, tail = rank_convergence(posterior, names)
    diagnostics: dict[str, Any] = {"r_hat": r_hat, "ess_bulk": bulk, "ess_tail": tail}
    if mcse:
        diagnostics["mcse_mean"], diagnostics["mcse_sd"] = mcse_extremes(posterior, names)
    diagnostics["minimum_ebfmi"] = minimum_ebfmi(np.asarray(extra["energy"], dtype=np.float64))
    diagnostics["divergences"] = divergence_count(extra["diverging"])
    diagnostics["max_tree_depth_hits"] = tree_depth_hits(extra["num_steps"], maximum_tree_depth)
    return diagnostics


def validate_source_request(
    request: Any,
    request_format: str,
    lock_sha: str,
    worker_sha: str,
    source_contract: ModuleType,
    extra_keys: Collection[str] = (),
    *,
    backend_path: str = "backend",
) -> tuple[dict[str, Any], dict[str, Any], str]:
    request = numpyro_envelope(
        request,
        {"source_request_sha256", "source_request", *extra_keys},
        request_format,
        lock_sha,
        worker_sha,
        backend_path=backend_path,
    )
    source_sha = sha256_digest(request["source_request_sha256"], "request.source_request_sha256")
    source_worker = (
        Path(source_contract.__file__).resolve().parents[1] / source_contract.SOURCE_WORKER
    )
    config = source_contract.validate_request(
        request["source_request"], lock_sha, worker_digests(source_worker)[1]
    )
    return request, config, source_sha


def serve_source_request(
    worker_file: str,
    request_format: str,
    source_contract: ModuleType,
    fit: Callable[[dict[str, Any], str, str, str, str], dict[str, Any]],
    *,
    input_limit: int = 2 * MIB,
    output_limit: int | str = 2 * MIB,
    newline: bool = True,
    backend_path: str = "backend",
) -> None:
    """``output_limit`` is the result's byte bound, or the name of the configuration field that
    holds it.
    """
    require_versions(numpyro=numpyro.__version__, jax=jax.__version__)
    lock_sha, worker_sha = worker_digests(worker_file)
    raw = read_request(input_limit)
    _, config, source_sha = validate_source_request(
        json.loads(raw),
        request_format,
        lock_sha,
        worker_sha,
        source_contract,
        backend_path=backend_path,
    )
    result = fit(config, sha256_hex(raw), source_sha, lock_sha, worker_sha)
    if isinstance(output_limit, str):
        output_limit = config[output_limit]
    write_result(result, max_bytes=output_limit, newline=newline)


def result_header(
    result_format: str,
    lock_sha: str,
    worker_sha: str,
    request_sha: str,
    source_sha: str,
    **identity: Any,
) -> dict[str, Any]:
    return {
        "format": result_format,
        "version": 1,
        "backend": backend_identity("numpyro", numpyro.__version__, lock_sha, worker_sha),
        "jax_version": jax.__version__,
        "request_sha256": request_sha,
        "source_request_sha256": source_sha,
        **identity,
    }


def fit_with_report(
    model: Callable[..., None],
    config: dict[str, Any],
    seed_for: Callable[[int, str], int],
    monitored: Sequence[str],
    site: str,
    arguments: dict[str, Any],
    report: Callable[[dict[str, np.ndarray], np.ndarray], tuple[dict[str, Any], bool]],
) -> dict[str, Any]:
    """``model`` observes ``config[site]`` at the sample site ``site`` through its argument
    ``observed_<site>``, which is None when simulating. ``report(samples, replicated)`` returns the
    worker's own result blocks and whether the draws satisfy the parameter constraints.
    """
    observed = f"observed_{site}"
    prior = Predictive(model, num_samples=config["prior_draws"])(
        jax.random.PRNGKey(seed_for(config["seed"], "prior")), **{observed: None}, **arguments
    )
    kernel = NUTS(
        model,
        target_accept_prob=config["target_accept"],
        max_tree_depth=config["maximum_tree_depth"],
        dense_mass=True,
    )
    sampler, samples = run_chains(
        kernel,
        config,
        jax.random.PRNGKey(seed_for(config["seed"], "sample")),
        {observed: jnp.asarray(config[site]), **arguments},
    )
    predictive = Predictive(
        model, posterior_samples=sampler.get_samples(group_by_chain=False), return_sites=[site]
    )(jax.random.PRNGKey(seed_for(config["seed"], "predictive")), **{observed: None}, **arguments)
    replicated = np.asarray(predictive[site], dtype=np.int64)
    extra = sampler.get_extra_fields(group_by_chain=True)
    diagnostics = nuts_diagnostics(
        samples, monitored, extra, config["maximum_tree_depth"], mcse=True
    )
    sections, constraints = report(samples, replicated)
    prior_finite = bool(all(np.isfinite(np.asarray(value)).all() for value in prior.values()))
    posterior_finite = bool(
        all(np.isfinite(value).all() for value in samples.values())
        and np.isfinite(replicated).all()
    )
    return {
        **fit_summary(diagnostics, config, prior_finite, posterior_finite, constraints),
        **sections,
    }
