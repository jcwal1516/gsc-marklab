#!/usr/bin/env python3
"""Bounded simulation-based calibration for Marklab's exact gridded LGCP."""

from __future__ import annotations

import json
import sys
from functools import partial
from pathlib import Path
from typing import Any

import arviz as az
import jax

jax.config.update("jax_enable_x64", True)

import numpy as np
import numpyro
from numpyro.infer import MCMC, NUTS

sys.path.append(str(Path(__file__).resolve().parent))

import marklab_numpyro_gridded_lgcp_worker as lgcp
from marklab_worker_support import gridded_lgcp as source_contract
from marklab_worker_support import numpyro_sbc, versions
from marklab_worker_support.diagnostics import (
    divergence_count,
    minimum_ebfmi,
    rank_convergence,
    tree_depth_hits,
)
from marklab_worker_support.protocol import (
    MIB,
    ContractError,
    envelope,
    exact,
    integer,
    number,
    obj,
    read_request,
    require_versions,
    run_worker,
    seeder,
    sha256_digest,
    worker_digests,
    write_result,
)
from marklab_worker_support.sbc import rank_and_coverage

REQUEST_FORMAT = "marklab.numpyro_gridded_lgcp_sbc_worker_request"
RESULT_FORMAT = "marklab.numpyro_gridded_lgcp_sbc_worker_result"
SBC_PARAMETERS = ("intercept", "coefficient", "latent_cell")
MONITORED = ["intercept", "coefficient", "field_raw"]


def validate(request: Any, lock_digest: str, worker_digest: str) -> dict[str, Any]:
    request = envelope(
        request,
        {
            "format",
            "version",
            "backend",
            "jax_version",
            "source_request_sha256",
            "source_request",
            "calibration",
            "resources",
        },
        REQUEST_FORMAT,
        ("numpyro", versions.NUMPYRO, lock_digest, worker_digest),
        backend_path="request.backend",
    )
    exact(request["jax_version"], versions.JAX, "request.jax_version")
    sha256_digest(request["source_request_sha256"], "request.source_request_sha256")
    pymc_worker_digest = worker_digests(Path(__file__).with_name(source_contract.SOURCE_WORKER))[1]
    config = source_contract.validate_request(
        request["source_request"], lock_digest, pymc_worker_digest
    )
    calibration = obj(
        request["calibration"],
        {
            "replicates",
            "rank_bins",
            "interval_probability",
            "latent_cell_index",
            "minimum_rank_uniformity_p_value",
            "minimum_coverage",
            "maximum_coverage",
        },
        "calibration",
    )
    config.update(
        {
            "replicates": integer(calibration["replicates"], "calibration.replicates", 20, 100),
            "rank_bins": integer(calibration["rank_bins"], "calibration.rank_bins", 2, 100),
            "latent_cell_index": integer(
                calibration["latent_cell_index"],
                "calibration.latent_cell_index",
                0,
                config["covariate"].size - 1,
            ),
            "minimum_rank_p": number(
                calibration["minimum_rank_uniformity_p_value"], "calibration.minimum_rank_p"
            ),
            "minimum_coverage": number(
                calibration["minimum_coverage"], "calibration.minimum_coverage"
            ),
            "maximum_coverage": number(
                calibration["maximum_coverage"], "calibration.maximum_coverage"
            ),
        }
    )
    interval = number(calibration["interval_probability"], "calibration.interval")
    exact(interval, 0.9, "interval")
    resources = obj(
        request["resources"],
        {
            "maximum_replicates",
            "maximum_simulated_cells",
            "maximum_total_iterations",
            "maximum_output_bytes",
            "timeout_seconds",
        },
        "resources",
    )
    replicates = config["replicates"]
    if replicates > integer(resources["maximum_replicates"], "resources.replicates", 1, 100):
        raise ContractError("replicates exceed resource limit")
    simulated_cells = replicates * config["covariate"].size
    if simulated_cells > integer(resources["maximum_simulated_cells"], "resources.cells", 1, 3600):
        raise ContractError("simulated cells exceed resource limit")
    iterations = replicates * config["chains"] * (config["tune"] + config["draws"])
    maximum_iterations = integer(
        resources["maximum_total_iterations"], "resources.iterations", 1, 1_000_000
    )
    if iterations > maximum_iterations:
        raise ContractError("iterations exceed resource limit")
    config["maximum_output_bytes"] = integer(
        resources["maximum_output_bytes"], "resources.output", 1, 2 * MIB
    )
    return config


seed_for = seeder("marklab-gridded-lgcp-sbc-v1")


def simulate(config: dict[str, Any], rng: np.random.Generator) -> tuple[dict[str, Any], Any]:
    """Draw the intercept, coefficient, and standard-normal field from their priors, form
    ``u = L z``, and simulate Poisson cell counts; return the truth and the counts."""
    true_intercept = float(rng.normal(config["intercept_mean"], config["intercept_sd"]))
    true_coefficient = float(rng.normal(config["coefficient_mean"], config["coefficient_sd"]))
    true_latent = config["cholesky"] @ rng.normal(0.0, 1.0, config["covariate"].size)
    expected = config["cell_area"] * np.exp(
        true_intercept + true_coefficient * config["covariate"] + config["offset"] + true_latent
    )
    truth = {
        "intercept": true_intercept,
        "coefficient": true_coefficient,
        "latent_cell": float(true_latent[config["latent_cell_index"]]),
    }
    return truth, rng.poisson(expected).astype(np.int64)


def fit(
    kernel: NUTS, config: dict[str, Any], counts: np.ndarray, seed: int
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Fit ``lgcp.model`` to one count grid by NUTS; return the samples, with the latent field
    ``L z`` of each draw as ``latent_field``, and the convergence diagnostics."""
    sampler = MCMC(
        kernel,
        num_warmup=config["tune"],
        num_samples=config["draws"],
        num_chains=config["chains"],
        chain_method="sequential",
        progress_bar=False,
    )
    sampler.run(
        jax.random.PRNGKey(seed),
        **lgcp.model_arguments(config, counts),
        extra_fields=("diverging", "num_steps", "energy"),
    )
    samples = {
        name: np.asarray(value, dtype=np.float64)
        for name, value in sampler.get_samples(group_by_chain=True).items()
    }
    samples["latent_field"] = np.einsum("ij,cdj->cdi", config["cholesky"], samples["field_raw"])
    posterior = az.from_dict({"posterior": {name: samples[name] for name in MONITORED}})
    r_hat, ess_bulk, ess_tail = rank_convergence(posterior, MONITORED)
    extra = sampler.get_extra_fields(group_by_chain=True)
    return samples, {
        "r_hat": r_hat,
        "ess_bulk": ess_bulk,
        "ess_tail": ess_tail,
        "minimum_ebfmi": minimum_ebfmi(np.asarray(extra["energy"], dtype=np.float64)),
        "divergences": divergence_count(extra["diverging"]),
        "max_tree_depth_hits": tree_depth_hits(extra["num_steps"], config["maximum_tree_depth"]),
    }


def ranks(
    config: dict[str, Any], samples: Any, truth: dict[str, Any], counts: Any, index: int
) -> dict[str, Any]:
    """Rank the true intercept, coefficient, and latent cell among the posterior draws."""
    draws = {
        "intercept": samples["intercept"].reshape(-1),
        "coefficient": samples["coefficient"].reshape(-1),
        "latent_cell": samples["latent_field"][..., config["latent_cell_index"]].reshape(-1),
    }
    row = {f"true_{name}": value for name, value in truth.items()}
    for name in SBC_PARAMETERS:
        row[f"{name}_rank"], row[f"{name}_covered"] = rank_and_coverage(draws[name], truth[name])
    return row


def run_sbc(config: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Simulate prior-generated count grids and refit the gridded LGCP to each by NUTS.

    Replicates that fail the diagnostic policy or raise are recorded as failures.
    """
    kernel = NUTS(
        lgcp.model,
        target_accept_prob=config["target_accept"],
        max_tree_depth=config["maximum_tree_depth"],
    )
    return numpyro_sbc.calibrate(config, seed_for, simulate, partial(fit, kernel), ranks)


def main() -> int:
    require_versions(numpyro=numpyro.__version__, jax=jax.__version__)
    lock_digest, worker_digest = worker_digests(__file__)
    raw = read_request(2 * MIB)
    config = validate(json.loads(raw), lock_digest, worker_digest)
    completed, failures = run_sbc(config)
    diagnostics = numpyro_sbc.summarize(SBC_PARAMETERS, completed, config)
    result = numpyro_sbc.result(
        RESULT_FORMAT,
        raw,
        lock_digest,
        worker_digest,
        config,
        completed,
        failures,
        diagnostics,
        diagnostics.values(),
    )
    write_result(result, max_bytes=config["maximum_output_bytes"], newline=False)
    return 0


if __name__ == "__main__":
    run_worker(main, "Marklab gridded LGCP SBC worker failed")
