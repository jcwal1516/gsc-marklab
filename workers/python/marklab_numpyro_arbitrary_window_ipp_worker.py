#!/usr/bin/env python3

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist

sys.path.append(str(Path(__file__).resolve().parent))

from marklab_worker_support import inhomogeneous_poisson as source_contract
from marklab_worker_support.numpyro_nuts import (
    nuts_diagnostics,
    result_header,
    sample_nuts,
    serve_source_request,
)
from marklab_worker_support.nuts_contract import fit_summary
from marklab_worker_support.posterior import summary
from marklab_worker_support.protocol import (
    DEFAULT_MAX_OUTPUT_BYTES,
    run_worker,
    seeder,
)

REQUEST_FORMAT = "marklab.numpyro_arbitrary_window_ipp_request"
RESULT_FORMAT = "marklab.numpyro_arbitrary_window_ipp_result"
MONITORED = ["intercept", "coefficient"]


seed_for = seeder("marklab-numpyro-arbitrary-window-ipp-v1")


def model(
    event_covariate: jnp.ndarray,
    event_offset: jnp.ndarray,
    grid_covariate: jnp.ndarray,
    grid_offset: jnp.ndarray,
    cell_area: float,
    intercept_mean: float,
    intercept_sd: float,
    coefficient_mean: float,
    coefficient_sd: float,
) -> None:
    """The log density is the event linear predictors minus the integrated intensity over quadrature
    nodes of area ``cell_area``.
    """
    intercept = numpyro.sample("intercept", dist.Normal(intercept_mean, intercept_sd))
    coefficient = numpyro.sample("coefficient", dist.Normal(coefficient_mean, coefficient_sd))
    event_eta = intercept + coefficient * event_covariate + event_offset
    grid_eta = intercept + coefficient * grid_covariate + grid_offset
    numpyro.factor(
        "point_process_likelihood",
        jnp.sum(event_eta) - cell_area * jnp.sum(jnp.exp(grid_eta)),
    )


def fit(
    config: dict[str, Any],
    request_sha256: str,
    source_request_sha256: str,
    lock_digest: str,
    worker_digest: str,
) -> dict[str, Any]:
    samples, extra = sample_nuts(
        model,
        config,
        config["maximum_tree_depth"],
        seed_for(config["seed"], "nuts"),
        {
            "event_covariate": jnp.asarray(config["event_covariate"]),
            "event_offset": jnp.asarray(config["event_offset"]),
            "grid_covariate": jnp.asarray(config["grid_covariate"]),
            "grid_offset": jnp.asarray(config["grid_offset"]),
            "cell_area": config["cell_area"],
            "intercept_mean": config["intercept_prior_mean"],
            "intercept_sd": config["intercept_prior_sd"],
            "coefficient_mean": config["coefficient_prior_mean"],
            "coefficient_sd": config["coefficient_prior_sd"],
        },
    )
    intercept = samples["intercept"]
    coefficient = samples["coefficient"]
    expected = config["cell_area"] * np.exp(
        intercept[..., None]
        + coefficient[..., None] * config["grid_covariate"]
        + config["grid_offset"]
    )
    diagnostics = nuts_diagnostics(
        samples, MONITORED, extra, config["maximum_tree_depth"], mcse=True
    )
    rng = np.random.default_rng(seed_for(config["seed"], "predictive"))
    replicated = rng.poisson(expected)
    prior_rng = np.random.default_rng(seed_for(config["seed"], "prior"))
    prior_intercept = prior_rng.normal(
        config["intercept_prior_mean"], config["intercept_prior_sd"], config["prior_draws"]
    )
    prior_coefficient = prior_rng.normal(
        config["coefficient_prior_mean"], config["coefficient_prior_sd"], config["prior_draws"]
    )
    prior_expected = config["cell_area"] * np.exp(
        prior_intercept[:, None]
        + prior_coefficient[:, None] * config["grid_covariate"]
        + config["grid_offset"]
    )
    prior_finite = bool(np.isfinite(prior_expected).all())
    posterior_finite = bool(
        np.isfinite(intercept).all()
        and np.isfinite(coefficient).all()
        and np.isfinite(expected).all()
        and np.isfinite(replicated).all()
    )
    constraints_valid = bool(np.all(expected > 0.0))
    totals = expected.reshape(-1, expected.shape[-1]).sum(axis=1)
    replicated_totals = replicated.reshape(-1, replicated.shape[-1]).sum(axis=1)
    return {
        **result_header(
            RESULT_FORMAT, lock_digest, worker_digest, request_sha256, source_request_sha256
        ),
        **fit_summary(diagnostics, config, prior_finite, posterior_finite, constraints_valid),
        "posterior": {
            "intercept": summary(intercept),
            "coefficient": summary(coefficient),
        },
        "total_expected_count_mean": float(totals.mean()),
        "replicated_total_mean": float(replicated_totals.mean()),
        "replicated_total_sd": float(replicated_totals.std(ddof=1)),
    }


def main() -> None:
    serve_source_request(
        __file__,
        REQUEST_FORMAT,
        source_contract,
        fit,
        input_limit=source_contract.INPUT_LIMIT,
        output_limit=DEFAULT_MAX_OUTPUT_BYTES,
    )


if __name__ == "__main__":
    run_worker(main, "marklab NumPyro arbitrary-window IPP worker failed")
