#!/usr/bin/env python3

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

sys.path.append(str(Path(__file__).resolve().parent))

from marklab_worker_support import pytensor_config  # noqa: F401

# isort: split
import numpy as np
import pymc as pm
import pytensor.tensor as pt

from marklab_worker_support.nuts_contract import fit_summary, pymc_nuts_diagnostics
from marklab_worker_support.posterior import summary
from marklab_worker_support.protocol import (
    MIB,
    backend_identity,
    derive_seed,
    require_versions,
    run_worker,
    serve,
)
from marklab_worker_support.replicated_lgcp import (
    HIERARCHY_PARAMETERS,
    draws_are_valid,
    effect_summaries,
    pattern_posterior_predictive,
    prior_is_finite,
    validate_request,
)

RESULT_FORMAT = "marklab.bayesian_replicated_arbitrary_window_lgcp_fit"


def pattern_means(values: Any, group_index: np.ndarray, groups: int) -> Any:
    """Symbolic mean of ``values`` within each group, as a PyTensor vector."""
    return pt.stack(
        [pt.mean(values[np.flatnonzero(group_index == group)]) for group in range(groups)]
    )


def fit(
    config: dict[str, Any], request_sha256: str, lock_digest: str, worker_digest: str
) -> dict[str, Any]:
    """Fit the fixed-kernel replicated patient LGCP by NUTS.

    Likelihood: node counts ``y ~ Poisson(exp(log(weight) + eta))`` with
    ``eta = intercept + group_effect * group + covariate_effect * covariate
    + patient_effect + pattern_effect + latent``.
    Priors: ``intercept ~ Normal(intercept_mean, intercept_sd)``, group and covariate effects
    ``~ Normal(0, sd)``, ``patient_sd, pattern_sd ~ HalfNormal(scale)``.
    Parameterization: non-centred; ``patient_effect = patient_sd * z_patient``,
    ``pattern_effect = pattern_sd * (z_pattern - mean of z_pattern within the patient)``, and
    ``latent = L z_field`` centred within each pattern, where ``L`` is the request's fixed
    block Cholesky factor of the Gaussian-field covariance.
    """
    priors = config["priors"]
    patient_count = len(config["patient_ids"])
    pattern_count = len(config["pattern_ids"])
    prior_finite = prior_is_finite(config)
    with pm.Model():
        intercept = pm.Normal(
            "intercept", mu=priors["intercept_mean"], sigma=priors["intercept_sd"]
        )
        group_effect = pm.Normal("group_effect", mu=0.0, sigma=priors["group_effect_sd"])
        covariate_effect = pm.Normal(
            "covariate_effect", mu=0.0, sigma=priors["covariate_effect_sd"]
        )
        patient_sd = pm.HalfNormal("patient_sd", sigma=priors["patient_sd_scale"])
        pattern_sd = pm.HalfNormal("pattern_sd", sigma=priors["pattern_sd_scale"])
        patient_raw = pm.Normal("patient_raw", 0.0, 1.0, shape=patient_count)
        pattern_raw = pm.Normal("pattern_raw", 0.0, 1.0, shape=pattern_count)
        field_raw = pm.Normal("field_raw", 0.0, 1.0, shape=len(config["counts"]))
        patient_effect = pm.Deterministic("patient_effect", patient_sd * patient_raw)
        pattern_patient_mean = pattern_means(
            pattern_raw, config["pattern_patient_index"], patient_count
        )
        pattern_effect = pm.Deterministic(
            "pattern_effect",
            pattern_sd * (pattern_raw - pattern_patient_mean[config["pattern_patient_index"]]),
        )
        latent_uncentered = config["cholesky"] @ field_raw
        latent_pattern_mean = pattern_means(
            latent_uncentered, config["pattern_index"], pattern_count
        )
        latent_effect = pm.Deterministic(
            "latent_effect",
            latent_uncentered - latent_pattern_mean[config["pattern_index"]],
        )
        log_expected = (
            intercept
            + group_effect * config["group"][config["patient_index"]]
            + covariate_effect * config["covariate"]
            + patient_effect[config["patient_index"]]
            + pattern_effect[config["pattern_index"]]
            + latent_effect
            + np.log(config["weight"])
        )
        expected_count = pm.Deterministic("expected_count", pm.math.exp(log_expected))
        pm.Poisson("observed_count", mu=expected_count, observed=config["counts"])
        trace = pm.sample(
            draws=config["draws"],
            tune=config["tune"],
            chains=config["chains"],
            cores=1,
            target_accept=config["target_accept"],
            random_seed=config["seed"],
            progressbar=False,
            compute_convergence_checks=False,
            return_inferencedata=True,
            nuts={"max_treedepth": config["policy"]["maximum_tree_depth"]},
        )
    names = [*HIERARCHY_PARAMETERS, "patient_raw", "pattern_raw", "field_raw"]
    diagnostics = pymc_nuts_diagnostics(trace, names)
    posterior = trace.posterior
    valid = draws_are_valid(posterior, names)
    expected_draws = np.asarray(posterior["expected_count"], dtype=np.float64).reshape(
        -1, len(config["counts"])
    )
    predictive_seed = derive_seed(
        "marklab-replicated-lgcp-posterior-predictive-v1", config["seed"], width=8
    )
    replicated_counts = np.random.default_rng(predictive_seed).poisson(expected_draws)
    return {
        "format": RESULT_FORMAT,
        "version": 2,
        "backend": backend_identity("pymc", pm.__version__, lock_digest, worker_digest),
        "input_sha256": config["request"]["input_sha256"],
        "request_sha256": request_sha256,
        **fit_summary(diagnostics, config, prior_finite, valid, valid, policy=config["policy"]),
        "posterior": {
            name: summary(posterior[name], dtype=np.float64, chains=config["chains"])
            for name in HIERARCHY_PARAMETERS
        },
        **effect_summaries(
            config,
            np.asarray(posterior["patient_effect"]),
            np.asarray(posterior["pattern_effect"]),
            np.asarray(posterior["latent_effect"]),
            expected_draws,
        ),
        "pattern_posterior_predictive": pattern_posterior_predictive(config, replicated_counts),
    }


def main() -> None:
    require_versions(pymc=pm.__version__)
    serve(__file__, 16 * MIB, validate_request, fit)


if __name__ == "__main__":
    run_worker(main, "marklab replicated LGCP failed")
