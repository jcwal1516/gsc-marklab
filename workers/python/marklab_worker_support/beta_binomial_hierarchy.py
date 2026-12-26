from __future__ import annotations

from typing import Any

import numpy as np

from . import pymc_request
from .protocol import ContractError, exact, number

SOURCE_WORKER = "marklab_pymc_beta_binomial_hierarchy_worker.py"

MODEL_KEYS = {
    "format",
    "version",
    "family",
    "population_probability_prior",
    "population_alpha",
    "population_beta",
    "concentration_prior",
    "concentration_prior_sd",
    "patient_probability",
    "likelihood",
    "overdispersion",
    "biological_unit",
    "backend_capability",
    "maturity",
}


def validate_request(request: Any, lock_digest: str, worker_digest: str) -> dict[str, Any]:
    request, model = pymc_request.validate_envelope(
        request, lock_digest, worker_digest, ("patients",), MODEL_KEYS
    )
    exact(model["family"], "patient_beta_binomial_hierarchy", "model.family")
    exact(model["population_probability_prior"], "beta", "model.population prior")
    exact(model["concentration_prior"], "half_normal", "model.concentration prior")
    exact(
        model["patient_probability"],
        "beta_population_mean_concentration",
        "model.patient probability",
    )
    exact(model["likelihood"], "binomial_successes_given_patient_trials", "model.likelihood")
    population_alpha = number(model["population_alpha"], "model.population_alpha")
    population_beta = number(model["population_beta"], "model.population_beta")
    concentration_sd = number(model["concentration_prior_sd"], "model.concentration_sd")
    if min(population_alpha, population_beta, concentration_sd) <= 0.0:
        raise ContractError("model priors must be positive")
    patients = pymc_request.binomial_patients(
        request["patients"],
        3,
        {},
        "patient identity is invalid",
    )
    sampling = pymc_request.validate_sampling(request["sampling"])
    output_limit = pymc_request.check_binomial_resources(
        request["resources"], patients["trials"], 3, sampling
    )
    policy = pymc_request.validate_policy(request["diagnostic_policy"])
    return {
        "population_alpha": population_alpha,
        "population_beta": population_beta,
        "concentration_sd": concentration_sd,
        "patient_ids": patients["patient_id"],
        "successes": np.asarray(patients["successes"], dtype=np.int64),
        "trials": np.asarray(patients["trials"], dtype=np.int64),
        "output_limit": output_limit,
        **sampling,
        **policy,
    }
