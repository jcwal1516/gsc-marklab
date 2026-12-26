from __future__ import annotations

from typing import Any

import numpy as np

from . import pymc_request
from .protocol import ContractError, exact, number

SOURCE_WORKER = "marklab_pymc_beta_binomial_group_regression_worker.py"

MODEL_KEYS = {
    "format",
    "version",
    "family",
    "reference_group",
    "comparison_group",
    "intercept_prior",
    "intercept_prior_mean",
    "intercept_prior_sd",
    "group_effect_prior",
    "group_effect_prior_sd",
    "concentration_prior",
    "concentration_prior_sd",
    "patient_probability",
    "likelihood",
    "inference_parameterization",
    "biological_unit",
    "backend_capability",
    "maturity",
}


def validate_request(request: Any, lock_digest: str, worker_digest: str) -> dict[str, Any]:
    request, model = pymc_request.validate_envelope(
        request, lock_digest, worker_digest, ("patients",), MODEL_KEYS
    )
    exact(model["family"], "patient_beta_binomial_group_regression", "model.family")
    exact(model["intercept_prior"], "normal_log_odds", "model.intercept_prior")
    exact(model["group_effect_prior"], "normal_log_odds_difference", "model.group_prior")
    exact(model["concentration_prior"], "half_normal", "model.concentration_prior")
    exact(model["patient_probability"], "beta_group_mean_concentration", "model.patient")
    exact(model["likelihood"], "beta_binomial_collapsed_patient_counts", "model.likelihood")
    exact(
        model["inference_parameterization"],
        "collapsed_with_exact_conditional_patient_draws",
        "model.parameterization",
    )
    reference_group, comparison_group = pymc_request.two_groups(model)
    intercept_mean = number(model["intercept_prior_mean"], "model.intercept_mean")
    intercept_sd = number(model["intercept_prior_sd"], "model.intercept_sd")
    group_sd = number(model["group_effect_prior_sd"], "model.group_sd")
    concentration_sd = number(model["concentration_prior_sd"], "model.concentration_sd")
    if min(intercept_sd, group_sd, concentration_sd) <= 0.0:
        raise ContractError("model scales must be positive")
    patients = pymc_request.binomial_patients(
        request["patients"],
        8,
        {"group": {reference_group, comparison_group}},
        "patient identity or group is invalid",
    )
    groups = patients["group"]
    if min(groups.count(reference_group), groups.count(comparison_group)) < 4:
        raise ContractError("each group requires four patients")
    sampling = pymc_request.validate_sampling(request["sampling"])
    output_limit = pymc_request.check_binomial_resources(
        request["resources"], patients["trials"], 8, sampling
    )
    policy = pymc_request.validate_policy(request["diagnostic_policy"])
    return {
        "reference_group": reference_group,
        "comparison_group": comparison_group,
        "intercept_mean": intercept_mean,
        "intercept_sd": intercept_sd,
        "group_sd": group_sd,
        "concentration_sd": concentration_sd,
        "patient_ids": patients["patient_id"],
        "groups": groups,
        "indicator": np.asarray([group == comparison_group for group in groups], dtype=np.float64),
        "successes": np.asarray(patients["successes"], dtype=np.int64),
        "trials": np.asarray(patients["trials"], dtype=np.int64),
        "output_limit": output_limit,
        **sampling,
        **policy,
    }
