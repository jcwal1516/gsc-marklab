from __future__ import annotations

from typing import Any

import numpy as np

from . import pymc_request
from .protocol import ContractError, exact, is_identifier, number

SOURCE_WORKER = "marklab_pymc_beta_binomial_group_gender_regression_worker.py"

MODEL_KEYS = {
    "format",
    "version",
    "family",
    "reference_group",
    "comparison_group",
    "reference_gender",
    "comparison_gender",
    "intercept_prior",
    "intercept_prior_mean",
    "intercept_prior_sd",
    "group_effect_prior",
    "group_effect_prior_sd",
    "gender_effect_prior",
    "gender_effect_prior_sd",
    "concentration_prior",
    "concentration_prior_sd",
    "patient_probability",
    "likelihood",
    "interaction",
    "standardization",
    "biological_unit",
    "backend_capability",
    "maturity",
}


def validate_request(request: Any, lock_digest: str, worker_digest: str) -> dict[str, Any]:
    request, model = pymc_request.validate_envelope(
        request, lock_digest, worker_digest, ("patients",), MODEL_KEYS
    )
    exact(model["family"], "patient_beta_binomial_group_gender_regression", "model.family")
    exact(model["intercept_prior"], "normal_log_odds", "model.intercept_prior")
    exact(model["group_effect_prior"], "normal_log_odds_difference", "model.group_prior")
    exact(model["gender_effect_prior"], "normal_log_odds_difference", "model.gender_prior")
    exact(model["concentration_prior"], "half_normal", "model.concentration_prior")
    exact(
        model["patient_probability"],
        "beta_additive_group_gender_mean_concentration",
        "model.patient",
    )
    exact(model["likelihood"], "beta_binomial_collapsed_patient_counts", "model.likelihood")
    exact(model["interaction"], "none", "model.interaction")
    exact(model["standardization"], "observed_gender_distribution", "model.standardization")
    reference_group = model["reference_group"]
    comparison_group = model["comparison_group"]
    reference_gender = model["reference_gender"]
    comparison_gender = model["comparison_gender"]
    identities = [reference_group, comparison_group, reference_gender, comparison_gender]
    if not all(is_identifier(value) for value in identities):
        raise ContractError("group or gender identities are invalid")
    if reference_group == comparison_group or reference_gender == comparison_gender:
        raise ContractError("group or gender contrasts are degenerate")
    intercept_mean = number(model["intercept_prior_mean"], "model.intercept_mean")
    intercept_sd = number(model["intercept_prior_sd"], "model.intercept_sd")
    group_sd = number(model["group_effect_prior_sd"], "model.group_sd")
    gender_sd = number(model["gender_effect_prior_sd"], "model.gender_sd")
    concentration_sd = number(model["concentration_prior_sd"], "model.concentration_sd")
    if min(intercept_sd, group_sd, gender_sd, concentration_sd) <= 0.0:
        raise ContractError("model scales must be positive")
    patients = pymc_request.binomial_patients(
        request["patients"],
        16,
        {
            "group": {reference_group, comparison_group},
            "gender": {reference_gender, comparison_gender},
        },
        "patient identity, group, or gender is invalid",
    )
    groups = patients["group"]
    genders = patients["gender"]
    design = list(zip(groups, genders, strict=True))
    for expected_group in (reference_group, comparison_group):
        for expected_gender in (reference_gender, comparison_gender):
            if design.count((expected_group, expected_gender)) < 4:
                raise ContractError("each group/gender design cell requires four patients")
    sampling = pymc_request.validate_sampling(request["sampling"])
    output_limit = pymc_request.check_binomial_resources(
        request["resources"], patients["trials"], 16, sampling
    )
    policy = pymc_request.validate_policy(request["diagnostic_policy"])
    return {
        "reference_group": reference_group,
        "comparison_group": comparison_group,
        "reference_gender": reference_gender,
        "comparison_gender": comparison_gender,
        "intercept_mean": intercept_mean,
        "intercept_sd": intercept_sd,
        "group_sd": group_sd,
        "gender_sd": gender_sd,
        "concentration_sd": concentration_sd,
        "patient_ids": patients["patient_id"],
        "groups": groups,
        "genders": genders,
        "group_indicator": np.asarray(
            [group == comparison_group for group in groups], dtype=np.float64
        ),
        "gender_indicator": np.asarray(
            [gender == comparison_gender for gender in genders], dtype=np.float64
        ),
        "successes": np.asarray(patients["successes"], dtype=np.int64),
        "trials": np.asarray(patients["trials"], dtype=np.int64),
        "output_limit": output_limit,
        **sampling,
        **policy,
    }
