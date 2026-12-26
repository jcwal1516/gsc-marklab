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

from marklab_worker_support import normal_models
from marklab_worker_support import student_t_hierarchy as source_contract
from marklab_worker_support.numpyro_nuts import (
    nuts_diagnostics,
    result_header,
    sample_nuts,
    serve_source_request,
)
from marklab_worker_support.nuts_contract import fit_summary
from marklab_worker_support.posterior import summary
from marklab_worker_support.protocol import DEFAULT_MAX_OUTPUT_BYTES, run_worker, seeder
from marklab_worker_support.student_t_hierarchy import (
    hierarchy_summaries,
    student_t_scale_from_sd,
)

REQUEST_FORMAT = "marklab.numpyro_student_t_hierarchy_worker_request"
RESULT_FORMAT = "marklab.numpyro_student_t_hierarchy_worker_result"


seed_for = seeder("marklab-numpyro-student-t-v1")


def model(
    patient_index: jnp.ndarray,
    observations: jnp.ndarray,
    patient_count: int,
    global_mean: float,
    global_sd: float,
    between_sd: float,
    observation_sd: float,
    df_rate: float,
) -> None:
    """NUTS moves in the likelihood scale ``s``, which the data identify separately from the
    degrees of freedom ``nu``; the prior on the observation SD ``s * sqrt(nu / (nu - 2))`` enters
    through the change-of-variables density.
    """
    population = numpyro.sample("global_mean", dist.Normal(global_mean, global_sd))
    between = numpyro.sample("between_patient_sd", dist.HalfNormal(between_sd))
    patient_z = numpyro.sample(
        "patient_z", dist.Normal(0.0, 1.0).expand([patient_count]).to_event(1)
    )
    patient_mean = numpyro.deterministic("patient_mean", population + between * patient_z)
    df_excess = numpyro.sample("degrees_of_freedom_excess", dist.Exponential(df_rate))
    degrees = numpyro.deterministic("degrees_of_freedom", 2.0 + df_excess)
    scale_per_sd = student_t_scale_from_sd(1.0, degrees)
    observation_scale = numpyro.sample(
        "observation_scale", dist.ImproperUniform(dist.constraints.positive, (), ())
    )
    inferred_observation_sd = numpyro.deterministic(
        "observation_sd", observation_scale / scale_per_sd
    )
    numpyro.factor(
        "observation_sd_prior",
        dist.HalfNormal(observation_sd).log_prob(inferred_observation_sd) - jnp.log(scale_per_sd),
    )
    numpyro.sample(
        "observation",
        dist.StudentT(degrees, patient_mean[patient_index], observation_scale),
        obs=observations,
    )


def model_arguments(config: dict[str, Any], patient_index: np.ndarray, observations: Any) -> dict:
    return {
        "patient_index": jnp.asarray(patient_index),
        "observations": jnp.asarray(observations),
        "patient_count": len(config["patient_ids"]),
        "global_mean": config["global_mean"],
        "global_sd": config["global_sd"],
        "between_sd": config["between_sd"],
        "observation_sd": config["observation_sd"],
        "df_rate": config["df_rate"],
    }


def prior_predictive_is_finite(config: dict[str, Any], patient_index: np.ndarray) -> bool:
    rng = np.random.default_rng(seed_for(config["seed"], "prior"))
    draws = config["prior_draws"]
    patient_count = len(config["patient_ids"])
    population = rng.normal(config["global_mean"], config["global_sd"], draws)
    between_patient_sd = np.abs(rng.normal(0.0, config["between_sd"], draws))
    observation_sd = np.abs(rng.normal(0.0, config["observation_sd"], draws))
    degrees_of_freedom = 2.0 + rng.exponential(1.0 / config["df_rate"], draws)
    if not (
        np.isfinite(population).all()
        and np.isfinite(between_patient_sd).all()
        and np.isfinite(observation_sd).all()
        and np.isfinite(degrees_of_freedom).all()
    ):
        return False
    # Only a finiteness flag is needed; keep one generated observation vector
    # at a time instead of retaining prior_draws * observation_count values.
    for mean, between, sd, degrees in zip(
        population, between_patient_sd, observation_sd, degrees_of_freedom, strict=True
    ):
        patient_z = rng.normal(size=patient_count)
        with np.errstate(over="ignore", invalid="ignore"):
            patient_mean = mean + between * patient_z
            observation_scale = student_t_scale_from_sd(sd, degrees)
            observations = patient_mean[patient_index] + observation_scale * rng.standard_t(
                degrees, size=patient_index.size
            )
        if not (
            np.isfinite(patient_z).all()
            and np.isfinite(patient_mean).all()
            and np.isfinite(observation_scale)
            and np.isfinite(observations).all()
        ):
            return False
    return True


def fit(
    config: dict[str, Any], request_sha: str, source_sha: str, lock_sha: str, worker_sha: str
) -> dict[str, Any]:
    patient_index = normal_models.patient_index(config["patient_values"], np.int32)
    observations = np.concatenate(config["patient_values"])
    samples, extra = sample_nuts(
        model,
        config,
        config["maximum_tree_depth"],
        seed_for(config["seed"], "nuts"),
        model_arguments(config, patient_index, observations),
        dense_mass=True,
    )
    degrees = 2.0 + samples["degrees_of_freedom_excess"]
    monitored = {
        "global_mean": samples["global_mean"],
        "between_patient_sd": samples["between_patient_sd"],
        "patient_mean": samples["patient_mean"],
        "observation_sd": samples["observation_sd"],
        "degrees_of_freedom": degrees,
    }
    diagnostics = nuts_diagnostics(
        monitored,
        list(monitored),
        extra,
        config["maximum_tree_depth"],
        mcse=True,
    )
    rng = np.random.default_rng(seed_for(config["seed"], "predictive"))
    patient_draws = samples["patient_mean"]
    predictive_scale = student_t_scale_from_sd(samples["observation_sd"], degrees)
    predictive_location = patient_draws[..., patient_index]
    predictive = predictive_location + predictive_scale[..., None] * rng.standard_t(
        degrees[..., None], size=predictive_location.shape
    )
    prior_finite = prior_predictive_is_finite(config, patient_index)
    posterior_finite = bool(
        all(np.isfinite(value).all() for value in monitored.values())
        and np.isfinite(predictive).all()
    )
    constraints = bool(
        np.all(samples["between_patient_sd"] > 0.0)
        and np.all(samples["observation_sd"] > 0.0)
        and np.all(degrees > 2.0)
    )
    return {
        **result_header(RESULT_FORMAT, lock_sha, worker_sha, request_sha, source_sha),
        **fit_summary(diagnostics, config, prior_finite, posterior_finite, constraints),
        "posterior": {
            "global_mean": summary(samples["global_mean"], chains=config["chains"]),
            "between_patient_sd": summary(samples["between_patient_sd"], chains=config["chains"]),
            "observation_sd": summary(samples["observation_sd"], chains=config["chains"]),
            "degrees_of_freedom": summary(degrees, chains=config["chains"]),
        },
        **hierarchy_summaries(
            config,
            observations,
            patient_index,
            samples["global_mean"],
            patient_draws.reshape(-1, patient_draws.shape[-1]),
            predictive.reshape(-1, observations.size),
        ),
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
    run_worker(main, "Marklab NumPyro Student-t worker failed")
