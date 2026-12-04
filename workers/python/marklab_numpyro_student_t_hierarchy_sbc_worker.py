#!/usr/bin/env python3
"""Simulation-based calibration of the NumPyro robust Student-t patient hierarchy."""

from __future__ import annotations

import sys
from functools import partial
from pathlib import Path
from typing import Any

import jax

jax.config.update("jax_enable_x64", True)

import numpy as np

sys.path.append(str(Path(__file__).resolve().parent))

import marklab_numpyro_student_t_hierarchy_worker as agreement
from marklab_worker_support import numpyro_sbc
from marklab_worker_support import student_t_hierarchy as source_contract
from marklab_worker_support.protocol import run_worker, seeder
from marklab_worker_support.student_t_hierarchy import student_t_scale_from_sd

REQUEST_FORMAT = "marklab.numpyro_student_t_hierarchy_sbc_worker_request"
RESULT_FORMAT = "marklab.numpyro_student_t_hierarchy_sbc_worker_result"
MONITORED = [
    "global_mean",
    "between_patient_sd",
    "observation_sd",
    "degrees_of_freedom",
    "patient_mean",
]
CALIBRATED = ["global_mean", "between_patient_sd", "observation_sd", "degrees_of_freedom"]


seed_for = seeder("marklab-student-t-sbc-v1")


def observation_count(config: dict[str, Any]) -> int:
    return sum(map(len, config["patient_values"]))


def degrees_of_freedom(samples: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    return {"degrees_of_freedom": 2.0 + samples["degrees_of_freedom_excess"]}


def simulate(config: dict[str, Any], rng: np.random.Generator) -> tuple[dict[str, Any], Any]:
    """Draw the hierarchy and patient means from the prior and simulate the observations;
    return the truth and the model arguments."""
    patient_index = agreement.observation_patients(config)
    true_global = float(rng.normal(config["global_mean"], config["global_sd"]))
    true_between = float(abs(rng.normal(0.0, config["between_sd"])))
    true_observation = float(abs(rng.normal(0.0, config["observation_sd"])))
    true_df = float(2.0 + rng.exponential(1.0 / config["df_rate"]))
    patient_means = true_global + true_between * rng.normal(0.0, 1.0, len(config["patient_ids"]))
    true_scale = student_t_scale_from_sd(true_observation, true_df)
    observations = patient_means[patient_index] + true_scale * rng.standard_t(
        true_df, patient_index.size
    )
    truth = {
        "global_mean": true_global,
        "between_patient_sd": true_between,
        "observation_sd": true_observation,
        "degrees_of_freedom": true_df,
    }
    return truth, agreement.model_arguments(config, patient_index, observations)


def ranks(
    config: dict[str, Any], samples: Any, truth: dict[str, Any], arguments: Any, index: int
) -> dict[str, Any]:
    """Rank the true values among the posterior draws."""
    return numpyro_sbc.scalar_ranks(truth, {name: samples[name].reshape(-1) for name in truth})


def main() -> None:
    numpyro_sbc.serve(
        __file__,
        REQUEST_FORMAT,
        RESULT_FORMAT,
        source_contract,
        agreement.model,
        MONITORED,
        seed_for,
        simulate,
        ranks,
        partial(numpyro_sbc.summarize, CALIBRATED),
        derive=degrees_of_freedom,
        simulated_resource="maximum_simulated_observations",
        simulated_limit=10_000_000,
        simulated_per_replicate=observation_count,
    )


if __name__ == "__main__":
    run_worker(main, "Marklab Student-t SBC worker failed")
