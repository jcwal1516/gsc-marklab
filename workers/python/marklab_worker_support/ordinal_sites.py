"""The two callers check the site list and the patient count themselves, and differently."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from .protocol import MIB, ContractError, integer, is_identifier, obj


@dataclass(frozen=True)
class PatientRows:
    count: int
    comparison: np.ndarray
    outcomes: np.ndarray
    site_index: np.ndarray
    supported: bool
    """IDs strictly increase, every site has two patients per group, and every level occurs."""


def patient_rows(
    patients: list[Any], site_ids: list[str], groups: tuple[str, str], level_count: int
) -> PatientRows:
    """``groups`` is the reference group, then the comparison group."""
    site_lookup = {site: index for index, site in enumerate(site_ids)}
    patient_ids: list[str] = []
    comparison: list[bool] = []
    outcomes: list[int] = []
    site_index: list[int] = []
    group_counts = np.zeros((len(site_ids), 2), dtype=np.int64)
    for index, raw in enumerate(patients):
        row = obj(raw, {"patient_id", "site_id", "group", "outcome_code"}, f"patients[{index}]")
        if (
            not is_identifier(row["patient_id"])
            or row["site_id"] not in site_lookup
            or row["group"] not in set(groups)
        ):
            raise ContractError("patient identity is invalid")
        patient_ids.append(row["patient_id"])
        comparison.append(row["group"] == groups[1])
        outcomes.append(integer(row["outcome_code"], "patient.outcome", 0, level_count - 1))
        site_index.append(site_lookup[row["site_id"]])
        group_counts[site_index[-1], int(comparison[-1])] += 1
    return PatientRows(
        count=len(patient_ids),
        comparison=np.asarray(comparison, dtype=bool),
        outcomes=np.asarray(outcomes, dtype=np.int64),
        site_index=np.asarray(site_index, dtype=np.int64),
        supported=(
            patient_ids == sorted(patient_ids)
            and len(set(patient_ids)) == len(patient_ids)
            and not np.any(group_counts < 2)
            and set(outcomes) == set(range(level_count))
        ),
    )


def prior_site_effects(
    rng: np.random.Generator, sd_scale: float, draws: int, sites: int
) -> np.ndarray:
    """``sigma * (z - mean(z))`` over the sites, with ``sigma ~ HalfNormal(sd_scale)``."""
    sd = np.abs(rng.normal(0.0, sd_scale, size=(draws, 1)))
    raw = rng.normal(size=(draws, sites))
    return sd * (raw - raw.mean(axis=1, keepdims=True))


def output_limit(
    value: Any, *, patients: int, sites: int, levels: int, sampling: dict[str, Any]
) -> int:
    resources = obj(
        value,
        {
            "maximum_patients",
            "maximum_sites",
            "maximum_levels",
            "maximum_total_iterations",
            "maximum_output_bytes",
            "timeout_seconds",
        },
        "resources",
    )
    iterations = sampling["chains"] * (sampling["tune"] + sampling["draws"])
    if (
        patients > integer(resources["maximum_patients"], "resources.patients", 32, 1024)
        or sites > integer(resources["maximum_sites"], "resources.sites", 8, 64)
        or levels > integer(resources["maximum_levels"], "resources.levels", 2, 8)
        or iterations
        > integer(resources["maximum_total_iterations"], "resources.iterations", 1, 400_000)
    ):
        raise ContractError("resource limit exceeded")
    limit = integer(resources["maximum_output_bytes"], "resources.output", 1, 2 * MIB)
    integer(resources["timeout_seconds"], "resources.timeout", 1, 3600)
    return limit
