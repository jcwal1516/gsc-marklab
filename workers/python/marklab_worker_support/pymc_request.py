from __future__ import annotations

from collections.abc import Collection
from typing import Any

from . import versions
from .nuts_contract import UNBOUNDED_COUNT, nuts_policy, nuts_sampling
from .protocol import MIB, ContractError, envelope, exact, integer, is_identifier, obj


def validate_envelope(
    request: Any,
    lock_digest: str,
    worker_digest: str,
    data_keys: Collection[str],
    model_keys: Collection[str],
) -> tuple[dict[str, Any], dict[str, Any]]:
    keys = {"format", "version", "backend", "model", "sampling", "resources", "diagnostic_policy"}
    request = envelope(
        request,
        keys | set(data_keys),
        "marklab.pymc_worker_request",
        ("pymc", versions.PYMC, lock_digest, worker_digest),
    )
    model = obj(request["model"], model_keys, "model")
    exact(model["format"], "marklab.bayesian_model_ir", "model.format")
    exact(model["version"], 1, "model.version")
    return request, model


def validate_sampling(value: Any, *, bounded_target_accept: bool = False) -> dict[str, Any]:
    return nuts_sampling(value, "sampling", bounded_target_accept=bounded_target_accept)


def validate_policy(value: Any) -> dict[str, Any]:
    return nuts_policy(
        value,
        "policy",
        prior_draw_range=(1, 100_000),
        count_ceiling=UNBOUNDED_COUNT,
        check_thresholds=False,
    )


def two_groups(model: dict[str, Any]) -> tuple[str, str]:
    reference, comparison = model["reference_group"], model["comparison_group"]
    if not is_identifier(reference) or not is_identifier(comparison) or reference == comparison:
        raise ContractError("group identities are invalid")
    return reference, comparison


def binomial_patients(
    patients: Any, minimum: int, labels: dict[str, set[str]], invalid: str
) -> dict[str, list[Any]]:
    """``labels`` gives the values allowed in each further row field."""
    if not isinstance(patients, list) or not minimum <= len(patients) <= 512:
        raise ContractError("patient count is invalid")
    columns: dict[str, list[Any]] = {
        name: [] for name in ("patient_id", *labels, "successes", "trials")
    }
    for index, raw in enumerate(patients):
        row = obj(raw, columns.keys(), f"patients[{index}]")
        if not is_identifier(row["patient_id"]) or any(
            row[name] not in allowed for name, allowed in labels.items()
        ):
            raise ContractError(invalid)
        trials = integer(row["trials"], "patient.trials", 1, 10_000_000)
        integer(row["successes"], "patient.successes", 0, trials)
        for name, values in columns.items():
            values.append(row[name])
    patient_ids = columns["patient_id"]
    if patient_ids != sorted(patient_ids) or len(set(patient_ids)) != len(patient_ids):
        raise ContractError("patient identities must be unique and sorted")
    return columns


def check_patient_limit(resources: dict[str, Any], patients: int, minimum: int) -> None:
    if patients > integer(resources["maximum_patients"], "resources.patients", minimum, 512):
        raise ContractError("patient limit exceeded")


def check_iteration_limit(resources: dict[str, Any], sampling: dict[str, Any]) -> None:
    iterations = sampling["chains"] * (sampling["tune"] + sampling["draws"])
    if iterations > integer(
        resources["maximum_total_iterations"], "resources.iterations", 1, 400_000
    ):
        raise ContractError("iteration limit exceeded")


def check_output_limit(resources: dict[str, Any]) -> int:
    limit = integer(resources["maximum_output_bytes"], "resources.output", 1, 2 * MIB)
    integer(resources["timeout_seconds"], "resources.timeout", 1, 3_600)
    return limit


def check_binomial_resources(
    value: Any, trials: list[int], minimum: int, sampling: dict[str, Any]
) -> int:
    resources = obj(
        value,
        {
            "maximum_patients",
            "maximum_total_trials",
            "maximum_total_iterations",
            "maximum_output_bytes",
            "timeout_seconds",
        },
        "resources",
    )
    check_patient_limit(resources, len(trials), minimum)
    if sum(trials) > integer(resources["maximum_total_trials"], "resources.trials", 1, 10_000_000):
        raise ContractError("trial limit exceeded")
    check_iteration_limit(resources, sampling)
    return check_output_limit(resources)
