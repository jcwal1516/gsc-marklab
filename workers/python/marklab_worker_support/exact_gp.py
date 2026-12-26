from __future__ import annotations

from collections.abc import Sequence
from typing import Any, NamedTuple

import numpy as np

from .protocol import MIB, integer, obj


class Limits(NamedTuple):
    observations: int
    predictions: int
    iterations: int
    conditioning_work: int
    output_bytes: int


def resource_limits(
    value: Any, path: str, *, observations: tuple[int, int], maximum_predictions: int
) -> Limits:
    """``observations`` is the range that ``maximum_observations`` may take."""
    resources = obj(
        value,
        {
            "maximum_observations",
            "maximum_predictions",
            "maximum_total_iterations",
            "maximum_conditioning_work",
            "maximum_output_bytes",
            "timeout_seconds",
        },
        path,
    )
    limits = Limits(
        integer(resources["maximum_observations"], "resources.observations", *observations),
        integer(resources["maximum_predictions"], "resources.predictions", 1, maximum_predictions),
        integer(resources["maximum_total_iterations"], "resources.iterations", 1, 800_000),
        integer(resources["maximum_conditioning_work"], "resources.work", 1, 2_000_000_000),
        integer(resources["maximum_output_bytes"], "resources.output", 1, MIB),
    )
    integer(resources["timeout_seconds"], "resources.timeout", 1, 3_600)
    return limits


def draws_are_finite(
    prior: Any, names: Sequence[str], observed: str, *posterior_draws: np.ndarray
) -> tuple[bool, bool]:
    prior_finite = bool(
        all(np.isfinite(prior["prior"][name].values).all() for name in names)
        and np.isfinite(prior["prior_predictive"][observed].values).all()
    )
    return prior_finite, all(bool(np.isfinite(draws).all()) for draws in posterior_draws)
