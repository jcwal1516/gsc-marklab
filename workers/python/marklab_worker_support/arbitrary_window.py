from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import numpy as np

from .posterior import two_sided_tail
from .protocol import ContractError, integer, obj, sha256_digest

INPUT_DIGEST_KEYS = frozenset(
    {"events_digest", "event_membership_digest", "quadrature_digest", "window_logical_digest"}
)


def validate_input_identity(value: Any) -> dict[str, Any]:
    identity = obj(value, INPUT_DIGEST_KEYS, "input")
    for name, digest in identity.items():
        sha256_digest(digest, f"input.{name}")
    return identity


def neighbor_pairs(raw_pairs: Any, node_count: int) -> list[tuple[int, int]]:
    if not isinstance(raw_pairs, list) or not raw_pairs:
        raise ContractError("at least one physical neighbor pair is required")
    pairs = []
    previous = None
    for raw in raw_pairs:
        if not isinstance(raw, list) or len(raw) != 2:
            raise ContractError("physical neighbor pairs must contain two indices")
        pair = (
            integer(raw[0], "neighbor_pairs[].left", 0, node_count - 1),
            integer(raw[1], "neighbor_pairs[].right", 0, node_count - 1),
        )
        if pair[0] >= pair[1] or (previous is not None and pair <= previous):
            raise ContractError("physical neighbor pairs must be unique and canonical")
        pairs.append(pair)
        previous = pair
    return pairs


def distance_blocks(
    nodes: list[dict[str, Any]], node_patterns: np.ndarray, patterns: int
) -> list[tuple[np.ndarray, np.ndarray]]:
    blocks = []
    for pattern in range(patterns):
        selected = np.flatnonzero(node_patterns == pattern)
        rows = [nodes[index] for index in selected]
        coordinates = np.asarray([[row["x_um"], row["y_um"]] for row in rows])
        distance = np.linalg.norm(coordinates[:, None, :] - coordinates[None, :, :], axis=2)
        blocks.append((selected, distance))
    return blocks


def matern32(distance: Any, amplitude: Any, length: Any, exp: Callable[[Any], Any]) -> Any:
    """``exp`` is the array library's exponential so that NumPy, PyTensor, and JAX share one
    expression.
    """
    scaled = math.sqrt(3.0) * distance / length
    return amplitude**2 * (1.0 + scaled) * exp(-scaled)


def node_count_check(observed: np.ndarray, replicated: np.ndarray) -> dict[str, Any]:
    """``replicated`` has one row of node counts per posterior draw."""
    observed_total = int(observed.sum())
    totals = replicated.sum(axis=1)
    observed_variance = float(np.var(observed))
    variances = np.var(replicated, axis=1)
    return {
        "observed_total_count": observed_total,
        "replicate_count": len(totals),
        "replicated_total_count_mean": float(totals.mean()),
        "replicated_total_count_sd": float(totals.std(ddof=1)),
        "replicated_total_count_interval_lower": float(np.quantile(totals, 0.025)),
        "replicated_total_count_interval_upper": float(np.quantile(totals, 0.975)),
        "total_count_two_sided_tail_probability": two_sided_tail(totals, observed_total),
        "observed_node_count_variance": observed_variance,
        "replicated_node_count_variance_mean": float(variances.mean()),
        "node_variance_two_sided_tail_probability": two_sided_tail(variances, observed_variance),
    }


def density_statistics(
    counts: np.ndarray, weights: np.ndarray, pairs: list[tuple[int, int]]
) -> tuple[np.ndarray, np.ndarray]:
    """Densities are counts per square micrometer."""
    density = counts / weights
    variance = np.var(density, axis=-1)
    differences = [np.abs(density[..., left] - density[..., right]) for left, right in pairs]
    contrast = np.mean(np.stack(differences), axis=0)
    return variance, contrast


def statistic_check(observed: float, replicated: np.ndarray) -> dict[str, float]:
    return {
        "observed": observed,
        "replicated_mean": float(replicated.mean()),
        "replicated_sd": float(replicated.std(ddof=1)),
        "probability_replicated_at_least_observed": float(np.mean(replicated >= observed)),
    }
