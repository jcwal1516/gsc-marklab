"""The one rule for a feature that does not vary on the rows a standardization is fitted to.

A feature is inactive in a fit when every fitting value (every observed fitting entry, where
entries are masked) lies within ``INACTIVE_FEATURE_TOLERANCE * max |x|`` of the centre the fit
uses. The rule is relative to the feature's own magnitude, so it does not depend on the unit
the feature is expressed in; an exactly constant feature, including an all-zero one, is
inactive. An inactive feature standardizes to exactly zero for every row of that fit, fitting
and held-out alike, and is left out of estimation. The Rust crate ``marklab-prediction``
applies the same rule from ``src/standardization.rs``.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

INACTIVE_FEATURE_TOLERANCE = 1e-12


def negligible(spread, magnitude) -> np.ndarray:
    """Elementwise ``spread <= 1e-12 * magnitude``; a NaN spread is never negligible.

    ``magnitude`` is the largest absolute fitting value. Sites whose weighting is part of their
    estimand pass their own spread statistic.
    """
    spread = np.asarray(spread, dtype=np.float64)
    magnitude = np.asarray(magnitude, dtype=np.float64)
    return spread <= INACTIVE_FEATURE_TOLERANCE * magnitude


def inactive_mask(values, centre, observed=None) -> np.ndarray:
    """Whether each column (axis 0) of ``values`` is inactive about ``centre``.

    ``observed``, when given, selects the fitting entries; other entries may hold anything.
    A column without fitting entries is inactive.
    """
    values = np.asarray(values, dtype=np.float64)
    where = (
        np.ones(values.shape, dtype=bool) if observed is None else np.asarray(observed, dtype=bool)
    )
    with np.errstate(invalid="ignore"):
        deviation = np.abs(values - np.asarray(centre, dtype=np.float64))
        magnitude = np.abs(values)
    spread = np.max(deviation, axis=0, initial=0.0, where=where)
    largest = np.max(magnitude, axis=0, initial=0.0, where=where)
    return negligible(spread, largest)


def inactive_names(names: Sequence[str], inactive) -> list[str]:
    """Names of the inactive features, in declared order."""
    flags = np.asarray(inactive, dtype=bool)
    return [name for name, flag in zip(names, flags, strict=True) if flag]


def scatter_rows(active_rows: np.ndarray, active) -> np.ndarray:
    """Place per-active-feature rows at their declared positions; inactive rows are 0.0."""
    active = np.asarray(active, dtype=bool)
    rows = np.asarray(active_rows, dtype=np.float64)
    result = np.zeros((len(active), *rows.shape[1:]), dtype=np.float64)
    result[active] = rows
    return result
