from __future__ import annotations

import numpy as np


def pixel_grid(height: int, width: int) -> tuple[np.ndarray, np.ndarray]:
    return np.meshgrid(np.arange(height, dtype=float), np.arange(width, dtype=float), indexing="ij")


def center_of_mass_translation(
    fixed: np.ndarray, moving: np.ndarray, yy: np.ndarray, xx: np.ndarray
) -> np.ndarray:
    """Moving-minus-fixed intensity centre of mass, as ``(row, column)`` pixels."""
    fixed_mass = fixed.sum()
    moving_mass = moving.sum()
    fixed_center = np.asarray([(fixed * yy).sum() / fixed_mass, (fixed * xx).sum() / fixed_mass])
    moving_center = np.asarray(
        [(moving * yy).sum() / moving_mass, (moving * xx).sum() / moving_mass]
    )
    return moving_center - fixed_center
