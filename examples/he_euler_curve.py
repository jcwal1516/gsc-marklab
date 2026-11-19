#!/usr/bin/env python3
"""Write a bounded hematoxylin superlevel Euler curve for one H&E tile.

The curve counts components minus holes in the calibrated stain image at each
supplied optical density threshold.
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import sys
import tempfile
from itertools import pairwise
from pathlib import Path

import numpy as np
from PIL import Image
from skimage.measure import euler_number

REPOSITORY = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY / "clients/python"))

from _nuclear_measurements import _stain_projection

MAXIMUM_FILE_BYTES = 64 * 1024 * 1024
MAXIMUM_PIXELS = 4_194_304
MAXIMUM_THRESHOLDS = 64
MAXIMUM_THRESHOLD_PIXEL_WORK = 64 * 1024 * 1024


def _read_pixels(path: Path, modes: tuple[str, ...]) -> np.ndarray:
    if not path.is_file() or not 0 < path.stat().st_size <= MAXIMUM_FILE_BYTES:
        raise ValueError(f"{path} must be a nonempty regular file within {MAXIMUM_FILE_BYTES} bytes")
    with Image.open(path) as image:
        width, height = image.size
        if not 0 < width * height <= MAXIMUM_PIXELS or getattr(image, "n_frames", 1) != 1:
            raise ValueError(f"{path} must contain one image within {MAXIMUM_PIXELS} pixels")
        if image.mode not in modes:
            raise ValueError(f"{path} has mode {image.mode}, expected {' or '.join(modes)}")
        return np.array(image)


def _load_support_mask(path: Path, expected_shape: tuple[int, int]) -> np.ndarray:
    pixels = _read_pixels(path, ("1", "L"))
    if pixels.shape != expected_shape:
        raise ValueError("support mask dimensions must match the H&E tile")
    values = set(np.unique(pixels).tolist())
    if not (values.issubset({0, 1}) or values.issubset({0, 255})):
        raise ValueError("support mask pixels must be binary 0/1 or 0/255")
    return pixels != 0


def _write_curve(
    *,
    tile: Path,
    support_path: Path | None,
    output: Path,
    thresholds,
    stain_vectors,
    white_rgb,
    foreground_connectivity,
) -> None:
    rgb = _read_pixels(tile, ("RGB", "RGBA"))
    if rgb.shape[2] == 4:
        if not np.all(rgb[..., 3] == 255):
            raise ValueError("H&E tile RGBA alpha must be fully opaque")
        rgb = rgb[..., :3]
    if (
        not thresholds
        or len(thresholds) > MAXIMUM_THRESHOLDS
        or not all(math.isfinite(value) for value in thresholds)
        or any(
            left >= right
            for left, right in pairwise(thresholds)
        )
    ):
        raise ValueError(
            f"supply 1-{MAXIMUM_THRESHOLDS} finite strictly increasing OD thresholds"
        )
    pixel_count = rgb.shape[0] * rgb.shape[1]
    if pixel_count * len(thresholds) > MAXIMUM_THRESHOLD_PIXEL_WORK:
        raise ValueError(
            "threshold count times tile pixels exceeds the bounded topology work limit"
        )
    if support_path is None:
        support = np.ones(rgb.shape[:2], dtype=bool)
        support_kind = "full_rectangle"
    else:
        support = _load_support_mask(support_path, rgb.shape[:2])
        support_kind = "binary_mask"
    od_by_byte, projection = _stain_projection(stain_vectors, white_rgb)
    hematoxylin = np.zeros(rgb.shape[:2], dtype=np.float64)
    for channel in range(3):
        hematoxylin += od_by_byte[rgb[..., channel], channel] * projection[channel, 0]
    supported_pixels = int(np.count_nonzero(support))
    skimage_connectivity = 1 if foreground_connectivity == 4 else 2
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        newline="",
        dir=output.parent,
        prefix=f".{output.name}.",
    ) as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(
            (
                "threshold_od",
                "support_kind",
                "foreground_connectivity",
                "supported_pixels",
                "foreground_pixels",
                "euler_number",
            )
        )
        for threshold in thresholds:
            foreground = support & (hematoxylin >= threshold)
            writer.writerow(
                (
                    threshold,
                    support_kind,
                    foreground_connectivity,
                    supported_pixels,
                    int(np.count_nonzero(foreground)),
                    int(euler_number(foreground, connectivity=skimage_connectivity)),
                )
            )
        stream.flush()
        os.fsync(stream.fileno())
        os.link(stream.name, output)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tile", required=True, type=Path, help="bounded RGB H&E tile")
    parser.add_argument(
        "--support",
        type=Path,
        help="optional aligned binary support mask; omission declares the full rectangle observed",
    )
    parser.add_argument(
        "--threshold",
        required=True,
        action="append",
        type=float,
        help="prespecified hematoxylin OD threshold; repeat in increasing order",
    )
    for flag, help_text in (
        ("--hematoxylin-vector", "hematoxylin RGB stain direction"),
        ("--eosin-vector", "eosin RGB stain direction"),
        ("--white-rgb", "background RGB intensities in (0,255]"),
    ):
        parser.add_argument(flag, required=True, nargs=3, type=float, metavar=("R", "G", "B"),
                            help=help_text)
    parser.add_argument(
        "--foreground-connectivity",
        required=True,
        type=int,
        choices=(4, 8),
        help="4 joins edge-sharing pixels; 8 also joins corner-sharing pixels",
    )
    parser.add_argument("--out", required=True, type=Path, help="new ordinary CSV output")
    args = parser.parse_args(argv)
    try:
        _write_curve(
            tile=args.tile,
            support_path=args.support,
            output=args.out,
            thresholds=args.threshold,
            stain_vectors=(args.hematoxylin_vector, args.eosin_vector),
            white_rgb=args.white_rgb,
            foreground_connectivity=args.foreground_connectivity,
        )
    except (OSError, ValueError, Image.DecompressionBombError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
