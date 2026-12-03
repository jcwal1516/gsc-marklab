#!/usr/bin/env python3
"""Stream one bounded ORION tissue-tile probability field to the uncertain-mark CLI.

Reads existing prepared arrays without modifying them. These are tissue tile
probabilities, not per-cell posteriors or a newly calibrated classifier.
"""

import argparse
import json
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--label-samples", type=int, choices=(32, 128), default=32)
    args = parser.parse_args()
    with np.load(args.input, allow_pickle=False) as source:
        coordinates = source["tile_centre_um"].astype(float)
        probability = source["tile_probability"].astype(float)
        classes = source["tissue_classes"].tolist()
        span = float(source["tile_span_um"])
        section = str(source["section"])
    if (
        coordinates.ndim != 2
        or coordinates.shape[1] != 2
        or len(coordinates) < 64
        or probability.shape != (len(coordinates), len(classes))
        or not np.isfinite(coordinates).all()
        or not np.isfinite(probability).all()
        or not np.isfinite(span)
        or span <= 0
        or np.any(probability < 0)
        or np.any(probability > 1)
        or np.max(np.abs(probability.sum(axis=1) - 1)) > 1e-6
    ):
        raise ValueError(
            "source tile coordinates or complete probability vectors are invalid"
        )
    center = np.median(coordinates, axis=0)
    distance = np.sum(((coordinates - center) / span) ** 2, axis=1)
    selected = np.sort(np.lexsort((np.arange(len(coordinates)), distance))[:64])
    spec = {
        "pattern_id": f"{section}-64-central-tiles",
        "type_ids": classes,
        "radius_um": 1.5 * span,
        "points": [
            {
                "point_id": f"tile-{index:06}",
                "x_um": coordinates[index, 0],
                "y_um": coordinates[index, 1],
            }
            for index in selected
        ],
        "classifier": {
            "method": "single",
            "calibration_status": "unverified",
            "provenance": {
                "dataset": "ORION CRC",
                "source_path": str(args.input),
                "observation_unit": "tissue tile",
                "tile_span_um": span,
                "selection": "64 nearest tiles to coordinate-wise median; no probability-based selection",
                "classifier": "stored nine-class tissue predictions; checkpoint not independently verified",
            },
        },
        "probability_draws": [
            {
                "draw_id": "stored-prediction",
                "weight": 1.0,
                "rows": [
                    {
                        "point_id": f"tile-{index:06}",
                        "probabilities": probability[index].tolist(),
                    }
                    for index in selected
                ],
            }
        ],
        "settings": {
            "seed": 20261117,
            "label_samples_per_draw": args.label_samples,
            "intercept_prior_sd": 2.0,
            "interaction_prior_sd": 0.5,
            "maximum_iterations": 100,
        },
        "limits": {
            "maximum_edges": 1000,
            "maximum_memory_mib": 512,
            "maximum_work_units": 200_000_000_000,
        },
    }
    print(json.dumps(spec, allow_nan=False))


if __name__ == "__main__":
    main()
