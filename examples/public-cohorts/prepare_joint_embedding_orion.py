#!/usr/bin/env python3
"""Prepare a bounded real ORION comparison from existing read-only paired features.

Writes the Marklab input to stdout and sampling counts to stderr. Requires NumPy,
but does not load image/token arrays, run upstream scripts, or modify source files.
The original design uses 64 rows per section, 50 um neighborhoods, three embedding
dimensions, and mean log1p raw Ki67 intensity as the group target. Pass --dimensions 1
to reproduce the completed run after the recorded three-dimensional rank failure.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

SEED = 20261117
ROWS_PER_SECTION = 64
CLASSES = ["neoplastic", "inflammatory", "connective", "dead", "epithelial"]


def prepare(root: Path, identity: Path, dimensions: int = 3):
    records = json.loads(identity.read_text())["orion"]
    participants = {row["orion_section"]: row["participant"] for row in records}
    if len(participants) != len(records):
        raise ValueError("source identity table has duplicate sections")
    paths = sorted((root / "features").glob("CRC*.json"))
    if not paths:
        raise ValueError("no source feature summaries found")
    rows, counts, morphology_names = [], [], None
    targets = defaultdict(list)
    for position, path in enumerate(paths):
        section = path.stem
        participant = participants[section]
        registration = json.loads((root / "positions" / f"{section}.json").read_text())
        if registration["status"] != "PASS":
            raise ValueError(
                f"{section}: coordinate correction/registration did not pass"
            )
        summary = json.loads(path.read_text())
        with np.load(path.with_suffix(".npz"), allow_pickle=False) as arrays:
            names = arrays["morphology_names"].tolist()
            if morphology_names is None:
                morphology_names = names
            if names != morphology_names:
                raise ValueError("morphology schemas differ between sections")
            radii = arrays["radii_um"].tolist()
            if radii.count(50.0) != 1:
                raise ValueError("exactly one 50 um context is required")
            morphology = arrays["morphology"].astype(float)
            classes = arrays["pannuke_one_hot"].astype(float)
            confidence = arrays["type_prob"].astype(float)
            context = arrays["neighbour_class_counts"][radii.index(50.0)].astype(float)
            cell_ids = arrays["nucleus_row"]
            paired_ids = arrays["orion_row"]
            match_um = arrays["match_um"]
            marker_names = arrays["markers"].tolist()
            if marker_names.count("Ki67") != 1:
                raise ValueError("raw Ki67 measurement is absent or ambiguous")
            outcome = arrays["raw_intensity"][:, marker_names.index("Ki67")].astype(
                float
            )
        n = len(morphology)
        if (
            n != summary["sampled"]
            or classes.shape != (n, 5)
            or context.shape != (n, 5)
            or confidence.shape != (n,)
            or outcome.shape != (n,)
            or cell_ids.shape != (n,)
            or paired_ids.shape != (n,)
            or match_um.shape != (n,)
            or cell_ids.dtype.kind not in "iu"
            or paired_ids.dtype.kind not in "iu"
            or np.any(cell_ids < 0)
            or np.any(paired_ids < 0)
            or len(np.unique(cell_ids)) != n
            or len(np.unique(paired_ids)) != n
            or not np.isfinite(match_um).all()
            or np.any(match_um < 0)
            or np.any(match_um > 5.0 + 1e-6)
        ):
            raise ValueError(f"{section}: paired row shape or identity mismatch")
        if not np.isfinite(outcome).all() or np.any(outcome < 0):
            raise ValueError(f"{section}: raw Ki67 must be finite and nonnegative")
        complete = (
            np.isfinite(morphology).all(axis=1)
            & (morphology >= 0).all(axis=1)
            & np.isfinite(context).all(axis=1)
            & (context >= 0).all(axis=1)
            & np.isfinite(classes).all(axis=1)
            & np.isin(classes, [0, 1]).all(axis=1)
            & (classes.sum(axis=1) == 1)
            & np.isfinite(confidence)
            & (confidence >= 0)
            & (confidence <= 1)
        )
        eligible = np.flatnonzero(complete)
        if len(eligible) < ROWS_PER_SECTION:
            raise ValueError(f"{section}: fewer than 64 complete paired rows")
        selected = np.sort(
            np.random.default_rng([SEED, position]).choice(
                eligible, ROWS_PER_SECTION, replace=False
            )
        )
        # Transforms are fixed and label-free. Scaling is subsequently fitted inside folds.
        first = np.column_stack(
            (np.log1p(morphology[selected]), classes[selected], confidence[selected])
        )
        second = np.log1p(context[selected])
        for i, index in enumerate(selected):
            rows.append(
                {
                    "id": f"{section}:{int(cell_ids[index])}",
                    "group_id": participant,
                    "first": first[i].tolist(),
                    "second": second[i].tolist(),
                }
            )
        # Use all raw measurements in the existing 10000-cell source sample, without gating.
        targets[participant].append(float(np.log1p(outcome).mean()))
        counts.append(
            {
                "section": section,
                "group_id": participant,
                "source_rows": n,
                "eligible_rows": len(eligible),
                "excluded_rows": n - len(eligible),
                "selected_rows": len(selected),
                "maximum_match_um": float(match_um.max()),
            }
        )
    group_ids = sorted(targets)
    order = np.random.default_rng(SEED).permutation(len(group_ids))
    folds = {group_ids[index]: (i % 5, (i // 5) % 3) for i, index in enumerate(order)}
    metadata = {
        "dataset": "ORION CRC paired H&E/IF",
        "source": str(root / "features"),
        "participant_identity": str(identity),
        "sampling_seed": SEED,
        "rows_per_section": ROWS_PER_SECTION,
        "pairing": "existing corrected-position one-to-one H&E/ORION matches within 5 um",
        "registration": "all included sections require PASS",
        "feature_fitting": "no cohort PCA or outcome-derived feature preparation",
    }
    study = {
        "views": {
            "first": {
                "name": "he_nuclear_measurements",
                "feature_names": [f"log1p_{name}" for name in morphology_names]
                + [f"pannuke_{name}" for name in CLASSES]
                + ["pannuke_probability"],
                "provenance": metadata
                | {"transform": "log1p morphology; original classes/probability"},
            },
            "second": {
                "name": "he_spatial_neighborhood",
                "feature_names": [f"log1p_count_{name}_50um" for name in CLASSES],
                "provenance": metadata
                | {
                    "transform": "log1p neighbor counts",
                    "self_excluded": True,
                    "radius_um": 50,
                    "edge_correction": "none",
                },
            },
        },
        "rows": rows,
        "settings": {
            "dimensions": dimensions,
            "seed": SEED,
            "maximum_iterations": 1000,
        },
        "limits": {"maximum_memory_mib": 512, "maximum_work_units": 500_000_000_000},
        "evaluation": {
            "target_name": "mean_log1p_raw_Ki67",
            "target_unit": "log1p original fluorescence units",
            "outer_folds": 5,
            "inner_folds": 3,
            "ridge_penalties": [0.01, 0.1, 1.0, 10.0, 100.0],
            "groups": [
                {
                    "group_id": group,
                    "target": float(np.mean(targets[group])),
                    "outer_fold": folds[group][0],
                    "inner_fold": folds[group][1],
                }
                for group in group_ids
            ],
        },
    }
    summary = {
        "sections": len(paths),
        "independent_groups": len(group_ids),
        "selected_rows": len(rows),
        "missing_source_sections": sorted(set(participants) - {p.stem for p in paths}),
        "target_reduction": "mean log1p raw Ki67 over source sampled cells; equal-section mean per participant",
        "source_upstream_sampling": "10000 matched nuclei per section, seed 20261021, no target stratification",
        "sections_detail": counts,
    }
    return study, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--identity", type=Path, required=True)
    parser.add_argument("--dimensions", type=int, choices=(1, 2, 3), default=3)
    args = parser.parse_args()
    study, summary = prepare(args.root, args.identity, args.dimensions)
    print(json.dumps(study, allow_nan=False))
    print(json.dumps(summary, indent=2, allow_nan=False), file=sys.stderr)


if __name__ == "__main__":
    main()
