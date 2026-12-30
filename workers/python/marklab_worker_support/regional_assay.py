"""Patient-held-out comparison of H&E predictors with geographically matched assays."""

from collections import defaultdict
from itertools import groupby

import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import kendalltau, rankdata

from .assay_footprints import (
    assign_footprints,
    bounded_list,
    compare_geometry,
    coordinate,
    description,
    identifier,
    identifiers,
    summarize,
)
from .protocol import integer, number, obj
from .standardization import inactive_names, negligible

CENTRE_TOLERANCE_UM = 1e-6


def _measurement(value, measure):
    if measure == "fraction":
        obj(value, {"numerator", "denominator"}, "regional fraction")
        total = integer(value["denominator"], "denominator", 1, 2**53)
        return integer(value["numerator"], "numerator", 0, total) / total
    return number(value, "regional measurement")


def _scoring_design(spec):
    assay = obj(spec["assay"], {"name", "unit", "compartment", "measure", "denominator"}, "assay")
    for text in assay.values():
        description(text)
    description(spec["support"])
    if assay["measure"] not in ("fraction", "continuous") or spec["within"] not in (
        "section",
        "patient",
    ):
        raise ValueError("Use measure fraction or continuous and within section or patient")
    integer(spec["min_shift_pairs"], "min_shift_pairs", 3, 100_000)
    integer(spec["bootstrap"], "bootstrap", 0, 10_000)
    integer(spec["seed"], "seed", 0, 2**32 - 1)
    if spec["shift_um"] is not None:
        number(spec["shift_um"], "shift_um", 1e-9, 1e8)
    return assay


def _read(spec):
    obj(
        spec,
        {
            "operation",
            "assay",
            "support",
            "baseline",
            "added",
            "within",
            "shift_um",
            "min_shift_pairs",
            "external_cohort",
            "sections",
            "seed",
            "bootstrap",
            "ridge",
        },
        "evaluate",
    )
    assay = _scoring_design(spec)
    baseline = identifiers(spec["baseline"], 64)
    names = identifiers(baseline + identifiers(spec["added"], 64), 64)
    number(spec["ridge"], "ridge", 1e-8, 1e8)
    if spec["external_cohort"] is not None:
        identifier(spec["external_cohort"])
    rows, cohorts = _sections(spec["sections"], len(names), spec["shift_um"], assay["measure"])
    return rows, cohorts, len(baseline)


def _sections(section_rows, width, shift=None, measure=None):
    rows, cohorts, sections, assay_ids = [], {}, set(), set()
    for section in bounded_list(section_rows, "sections", 10_000):
        obj(
            section,
            {
                "patient",
                "block",
                "section",
                "frame",
                "registration_uncertainty_um",
                "cohort",
                "regions",
            },
            "section",
        )
        patient, block, slide, cohort = [
            identifier(section[k]) for k in ("patient", "block", "section", "cohort")
        ]
        key = (patient, block, slide)
        if key in sections or cohorts.setdefault(patient, cohort) != cohort:
            raise ValueError("Repeated section or patient shared across cohorts")
        sections.add(key)
        identifier(section["frame"])
        error = section["registration_uncertainty_um"]
        if error is not None:
            number(error, "registration_uncertainty_um", 0, 1e8)
            if shift is not None and shift <= 2 * error:
                raise ValueError("Requested displacement is unresolved at the declared uncertainty")
        regions = bounded_list(section["regions"], "regions", 50_000)
        identifiers([r["id"] for r in regions], 50_000)
        centres = set()
        for r in regions:
            row_fields = {"id", "center_um", "features"}
            if measure is not None:
                row_fields.update(("assay_id", "measurement"))
            obj(r, row_fields, "region")
            aid = None
            if measure is not None:
                aid = identifier(r["assay_id"])
                if aid in assay_ids:
                    raise ValueError(
                        "Repeated assay_id; aggregate technical replicates before inference"
                    )
                assay_ids.add(aid)
            pos = coordinate(r["center_um"]) if r["center_um"] is not None else None
            if shift is not None and (pos is None or pos in centres):
                raise ValueError(
                    "A displaced comparison requires unique centres within each section"
                )
            centres.add(pos)
            values = bounded_list(r["features"], "features", width, width)
            x = [number(v, "H&E feature") for v in values]
            y = _measurement(r["measurement"], measure) if measure is not None else None
            rows.append((key, r["id"], aid, pos, x, y, r.get("measurement")))
    if len(rows) > 50_000 or len(cohorts) > 2_000:
        raise ValueError("Region or patient limit exceeded")
    rows.sort(key=lambda r: (r[0], r[1]))
    return rows, cohorts


def _ridge(x, y, weights, penalty, between, magnitude):
    """Training-only centering and scaling. Local inputs have already been demeaned by group.

    A feature is inactive when its weighted spread about the fit's centre is within the shared
    relative tolerance of ``magnitude``, its largest absolute value on the fitting rows before
    any demeaning. It standardizes to exactly zero and gets a zero coefficient. A fit, or a
    block, without an active feature is allowed: a within-unit baseline is often constant.
    Returns the coefficients, the intercept and the inactive flags.
    """
    weights = weights / weights.sum()
    mean = np.average(x, weights=weights, axis=0) if between else np.zeros(x.shape[1])
    intercept = np.average(y, weights=weights) if between else 0.0
    x = x - mean
    scale = np.sqrt(np.average(x * x, weights=weights, axis=0))
    inactive = negligible(scale, magnitude)
    scale = np.where(inactive, 1.0, scale)
    x /= scale
    x[:, inactive] = 0.0
    gram = (x.T * weights) @ x
    coef = np.linalg.solve(gram + penalty * np.eye(len(scale)), x.T @ (weights * (y - intercept)))
    coef /= scale
    return coef, float(intercept - mean @ coef), inactive


def _inactive_blocks(fits, names, nbase):
    """Inactive features of each named fit, split into the baseline and added blocks.

    Fits and blocks without an inactive feature are omitted.
    """
    report = {}
    for fit, inactive in fits.items():
        blocks = {
            "baseline": inactive_names(names[:nbase], inactive[:nbase]),
            "added": inactive_names(names[nbase : len(inactive)], inactive[nbase:]),
        }
        if blocks := {block: listed for block, listed in blocks.items() if listed}:
            report[fit] = blocks
    return report


def _rho(a, b):
    if len(a) < 2 or np.ptp(a) == 0 or np.ptp(b) == 0:
        return None
    return float(np.corrcoef(rankdata(a), rankdata(b))[0, 1])


def _concordance(predicted, truth):
    """Ordering of distinct outcome pairs; tied predictions get half credit."""

    def untied(v):
        _, counts = np.unique(v, return_counts=True)
        return (len(v) ** 2 - int(counts @ counts)) // 2

    comparable = untied(truth)
    if not comparable:
        return None
    if not (predicted_pairs := untied(predicted)):
        return 0.5
    tau = kendalltau(predicted, truth).statistic
    return float(np.clip((1 + tau * np.sqrt(predicted_pairs / comparable)) / 2, 0, 1))


def _summary(values, spec):
    values = np.asarray([v for v in values if v is not None])
    if not len(values):
        return dict(n=0, estimate=None, mean=None, ci95=None, mean_ci95=None)
    interval = mean_interval = None
    if (draws := spec["bootstrap"]) and len(values) >= 2:
        rng = np.random.default_rng(spec["seed"])
        samples, means = [], []
        for start in range(0, draws, 128):
            selection = rng.choice(values, (min(128, draws - start), len(values)), replace=True)
            samples.extend(np.median(selection, axis=1))
            means.extend(np.mean(selection, axis=1))
        interval = np.quantile(samples, [0.025, 0.975]).tolist()
        mean_interval = np.quantile(means, [0.025, 0.975]).tolist()
    return dict(
        n=len(values),
        estimate=float(np.median(values)),
        mean=float(np.mean(values)),
        ci95=interval,
        mean_ci95=mean_interval,
    )


def _patient_means(measures):
    return [float(np.mean(values)) for values in measures.values() if values]


def _local_scores(groups, evaluated, scores, y, rows, spec):
    records = defaultdict(lambda: defaultdict(list))
    for key, indices in groups.items():
        sel = np.asarray(indices)
        pid = key[0]
        if not evaluated[sel[0]]:
            continue
        for label, metric in [("spearman", _rho), ("concordance", _concordance)]:
            base, full = [metric(s[sel], y[sel]) for s in scores]
            for name, val in [("baseline", base), ("full", full)]:
                if val is not None:
                    records[name + "_" + label][pid].append(val)
            if base is not None and full is not None:
                records["gain_" + label][pid].append(full - base)
    metrics = [
        a + "_" + b for b in ("spearman", "concordance") for a in ("baseline", "full", "gain")
    ]
    within = {m: _summary(_patient_means(records[m]), spec) for m in metrics}
    displaced = defaultdict(lambda: defaultdict(list))
    if (shift := spec["shift_um"]) is not None:
        for section, seq in groupby(range(len(rows)), key=lambda i: rows[i][0]):
            ix = np.asarray(list(seq))
            if not evaluated[ix[0]]:
                continue
            centres = np.asarray([rows[i][3] for i in ix])
            tree = cKDTree(centres)
            # WHY: centres scaled from pixels carry rounding error, so equality loses pairs. The
            # bound stays below the shift so that no tile is its own partner.
            bound = min(CENTRE_TOLERANCE_UM, shift / 2)
            matched = []
            for displacement in [(shift, 0), (0, shift)]:
                _, partner = tree.query(centres + displacement, distance_upper_bound=bound)
                found = partner < len(ix)
                if found.sum() < spec["min_shift_pairs"]:
                    continue
                a, b = ix[found], ix[partner[found]]
                aligned, shifted = _rho(scores[1][a], y[a]), _rho(scores[1][a], y[b])
                if aligned is not None and shifted is not None:
                    matched.append((aligned, shifted))
            if matched:
                a, b = np.mean(matched, axis=0)
                for k, value in [("aligned", a), ("shifted", b), ("paired_difference", a - b)]:
                    displaced[k][section[0]].append(value)
    control = {
        k: _summary(_patient_means(displaced[k]), spec)
        for k in ("aligned", "shifted", "paired_difference")
    }
    return within, control


def evaluate(spec):
    rows, cohorts, nbase = _read(spec)
    names = [*spec["baseline"], *spec["added"]]
    people = sorted(cohorts)
    by_id = {p: i for i, p in enumerate(people)}
    pid = np.array([by_id[r[0][0]] for r in rows])
    x = np.asarray([r[4] for r in rows], dtype=float)
    y = np.asarray([r[5] for r in rows], dtype=float)
    dx, dy = np.empty_like(x), np.empty_like(y)
    groups, sections = defaultdict(list), defaultdict(list)
    for i, r in enumerate(rows):
        sections[r[0]].append(i)
        groups[r[0] if spec["within"] == "section" else r[0][:1]].append(i)
    weight = np.empty(len(rows))
    px, py = np.zeros((len(people), x.shape[1])), np.zeros(len(people))
    section_counts = np.bincount([by_id[k[0]] for k in sections], minlength=len(people))
    for key, indices in sections.items():
        p = by_id[key[0]]
        px[p] += x[indices].mean(axis=0) / section_counts[p]
        py[p] += y[indices].mean() / section_counts[p]
        weight[indices] = 1 / (len(indices) * section_counts[p])
    for indices in groups.values():
        if spec["within"] == "patient":
            weight[indices] = 1 / len(indices)
        w = weight[indices]
        dx[indices] = x[indices] - np.average(x[indices], weights=w, axis=0)
        dy[indices] = y[indices] - np.average(y[indices], weights=w)
    cohort = spec["external_cohort"]
    test = np.array([cohort is None or cohorts[p] == cohort for p in people])
    fit_only = spec["operation"] == "fit"
    if (
        not test.any()
        or (cohort is not None and (~test).sum() < 2)
        or (cohort is None and len(people) < (2 if fit_only else 3))
    ):
        raise ValueError(
            "Each validation fold needs a test patient and at least two training patients"
        )
    folds = (
        [np.array([i]) for i in range(len(people))] if cohort is None else [np.flatnonzero(test)]
    )
    if (1 if fit_only else len(folds)) * len(rows) * x.shape[1] ** 2 > 1_000_000_000:
        raise ValueError("Ridge fold computation limit exceeded")
    local = np.full((2, len(rows)), np.nan)
    between = np.full((2, len(people)), np.nan)
    fold_inactive = []
    if fit_only:
        folds = [np.flatnonzero(test) if cohort is not None else np.array([], dtype=int)]
    for held in folds:
        trained = np.ones(len(people), dtype=bool)
        trained[held] = False
        tr, te = trained[pid], ~trained[pid]
        if not any(tr[ix[0]] and len(ix) >= 2 for ix in groups.values()):
            raise ValueError(
                "Training data have no repeated regions for the requested within-unit comparison"
            )
        weights, inactive = {}, {}
        for j, (label, width) in enumerate([("baseline", nbase), ("full", x.shape[1])]):
            magnitude = np.max(np.abs(x[tr, :width]), axis=0)
            coef, intercept, inactive["local_" + label] = _ridge(
                dx[tr, :width], dy[tr], weight[tr], spec["ridge"], False, magnitude
            )
            local[j, te] = x[te, :width] @ coef + intercept
            weights["local_" + label] = [intercept, *coef.tolist()]
            magnitude = np.max(np.abs(px[trained, :width]), axis=0)
            coef, intercept, inactive["between_" + label] = _ridge(
                px[trained, :width],
                py[trained],
                np.ones(trained.sum()),
                spec["ridge"],
                True,
                magnitude,
            )
            between[j, held] = px[held, :width] @ coef + intercept
            weights["between_" + label] = [intercept, *coef.tolist()]
        inactive = _inactive_blocks(inactive, names, nbase)
        if fit_only:
            result = dict(
                operation="fit",
                n_training_patients=int(trained.sum()),
                model=dict(
                    format="marklab.regional_ridge",
                    version=1,
                    assay=spec["assay"],
                    support=spec["support"],
                    within=spec["within"],
                    ridge=spec["ridge"],
                    baseline=spec["baseline"],
                    added=spec["added"],
                    weights=weights,
                ),
            )
            if inactive:
                result["inactive_features"] = inactive
            return result
        if inactive:
            fold_inactive.append(dict(held_out_patients=[people[i] for i in held], fits=inactive))
    if not np.isfinite(local[:, test[pid]]).all() or not np.isfinite(between[:, test]).all():
        raise ValueError("Non-finite fitted predictions")
    within, control = _local_scores(groups, test[pid], local, y, rows, spec)
    patients = [
        dict(patient=p, measured=py[i], baseline=between[0, i], full=between[1, i])
        for i, p in enumerate(people)
        if test[i]
    ]
    predictions = [
        dict(
            patient=r[0][0],
            block=r[0][1],
            section=r[0][2],
            region=r[1],
            assay_id=r[2],
            observed=r[6],
            center_um=r[3],
            baseline=local[0, i],
            full=local[1, i],
        )
        for i, r in enumerate(rows)
        if test[pid[i]]
    ]
    result = dict(
        operation="evaluate",
        assay=spec["assay"],
        support=spec["support"],
        within_unit=spec["within"],
        external_cohort=cohort,
        design={
            k: spec[k]
            for k in (
                "baseline",
                "added",
                "ridge",
                "shift_um",
                "min_shift_pairs",
                "seed",
                "bootstrap",
            )
        },
        sections=[
            {k: v for k, v in s.items() if k != "regions"} | {"n_regions": len(s["regions"])}
            for s in spec["sections"]
        ],
        n_training_patients=len(people) - len(folds[0]),
        n_evaluated_patients=int(test.sum()),
        n_evaluated_regions=len(predictions),
        within=within,
        spatial_control=control,
        between=dict(
            baseline_spearman=_rho(between[0, test], py[test]),
            full_spearman=_rho(between[1, test], py[test]),
            patients=patients,
        ),
        predictions=predictions,
    )
    if fold_inactive:
        result["inactive_features"] = fold_inactive
    return result


def apply_model(spec):
    obj(spec, {"operation", "features", "model", "support", "sections"}, "apply")
    support = description(spec["support"])
    model = obj(
        spec["model"],
        {
            "format",
            "version",
            "assay",
            "support",
            "within",
            "ridge",
            "baseline",
            "added",
            "weights",
        },
        "model",
    )
    integer(model["version"], "model version", 1, 1)
    if model["format"] != "marklab.regional_ridge":
        raise ValueError("Unknown regional model")
    description(model["support"])
    number(model["ridge"], "ridge", 1e-8, 1e8)
    assay = obj(
        model["assay"], {"name", "unit", "compartment", "measure", "denominator"}, "model assay"
    )
    for text in assay.values():
        description(text)
    if model["within"] not in ("patient", "section") or assay["measure"] not in (
        "continuous",
        "fraction",
    ):
        raise ValueError("Unknown fitted model estimand")
    baseline = identifiers(model["baseline"], 64)
    names = identifiers(baseline + identifiers(model["added"], 64), 64)
    if names != spec["features"]:
        raise ValueError("Input feature names and order must match the fitted model")
    rows, _ = _sections(spec["sections"], len(names))
    x = np.asarray([r[4] for r in rows])
    patient_means = defaultdict(list)
    for key, group in groupby(range(len(rows)), key=lambda i: rows[i][0]):
        patient_means[key[0]].append(x[list(group)].mean(axis=0))
    people = sorted(patient_means)
    px = np.array([np.mean(patient_means[p], axis=0) for p in people])
    local_scores, patient_scores = {}, {}
    expected = {"local_baseline", "local_full", "between_baseline", "between_full"}
    weights = obj(model["weights"], expected, "model weights")
    for name, width in [("baseline", len(baseline)), ("full", len(names))]:
        for prefix, matrix, scores in [
            ("local_", x, local_scores),
            ("between_", px, patient_scores),
        ]:
            w = bounded_list(weights[prefix + name], "linear weights", width + 1, width + 1)
            coef = np.array([number(v, "linear weight") for v in w])
            scores[name] = coef[0] + matrix[:, :width] @ coef[1:]
            if not np.isfinite(scores[name]).all():
                raise ValueError("Non-finite regional predictions")
    return dict(
        operation="apply",
        assay=model["assay"],
        support=support,
        training_support=model["support"],
        within_unit=model["within"],
        predictions=[
            dict(
                patient=r[0][0],
                block=r[0][1],
                section=r[0][2],
                region=r[1],
                center_um=r[3],
                baseline=local_scores["baseline"][i],
                full=local_scores["full"][i],
            )
            for i, r in enumerate(rows)
        ],
        patients=[
            dict(patient=p, baseline=patient_scores["baseline"][i], full=patient_scores["full"][i])
            for i, p in enumerate(people)
        ],
    )


def score(spec):
    obj(
        spec,
        {
            "operation",
            "assay",
            "support",
            "score_names",
            "within",
            "shift_um",
            "min_shift_pairs",
            "seed",
            "bootstrap",
            "sections",
        },
        "score",
    )
    assay = _scoring_design(spec)
    names = identifiers(spec["score_names"], 2, 2)
    rows, cohorts = _sections(spec["sections"], 2, spec["shift_um"], assay["measure"])
    groups, section_values = defaultdict(list), defaultdict(list)
    for i, r in enumerate(rows):
        groups[r[0] if spec["within"] == "section" else r[0][:1]].append(i)
        section_values[r[0]].append([*r[4], r[5]])
    patient_values = defaultdict(list)
    for key, values in section_values.items():
        patient_values[key[0]].append(np.mean(values, axis=0))
    patient_rows = [
        dict(patient=p, baseline=v[0], full=v[1], measured=v[2])
        for p, ss in sorted(patient_values.items())
        for v in [np.mean(ss, axis=0)]
    ]
    arrays = {k: np.array([r[k] for r in patient_rows]) for k in ("baseline", "full", "measured")}
    scores = np.array([r[4] for r in rows]).T
    target = np.array([r[5] for r in rows])
    within, control = _local_scores(
        groups, np.ones(len(rows), dtype=bool), scores, target, rows, spec
    )
    return dict(
        operation="score",
        assay=assay,
        support=spec["support"],
        score_names=names,
        within_unit=spec["within"],
        n_evaluated_patients=len(cohorts),
        n_evaluated_regions=len(rows),
        within=within,
        spatial_control=control,
        between=dict(
            baseline_spearman=_rho(arrays["baseline"], arrays["measured"]),
            full_spearman=_rho(arrays["full"], arrays["measured"]),
            patients=patient_rows,
        ),
    )


def analyze(spec):
    if not isinstance(spec, dict):
        raise ValueError("A regional assay recipe must be an object")
    operations = {
        "footprints": assign_footprints,
        "geometry": compare_geometry,
        "summarize": summarize,
        "evaluate": evaluate,
        "fit": evaluate,
        "apply": apply_model,
        "score": score,
    }
    if spec.get("operation") not in operations:
        raise ValueError("Unknown regional assay operation")
    return operations[spec["operation"]](spec)
