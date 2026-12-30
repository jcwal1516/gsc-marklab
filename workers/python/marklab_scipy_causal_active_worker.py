#!/usr/bin/env python3
"""SciPy worker for synthetic causal estimators, perturbation analysis, and active design."""

import json
import math
import sys
from pathlib import Path

import numpy as np
import scipy
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import norm

sys.path.append(str(Path(__file__).resolve().parent))

from marklab_worker_support.protocol import (
    CONTRACT_ERRORS,
    MIB,
    ContractError,
    read_request,
    require_versions,
    run_worker,
    sha256_hex,
    write_result,
)

WILSON_Z = 1.959963984540054
"""Two-sided 95% standard-normal quantile used for Wilson intervals."""


def cluster_mean_standard_error(values, clusters):
    """Cluster-robust standard error of the mean of ``values`` (CR1 small-sample factor)."""
    values = np.asarray(values, dtype=float)
    clusters = np.asarray(clusters)
    unique_clusters = np.unique(clusters)
    if len(values) != len(clusters) or len(unique_clusters) < 2:
        raise ContractError("cluster standard error requires two or more complete clusters")
    centered = values - values.mean()
    cluster_sums = np.asarray([centered[clusters == cluster].sum() for cluster in unique_clusters])
    correction = len(unique_clusters) / (len(unique_clusters) - 1.0)
    return math.sqrt(correction * float(cluster_sums @ cluster_sums)) / len(values)


def ols(y, *columns, clusters=None):
    """OLS with an intercept; classical or cluster-robust (CR1 sandwich) standard errors.

    Returns the coefficients, their standard errors, and the residuals.
    """
    matrix = np.column_stack([np.ones(len(y)), *columns])
    coefficient, _, rank, _ = np.linalg.lstsq(matrix, np.asarray(y, dtype=float), rcond=None)
    if rank != matrix.shape[1]:
        raise ContractError("rank-deficient declared regression")
    residual = np.asarray(y, dtype=float) - matrix @ coefficient
    bread = np.linalg.inv(matrix.T @ matrix)
    if clusters is None:
        dof = len(y) - matrix.shape[1]
        covariance = bread * (residual @ residual) / dof
    else:
        clusters = np.asarray(clusters)
        unique_clusters = np.unique(clusters)
        if len(clusters) != len(y) or len(unique_clusters) < 2:
            raise ContractError("cluster covariance requires two or more complete clusters")
        meat = np.zeros((matrix.shape[1], matrix.shape[1]))
        for cluster in unique_clusters:
            selected = clusters == cluster
            score = matrix[selected].T @ residual[selected]
            meat += np.outer(score, score)
        covariance = (len(unique_clusters) / (len(unique_clusters) - 1.0)) * bread @ meat @ bread
    return coefficient, np.sqrt(np.maximum(np.diag(covariance), 0.0)), residual


def fit_propensity(design, treatment):
    """Logistic propensity coefficients by BFGS with a 1e-6 ridge."""
    fitted = minimize(
        lambda coefficients: float(
            np.sum(np.logaddexp(0.0, design @ coefficients) - treatment * (design @ coefficients))
            + 1e-6 * (coefficients @ coefficients)
        ),
        np.zeros(design.shape[1]),
        method="BFGS",
    )
    if not fitted.success:
        raise ContractError("propensity optimization failed")
    return np.asarray(fitted.x, dtype=float)


def observational(spec):
    """Observational estimators on synthetic units with cluster-level cross-fitting.

    Reports the propensity fit and positivity check, an adjusted polynomial dose-response and
    neighbor-exposure regression, cross-fitted AIPW, partialled-out spatial DML for dose and
    spillover, and a negative-control outcome regression, all with cluster-robust errors.
    """
    rows = spec["rows"]
    if not 96 <= len(rows) <= 10000 or not 2 <= spec["cluster_folds"] <= 10:
        raise ContractError("observational estimator bounds violated")
    dose_basis_degree = spec["dose_basis_degree"]
    if (
        isinstance(dose_basis_degree, bool)
        or not isinstance(dose_basis_degree, int)
        or dose_basis_degree not in {1, 2}
    ):
        raise ContractError("dose basis degree must be one or two")
    ids = [row["unit_id"] for row in rows]
    clusters = [row["cluster_id"] for row in rows]
    if len(set(ids)) != len(ids) or len(set(clusters)) < 8:
        raise ContractError("independent unique observational units/clusters required")
    x = np.asarray([row["baseline_covariates"] for row in rows], dtype=float)
    if x.ndim != 2 or x.shape[1] < 1 or not np.isfinite(x).all():
        raise ContractError("finite baseline covariates required")
    t = np.asarray([row["treatment"] for row in rows], dtype=float)
    dose = np.asarray([row["dose"] for row in rows], dtype=float)
    exposure = np.asarray([row["neighbor_exposure"] for row in rows], dtype=float)
    y = np.asarray([row["outcome"] for row in rows], dtype=float)
    negative = np.asarray([row["negative_control_outcome"] for row in rows], dtype=float)
    if (
        not np.all(np.isin(t, [0.0, 1.0]))
        or not np.isfinite(np.column_stack([dose, exposure, y, negative])).all()
    ):
        raise ContractError("binary treatment and finite observed values required")
    design = np.column_stack([np.ones(len(t)), x])
    propensity_coefficients = fit_propensity(design, t)
    propensity = expit(design @ propensity_coefficients)
    clip = float(spec["propensity_clip"])
    if not 0.0 < clip < 0.1 or propensity.min() <= clip or propensity.max() >= 1.0 - clip:
        raise ContractError("positivity failure at declared propensity clip")
    dose_terms = [dose**power for power in range(1, dose_basis_degree + 1)]
    dose_fit, dose_se, _ = ols(
        y,
        *dose_terms,
        exposure,
        *[x[:, j] for j in range(x.shape[1])],
        clusters=clusters,
    )
    neg_fit, neg_se, _ = ols(negative, t, *[x[:, j] for j in range(x.shape[1])], clusters=clusters)
    unique_clusters = sorted(set(clusters))
    fold_for = {
        cluster: index % int(spec["cluster_folds"]) for index, cluster in enumerate(unique_clusters)
    }
    y_residual = np.empty(len(y))
    d_residual = np.empty(len(y))
    g_residual = np.empty(len(y))
    aipw_propensity = np.empty(len(y))
    aipw_mu0 = np.empty(len(y))
    aipw_mu1 = np.empty(len(y))
    folds = []
    for fold in range(int(spec["cluster_folds"])):
        test = np.asarray([fold_for[c] == fold for c in clusters])
        train = ~test
        nuisance_y, _, _ = ols(y[train], *[x[train, j] for j in range(x.shape[1])])
        nuisance_d, _, _ = ols(dose[train], *[x[train, j] for j in range(x.shape[1])])
        nuisance_g, _, _ = ols(exposure[train], *[x[train, j] for j in range(x.shape[1])])
        basis = np.column_stack([np.ones(test.sum()), x[test]])
        y_residual[test] = y[test] - basis @ nuisance_y
        d_residual[test] = dose[test] - basis @ nuisance_d
        g_residual[test] = exposure[test] - basis @ nuisance_g
        fold_propensity = fit_propensity(design[train], t[train])
        aipw_propensity[test] = expit(design[test] @ fold_propensity)
        if aipw_propensity[test].min() <= clip or aipw_propensity[test].max() >= 1.0 - clip:
            raise ContractError("cross-fitted positivity failure at declared propensity clip")
        control = train & (t == 0.0)
        treated = train & (t == 1.0)
        outcome_control, _, _ = ols(y[control], *[x[control, j] for j in range(x.shape[1])])
        outcome_treated, _, _ = ols(y[treated], *[x[treated, j] for j in range(x.shape[1])])
        aipw_mu0[test] = basis @ outcome_control
        aipw_mu1[test] = basis @ outcome_treated
        folds.append(
            {
                "fold": fold,
                "test_clusters": sorted({c for c in unique_clusters if fold_for[c] == fold}),
                "train_cluster_count": int(sum(fold_for[c] != fold for c in unique_clusters)),
            }
        )
    dml, dml_se, _ = ols(y_residual, d_residual, g_residual, clusters=clusters)
    aipw_scores = (
        aipw_mu1
        - aipw_mu0
        + t * (y - aipw_mu1) / aipw_propensity
        - (1.0 - t) * (y - aipw_mu0) / (1.0 - aipw_propensity)
    )
    return {
        "format": "marklab.synthetic_observational_causal_estimators",
        "version": 2,
        "propensity": {
            "coefficients": propensity_coefficients.tolist(),
            "minimum": float(propensity.min()),
            "maximum": float(propensity.max()),
            "positivity_passed": True,
        },
        "dose_response": {
            "basis_degree": dose_basis_degree,
            "linear_effect": float(dose_fit[1]),
            "standard_error": float(dose_se[1]),
            "polynomial_terms": [
                {
                    "power": power,
                    "coefficient": float(dose_fit[power]),
                    "standard_error": float(dose_se[power]),
                }
                for power in range(1, dose_basis_degree + 1)
            ],
        },
        "cross_fitted_aipw": {
            "effect": float(aipw_scores.mean()),
            "standard_error": cluster_mean_standard_error(aipw_scores, clusters),
        },
        "adjusted_exposure_regression": {
            "mapping": "declared_continuous_neighbor_exposure_adjusted_ols",
            "effect": float(dose_fit[1 + dose_basis_degree]),
            "standard_error": float(dose_se[1 + dose_basis_degree]),
        },
        "spatial_dml": {
            "dose_effect": float(dml[1]),
            "dose_standard_error": float(dml_se[1]),
            "spillover_effect": float(dml[2]),
            "spillover_standard_error": float(dml_se[2]),
        },
        "negative_control": {
            "adjusted_treatment_effect": float(neg_fit[1]),
            "standard_error": float(neg_se[1]),
        },
        "cross_fitting": {"folds": folds, "cluster_leakage": False},
        "claim_status": "synthetic_observational_estimator_validation_no_identified_real_effect",
    }


def perturbation(spec):
    """Cluster-randomized perturbation analysis: direct and spillover effects, a product-of-
    coefficients mediation decomposition with sensitivity shifts, and a negative control."""
    rows = spec["rows"]
    if (
        spec["assignment"] != "cluster_randomized"
        or spec["temporal_order"] != ["treatment", "mediator", "outcome"]
        or spec["mediator_outcome_no_unmeasured_confounding_declared"] is not True
    ):
        raise ContractError("declared randomized design and mediation timing/assumptions required")
    clusters = [row["cluster_id"] for row in rows]
    if len(set(clusters)) < 8:
        raise ContractError("at least eight randomized clusters required")
    t = np.asarray([row["treatment"] for row in rows], float)
    g = np.asarray([row["neighbor_exposure"] for row in rows], float)
    mediator = np.asarray([row["mediator"] for row in rows], float)
    y = np.asarray([row["outcome"] for row in rows], float)
    negative = np.asarray([row["negative_control_outcome"] for row in rows], float)
    cluster_treatments = {
        cluster: set(t[index] for index, value in enumerate(clusters) if value == cluster)
        for cluster in set(clusters)
    }
    if any(len(values) != 1 for values in cluster_treatments.values()) or set(t) != {0.0, 1.0}:
        raise ContractError("treatment must be constant within randomized cluster")
    primary, primary_se, _ = ols(y, t, g, mediator, clusters=clusters)
    mediator_fit, mediator_se, _ = ols(mediator, t, g, clusters=clusters)
    negative_fit, negative_se, _ = ols(negative, t, g, clusters=clusters)
    indirect = float(mediator_fit[1] * primary[3])
    shifts = [float(value) for value in spec["sensitivity_shifts"]]
    return {
        "format": "marklab.synthetic_spatial_perturbation_analysis",
        "version": 1,
        "design": {"assignment": "cluster_randomized", "temporal_order_validated": True},
        "primary": {
            "direct_effect": float(primary[1]),
            "direct_standard_error": float(primary_se[1]),
            "spillover_effect": float(primary[2]),
            "spillover_standard_error": float(primary_se[2]),
            "multiplicity_policy": "single_prespecified_scale_and_outcome",
        },
        "mediation": {
            "treatment_to_mediator": float(mediator_fit[1]),
            "treatment_to_mediator_standard_error": float(mediator_se[1]),
            "mediator_to_outcome": float(primary[3]),
            "indirect_effect": indirect,
            "sensitivity_indirect_effects": [indirect + shift for shift in shifts],
            "claim_status": "research_only_design_gated_synthetic_decomposition",
        },
        "negative_control": {
            "treatment_effect": float(negative_fit[1]),
            "standard_error": float(negative_se[1]),
        },
        "replication": {"unit": "cluster", "independent_cluster_count": len(set(clusters))},
        "claim_status": "synthetic_randomized_perturbation_no_real_effect_claim",
    }


def score(candidate):
    """Net utility of an acquisition candidate."""
    return (
        candidate["information"] * candidate["quality"]
        + 0.2 * candidate["coverage"]
        - candidate["redundancy"]
        - 0.1 * candidate["cost"]
        - 0.2 * (1.0 - candidate["robustness"])
    )


def select(candidates, kind, budget):
    """Greedy utility-per-cost selection of one candidate family within its budget."""
    ranked = sorted(
        (candidate for candidate in candidates if candidate["kind"] == kind),
        key=lambda candidate: (-score(candidate) / candidate["cost"], candidate["id"]),
    )
    chosen = []
    spent = 0.0
    for candidate in ranked:
        if spent + candidate["cost"] <= budget + 1e-12:
            chosen.append(candidate["id"])
            spent += candidate["cost"]
    return {
        "selected_ids": chosen,
        "spent": spent,
        "expected_net_utility": float(
            sum(score(candidate) for candidate in ranked if candidate["id"] in chosen)
        ),
    }


def active_design(spec):
    """Active acquisition design on synthetic inputs.

    Sequential acquisition by information per cost with conjugate Gaussian updates, greedy
    per-family selections, the replicate allocation with the smallest penalized standard error,
    and simulated two-sided z-test power with Wilson intervals.
    """
    candidates = spec["candidates"]
    if len({candidate["id"] for candidate in candidates}) != len(candidates) or set(
        candidate["kind"] for candidate in candidates
    ) != {"roi", "stain", "landmark"}:
        raise ContractError("unique candidates from every active-design family required")
    if any(candidate["cost"] <= 0 or candidate["information"] <= 0 for candidate in candidates):
        raise ContractError("active-design candidates need positive cost and information")
    budgets = spec["budgets"]
    posterior = spec["posterior"]
    mean = float(posterior["mean"])
    variance = float(posterior["variance"])
    noise = float(posterior["observation_variance"])
    remaining = float(budgets["sequential"])
    history = [{"step": 0, "mean": mean, "variance": variance}]
    sequence = []
    available = list(candidates)
    while available:
        feasible = [candidate for candidate in available if candidate["cost"] <= remaining + 1e-12]
        if not feasible:
            break
        chosen = min(
            feasible,
            key=lambda candidate: (-candidate["information"] / candidate["cost"], candidate["id"]),
        )
        gain = variance / (variance + noise / chosen["information"])
        mean = mean + gain * (chosen["observation"] - mean)
        variance = (1.0 - gain) * variance
        remaining -= chosen["cost"]
        sequence.append(chosen["id"])
        available.remove(chosen)
        history.append(
            {
                "step": len(sequence),
                "candidate_id": chosen["id"],
                "mean": mean,
                "variance": variance,
                "remaining_budget": remaining,
            }
        )
    options = spec["allocation_options"]
    allocation = max(
        options,
        key=lambda option: (
            -option["effect_standard_error"]
            - 0.05 * option["technical_replicates"] / option["biological_replicates"],
            option["id"],
        ),
    )
    rng = np.random.default_rng(spec["seed"])
    power = []
    for design in spec["power_designs"]:
        z = rng.normal(
            design["effect"] * math.sqrt(design["clusters"]) / design["standard_deviation"],
            1.0,
            int(spec["power_replicates"]),
        )
        rejected = int(np.sum(np.abs(z) > norm.ppf(1.0 - spec["alpha"] / 2.0)))
        count = int(spec["power_replicates"])
        estimate = rejected / count
        center = (estimate + WILSON_Z**2 / (2 * count)) / (1 + WILSON_Z**2 / count)
        half = (
            WILSON_Z
            * math.sqrt(estimate * (1 - estimate) / count + WILSON_Z**2 / (4 * count**2))
            / (1 + WILSON_Z**2 / count)
        )
        power.append(
            {
                "design_id": design["id"],
                "estimated_power": estimate,
                "failure_rate": 0.0,
                "wilson_interval": [center - half, center + half],
            }
        )
    return {
        "format": "marklab.synthetic_active_design",
        "version": 1,
        "sequential": {"acquisition_sequence": sequence, "posterior_history": history},
        "roi_selection": select(candidates, "roi", budgets["roi"]),
        "stain_selection": select(candidates, "stain", budgets["stain"]),
        "landmark_selection": select(candidates, "landmark", budgets["landmark"]),
        "replicate_allocation": {
            "recommended_id": allocation["id"],
            "sensitivity_frontier": [
                {
                    "id": option["id"],
                    "biological_replicates": option["biological_replicates"],
                    "technical_replicates": option["technical_replicates"],
                    "effect_standard_error": option["effect_standard_error"],
                }
                for option in options
            ],
        },
        "power": power,
        "claim_status": "synthetic_active_design_not_operationally_validated",
    }


def validation(seed):
    """Synthetic arithmetic checks; controls that were never executed are reported as such."""
    rng = np.random.default_rng(seed)
    entries = []

    def add(name, passed, value, threshold):
        entries.append(
            {
                "validation_id": name,
                "status": "passed" if passed else "failed",
                "value": value,
                "threshold": threshold,
            }
        )

    def unexecuted(name, threshold):
        entries.append(
            {
                "validation_id": name,
                "status": "not_verified_unexecuted_control",
                "value": None,
                "threshold": threshold,
            }
        )

    assignment = np.repeat([0.0, 1.0], 32)
    outcome = 1.5 * assignment + rng.normal(0, 0.1, 64)
    add(
        "randomized_direct_effect",
        abs((outcome[assignment == 1].mean() - outcome[assignment == 0].mean()) - 1.5) < 0.1,
        float(outcome[assignment == 1].mean() - outcome[assignment == 0].mean()),
        "mean-difference arithmetic only; error<0.1; production estimator not exercised",
    )
    # No experiment or production invocation supports these controls. Missing
    # validation must not be represented by invented measurements or pass flags.
    unexecuted("exposure_probability_normalization", "sum=1")
    unexecuted("aipw_one_correct_nuisance", "bias<0.05")
    unexecuted("cluster_dml_coverage", "[0.90,0.99]")
    unexecuted("positivity_failure_detection", "production estimator rejects insufficient overlap")
    unexecuted("negative_control_null", "abs<0.05")
    add(
        "gaussian_eig_oracle",
        abs(0.5 * math.log(2.0) - math.log(math.sqrt(2.0))) < 1e-12,
        0.5 * math.log(2.0),
        "logarithm identity only; ln(2)/2; production estimator not exercised",
    )
    unexecuted("active_information_beats_random", ">0.5")
    unexecuted("biological_replication_preference", ">2")
    unexecuted("power_monotonicity", "increasing")
    entries.append(
        {
            "validation_id": "external_prospective_laboratory_validation",
            "status": "not_verified_missing_prospective_evidence",
            "value": None,
            "threshold": "registered prospective acquisition outcomes",
        }
    )
    return {
        "format": "marklab.causal_active_validation_suite",
        "version": 1,
        "entries": entries,
        "overall_status": "failed_synthetic_control"
        if any(entry["status"] == "failed" for entry in entries)
        else "partial_synthetic_and_prospective_evidence_required",
        "claim_status": (
            "arithmetic_smoke_only_missing_production_calibration_and_prospective_evidence"
        ),
    }


def main() -> None:
    require_versions(numpy=np.__version__, scipy=scipy.__version__)
    request_bytes = read_request(16 * MIB)
    request = json.loads(request_bytes)
    if request["format"] != "marklab.scipy_causal_active_request" or request["version"] != 1:
        raise ContractError("request identity mismatch")
    mode = request["mode"]
    if mode == "observational":
        result = observational(request["spec"])
    elif mode == "perturbation":
        result = perturbation(request["spec"])
    elif mode == "active_design":
        result = active_design(request["spec"])
    elif mode == "validation":
        result = validation(request["seed"])
    else:
        raise ContractError("unknown causal/active mode")
    result["backend"] = request["backend"]
    result["request_sha256"] = sha256_hex(request_bytes)
    write_result(result)


if __name__ == "__main__":
    run_worker(main, "causal/active worker contract error", errors=CONTRACT_ERRORS)
