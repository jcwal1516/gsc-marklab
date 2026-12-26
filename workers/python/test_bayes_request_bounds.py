import copy
import importlib
import io
import json
import sys
import unittest
from pathlib import Path
from unittest import mock

WORKER_DIRECTORY = Path(__file__).resolve().parent
sys.path.insert(0, str(WORKER_DIRECTORY))

import jax  # noqa: E402

jax.config.update("jax_enable_x64", True)

import numpy as np  # noqa: E402

import marklab_numpy_scipy_sbc_worker as normal_mean_sbc  # noqa: E402
import marklab_numpyro_conditional_multitype_mark_sbc_worker as conditional_sbc  # noqa: E402
import marklab_numpyro_correlated_replicated_arbitrary_window_multitype_lgcp_worker as correlated  # noqa: E402, E501
import marklab_numpyro_gridded_lgcp_sbc_worker as gridded_sbc  # noqa: E402
import marklab_numpyro_hierarchical_sbc_worker as hierarchical_sbc  # noqa: E402
import marklab_numpyro_hierarchical_worker as hierarchical  # noqa: E402
import marklab_numpyro_joint_replicated_location_embedding_worker as joint_embedding  # noqa: E402
import marklab_numpyro_joint_replicated_location_mark_worker as joint_mark  # noqa: E402
import marklab_numpyro_replicated_arbitrary_window_lgcp_inferred_kernel_worker as inferred_lgcp  # noqa: E402, E501
import marklab_numpyro_replicated_arbitrary_window_multitype_lgcp_inferred_kernel_sbc_worker as multitype_sbc  # noqa: E402, E501
import marklab_numpyro_student_t_hierarchy_sbc_worker as student_t_sbc  # noqa: E402
import marklab_numpyro_student_t_hierarchy_worker as student_t_fit  # noqa: E402
from marklab_worker_support import (  # noqa: E402
    beta_binomial_group,
    beta_binomial_group_gender,
    beta_binomial_hierarchy,
    beta_binomial_slide_hierarchy,
    conditional_mark,
    dirichlet_multinomial_group,
    fused_gromov,
    inhomogeneous_poisson,
    joint_location,
    multitype_lgcp,
    normal_models,
    numpyro_nuts,
    numpyro_sbc,
    nuts_contract,
    protocol,
    replicated_lgcp,
    replicated_lgcp_sbc,
    student_t_hierarchy,
    versions,
)
from marklab_worker_support.protocol import ContractError  # noqa: E402

LOCK, WORKER, SOURCE, DIGEST = "1" * 64, "2" * 64, "3" * 64, "4" * 64
SAMPLING = {
    "chains": 2,
    "tune_per_chain": 100,
    "draws_per_chain": 100,
    "target_accept": 0.9,
    "seed": 1,
}
THRESHOLDS = {
    "maximum_r_hat": 1.01,
    "minimum_bulk_ess": 400.0,
    "minimum_tail_ess": 400.0,
    "minimum_ebfmi": 0.3,
    "maximum_divergences": 0,
    "maximum_tree_depth_hits": 0,
}
POLICY = {**THRESHOLDS, "prior_predictive_draws": 500, "maximum_tree_depth": 10}
CALIBRATION = {
    "replicates": 20,
    "rank_bins": 10,
    "interval_probability": 0.9,
    "minimum_rank_uniformity_p_value": 0.01,
    "minimum_coverage": 0.7,
    "maximum_coverage": 1.0,
}
GROUPS = {"reference_group": "A", "comparison_group": "B"}
GENDERS = {"reference_gender": "F", "comparison_gender": "M"}
INTERCEPT = {
    "intercept_prior": "normal_log_odds",
    "intercept_prior_mean": 0.0,
    "intercept_prior_sd": 2.0,
    "group_effect_prior": "normal_log_odds_difference",
    "group_effect_prior_sd": 1.0,
}
GENDER_EFFECT = {
    "gender_effect_prior": "normal_log_odds_difference",
    "gender_effect_prior_sd": 1.0,
    "interaction": "none",
}
CONCENTRATION = {"concentration_prior": "half_normal", "concentration_prior_sd": 20.0}


def pymc_backend(worker=WORKER):
    return protocol.backend_identity("pymc", versions.PYMC, LOCK, worker)


def numpyro_request(request_format, source, **blocks):
    return {
        "format": request_format,
        "version": 1,
        "backend": protocol.backend_identity("numpyro", versions.NUMPYRO, LOCK, WORKER),
        "jax_version": versions.JAX,
        "source_request_sha256": DIGEST,
        "source_request": source,
        **blocks,
    }


def model_request(model, resources, worker=WORKER, **data):
    return {
        "format": "marklab.pymc_worker_request",
        "version": 1,
        "backend": pymc_backend(worker),
        "model": {
            "format": "marklab.bayesian_model_ir",
            "version": 1,
            "biological_unit": "patient",
            "backend_capability": "nuts",
            "maturity": "experimental",
            **model,
        },
        "sampling": SAMPLING,
        "diagnostic_policy": POLICY,
        "resources": {
            "maximum_total_iterations": 400_000,
            "maximum_output_bytes": 1_048_576,
            "timeout_seconds": 60,
            **resources,
        },
        **data,
    }


def design(cells):
    return [
        {"patient_id": f"p{index:02}", "group": group, "gender": gender}
        for index, (group, gender) in enumerate(cells * 4)
    ]


CELLS = [("A", "F"), ("A", "M"), ("B", "F"), ("B", "M")]
TRIALS = {"maximum_patients": 512, "maximum_total_trials": 10_000}
COUNTS = {"successes": 3, "trials": 10}


def group_request(worker=WORKER):
    rows = [{"patient_id": r["patient_id"], "group": r["group"], **COUNTS} for r in design(CELLS)]
    model = {
        "family": "patient_beta_binomial_group_regression",
        **GROUPS,
        **INTERCEPT,
        **CONCENTRATION,
        "patient_probability": "beta_group_mean_concentration",
        "likelihood": "beta_binomial_collapsed_patient_counts",
        "inference_parameterization": "collapsed_with_exact_conditional_patient_draws",
    }
    return model_request(model, TRIALS, worker, patients=rows)


def group_gender_request():
    model = {
        "family": "patient_beta_binomial_group_gender_regression",
        **GROUPS,
        **GENDERS,
        **INTERCEPT,
        **GENDER_EFFECT,
        **CONCENTRATION,
        "patient_probability": "beta_additive_group_gender_mean_concentration",
        "likelihood": "beta_binomial_collapsed_patient_counts",
        "standardization": "observed_gender_distribution",
    }
    return model_request(model, TRIALS, patients=[{**row, **COUNTS} for row in design(CELLS)])


def patient_hierarchy_request():
    model = {
        "family": "patient_beta_binomial_hierarchy",
        "population_probability_prior": "beta",
        "population_alpha": 2.0,
        "population_beta": 2.0,
        **CONCENTRATION,
        "patient_probability": "beta_population_mean_concentration",
        "likelihood": "binomial_successes_given_patient_trials",
        "overdispersion": "one_over_concentration_plus_one",
    }
    rows = [{"patient_id": f"p{index}", **COUNTS} for index in range(3)]
    return model_request(model, TRIALS, patients=rows)


def slide_request():
    model = {
        "family": "beta_binomial_group_gender_slide_within_patient_hierarchy",
        **GROUPS,
        **GENDERS,
        **INTERCEPT,
        **GENDER_EFFECT,
        "patient_effect": "noncentered_normal_random_intercept",
        "patient_log_odds_sd_prior": "half_normal",
        "patient_log_odds_sd_prior_sd": 1.0,
        "slide_concentration_prior": "half_normal",
        "slide_concentration_prior_sd": 20.0,
        "likelihood": "beta_binomial_slide_counts",
        "standardization": "observed_gender_distribution_typical_patient",
        "nesting": "slide_within_patient",
    }
    slides = [
        {"slide_id": f"{row['patient_id']}-s{slide}", **row, **COUNTS}
        for row in design(CELLS)
        for slide in range(2)
    ]
    return model_request(model, {**TRIALS, "maximum_slides": 2048}, slides=slides)


def dirichlet_request():
    model = {
        "family": "patient_dirichlet_multinomial_group_regression",
        **GROUPS,
        "class_ids": ["x", "y", "z"],
        "reference_class": "z",
        "baseline_logit_prior": "normal_with_reference_class_zero",
        "logit_prior_sd": 1.5,
        "group_effect_prior": "normal_log_ratio_difference_with_reference_class_zero",
        "group_effect_prior_sd": 1.0,
        **CONCENTRATION,
        "likelihood": "dirichlet_multinomial_collapsed_patient_count_vectors",
        "observation_unit": "patient_complete_class_count_vector",
    }
    rows = [
        {"patient_id": row["patient_id"], "group": row["group"], "counts": [1, 2, 3]}
        for row in design(CELLS)
    ]
    limits = {"maximum_patients": 512, "maximum_classes": 16, "maximum_total_cells": 10_000}
    return model_request(model, limits, patients=rows)


def scale_prior(sd):
    return {
        "family": "half_normal",
        "sd": sd,
        "support": "positive",
        "rationale": "user_supplied",
    }


NORMAL_HIERARCHY = {
    "format": "marklab.bayesian_model_ir",
    "version": 1,
    "family": "gaussian_patient_varying_intercept",
    "global_mean_prior": {
        "family": "normal",
        "mean": 0.0,
        "sd": 5.0,
        "rationale": "user_supplied",
    },
    "between_patient_sd_prior": scale_prior(2.0),
    "patient_effect_parameterization": "noncentered",
    "likelihood": {"family": "normal_known_sigma", "known_sigma": 1.0, "link": "identity"},
    "observation_unit": "patient_nested_scalar_observation",
    "biological_unit": "patient",
    "hierarchy": ["patient"],
    "spatial_component": "none",
    "generated_quantities": [
        "patient_mean",
        "variance_partition",
        "posterior_predictive_observation",
    ],
    "posterior_predictive_statistics": ["global_mean", "patient_mean_sd"],
    "backend_capability": "nuts",
    "maturity": "experimental",
}


def hierarchical_sbc_request():
    request = numpyro_request(hierarchical_sbc.REQUEST_FORMAT, None)
    del request["source_request"], request["source_request_sha256"]
    return {
        **request,
        "model": copy.deepcopy(NORMAL_HIERARCHY),
        "sampling": SAMPLING,
        "calibration": {**CALIBRATION, "patient_count": 3, "observations_per_patient": 2},
        "diagnostic_policy": dict(POLICY),
        "resources": {
            "maximum_replicates": 100,
            "maximum_simulated_observations": 100_000,
            "maximum_total_iterations": 1_000_000,
            "maximum_output_bytes": 1_048_576,
            "timeout_seconds": 60,
        },
    }


def conditional_request(worker=WORKER):
    points = [
        {"point_id": f"p{index}", "type_index": index % 3, "neighbor_counts": [0, 0, 0]}
        for index in range(6)
    ]
    points[0]["neighbor_counts"], points[1]["neighbor_counts"] = [0, 1, 0], [1, 0, 0]
    return {
        "format": conditional_mark.SINGLE_REQUEST_FORMAT,
        "version": 1,
        "backend": pymc_backend(worker),
        "input_sha256": DIGEST,
        "type_ids": ["A", "B", "C"],
        "reference_type": "A",
        "radius_um": 1.0,
        "points": points,
        "edges": [{"left": 0, "right": 1}],
        "priors": {"intercept_sd": 2.0, "interaction_sd": 1.0},
        "sampling": SAMPLING,
        "diagnostic_policy": THRESHOLDS,
        "resources": {
            "maximum_points": 10,
            "maximum_types": 3,
            "maximum_neighbor_visits": 100,
            "neighbor_visits": 15,
            "maximum_edges": 10,
            "maximum_draw_parameter_work": 10_000,
            "draw_parameter_work": 200 * 7,
            "maximum_working_bytes": 1_048_576,
            "estimated_working_bytes": 1024,
            "memory_scope": (
                "retained_request_graph_and_posterior_summaries_excluding_pinned_runtime_rss"
            ),
            "maximum_output_bytes": 1_048_576,
            "maximum_tree_depth": 12,
            "timeout_seconds": 60,
        },
    }


def replicated_conditional_request():
    patterns, points, edges = [], [], []
    for pattern in range(8):
        patient, group = pattern // 2, pattern // 4
        owner = {"patient_index": patient, "group_index": group}
        patterns.append({"pattern_id": f"s{pattern}", **owner, "point_count": 6, "edge_count": 1})
        edges.append({"left": 6 * pattern, "right": 6 * pattern + 1, "pattern_index": pattern})
        for index, neighbours in enumerate([[0, 1, 0], [1, 0, 0], *[[0, 0, 0]] * 4]):
            points.append(
                {
                    "point_id": f"s{pattern}-{index}",
                    "pattern_index": pattern,
                    **owner,
                    "type_index": index % 3,
                    "neighbor_counts": neighbours,
                }
            )
    return {
        "format": conditional_mark.REPLICATED_REQUEST_FORMAT,
        "version": 1,
        "backend": pymc_backend(),
        "input_sha256": DIGEST,
        "group_ids": ["R", "S"],
        "reference_group": "R",
        "type_ids": ["A", "B", "C"],
        "reference_type": "A",
        "radius_um": 1.0,
        "patients": [{"patient_id": f"p{index}", "group_index": index // 2} for index in range(4)],
        "patterns": patterns,
        "points": points,
        "edges": edges,
        "priors": {
            "intercept_sd": 2.0,
            "interaction_sd": 1.0,
            "group_effect_sd": 1.0,
            "patient_sd_scale": 0.5,
            "pattern_sd_scale": 0.5,
        },
        "sampling": SAMPLING,
        "diagnostic_policy": THRESHOLDS,
        "resources": {
            "maximum_patients": 4,
            "maximum_patterns": 8,
            "maximum_points": 48,
            "maximum_types": 3,
            "maximum_neighbor_visits": 120,
            "neighbor_visits": 120,
            "maximum_edges": 8,
            "maximum_draw_parameter_work": 10**6,
            "draw_parameter_work": 200 * (2 * 7 + 12 * 7 + 4),
            "maximum_working_bytes": 1_048_576,
            "estimated_working_bytes": 1024,
            "memory_scope": (
                "retained_request_graph_and_posterior_parameters_excluding_pinned_runtime_rss"
            ),
            "maximum_output_bytes": 1_048_576,
            "maximum_tree_depth": 12,
            "timeout_seconds": 60,
        },
    }


FIELD_PRIORS = {
    "intercept_mean": 0.0,
    "intercept_sd": 1.0,
    "group_effect_sd": 1.0,
    "covariate_effect_sd": 1.0,
    "patient_sd_scale": 0.5,
    "pattern_sd_scale": 0.5,
    "field_amplitude": 0.5,
    "field_length_scale_um": 2.0,
    "jitter": 1e-6,
}


def lgcp_request(multitype, nodes_per_pattern=4, node_limit=36, worker=WORKER):
    """Two patients of one pattern each, in the fixed-kernel contract of either LGCP family."""
    nodes = 2 * nodes_per_pattern
    contract = multitype_lgcp if multitype else replicated_lgcp
    request = {
        "format": contract.FIXED_KERNEL_REQUEST_FORMAT,
        "version": 1,
        "backend": pymc_backend(worker),
        "input_sha256": DIGEST,
        **GROUPS,
        "patients": [{"patient_id": f"p{i}", "group_index": i} for i in range(2)],
        "patterns": [
            {
                "pattern_id": f"s{i}",
                "patient_index": i,
                "node_count": nodes_per_pattern,
                "event_count": nodes_per_pattern * (3 if multitype else 1),
                "window_area_um2": float(nodes_per_pattern),
            }
            for i in range(2)
        ],
        "nodes": [
            {
                "node_id": f"q{i}",
                "pattern_id": f"s{i // nodes_per_pattern}",
                "pattern_index": i // nodes_per_pattern,
                "patient_index": i // nodes_per_pattern,
                "x_um": float(i),
                "y_um": 0.0,
                "weight_um2": 1.0,
                "covariate": float(i % 2),
                **({} if multitype else {"count": 1}),
            }
            for i in range(nodes)
        ],
        "cholesky": [float(row == column) for row in range(nodes) for column in range(nodes)],
        "priors": FIELD_PRIORS,
        "sampling": dict(SAMPLING),
        "diagnostic_policy": POLICY,
        "resources": {
            "maximum_patients": 8,
            "maximum_patterns": 16,
            "maximum_nodes_per_pattern": node_limit,
            "maximum_total_nodes": 512,
            "maximum_total_events": 10_000,
            "timeout_seconds": 60,
        },
    }
    if multitype:
        rows = 3 * nodes
        request["type_ids"], request["reference_type"] = ["A", "B", "C"], "A"
        request["node_type_counts"] = [
            {"node_index": row // 3, "type_index": row % 3, "count": 1} for row in range(rows)
        ]
        request["resources"].update(
            maximum_types=3,
            maximum_total_node_type_rows=4096,
            maximum_draw_node_type_work=10**9,
            draw_node_type_work=200 * rows,
        )
    else:
        request["resources"].update(maximum_draw_node_work=10**9, draw_node_work=200 * nodes)
    return request


def inferred_request(multitype):
    source = lgcp_request(multitype, worker=SOURCE)
    contract = multitype_lgcp if multitype else replicated_lgcp
    return {
        "format": contract.INFERRED_KERNEL_REQUEST_FORMAT,
        "version": 1,
        "backend": pymc_backend(),
        "source_backend": source["backend"],
        "source_request_sha256": DIGEST,
        "source_request": source,
        "kernel_priors": {
            "field_amplitude_scale": 0.5,
            "field_length_scale_scale_um": 2.0,
            "jitter": 1e-6,
        },
        "resources": {
            "maximum_kernel_cube_work": 128,
            "kernel_cube_work": 128,
            "maximum_tree_depth": 12,
            "timeout_seconds": 60,
        },
    }


def replicated_sbc_request():
    return numpyro_request(
        "sbc",
        lgcp_request(False),
        calibration={**CALIBRATION, "latent_node_index": 0},
        resources={
            "maximum_replicates": 100,
            "maximum_simulated_nodes": 51_200,
            "maximum_total_iterations": 2_000_000,
            "maximum_output_bytes": 1_048_576,
            "timeout_seconds": 60,
        },
    )


def group_sbc_request():
    source_worker = WORKER_DIRECTORY / beta_binomial_group.SOURCE_WORKER
    return numpyro_request(
        "sbc",
        group_request(protocol.worker_digests(source_worker)[1]),
        calibration={**CALIBRATION, "maximum_tree_depth": 10},
        resources={
            "maximum_replicates": 100,
            "maximum_simulated_trials": 200_000_000,
            "maximum_total_iterations": 1_000_000,
            "maximum_output_bytes": 1_048_576,
            "timeout_seconds": 60,
        },
    )


def conditional_sbc_request():
    source_worker = WORKER_DIRECTORY / conditional_sbc.PYMC_WORKER
    states = 3**6
    return numpyro_request(
        conditional_sbc.REQUEST_FORMAT,
        conditional_request(protocol.worker_digests(source_worker)[1]),
        calibration=CALIBRATION,
        resources={
            "maximum_states": states,
            "state_count": states,
            "maximum_enumeration_work": 7 * states,
            "enumeration_work": 7 * states,
            "maximum_enumeration_bytes": 28 * states,
            "enumeration_bytes": 28 * states,
            "maximum_total_iterations": 1_000_000,
            "maximum_output_bytes": 1_048_576,
            "timeout_seconds": 60,
        },
    )


def multitype_sbc_request():
    replicates, rows, nodes, draws = 5, 24, 8, 200
    work = {
        "simulated_node_type_work": replicates * rows,
        "total_iterations": replicates * 400,
        "ppc_pair_work": replicates * nodes * nodes * draws,
        "estimated_working_bytes": replicates * rows * 256 + 384 * 1024**2,
    }
    ceilings = {"maximum_" + name.removeprefix("estimated_"): value for name, value in work.items()}
    return numpyro_request(
        multitype_sbc.REQUEST_FORMAT,
        inferred_request(True),
        calibration={
            "scenarios": list(multitype_sbc.SCENARIOS),
            "replicates_per_scenario": 1,
            "rank_bins": 10,
            "interval_probability": 0.9,
            "latent_node_index": 0,
        },
        resources={
            "scenario_replicates": replicates,
            **work,
            **ceilings,
            "maximum_output_bytes": 1_048_576,
            "timeout_seconds": 60,
        },
    )


def gridded_sbc_request():
    return numpyro_request(
        gridded_sbc.REQUEST_FORMAT,
        {},
        calibration={**CALIBRATION, "latent_cell_index": 0},
        resources={
            "maximum_replicates": 100,
            "maximum_simulated_cells": 3600,
            "maximum_total_iterations": 1_000_000,
            "maximum_output_bytes": 1_048_576,
            "timeout_seconds": 60,
        },
    )


def validate_gridded_sbc(request):
    source = {"covariate": np.zeros(4), "chains": 2, "tune": 100, "draws": 100}
    with mock.patch.object(gridded_sbc.source_contract, "validate_request", return_value=source):
        return gridded_sbc.validate(request, LOCK, WORKER)


def correlated_request():
    return numpyro_request(
        correlated.REQUEST_FORMAT,
        inferred_request(True),
        correlation_prior={"lkj_concentration": 2.0, "marginal_field_scale": 0.5},
        resources={
            "coregionalization_work": 1,
            "maximum_coregionalization_work": 1,
            "maximum_output_bytes": protocol.MIB,
            "timeout_seconds": 60,
        },
        maximum_tree_depth=12,
    )


def joint_request(contract, version, outcome, header, cells, resources, **blocks):
    """Two patients with two patterns each; a pattern has one location node and one outcome row."""
    owners = [(f"s{index}", f"p{index // 2}", "AB"[index // 2]) for index in range(4)]
    tables = {
        "location": [
            joint_location.LOCATION_FIELDS,
            *((*owner, "c", "n", "T", 0, 0, 1, 1, 0, 1, DIGEST, DIGEST) for owner in owners),
        ],
        outcome: [header, *((*owner, f"x{owner[0]}", 0, 0, *cells) for owner in owners)],
    }
    request = numpyro_request(contract.REQUEST_FORMAT, None, **GROUPS, **blocks)
    del request["source_request"], request["source_request_sha256"]
    for name, rows in tables.items():
        text = "".join(",".join(map(str, row)) + "\n" for row in rows)
        request[f"{name}_csv"] = text
        request[f"{name}_sha256"] = protocol.sha256_hex(text.encode())
    return {
        **request,
        "version": version,
        "sampling": {"chains": 2, "tune": 100, "draws": 100, "target_accept": 0.9, "seed": 1},
        "resources": {
            "maximum_patients": 2,
            "maximum_patterns": 4,
            "maximum_location_rows": 4,
            "maximum_working_bytes": protocol.MIB * 1024,
            "maximum_tree_depth": 12,
            "maximum_output_bytes": protocol.MIB,
            "timeout_seconds": 60,
            **resources,
            **{
                f"maximum_{name}": value
                for name, value in resources.items()
                if name.endswith("_work")
            },
        },
    }


def joint_mark_request():
    return joint_request(
        joint_mark,
        1,
        "mark",
        joint_mark.MARK_FIELDS,
        ["T"],
        {
            "maximum_types": 1,
            "maximum_mark_points": 4,
            "neighbor_visits": 0,
            "maximum_neighbor_visits": 1,
            "draw_observation_work": 200 * 8 * 3,
            "estimated_working_bytes": 4 * 256 + 4 * 512 + 384 * 1024**2,
        },
        reference_type="T",
        neighbor_radius_um=1.0,
        priors=dict.fromkeys(joint_mark.PRIOR_FIELDS, 1.0),
    )


def joint_embedding_request():
    return joint_request(
        joint_embedding,
        2,
        "embedding",
        [*joint_embedding.EMBEDDING_PREFIX, "embedding_0", "embedding_1"],
        [0.5, 1.5],
        {
            "maximum_embedding_points": 4,
            "maximum_embedding_dimension": 2,
            "maximum_factor_count": 1,
            "location_node_count": 4,
            "embedding_point_count": 4,
            "embedding_dimension": 2,
            "factor_count": 1,
            "nearest_node_visits": 4,
            "maximum_nearest_node_visits": 4,
            "kernel_cube_work": 4,
            "draw_observation_work": 200 * (4 + 4 * 2) * 2,
            "estimated_working_bytes": 4 * 256 + 4 * 2 * 32 + 4 * 16 + 384 * 1024**2,
        },
        embedding_projection_identity=DIGEST,
        embedding_residual={"family": "gaussian", "student_t_degrees_of_freedom": None},
        priors=dict.fromkeys(
            [
                "location_sd",
                "group_sd",
                "patient_factor_scale",
                "location_factor_loading_sd",
                "embedding_loading_sd",
                "embedding_noise_scale",
                "field_length_scale_um",
                "jitter",
            ],
            1.0,
        ),
    )


def fused_gromov_request():
    point = {"id": "a", "mass": 1.0, "features": [0.0]}
    return {
        **dict.fromkeys(fused_gromov.REQUEST_KEYS),
        "format": "fgw",
        "version": 1,
        "backend": protocol.backend_identity("pot", versions.POT, LOCK, WORKER),
        "source": [point],
        "target": [point],
        "resources": {**dict.fromkeys(fused_gromov.RESOURCE_KEYS), "timeout_seconds": 60},
    }


def validate_fused_gromov(request):
    return fused_gromov.validate_request(
        request,
        request_format="fgw",
        extra_request_keys=(),
        extra_resource_keys=(),
        lock_sha256=LOCK,
        worker_sha256=WORKER,
    )


def student_t_request():
    model = {
        **NORMAL_HIERARCHY,
        "family": "student_t_patient_varying_intercept",
        "likelihood": {
            "family": "student_t_inferred_scale_and_degrees_of_freedom",
            "observation_sd_prior": scale_prior(1.0),
            "degrees_of_freedom": "two_plus_positive_excess",
            "degrees_of_freedom_excess_prior": "exponential_rate",
            "degrees_of_freedom_excess_rate": 0.1,
            "finite_variance_floor": 2.0,
            "link": "identity",
        },
        "posterior_predictive_statistics": [
            "global_mean",
            "patient_mean_sd",
            "maximum_absolute_residual",
        ],
    }
    del model["generated_quantities"]
    rows = [{"patient_id": f"p{index}", "observations": [0.0, 1.0]} for index in range(3)]
    return model_request(model, {"maximum_observations": 100}, patients=rows)


def normal_mean_sbc_request(replicates=20):
    lock, worker = protocol.worker_digests(normal_mean_sbc.__file__)
    return {
        "format": "marklab.pymc_worker_request",
        "version": 1,
        "backend": protocol.backend_identity(
            "numpy_scipy", normal_mean_sbc.BACKEND_VERSION, lock, worker
        ),
        "model": {
            "format": "marklab.bayesian_model_ir",
            "version": 1,
            "family": "normal_mean_known_sigma",
            "parameter": "mu",
            "prior": "normal",
            "prior_mean": 0.0,
            "prior_sd": 1.0,
            "likelihood": "normal_known_sigma",
            "known_sigma": 1.0,
            "inference_algorithm": "exact_conjugate_independent_posterior_sampler",
            "backend_capability": "simulation_based_calibration",
            "maturity": "experimental_calibration",
        },
        "sbc": {
            "observations_per_replicate": 1,
            "replicates": replicates,
            "posterior_draws": 20,
            "interval_probability": 0.95,
            "rank_histogram_bins": 20,
            "uniformity_p_value_minimum": 0.01,
            "envelope_alpha": 0.01,
            "seed": 0,
        },
        "resources": {
            "maximum_simulated_values": 2_000_000,
            "maximum_output_bytes": 4 * protocol.MIB,
            "timeout_seconds": 60,
        },
    }


def answer(main, request):
    """The bytes ``main`` writes for ``request``."""
    output = io.TextIOWrapper(io.BytesIO())
    with (
        mock.patch.object(sys, "stdin", io.TextIOWrapper(io.BytesIO(json.dumps(request).encode()))),
        mock.patch.object(sys, "stdout", output),
    ):
        main()
        return output.buffer.getvalue()


def plain(contract):
    return lambda request: contract(request, LOCK, WORKER)


TIMEOUT_CONTRACTS = {
    "group": (group_request, plain(beta_binomial_group.validate_request)),
    "group_gender": (group_gender_request, plain(beta_binomial_group_gender.validate_request)),
    "hierarchy": (patient_hierarchy_request, plain(beta_binomial_hierarchy.validate_request)),
    "slides": (slide_request, plain(beta_binomial_slide_hierarchy.validate_request)),
    "dirichlet": (dirichlet_request, plain(dirichlet_multinomial_group.validate_request)),
    "student_t": (student_t_request, plain(student_t_hierarchy.validate_request)),
    "conditional": (conditional_request, plain(conditional_mark.validate_single_request)),
    "replicated_conditional": (
        replicated_conditional_request,
        plain(conditional_mark.validate_replicated_request),
    ),
    "lgcp": (lambda: lgcp_request(False), plain(replicated_lgcp.validate_request)),
    "lgcp_inferred": (
        lambda: inferred_request(False),
        lambda r: replicated_lgcp.validate_inferred_kernel_request(r, LOCK, WORKER, SOURCE),
    ),
    "multitype": (
        lambda: lgcp_request(True),
        plain(multitype_lgcp.validate_fixed_kernel_request),
    ),
    "multitype_inferred": (
        lambda: inferred_request(True),
        lambda r: multitype_lgcp.validate_inferred_kernel_request(r, LOCK, WORKER, SOURCE),
    ),
    "group_sbc": (
        group_sbc_request,
        lambda r: numpyro_sbc.validate_request(r, "sbc", LOCK, WORKER, beta_binomial_group),
    ),
    "lgcp_sbc": (
        replicated_sbc_request,
        lambda r: replicated_lgcp_sbc.validate_sbc_request(
            r, "sbc", LOCK, WORKER, plain(replicated_lgcp.validate_request)
        ),
    ),
    "hierarchical_sbc": (hierarchical_sbc_request, plain(hierarchical_sbc.validate)),
    "conditional_sbc": (conditional_sbc_request, plain(conditional_sbc.validate)),
    "multitype_sbc": (
        multitype_sbc_request,
        lambda r: multitype_sbc.validate(r, LOCK, WORKER, WORKER, SOURCE),
    ),
    "gridded_sbc": (gridded_sbc_request, validate_gridded_sbc),
    "fused_gromov": (fused_gromov_request, validate_fused_gromov),
    "joint_mark": (joint_mark_request, plain(joint_mark.validate)),
    "joint_embedding": (joint_embedding_request, plain(joint_embedding.validate)),
    "correlated": (
        correlated_request,
        lambda r: correlated.validate(r, LOCK, WORKER, WORKER, SOURCE),
    ),
}


CSV_LIMIT = 16 * protocol.MIB  # MAXIMUM_INPUT_BYTES in src/bin/marklab/bayes.rs
LONGEST_NAME = "\\" * 255  # a backslash takes one byte in CSV and two in JSON
LONGEST_NUMBER = -1.2345678901234567e-300
FIXED_BLOCKS = 4096  # backend, model, sampling, resources, and policy


def encoded(row):
    return len(json.dumps(row, separators=(",", ":"))) + 1


def largest_point_process():
    """100,000 events whose CSV rows hold an ID, four one-character numbers, and five separators."""
    numbers = dict.fromkeys(("x_um", "y_um", "covariate", "offset"), LONGEST_NUMBER)
    node = {"ix": 4095, "iy": 4095, "covariate": LONGEST_NUMBER, "offset": LONGEST_NUMBER}
    return (
        FIXED_BLOCKS
        + 2 * (CSV_LIMIT - 100_000 * 9)
        + 100_000 * encoded({"event_id": "", **numbers})
        + 4096 * (encoded(node) + encoded(100_000))
    )


def largest_hierarchy():
    """100,000 CSV rows of an ID, a one-character number, and two separators, two rows a patient."""
    row = {"patient_id": "", "observations": [LONGEST_NUMBER] * 2}
    return FIXED_BLOCKS + CSV_LIMIT - 100_000 * 3 + 50_000 * encoded(row)


def largest_slides():
    names = dict.fromkeys(("slide_id", "patient_id", "group", "gender"), LONGEST_NAME)
    return FIXED_BLOCKS + 2048 * encoded({**names, "successes": 10_000_000, "trials": 10_000_000})


WRAPPER = protocol.MIB
INPUT_LIMITS = {
    # request: (largest request Rust sends, limit, workers that read it)
    "point_process": (
        largest_point_process(),
        lambda: inhomogeneous_poisson.INPUT_LIMIT,
        ("arbitrary_window_ipp", "arbitrary_window_ipp_sbc"),
    ),
    "normal_hierarchy": (
        largest_hierarchy(),
        lambda: normal_models.HIERARCHY_INPUT_LIMIT,
        ("hierarchical",),
    ),
    "student_t": (
        largest_hierarchy(),
        lambda: student_t_hierarchy.INPUT_LIMIT,
        ("student_t_hierarchy", "student_t_hierarchy_sbc"),
    ),
    "slides": (
        largest_slides(),
        lambda: beta_binomial_slide_hierarchy.INPUT_LIMIT,
        (
            "beta_binomial_group_gender_slide_hierarchy",
            "beta_binomial_group_gender_slide_hierarchy_sbc",
        ),
    ),
    # Rust refuses to send a larger conditional-mark request (MAXIMUM_INPUT_BYTES in both modules).
    "conditional": (
        16 * protocol.MIB + WRAPPER,
        lambda: conditional_mark.SINGLE_INPUT_LIMIT,
        ("conditional_multitype_mark", "conditional_multitype_mark_sbc"),
    ),
    "replicated_conditional": (
        64 * protocol.MIB + WRAPPER,
        lambda: conditional_mark.REPLICATED_INPUT_LIMIT,
        ("replicated_conditional_multitype_mark", "replicated_conditional_multitype_mark_sbc"),
    ),
    # Two whole CSV files as JSON strings, where a line break or a backslash takes two bytes.
    "joint_location": (
        2 * 2 * CSV_LIMIT + WRAPPER,
        lambda: joint_location.INPUT_LIMIT,
        ("joint_replicated_location_mark", "joint_replicated_location_embedding"),
    ),
}


class RequestBoundTests(unittest.TestCase):
    def test_timeouts_follow_the_rust_worker_timeout_range(self):
        for name, (build, validate) in TIMEOUT_CONTRACTS.items():
            for value, accepted in [(1, True), (3600, True), (0, False), (3601, False)]:
                request = copy.deepcopy(build())
                request["resources"]["timeout_seconds"] = value
                with self.subTest(contract=name, timeout=value):
                    if accepted:
                        validate(request)
                    else:
                        with self.assertRaisesRegex(ContractError, "resources.timeout"):
                            validate(request)

    def test_count_contracts_return_their_checked_output_limit(self):
        ceilings = dict.fromkeys(("group", "group_gender", "hierarchy", "dirichlet"), 2)
        for name, ceiling in {**ceilings, "student_t": 16}.items():
            build, validate = TIMEOUT_CONTRACTS[name]
            for limit in (1, ceiling * protocol.MIB):
                request = build()
                request["resources"]["maximum_output_bytes"] = limit
                with self.subTest(contract=name, limit=limit):
                    self.assertEqual(validate(request)["output_limit"], limit)
            for limit in (0, ceiling * protocol.MIB + 1):
                request = build()
                request["resources"]["maximum_output_bytes"] = limit
                with self.subTest(contract=name, limit=limit):
                    with self.assertRaisesRegex(ContractError, "resources.output"):
                        validate(request)

    def test_the_normal_hierarchy_allows_a_larger_output_limit_than_other_nuts_requests(self):
        patients = [{"patient_id": f"p{i}", "observations": [0.0, 1.0]} for i in range(3)]
        request = model_request(NORMAL_HIERARCHY, {"maximum_observations": 100}, patients=patients)
        for limit in (protocol.MIB, 16 * protocol.MIB):
            request["resources"]["maximum_output_bytes"] = limit
            config = normal_models.validate_hierarchy_request(request, LOCK, WORKER)
            self.assertEqual(config["maximum_output_bytes"], limit)
        request["resources"]["maximum_output_bytes"] = 16 * protocol.MIB + 1
        with self.assertRaisesRegex(ContractError, "maximum_output_bytes"):
            normal_models.validate_hierarchy_request(request, LOCK, WORKER)
        request["resources"]["maximum_output_bytes"] = protocol.MIB + 1
        with self.assertRaisesRegex(ContractError, "maximum_output_bytes"):
            nuts_contract.nuts_resources(
                request["resources"], "resources", observations=1, iterations=1
            )

    def test_normal_mean_sbc_applies_its_output_limit(self):
        request = normal_mean_sbc_request()
        size = len(answer(normal_mean_sbc.main, request))
        for limit, accepted in [(size, True), (size - 1, False)]:
            request["resources"]["maximum_output_bytes"] = limit
            with self.subTest(limit=limit):
                if accepted:
                    self.assertEqual(len(answer(normal_mean_sbc.main, request)), size)
                else:
                    with self.assertRaisesRegex(ContractError, "output limit"):
                        answer(normal_mean_sbc.main, request)

    def test_the_largest_normal_mean_sbc_result_fits_the_limit_rust_declares(self):
        request = normal_mean_sbc_request(replicates=5000)
        scale = 1.2345678901234567e-150
        request["model"].update(prior_mean=-scale, prior_sd=scale, known_sigma=scale)
        self.assertLess(len(answer(normal_mean_sbc.main, request)), 2 * protocol.MIB)

    def test_inferred_kernel_lgcp_requires_positive_expected_counts(self):
        config = replicated_lgcp.validate_inferred_kernel_request(
            inferred_request(False), LOCK, WORKER, SOURCE
        )
        config["numpyro_maximum_tree_depth"] = 10
        rng = np.random.default_rng(0)
        shapes = {"patient_raw": 2, "pattern_raw": 2, "patient_effect": 2, "pattern_effect": 2}
        shapes |= {"field_raw": 8, "latent_effect": 8, "expected_count": 8}
        samples = {
            name: np.abs(rng.normal(size=(2, 100, shapes[name]) if name in shapes else (2, 100)))
            for name in {*inferred_lgcp.MONITORED, *shapes}
        }
        converged = {
            "r_hat": 1.0,
            "ess_bulk": 500.0,
            "ess_tail": 500.0,
            "minimum_ebfmi": 0.8,
            "divergences": 0,
            "max_tree_depth_hits": 0,
        }
        for zero in (False, True):
            if zero:
                samples["expected_count"][1, 7, 3] = 0.0
            with (
                self.subTest(zero=zero),
                mock.patch.multiple(
                    inferred_lgcp,
                    sample_nuts=mock.Mock(return_value=(samples, {})),
                    nuts_diagnostics=mock.Mock(return_value=converged),
                    inferred_kernel_prior_is_finite=mock.Mock(return_value=True),
                ),
            ):
                result = inferred_lgcp.fit(config, DIGEST, DIGEST, LOCK, WORKER)
                self.assertIs(result["diagnostics"]["posterior_finite"], not zero)
                self.assertIs(result["diagnostics"]["constraints_valid"], not zero)
                self.assertEqual(result["fit_state"], "nonconverged" if zero else "complete")

    def test_student_t_workers_read_the_largest_observation_count_that_rust_accepts(self):
        rng = np.random.default_rng(0)
        source = student_t_request()
        source["patients"] = [
            {"patient_id": f"patient-{index:05}", "observations": pair}
            for index, pair in enumerate(rng.normal(size=(50_000, 2)).tolist())
        ]
        source["resources"]["maximum_observations"] = 100_000
        source_worker = WORKER_DIRECTORY / student_t_hierarchy.SOURCE_WORKER
        lock, digest = protocol.worker_digests(source_worker)
        source["backend"] = protocol.backend_identity("pymc", versions.PYMC, lock, digest)
        resources = {
            "maximum_replicates": 100,
            "maximum_simulated_observations": 10_000_000,
            "maximum_total_iterations": 1_000_000,
            "maximum_output_bytes": protocol.MIB,
            "timeout_seconds": 60,
        }
        calibration = {**CALIBRATION, "maximum_tree_depth": 10}
        for worker, stage, blocks in [
            (student_t_fit, mock.patch.object(student_t_fit, "fit"), {}),
            (
                student_t_sbc,
                mock.patch.object(numpyro_sbc, "calibrate"),
                {"calibration": calibration, "resources": resources},
            ),
        ]:
            request = numpyro_request(worker.REQUEST_FORMAT, source, **blocks)
            request["backend"] = protocol.backend_identity(
                "numpyro", versions.NUMPYRO, *protocol.worker_digests(worker.__file__)
            )
            self.assertGreater(len(json.dumps(request)), 2 * protocol.MIB)
            with self.subTest(worker=worker.__name__), stage as started:
                started.side_effect = RuntimeError("validated")
                with self.assertRaisesRegex(RuntimeError, "validated"):
                    answer(worker.main, request)
                self.assertEqual(
                    sum(map(len, started.call_args.args[0]["patient_values"])), 100_000
                )

    def test_every_worker_of_a_request_reads_the_largest_one_that_rust_sends(self):
        for request, (largest, limit, workers) in INPUT_LIMITS.items():
            with self.subTest(request=request):
                self.assertLessEqual(largest, limit())
            for name in workers:
                worker = importlib.import_module(f"marklab_numpyro_{name}_worker")
                refuse = mock.Mock(side_effect=RuntimeError("read"))
                with (
                    self.subTest(worker=name),
                    mock.patch.object(worker, "read_request", refuse, create=True),
                    mock.patch.object(numpyro_nuts, "read_request", refuse),
                    mock.patch.object(numpyro_sbc, "read_request", refuse),
                    self.assertRaisesRegex(RuntimeError, "read"),
                ):
                    worker.main()
                with self.subTest(worker=name):
                    refuse.assert_called_once_with(limit())

    def test_replicated_lgcp_sampling_bounds_match_the_rust_sampling_contract(self):
        validate = plain(replicated_lgcp.validate_request)
        for key, values in {
            "chains": [1, 9],
            "tune_per_chain": [99, 100_001],
            "draws_per_chain": [99, 100_001],
            "target_accept": [0.49, 1.0],
            "seed": [-1, 2**64],
        }.items():
            for value in values:
                request = lgcp_request(False)
                request["sampling"][key] = value
                chains, draws = (request["sampling"][k] for k in ("chains", "draws_per_chain"))
                request["resources"]["draw_node_work"] = chains * draws * 8
                with self.subTest(key=key, value=value):
                    with self.assertRaisesRegex(ContractError, f"sampling.{key}"):
                        validate(request)

    def test_joint_location_fits_use_the_convergence_limits_of_the_other_models(self):
        diagnostics = {
            "maximum_r_hat": 1.01,
            "minimum_bulk_ess": 400.0,
            "minimum_tail_ess": 400.0,
            "minimum_ebfmi": 0.3,
            "divergences": 0,
            "max_tree_depth_hits": 0,
        }
        self.assertIs(joint_location.diagnostics_complete(diagnostics), True)
        for name, value in {
            "maximum_r_hat": 1.011,
            "minimum_bulk_ess": 399.0,
            "minimum_tail_ess": 399.0,
            "minimum_ebfmi": 0.29,
            "divergences": 1,
            "max_tree_depth_hits": 1,
        }.items():
            with self.subTest(diagnostic=name):
                failed = joint_location.diagnostics_complete({**diagnostics, name: value})
                self.assertIs(failed, False)

    def test_replicated_lgcp_enforces_the_node_ceiling_of_each_pattern(self):
        validate = plain(replicated_lgcp.validate_request)
        validate(lgcp_request(False, nodes_per_pattern=5, node_limit=5))
        with self.assertRaisesRegex(ContractError, "ceiling differs"):
            validate(lgcp_request(False, nodes_per_pattern=5, node_limit=4))
        for limit in (3, 37):
            with self.subTest(limit=limit):
                with self.assertRaisesRegex(ContractError, "resources.nodes_per_pattern"):
                    validate(lgcp_request(False, node_limit=limit))

    def test_source_digests_must_be_lowercase_hexadecimal(self):
        def inferred(digest):
            request = inferred_request(True)
            request["source_request_sha256"] = digest
            multitype_lgcp.validate_inferred_kernel_request(request, LOCK, WORKER, SOURCE)

        def multitype_input(digest):
            request = lgcp_request(True)
            request["input_sha256"] = digest
            multitype_lgcp.validate_fixed_kernel_request(request, LOCK, WORKER)

        def hierarchy(digest):
            patients = [{"patient_id": f"p{i}", "observations": [0.0, 1.0]} for i in range(3)]
            source = model_request(
                NORMAL_HIERARCHY, {"maximum_observations": 100}, SOURCE, patients=patients
            )
            request = numpyro_request(hierarchical.REQUEST_FORMAT, source)
            request["source_request_sha256"] = digest
            hierarchical.validate_wrapper(request, LOCK, WORKER, SOURCE)

        def multitype_agreement(digest):
            request = multitype_sbc_request()
            request["source_request_sha256"] = digest
            multitype_sbc.validate(request, LOCK, WORKER, WORKER, SOURCE)

        def conditional_agreement(digest):
            request = conditional_sbc_request()
            request["source_request_sha256"] = digest
            conditional_sbc.validate(request, LOCK, WORKER)

        for validate in (
            inferred,
            multitype_input,
            hierarchy,
            multitype_agreement,
            conditional_agreement,
        ):
            validate("a0" * 32)
            for digest in ("g" * 64, "A" * 64):
                with self.subTest(contract=validate.__name__, digest=digest[0]):
                    with self.assertRaisesRegex(ContractError, "lowercase SHA-256 digest"):
                        validate(digest)

    def test_hierarchical_sbc_validates_the_whole_model_and_the_prior_draw_count(self):
        validate = plain(hierarchical_sbc.validate)
        self.assertEqual(validate(hierarchical_sbc_request())["global_sd"], 5.0)
        for key, value in {
            "patient_effect_parameterization": "centered",
            "observation_unit": "cell",
            "biological_unit": "slide",
            "hierarchy": ["slide"],
            "spatial_component": "matern",
            "generated_quantities": [],
            "posterior_predictive_statistics": [],
            "backend_capability": "smc",
            "maturity": "stable",
            "likelihood": {"family": "normal_known_sigma", "known_sigma": 1.0, "link": "log"},
        }.items():
            request = hierarchical_sbc_request()
            request["model"][key] = value
            with self.subTest(field=key):
                with self.assertRaisesRegex(ContractError, f"request.model.{key}"):
                    validate(request)
        for draws in (0, 99, 10_001, "500"):
            request = hierarchical_sbc_request()
            request["diagnostic_policy"]["prior_predictive_draws"] = draws
            with self.subTest(prior_predictive_draws=draws):
                with self.assertRaisesRegex(ContractError, "prior_predictive_draws"):
                    validate(request)

    def test_conditional_sbc_fails_a_replicate_with_a_non_finite_diagnostic(self):
        config = {
            **THRESHOLDS,
            "replicates": 1,
            "seed": 1,
            "chains": 2,
            "draws": 100,
            "rank_bins": 10,
            "type_ids": ["A", "B", "C"],
            "observed": [0] * 6,
            "input_sha": DIGEST,
            "source_request_sha256": DIGEST,
            "maximum_output_bytes": 1024,
        }
        converged = {
            "r_hat": 1.0,
            "ess_bulk": 500.0,
            "ess_tail": 500.0,
            "minimum_ebfmi": 0.8,
            "divergences": 0,
            "max_tree_depth_hits": 0,
        }
        for name in (None, "ess_bulk", "ess_tail", "minimum_ebfmi"):
            diagnostics = converged if name is None else {**converged, name: float("inf")}
            replacements = {
                "read_request": mock.Mock(return_value=b"{}"),
                "validate": mock.Mock(return_value=config),
                "state_table": mock.Mock(return_value=[]),
                "simulate": lambda _config, _rng, states: ({}, None),
                "fit": lambda _config, _data, _seed, found=diagnostics: ({}, found),
                "ranks": mock.Mock(return_value={}),
                "sbc_parameter_summaries": mock.Mock(return_value=[]),
                "write_result": mock.Mock(),
            }
            with (
                self.subTest(infinite=name),
                mock.patch.multiple(conditional_sbc, **replacements),
                mock.patch.object(numpyro_sbc, "result") as result,
            ):
                conditional_sbc.main()
                completed, failures = result.call_args.args[5:7]
                self.assertEqual((len(completed), len(failures)), (0, 1) if name else (1, 0))


if __name__ == "__main__":
    unittest.main()
