use marklab_bayes::{
    BayesError, BetaBinomialHierarchySpec, BetaBinomialHierarchyWorkerRequest,
    BetaBinomialPatientData, GriddedLgcpFitSpec, GriddedLgcpFitWorkerRequest, GriddedLgcpSpec,
    InhomogeneousPoissonEvent, MidpointQuadratureValue, NumpyroBetaBinomialSbcWorkerRequest,
    NumpyroBetaBinomialSbcWorkerResult, NumpyroGriddedLgcpSbcWorkerRequest,
    NumpyroGriddedLgcpSbcWorkerResult, NumpyroHierarchySbcWorkerRequest,
    NumpyroHierarchySbcWorkerResult, NutsSamplingSpec, RectangularWindow, SbcControls,
};
use serde_json::{json, Value};

#[test]
fn conditional_mark_sbc_requires_the_exact_enumeration_oracle() {
    use marklab_bayes::protocol::conditional_multitype_mark_sbc::{
        Design, WorkerRequest, WorkerResult, ONE_PATTERN,
    };
    use marklab_bayes::protocol::replicated_conditional_multitype_mark_sbc::REPLICATED;
    use marklab_bayes::BackendContract;
    use marklab_core::backend::versions::{JAX_VERSION, NUMPYRO_VERSION};

    let backend = BackendContract::new("numpyro", NUMPYRO_VERSION, "lock".into(), "worker".into());
    let sampling = NutsSamplingSpec {
        chains: 2,
        tune_per_chain: 500,
        draws_per_chain: 1000,
        target_accept: 0.95,
        seed: 17,
    };
    let controls = SbcControls {
        replicates: 1,
        minimum_rank_uniformity_p_value: 0.001,
        minimum_coverage: 0.0,
        maximum_coverage: 1.0,
    };
    for is_replicated in [false, true] {
        let (format, names, states_field, normalizer_field) = if is_replicated {
            (
                "marklab.numpyro_replicated_conditional_multitype_mark_sbc_result",
                vec![
                    "baseline_affinity:A|B",
                    "group_affinity_shift:A|B",
                    "patient_intercept_sd",
                    "patient_potential_sd",
                    "pattern_intercept_sd",
                    "pattern_potential_sd",
                ],
                "states_per_pattern",
                "zero_parameter_log_normalizer_per_pattern",
            )
        } else {
            (
                "marklab.numpyro_conditional_multitype_mark_sbc_result",
                vec![
                    "intercept:B",
                    "potential:A|B",
                    "potential:B|B",
                    "affinity:A|B",
                ],
                "state_count",
                "zero_parameter_log_normalizer",
            )
        };
        let request = WorkerRequest::new(
            Design {
                model: if is_replicated {
                    &REPLICATED
                } else {
                    &ONE_PATTERN
                },
                input_sha256: "input".into(),
                types: 2,
                patterns: is_replicated.then_some(2),
                points_per_pattern: 3,
                parameters: names.iter().map(|name| (*name).to_owned()).collect(),
                sampling: sampling.clone(),
            },
            b"{}",
            "source",
            controls,
            (),
            backend.clone(),
        )
        .unwrap();
        let baseline = json!({
            "format": format, "version": 1, "backend": backend, "jax_version": JAX_VERSION,
            "input_sha256": "input", "request_sha256": "request", "source_request_sha256": "source",
            "fit_state": "nonconverged", "replicates": [],
            "failures": [{"replicate": 0, "reason": "diagnostics_failed"}],
            "enumeration_oracle": {states_field: 8, normalizer_field: 3.0 * 2.0_f64.ln()},
            "diagnostics": names.iter().map(|name| json!({
                "parameter": name, "rank_histogram": vec![0; 10], "rank_uniformity_p_value": 0.0,
                "coverage_90": 0.0, "mean_normalized_rank": 0.0,
            })).collect::<Vec<_>>(),
        });
        let validate = |value: Value| {
            let reply: WorkerResult = serde_json::from_value(value).unwrap();
            reply.validate(&request, "request")
        };
        validate(baseline.clone()).unwrap();
        for (field, value) in [(states_field, json!(7)), (normalizer_field, json!(0.0))] {
            let mut invalid = baseline.clone();
            invalid["enumeration_oracle"][field] = value;
            assert!(
                validate(invalid).is_err(),
                "{format}: accepted incorrect {field}"
            );
        }
        let mut invalid = baseline.clone();
        invalid["failures"][0]["replicate"] = json!(1);
        assert!(validate(invalid).is_err());
        let mut invalid = baseline.clone();
        invalid["diagnostics"][0]["rank_histogram"][0] = json!(1);
        assert!(validate(invalid).is_err());
        let mut invalid = baseline.clone();
        invalid["fit_state"] = json!("complete");
        assert!(validate(invalid).is_err());

        let (counts_field, counts) = if is_replicated {
            ("simulated_pattern_type_counts", json!([[1, 2], [3, 0]]))
        } else {
            ("simulated_type_counts", json!([1, 2]))
        };
        let mut completed = baseline;
        completed["fit_state"] = json!("complete");
        completed["failures"] = json!([]);
        completed["replicates"] = json!([{
            "replicate": 0, counts_field: counts, "r_hat": 1.0, "ess_bulk": 1000.0,
            "ess_tail": 1000.0, "minimum_ebfmi": 0.8, "divergences": 0, "max_tree_depth_hits": 0,
            "parameters": names.iter().map(|name| json!({
                "parameter": name, "truth": 0.5, "rank": 200, "covered": true,
            })).collect::<Vec<_>>(),
        }]);
        for diagnostic in completed["diagnostics"].as_array_mut().unwrap() {
            diagnostic["rank_histogram"][0] = json!(1);
            diagnostic["rank_uniformity_p_value"] = json!(1.0);
            diagnostic["coverage_90"] = json!(1.0);
            diagnostic["mean_normalized_rank"] = json!(0.1);
        }
        validate(completed.clone()).unwrap();
        let other_counts = if is_replicated {
            json!([[1, 2], [3, 1]])
        } else {
            json!([1, 1])
        };
        for (pointer, value) in [
            ("/diagnostics/0/rank_histogram/0", json!(2)),
            ("/diagnostics/0/rank_uniformity_p_value", json!(0.5)),
            ("/diagnostics/0/coverage_90", json!(0.5)),
            ("/diagnostics/0/mean_normalized_rank", json!(0.2)),
            ("/diagnostics/0/parameter", json!("other")),
            ("/replicates/0/parameters/0/rank", json!(2001)),
            ("/replicates/0/parameters/0/covered", json!(false)),
            ("/replicates/0/parameters/0/parameter", json!("other")),
            ("/replicates/0/r_hat", json!(1.02)),
            ("/input_sha256", json!("other")),
            ("/source_request_sha256", json!("other")),
            (
                &format!("/replicates/0/{counts_field}"),
                other_counts.clone(),
            ),
        ] {
            let mut invalid = completed.clone();
            *invalid.pointer_mut(pointer).unwrap() = value;
            assert!(validate(invalid).is_err(), "{format}: accepted {pointer}");
        }
    }
}

#[test]
fn exact_window_ipp_sbc_requires_summaries_that_follow_from_the_replicates() {
    use marklab_bayes::protocol::arbitrary_window_ipp_sbc::{SbcRequest, SbcResult};
    use marklab_bayes::{
        BackendContract, InhomogeneousPoissonFitSpec, InhomogeneousPoissonFitWorkerRequest,
    };
    use marklab_core::backend::versions::{JAX_VERSION, NUMPYRO_VERSION};

    let source = InhomogeneousPoissonFitWorkerRequest::new(
        InhomogeneousPoissonFitSpec {
            window: RectangularWindow {
                xmin_um: 0.0,
                ymin_um: 0.0,
                xmax_um: 4.0,
                ymax_um: 1.0,
            },
            grid_x: 4,
            grid_y: 1,
            events: (0..20)
                .map(|index| InhomogeneousPoissonEvent {
                    event_id: format!("e{index}"),
                    x_um: 0.5,
                    y_um: 0.5,
                    covariate: -1.5,
                    offset: 0.0,
                })
                .collect(),
            quadrature: (0..4)
                .map(|ix| MidpointQuadratureValue {
                    ix,
                    iy: 0,
                    covariate: f64::from(ix) - 1.5,
                    offset: 0.0,
                })
                .collect(),
            intercept_prior_mean: 0.0,
            intercept_prior_sd: 1.0,
            coefficient_prior_mean: 0.0,
            coefficient_prior_sd: 1.0,
        },
        NutsSamplingSpec {
            chains: 2,
            tune_per_chain: 500,
            draws_per_chain: 1000,
            target_accept: 0.95,
            seed: 17,
        },
        "a".repeat(64),
        "b".repeat(64),
        300,
    )
    .unwrap();
    let request = SbcRequest {
        format: "marklab.numpyro_arbitrary_window_ipp_sbc_request",
        version: 1,
        backend: BackendContract::new("numpyro", NUMPYRO_VERSION, "lock".into(), "worker".into()),
        jax_version: JAX_VERSION,
        source_request_sha256: "source",
        source_request: &source,
        replicates: 20,
        maximum_generated_count: 100,
        maximum_total_work: 240_000,
    };
    let quantities = ["intercept", "coefficient", "total_expected_count"];
    let rows = (0..20)
        .map(|replicate| {
            let mut row = json!({
                "replicate": replicate, "realized_total_count": 3, "r_hat": 1.0, "divergences": 0,
            });
            for name in quantities {
                row[format!("true_{name}")] = json!(0.5);
                row[format!("{name}_rank")] = json!(100 + (replicate % 10) * 200);
                row[format!("{name}_covered_90")] = json!(replicate != 0);
            }
            row
        })
        .collect::<Vec<_>>();
    let calibration = quantities.map(|name| {
        let summary = json!({
            "replicates": 20, "posterior_draws_per_replicate": 2000, "normalized_mean_rank": 0.5,
            "coverage_90": 0.95, "accepted": true,
        });
        (name.to_owned(), summary)
    });
    let genuine = json!({
        "format": "marklab.arbitrary_window_ipp_sbc", "version": 1, "backend": request.backend,
        "jax_version": JAX_VERSION, "request_sha256": "request", "source_request_sha256": "source",
        "requested_replicates": 20, "completed_replicates": 20, "failed_replicates": 0,
        "replicates": rows, "failures": [],
        "calibration": serde_json::Map::from_iter(calibration), "calibration_status": "accepted",
        "total_work": 240_000, "maximum_generated_count": 100,
        "claim_status": "synthetic_prior_generative_calibration_only",
    });
    let validate = |value: Value| {
        let reply: SbcResult = serde_json::from_value(value).unwrap();
        reply.validate(&request, "request")
    };
    validate(genuine.clone()).unwrap();
    for (pointer, value) in [
        ("/calibration/intercept/normalized_mean_rank", json!(0.6)),
        ("/calibration/coefficient/coverage_90", json!(0.9)),
        ("/calibration/coefficient/accepted", json!(false)),
        ("/replicates/3/total_expected_count_rank", json!(701)),
        ("/replicates/3/intercept_rank", json!(2001)),
        ("/replicates/3/intercept_covered_90", json!(false)),
        ("/replicates/3/replicate", json!(4)),
        ("/calibration_status", json!("not_accepted")),
    ] {
        let mut invalid = genuine.clone();
        *invalid.pointer_mut(pointer).unwrap() = value;
        assert!(validate(invalid).is_err(), "accepted {pointer}");
    }
}

#[test]
fn sbc_results_reject_nonconverged_rows_and_require_failure_disposition() {
    let sampling = NutsSamplingSpec {
        chains: 2,
        tune_per_chain: 500,
        draws_per_chain: 1000,
        target_accept: 0.95,
        seed: 17,
    };
    let controls = SbcControls {
        replicates: 20,
        minimum_rank_uniformity_p_value: 0.001,
        minimum_coverage: 0.7,
        maximum_coverage: 1.0,
    };
    let hierarchy = NumpyroHierarchySbcWorkerRequest::new(
        0.0,
        1.0,
        0.5,
        1.0,
        6,
        4,
        controls,
        sampling.clone(),
        "a".repeat(64),
        "b".repeat(64),
        300,
    )
    .unwrap();
    let source = GriddedLgcpFitWorkerRequest::new(
        GriddedLgcpFitSpec {
            construction: GriddedLgcpSpec {
                window: RectangularWindow {
                    xmin_um: 0.0,
                    ymin_um: 0.0,
                    xmax_um: 2.0,
                    ymax_um: 2.0,
                },
                grid_x: 2,
                grid_y: 2,
                events: vec![InhomogeneousPoissonEvent {
                    event_id: "a".into(),
                    x_um: 0.25,
                    y_um: 0.25,
                    covariate: -1.5,
                    offset: 0.0,
                }],
                grid: (0..2)
                    .flat_map(|iy| {
                        (0..2).map(move |ix| MidpointQuadratureValue {
                            ix,
                            iy,
                            covariate: f64::from(iy * 2 + ix) - 1.5,
                            offset: 0.0,
                        })
                    })
                    .collect(),
                intercept_prior_mean: 0.0,
                intercept_prior_sd: 1.0,
                coefficient_prior_mean: 0.0,
                coefficient_prior_sd: 1.0,
                field_amplitude: 0.25,
                field_length_scale_um: 1.0,
                jitter: 1e-6,
            },
        },
        sampling.clone(),
        "a".repeat(64),
        "b".repeat(64),
        300,
    )
    .unwrap();
    let gridded = NumpyroGriddedLgcpSbcWorkerRequest::new(
        source,
        controls,
        "a".repeat(64),
        "b".repeat(64),
        300,
    )
    .unwrap();

    let beta_binomial = NumpyroBetaBinomialSbcWorkerRequest::new(
        BetaBinomialHierarchyWorkerRequest::new(
            BetaBinomialHierarchySpec {
                population_alpha: 2.0,
                population_beta: 2.0,
                concentration_prior_sd: 20.0,
                patients: (0..8)
                    .map(|index| BetaBinomialPatientData {
                        patient_id: format!("patient-{index}"),
                        successes: 5,
                        trials: 10,
                    })
                    .collect(),
            },
            sampling,
            "a".repeat(64),
            "b".repeat(64),
            300,
        )
        .unwrap(),
        controls,
        "a".repeat(64),
        "b".repeat(64),
        300,
    )
    .unwrap();

    for (request, parameters, format) in [
        (
            serde_json::to_value(&hierarchy).unwrap(),
            vec!["global_mean", "between_patient_sd"],
            "marklab.numpyro_hierarchical_sbc_worker_result",
        ),
        (
            serde_json::to_value(&gridded).unwrap(),
            vec!["intercept", "coefficient", "latent_cell"],
            "marklab.numpyro_gridded_lgcp_sbc_worker_result",
        ),
        (
            serde_json::to_value(&beta_binomial).unwrap(),
            vec![
                "population_probability",
                "concentration",
                "patient_probability_0",
            ],
            "marklab.numpyro_beta_binomial_hierarchy_sbc_worker_result",
        ),
    ] {
        let reports_ebfmi = !format.contains("hierarchical");
        let validate = |result: Value| -> Result<(), BayesError> {
            if format.contains("gridded") {
                serde_json::from_value::<NumpyroGriddedLgcpSbcWorkerResult>(result)
                    .unwrap()
                    .validate(&gridded, "request")
            } else if format.contains("beta_binomial") {
                serde_json::from_value::<NumpyroBetaBinomialSbcWorkerResult>(result)
                    .unwrap()
                    .validate(&beta_binomial, "request")
            } else {
                serde_json::from_value::<NumpyroHierarchySbcWorkerResult>(result)
                    .unwrap()
                    .validate(&hierarchy, "request")
            }
        };
        let rows: Vec<_> = (0..20)
            .map(|replicate| {
                let mut row = json!({
                    "replicate": replicate, "r_hat": 1.0, "ess_bulk": 1000.0,
                    "ess_tail": 1000.0, "divergences": 0, "max_tree_depth_hits": 0,
                });
                if reports_ebfmi {
                    row["minimum_ebfmi"] = json!(0.8);
                }
                for name in &parameters {
                    row[format!("true_{name}")] = json!(0.5);
                    row[format!("{name}_rank")] = json!(100 + (replicate % 10) * 200);
                    row[format!("{name}_covered")] = json!(true);
                }
                row
            })
            .collect();
        let diagnostics: serde_json::Map<_, _> = parameters
            .iter()
            .map(|name| {
                (
                    (*name).into(),
                    json!({
                        "rank_histogram": vec![2; 10], "rank_uniformity_p_value": 1.0,
                        "coverage_90": 1.0, "mean_normalized_rank": 0.5,
                    }),
                )
            })
            .collect();
        let result = json!({
            "format": format, "version": 1, "backend": request["backend"],
            "jax_version": request["jax_version"], "request_sha256": "request",
            "fit_state": "complete", "replicates": rows, "failures": [],
            "diagnostics": diagnostics,
        });
        validate(result.clone()).unwrap();
        for name in parameters
            .iter()
            .filter(|name| name.contains("probability"))
        {
            // A beta draw with a small concentration can round to exactly 0 or 1.
            for (truth, accepted) in [(0.0, true), (1.0, true), (1.0 + f64::EPSILON, false)] {
                let mut extreme = result.clone();
                extreme["replicates"][0][format!("true_{name}")] = json!(truth);
                assert_eq!(validate(extreme).is_ok(), accepted, "{name} = {truth}");
            }
        }
        for (field, value) in [
            ("r_hat", json!(1.02)),
            ("r_hat", json!(0.0)),
            ("ess_bulk", json!(399.0)),
            ("ess_tail", json!(399.0)),
            ("divergences", json!(1)),
            ("max_tree_depth_hits", json!(1)),
            ("minimum_ebfmi", json!(0.2)),
        ] {
            if field == "minimum_ebfmi" && !reports_ebfmi {
                continue;
            }
            let mut invalid = result.clone();
            invalid["replicates"][0][field] = value;
            assert!(
                matches!(validate(invalid), Err(BayesError::WorkerContract(message))
                if message.contains("replicate is invalid")),
                "{format}: {field}"
            );
        }

        let mut mixed = result.clone();
        mixed["replicates"].as_array_mut().unwrap().truncate(10);
        mixed["failures"] = json!((10..20)
            .map(|replicate| json!({
                "replicate": replicate, "reason": "diagnostics_failed:r_hat=1.02",
            }))
            .collect::<Vec<_>>());
        for name in &parameters {
            mixed["diagnostics"][*name]["rank_histogram"] = json!(vec![1; 10]);
        }
        assert!(matches!(
            validate(mixed.clone()),
            Err(BayesError::WorkerContract(message))
                if message.contains("fit state is invalid")
        ));
        mixed["fit_state"] = json!("nonconverged");
        validate(mixed).unwrap();

        let mut failed = result;
        failed["replicates"] = json!([]);
        failed["failures"] = json!((0..20)
            .map(|replicate| json!({
                "replicate": replicate, "reason": "diagnostics_failed:r_hat=1.02",
            }))
            .collect::<Vec<_>>());
        for name in parameters {
            failed["diagnostics"][name] = json!({
                "rank_histogram": vec![0; 10], "rank_uniformity_p_value": 0.0,
                "coverage_90": 0.0, "mean_normalized_rank": 0.0,
            });
        }
        assert!(matches!(
            validate(failed.clone()),
            Err(BayesError::WorkerContract(_))
        ));
        failed["fit_state"] = json!("nonconverged");
        validate(failed.clone()).unwrap();
        // Workers cut an error message to 400 characters, not bytes.
        failed["failures"][1]["reason"] = json!("\u{2500}".repeat(512));
        validate(failed.clone()).unwrap();
        failed["failures"][1]["reason"] = json!("\u{2500}".repeat(513));
        assert!(validate(failed.clone()).is_err());
        failed["failures"][1]["reason"] = json!("diagnostics_failed:r_hat=1.02");
        failed["failures"][1]["replicate"] = json!(0);
        assert!(
            matches!(validate(failed), Err(BayesError::WorkerContract(message))
            if message.contains("failure disposition is invalid"))
        );
    }
}
