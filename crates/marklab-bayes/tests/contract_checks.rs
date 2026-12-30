use marklab_bayes::protocol::{
    arbitrary_window_ipp_agreement as ipp_agreement, conditional_multitype_mark as mark,
    conditional_multitype_mark_agreement as mark_agreement,
    correlated_replicated_arbitrary_window_multitype_lgcp as correlated,
    joint_replicated_location_embedding as joint_embedding,
    joint_replicated_location_mark as joint_mark, replay_agreement::Replay,
    replicated_arbitrary_window_lgcp_agreement, replicated_arbitrary_window_lgcp_fit as lgcp,
    replicated_arbitrary_window_lgcp_inferred_kernel as inferred_lgcp,
    replicated_arbitrary_window_lgcp_inferred_kernel_agreement as inferred_lgcp_agreement,
    replicated_arbitrary_window_lgcp_sbc as lgcp_sbc,
    replicated_arbitrary_window_multitype_lgcp as multitype,
    replicated_arbitrary_window_multitype_lgcp_agreement as multitype_agreement,
    replicated_arbitrary_window_multitype_lgcp_inferred_kernel as inferred_multitype,
    replicated_arbitrary_window_multitype_lgcp_inferred_kernel_agreement as inferred_agreement,
    replicated_arbitrary_window_multitype_lgcp_inferred_kernel_sbc as multitype_sbc,
    replicated_arbitrary_window_multitype_lgcp_prior_calibration as prior_calibration,
    replicated_conditional_multitype_mark as replicated_mark,
    replicated_conditional_multitype_mark_agreement as replicated_mark_agreement,
};
use marklab_bayes::{
    compare_scalar, sha256_hex, AnisotropicGp3dObservation, AnisotropicGp3dPredictionCoordinate,
    AnisotropicGp3dSpec, AnisotropicGp3dWorkerRequest, AnisotropicGp3dWorkerResult,
    BackendContract, BayesError, BetaBinomialGroupGenderPatientData,
    BetaBinomialGroupGenderRegressionSpec, BetaBinomialGroupGenderRegressionWorkerRequest,
    BetaBinomialGroupGenderSlideData, BetaBinomialGroupGenderSlideHierarchySpec,
    BetaBinomialGroupGenderSlideHierarchyWorkerRequest,
    BetaBinomialGroupGenderSlideHierarchyWorkerResult, ClaimStatus, DiagnosticPolicy,
    DirichletMultinomialGroupSpec, DirichletMultinomialGroupWorkerRequest,
    DirichletMultinomialGroupWorkerResult, DirichletMultinomialPatientData, GpObservation,
    GpPredictionCoordinate, HierarchicalPatientData, InhomogeneousPoissonEvent,
    InhomogeneousPoissonFitSpec, InhomogeneousPoissonFitWorkerRequest, McseScalarSummary,
    MidpointQuadratureValue, NonproportionalOrdinalGroupSiteSpec,
    NonproportionalOrdinalGroupSiteWorkerRequest, NonproportionalOrdinalGroupSiteWorkerResult,
    NutsSamplingSpec, OrdinalGroupSitePatientData, RectangularWindow, SbcControls,
    StudentTHierarchySpec, StudentTHierarchyWorkerRequest, StudentTHierarchyWorkerResult,
    VariationalGpSpec, VariationalGpWorkerRequest, VariationalGpWorkerResult,
};
use marklab_core::backend::versions::{JAX_VERSION, NUMPYRO_VERSION, NUMPY_VERSION, PYMC_VERSION};
use marklab_core::vocabulary::{NullHypothesis, StatisticalUnit};
use serde::de::DeserializeOwned;
use serde_json::{json, Value};

const INPUT: &str = "input";
const REQUEST: &str = "request";
const SOURCE: &str = "source";

fn contract(name: &'static str) -> BackendContract {
    let version = if name == "pymc" {
        PYMC_VERSION
    } else {
        NUMPYRO_VERSION
    };
    BackendContract::new(name, version, "lock".into(), "worker".into())
}

/// The replay that every refit fixture answers.
fn replay(numpyro: &BackendContract) -> Replay {
    Replay {
        backend: numpyro.clone(),
        request_sha256: REQUEST.into(),
        source_request_sha256: SOURCE.into(),
        maximum_tree_depth: 12,
    }
}

fn sampling() -> NutsSamplingSpec {
    NutsSamplingSpec {
        chains: 2,
        tune_per_chain: 500,
        draws_per_chain: 1000,
        target_accept: 0.95,
        seed: 17,
    }
}

fn sampled() -> Value {
    json!({"chains": 2, "tune_per_chain": 500, "draws_per_chain": 1000, "completed_draws": 2000})
}

fn summary(mean: f64) -> Value {
    json!({
        "mean": mean, "sd": 0.2, "interval_lower": mean - 0.1, "interval_upper": mean + 0.1,
        "mcse_mean": 0.01,
    })
}

fn diagnostics() -> Value {
    json!({
        "r_hat": 1.0, "ess_bulk": 900.0, "ess_tail": 800.0, "mcse_mean": 0.01, "mcse_sd": 0.01,
        "minimum_ebfmi": 0.9, "divergences": 0, "max_tree_depth_hits": 0,
        "prior_predictive_finite": true, "posterior_finite": true, "constraints_valid": true,
        "identifiability_checks_passed": true,
    })
}

fn wire(value: impl serde::Serialize) -> Value {
    serde_json::to_value(value).unwrap()
}

fn with(base: &Value, fields: Value) -> Value {
    let mut merged = base.clone();
    let Value::Object(fields) = fields else {
        panic!("fields must be an object")
    };
    merged.as_object_mut().unwrap().extend(fields);
    merged
}

fn without(base: &Value, field: &str) -> Value {
    let mut reduced = base.clone();
    reduced.as_object_mut().unwrap().remove(field).unwrap();
    reduced
}

/// Values that every NUTS result must reject beside a "complete" fit state.
fn misreported() -> Vec<(&'static str, Value)> {
    let mut corruptions = vec![
        ("/sampling/chains", json!(4)),
        ("/sampling/tune_per_chain", json!(100)),
        ("/diagnostics/ess_tail", json!(399.0)),
        ("/diagnostics/minimum_ebfmi", json!(0.29)),
    ];
    corruptions.extend(OUT_OF_RANGE.map(|(pointer, value)| (pointer, json!(value))));
    corruptions
}

fn rejects<T: DeserializeOwned>(
    result: &str,
    genuine: &Value,
    validate: impl Fn(T) -> Result<(), BayesError>,
    corruptions: &[(&str, Value)],
) {
    let check = |value: Value| validate(serde_json::from_value(value).unwrap());
    check(genuine.clone()).unwrap_or_else(|error| panic!("{result}: genuine result: {error}"));
    let accepted = corruptions
        .iter()
        .filter(|(pointer, value)| {
            let mut corrupted = genuine.clone();
            *corrupted
                .pointer_mut(pointer)
                .unwrap_or_else(|| panic!("{result}: no {pointer}")) = value.clone();
            !matches!(check(corrupted), Err(BayesError::WorkerContract(_)))
        })
        .map(|(pointer, value)| format!("{pointer} = {value}"))
        .collect::<Vec<_>>();
    assert!(accepted.is_empty(), "{result}: accepted {accepted:?}");
}

fn group_gender(
    reference_group: &str,
    reference_gender: &str,
    sampling: NutsSamplingSpec,
) -> (
    Result<BetaBinomialGroupGenderRegressionWorkerRequest, BayesError>,
    Result<BetaBinomialGroupGenderSlideHierarchyWorkerRequest, BayesError>,
) {
    let rows = (0..16).map(|index| {
        let group = if index % 2 == 0 {
            reference_group
        } else {
            "comparison"
        };
        let gender = if index % 4 < 2 {
            reference_gender
        } else {
            "male"
        };
        (index, group.to_owned(), gender.to_owned())
    });
    let patients = rows
        .clone()
        .map(
            |(index, group, gender)| BetaBinomialGroupGenderPatientData {
                patient_id: format!("patient-{index}"),
                group,
                gender,
                successes: 1,
                trials: 10,
            },
        )
        .collect();
    let slides = rows
        .flat_map(|(index, group, gender)| {
            // The patient proportion is `tenths / 10`. Slide a is 1/10 below it, b 1/30 above.
            let tenths = [2, 5, 3, 6][index % 4];
            [("a", tenths - 1, 10), ("b", 3 * tenths + 1, 30)].map(|(slide, successes, trials)| {
                BetaBinomialGroupGenderSlideData {
                    slide_id: format!("slide-{index}-{slide}"),
                    patient_id: format!("patient-{index}"),
                    group: group.clone(),
                    gender: gender.clone(),
                    successes,
                    trials,
                }
            })
        })
        .collect();
    let digest = || "0".repeat(64);
    (
        BetaBinomialGroupGenderRegressionWorkerRequest::new(
            BetaBinomialGroupGenderRegressionSpec {
                reference_group: reference_group.into(),
                comparison_group: "comparison".into(),
                reference_gender: reference_gender.into(),
                comparison_gender: "male".into(),
                intercept_prior_mean: 0.0,
                intercept_prior_sd: 1.0,
                group_effect_prior_sd: 1.0,
                gender_effect_prior_sd: 1.0,
                concentration_prior_sd: 1.0,
                patients,
            },
            sampling.clone(),
            digest(),
            digest(),
            60,
        ),
        BetaBinomialGroupGenderSlideHierarchyWorkerRequest::new(
            BetaBinomialGroupGenderSlideHierarchySpec {
                reference_group: reference_group.into(),
                comparison_group: "comparison".into(),
                reference_gender: reference_gender.into(),
                comparison_gender: "male".into(),
                intercept_prior_mean: 0.0,
                intercept_prior_sd: 1.0,
                group_effect_prior_sd: 1.0,
                gender_effect_prior_sd: 1.0,
                patient_log_odds_sd_prior_sd: 1.0,
                slide_concentration_prior_sd: 1.0,
                slides,
            },
            sampling,
            digest(),
            digest(),
            60,
        ),
    )
}

#[test]
fn group_gender_requests_follow_the_sampling_and_identifier_contracts() {
    let (patients, slides) = group_gender("reference", "female", sampling());
    patients.expect("valid patient request");
    slides.expect("valid slide request");
    let with = |change: fn(&mut NutsSamplingSpec)| {
        let mut spec = sampling();
        change(&mut spec);
        spec
    };
    for (case, group, gender, spec) in [
        (
            "one chain",
            "reference",
            "female",
            with(|spec| spec.chains = 1),
        ),
        (
            "one draw",
            "reference",
            "female",
            with(|spec| spec.draws_per_chain = 1),
        ),
        (
            "NaN target acceptance",
            "reference",
            "female",
            with(|spec| spec.target_accept = f64::NAN),
        ),
        (
            "iterations that wrap in u32",
            "reference",
            "female",
            with(|spec| (spec.tune_per_chain, spec.draws_per_chain) = (u32::MAX, 100)),
        ),
        ("padded group", "reference ", "female", sampling()),
        (
            "control character in gender",
            "reference",
            "fe\tmale",
            sampling(),
        ),
    ] {
        let (patients, slides) = group_gender(group, gender, spec);
        for request in [patients.map(drop), slides.map(drop)] {
            assert!(
                matches!(request, Err(BayesError::InvalidSpec(_))),
                "accepted {case}"
            );
        }
    }
}

#[test]
fn slide_hierarchy_results_echo_the_observed_differences() {
    let request = group_gender("reference", "female", sampling()).1.unwrap();
    let mut patients = Vec::new();
    for slides in request.slides.chunks(2) {
        let [a, b] = slides else { unreachable!() };
        patients.push(json!({
            "patient_id": a.patient_id, "group": a.group, "gender": a.gender, "slide_count": 2,
            "successes": a.successes + b.successes, "trials": 40,
            "observed_proportion": (a.successes + b.successes) as f64 / 40.0,
            "random_log_odds_effect": summary(0.0), "posterior_probability": summary(0.4),
        }));
    }
    let slides = request
        .slides
        .iter()
        .map(|slide| {
            json!({
                "slide_id": slide.slide_id, "patient_id": slide.patient_id, "group": slide.group,
                "gender": slide.gender, "successes": slide.successes, "trials": slide.trials,
                "observed_proportion": slide.successes as f64 / slide.trials as f64,
                "posterior_patient_probability": summary(0.4),
            })
        })
        .collect::<Vec<_>>();
    // Patient proportions are 0.2 and 0.3 (reference) against 0.5 and 0.6 (comparison), and 0.2
    // and 0.5 (female) against 0.3 and 0.6 (male). Every patient's slides are 1/10 below and 1/30
    // above the patient, so their mean absolute deviation is 1/15.
    let result = json!({
        "format": "marklab.pymc_beta_binomial_group_gender_slide_hierarchy_worker_result",
        "version": 1, "backend": request.backend, "request_sha256": REQUEST,
        "fit_state": "complete", "sampling": sampled(),
        "posterior": {
            "intercept_log_odds": summary(0.0), "group_log_odds_effect": summary(0.0),
            "gender_log_odds_effect": summary(0.0), "patient_log_odds_sd": summary(1.0),
            "slide_concentration": summary(1.0),
            "reference_group_reference_gender_probability": summary(0.4),
            "comparison_group_reference_gender_probability": summary(0.4),
            "reference_group_comparison_gender_probability": summary(0.4),
            "comparison_group_comparison_gender_probability": summary(0.4),
            "marginal_reference_group_probability": summary(0.4),
            "marginal_comparison_group_probability": summary(0.4),
            "marginal_probability_difference_comparison_minus_reference": summary(0.0),
            "group_odds_ratio": summary(1.0), "gender_odds_ratio": summary(1.0),
            "slide_overdispersion_mean": 0.5,
        },
        "patients": patients, "slides": slides, "diagnostics": diagnostics(),
        "posterior_predictive": {
            "observed_total_successes": 256, "replicated_total_successes_mean": 256.0,
            "probability_replicated_total_successes_at_least_observed": 0.5,
            "observed_patient_group_mean_proportion_difference": 0.3,
            "replicated_patient_group_mean_proportion_difference_mean": 0.3,
            "probability_replicated_patient_group_difference_at_least_observed": 0.5,
            "observed_patient_gender_mean_proportion_difference": 0.1,
            "replicated_patient_gender_mean_proportion_difference_mean": 0.1,
            "probability_replicated_patient_gender_difference_at_least_observed": 0.5,
            "observed_mean_absolute_slide_patient_deviation": 1.0 / 15.0,
            "replicated_mean_absolute_slide_patient_deviation_mean": 0.1,
            "probability_replicated_slide_deviation_at_least_observed": 0.5,
        },
    });
    rejects(
        "slide hierarchy",
        &result,
        |result: BetaBinomialGroupGenderSlideHierarchyWorkerResult| {
            result.validate(&request, REQUEST)
        },
        &[
            (
                "/posterior_predictive/observed_patient_group_mean_proportion_difference",
                json!(-0.3),
            ),
            (
                "/posterior_predictive/observed_patient_gender_mean_proportion_difference",
                json!(0.3),
            ),
            (
                "/posterior_predictive/observed_mean_absolute_slide_patient_deviation",
                json!(0.0),
            ),
        ],
    );
}

#[test]
fn dirichlet_multinomial_results_echo_the_observed_group_means() {
    let request = DirichletMultinomialGroupWorkerRequest::new(
        DirichletMultinomialGroupSpec {
            reference_group: "reference".into(),
            comparison_group: "comparison".into(),
            class_ids: ["A", "B", "C"].map(str::to_owned).to_vec(),
            logit_prior_sd: 1.0,
            group_effect_prior_sd: 1.0,
            concentration_prior_sd: 1.0,
            patients: (0..8)
                .map(|index| {
                    let (group, counts) = [
                        ("reference", [2, 3, 5]),
                        ("reference", [8, 4, 8]),
                        ("comparison", [5, 3, 2]),
                        ("comparison", [6, 10, 4]),
                    ][index % 4];
                    DirichletMultinomialPatientData {
                        patient_id: format!("patient-{index}"),
                        group: group.into(),
                        counts: counts.to_vec(),
                    }
                })
                .collect(),
        },
        sampling(),
        "0".repeat(64),
        "1".repeat(64),
        60,
    )
    .unwrap();
    // Means of the patient proportions, not of the pooled counts: (0.2 + 0.4) / 2 for class A.
    let observed = [("A", 0.3, 0.4), ("B", 0.25, 0.4), ("C", 0.45, 0.2)];
    let probability = 1.0 / 3.0;
    let result = json!({
        "format": "marklab.pymc_dirichlet_multinomial_group_worker_result", "version": 1,
        "backend": request.backend, "request_sha256": REQUEST, "fit_state": "complete",
        "sampling": sampled(),
        "posterior": {
            "classes": observed.map(|(class_id, _, _)| json!({
                "class_id": class_id, "reference_probability": summary(probability),
                "comparison_probability": summary(probability),
                "difference_comparison_minus_reference": summary(0.0),
            })),
            "concentration": summary(1.0), "overdispersion_mean": 0.5,
        },
        "diagnostics": diagnostics(),
        "posterior_predictive": {
            "classes": observed.map(|(class_id, reference, comparison)| json!({
                "class_id": class_id, "observed_reference_mean_proportion": reference,
                "observed_comparison_mean_proportion": comparison,
                "replicated_reference_mean_proportion": probability,
                "replicated_comparison_mean_proportion": probability,
                "probability_replicated_difference_at_least_observed": 0.5,
            })),
        },
    });
    rejects(
        "Dirichlet-multinomial",
        &result,
        |result: DirichletMultinomialGroupWorkerResult| result.validate(&request, REQUEST),
        &[
            (
                "/posterior_predictive/classes/0/observed_reference_mean_proportion",
                json!(0.4),
            ),
            (
                "/posterior_predictive/classes/2/observed_comparison_mean_proportion",
                json!(0.45),
            ),
        ],
    );
}

#[test]
fn ipp_numpyro_refits_reject_inverted_intervals() {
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
                    covariate: 0.0,
                    offset: 0.0,
                })
                .collect(),
            quadrature: (0..4)
                .map(|ix| MidpointQuadratureValue {
                    ix,
                    iy: 0,
                    covariate: f64::from(ix),
                    offset: 0.0,
                })
                .collect(),
            intercept_prior_mean: 0.0,
            intercept_prior_sd: 1.0,
            coefficient_prior_mean: 0.0,
            coefficient_prior_sd: 1.0,
        },
        sampling(),
        "0".repeat(64),
        "1".repeat(64),
        60,
    )
    .unwrap();
    let request = ipp_agreement::NumpyroRequest {
        format: "request",
        version: 1,
        backend: contract("numpyro"),
        jax_version: JAX_VERSION,
        source_request_sha256: SOURCE,
        source_request: &source,
    };
    let result = json!({
        "format": "marklab.numpyro_arbitrary_window_ipp_result", "version": 1,
        "backend": request.backend, "jax_version": JAX_VERSION, "request_sha256": REQUEST,
        "source_request_sha256": SOURCE, "fit_state": "complete", "sampling": sampled(),
        "posterior": {"intercept": scalar(0.0), "coefficient": scalar(0.0)},
        "diagnostics": diagnostics(), "total_expected_count_mean": 20.0,
        "replicated_total_mean": 20.0, "replicated_total_sd": 4.0,
    });
    rejects(
        "exact-window IPP refit",
        &result,
        |result: ipp_agreement::NumpyroResult| {
            ipp_agreement::validate_numpyro(&result, &request, REQUEST, &source, SOURCE)
        },
        &[
            ("/posterior/intercept/interval_lower", json!(9.0)),
            ("/posterior/coefficient/interval_upper", json!(-9.0)),
            ("/posterior/coefficient/sd", json!(0.0)),
        ],
    );
}

fn lgcp_request() -> lgcp::WorkerRequest {
    lgcp::WorkerRequest {
        format: "request",
        version: 1,
        backend: contract("pymc"),
        input_sha256: INPUT.into(),
        reference_group: "reference".into(),
        comparison_group: "comparison".into(),
        patients: vec![lgcp::Patient {
            patient_id: "patient".into(),
            group: "reference".into(),
            group_index: 0,
        }],
        patterns: vec![lgcp::Pattern {
            pattern_id: "pattern".into(),
            patient_id: "patient".into(),
            patient_index: 0,
            cohort: "cohort".into(),
            window_sha256: "window".into(),
            window_area_um2: 1.0,
            event_sha256: "events".into(),
            event_count: 3,
            node_count: 1,
        }],
        nodes: vec![lgcp::Node {
            pattern_id: "pattern".into(),
            pattern_index: 0,
            patient_index: 0,
            node_id: "node".into(),
            x_um: 0.0,
            y_um: 0.0,
            weight_um2: 1.0,
            covariate: 0.0,
            count: 3,
        }],
        cholesky: vec![1.0],
        priors: lgcp::Priors {
            intercept_mean: 0.0,
            intercept_sd: 1.0,
            group_effect_sd: 1.0,
            covariate_effect_sd: 1.0,
            patient_sd_scale: 1.0,
            pattern_sd_scale: 1.0,
            field_amplitude: 1.0,
            field_length_scale_um: 1.0,
            jitter: 1e-6,
        },
        sampling: sampling(),
        diagnostic_policy: DiagnosticPolicy::default(),
        resources: lgcp::Resources {
            maximum_patients: 1,
            maximum_patterns: 1,
            maximum_nodes_per_pattern: 1,
            maximum_total_nodes: 1,
            maximum_total_events: 3,
            maximum_draw_node_work: 2000,
            draw_node_work: 2000,
            timeout_seconds: 60,
        },
    }
}

fn count_predictive(observed: u64) -> Value {
    json!({
        "pattern_id": "pattern", "observed_total_count": observed, "replicate_count": 2000,
        "replicated_total_count_mean": 3.0, "replicated_total_count_sd": 1.0,
        "replicated_total_count_interval_lower": 1.0, "replicated_total_count_interval_upper": 5.0,
        "total_count_two_sided_tail_probability": 0.5, "observed_node_count_variance": 0.0,
        "replicated_node_count_variance_mean": 0.0,
        "node_variance_two_sided_tail_probability": 1.0,
    })
}

#[test]
fn cached_replicated_lgcp_documents_pass_the_fresh_result_checks() {
    let request = lgcp_request();
    let numpyro = contract("numpyro");
    let rows = json!({
        "input_sha256": INPUT, "request_sha256": REQUEST, "fit_state": "complete",
        "sampling": sampled(),
        "posterior": {
            "intercept": summary(0.0), "group_effect": summary(0.0),
            "covariate_effect": summary(0.0), "patient_sd": summary(1.0),
            "pattern_sd": summary(1.0),
        },
        "patient_effects": [{"patient_id": "patient", "effect": summary(0.0)}],
        "pattern_effects": [{"pattern_id": "pattern", "effect": summary(0.0)}],
        "nodes": [{
            "pattern_id": "pattern", "node_id": "node", "latent_effect": summary(0.0),
            "expected_count": summary(3.0),
        }],
        "pattern_posterior_predictive": [count_predictive(3)], "diagnostics": diagnostics(),
    });
    let mut fewer_draws = rows.clone();
    fewer_draws["sampling"]["completed_draws"] = json!(1000);
    fewer_draws["pattern_posterior_predictive"][0]["replicate_count"] = json!(1000);
    let mut fit_corruptions = misreported();
    fit_corruptions.extend([
        ("/sampling", fewer_draws["sampling"].clone()),
        ("/posterior/patient_sd/sd", json!(-1.0)),
        ("/posterior/group_effect/interval_lower", json!(9.0)),
    ]);
    let counts = json!({
        "patient_count": 1, "pattern_count": 1, "total_node_count": 1, "total_event_count": 3,
        "groups": ["reference", "comparison"], "cohort_count": 1,
        "statistical_unit": StatisticalUnit::Patient,
        "pattern_unit": "slide_pattern_nested_in_patient",
        "null_model": NullHypothesis::ComparisonGroupLogIntensityEffectEqualsZero,
        "assumptions": [], "finite_result_policy": "",
        "claim_status": ClaimStatus::ExperimentalReplicatedPatternHierarchy,
    });
    let mut document_corruptions = fit_corruptions.clone();
    document_corruptions.extend([
        ("/groups", json!(["comparison", "reference"])),
        ("/cohort_count", json!(2)),
        ("/resources/timeout_seconds", json!(61)),
    ]);

    let fit = with(
        &rows,
        json!({
            "format": "marklab.bayesian_replicated_arbitrary_window_lgcp_fit", "version": 2,
            "backend": request.backend,
        }),
    );
    rejects(
        "replicated LGCP fit",
        &fit,
        |result: lgcp::WorkerResult| lgcp::validate_result(&result, &request, REQUEST),
        &fit_corruptions,
    );
    let document = with(
        &with(&fit, counts.clone()),
        json!({"priors": request.priors, "resources": request.resources}),
    );
    let mut lgcp_corruptions = document_corruptions.clone();
    lgcp_corruptions.extend([
        ("/priors/jitter", json!(1.0)),
        ("", with(&document, fewer_draws)),
    ]);
    rejects(
        "replicated LGCP document",
        &document,
        |result: lgcp::ResultDocument| result.validate_for(&request, REQUEST),
        &lgcp_corruptions,
    );
    let refit = json!({
        "version": 1, "backend": numpyro, "jax_version": JAX_VERSION,
        "source_request_sha256": SOURCE, "maximum_tree_depth": 12,
    });
    rejects(
        "replicated LGCP refit",
        &with(
            &with(&rows, refit.clone()),
            json!({"format": "marklab.numpyro_replicated_arbitrary_window_lgcp_result"}),
        ),
        |result: replicated_arbitrary_window_lgcp_agreement::NumpyroResult| {
            replicated_arbitrary_window_lgcp_agreement::validate_numpyro(
                &result,
                &request,
                &replay(&numpyro),
            )
        },
        &fit_corruptions,
    );

    let kernel_priors = inferred_lgcp::KernelPriors {
        field_amplitude_scale: 1.0,
        field_length_scale_scale_um: 1.0,
        jitter: 1e-6,
    };
    let kernel_resources = inferred_lgcp::KernelResources {
        maximum_kernel_cube_work: 1,
        kernel_cube_work: 1,
        maximum_tree_depth: 12,
        timeout_seconds: 60,
    };
    let context = inferred_lgcp::ValidationContext {
        source_request: &request,
        source_request_sha256: SOURCE,
        backend: &request.backend,
        request_sha256: REQUEST,
        kernel_priors: &kernel_priors,
        resources: &kernel_resources,
    };
    let kernel = json!({"field_amplitude": summary(1.0), "field_length_scale_um": summary(5.0)});
    let inferred = with(
        &with(
            &rows,
            json!({"posterior": with(&rows["posterior"], kernel)}),
        ),
        json!({
            "format": "marklab.bayesian_replicated_arbitrary_window_lgcp_inferred_kernel_fit",
            "version": 1, "backend": request.backend, "source_backend": request.backend,
            "source_request_sha256": SOURCE,
        }),
    );
    rejects(
        "inferred-kernel LGCP fit",
        &with(&inferred, json!({"kernel_cube_work": 1})),
        |result: inferred_lgcp::WorkerResult| inferred_lgcp::validate_result(&result, &context),
        &fit_corruptions,
    );
    document_corruptions.push(("/kernel_priors/jitter", json!(1.0)));
    rejects(
        "inferred-kernel LGCP document",
        &with(
            &with(&inferred, counts),
            json!({"kernel_priors": kernel_priors, "resources": kernel_resources}),
        ),
        |result: inferred_lgcp::ResultDocument| result.validate_for(&context),
        &document_corruptions,
    );
    let refit = with(&without(&inferred, "source_backend"), refit);
    rejects(
        "inferred-kernel LGCP refit",
        &with(
            &without(&refit, "pattern_posterior_predictive"),
            json!({
                "format": "marklab.numpyro_replicated_arbitrary_window_lgcp_inferred_kernel_result",
            }),
        ),
        |result: inferred_lgcp_agreement::NumpyroResult| {
            inferred_lgcp_agreement::validate_numpyro(&result, &request, &replay(&numpyro))
        },
        &fit_corruptions,
    );
}

fn multitype_request() -> multitype::WorkerRequest {
    let source = lgcp_request();
    multitype::WorkerRequest {
        format: "request",
        version: 1,
        backend: source.backend,
        input_sha256: INPUT.into(),
        reference_group: source.reference_group,
        comparison_group: source.comparison_group,
        type_ids: vec!["A".into(), "B".into()],
        reference_type: "A".into(),
        patients: vec![multitype::Patient {
            patient_id: "patient".into(),
            group: "reference".into(),
            group_index: 0,
        }],
        patterns: vec![multitype::Pattern {
            pattern_id: "pattern".into(),
            patient_id: "patient".into(),
            patient_index: 0,
            cohort: "cohort".into(),
            window_sha256: "window".into(),
            window_area_um2: 1.0,
            event_sha256: "events".into(),
            event_count: 7,
            node_count: 1,
        }],
        nodes: vec![multitype::Node {
            pattern_id: "pattern".into(),
            pattern_index: 0,
            patient_index: 0,
            node_id: "node".into(),
            x_um: 0.0,
            y_um: 0.0,
            weight_um2: 1.0,
            covariate: 0.0,
        }],
        node_type_counts: [3, 4]
            .into_iter()
            .enumerate()
            .map(|(type_index, count)| multitype::NodeTypeCount {
                node_index: 0,
                type_index,
                count,
            })
            .collect(),
        cholesky: vec![1.0],
        priors: multitype::Priors {
            intercept_mean: 0.0,
            intercept_sd: 1.0,
            group_effect_sd: 1.0,
            covariate_effect_sd: 1.0,
            patient_sd_scale: 1.0,
            pattern_sd_scale: 1.0,
            field_amplitude: 1.0,
            field_length_scale_um: 1.0,
            jitter: 1e-6,
        },
        sampling: sampling(),
        diagnostic_policy: DiagnosticPolicy::default(),
        resources: multitype::Resources {
            maximum_patients: 1,
            maximum_patterns: 1,
            maximum_types: 2,
            maximum_nodes_per_pattern: 1,
            maximum_total_nodes: 1,
            maximum_total_node_type_rows: 2,
            maximum_total_events: 7,
            maximum_draw_node_type_work: 4000,
            draw_node_type_work: 4000,
            timeout_seconds: 60,
        },
    }
}

fn type_predictive(type_id: &str, observed: u64) -> Value {
    with(&count_predictive(observed), json!({"type_id": type_id}))
}

fn multitype_rows() -> Value {
    let effect = |owner: &str| {
        json!([
            {"owner_id": owner, "type_id": "A", "effect": summary(0.0)},
            {"owner_id": owner, "type_id": "B", "effect": summary(0.0)},
        ])
    };
    let node = |type_id: &str| {
        json!({
            "pattern_id": "pattern", "node_id": "node", "type_id": type_id,
            "latent_effect": summary(0.0), "expected_count": summary(3.0),
        })
    };
    let per_type = |type_id: &str| {
        json!({
            "type_id": type_id, "intercept": summary(0.0), "group_effect": summary(0.0),
            "covariate_effect": summary(0.0), "patient_sd": summary(1.0),
            "pattern_sd": summary(1.0),
        })
    };
    json!({
        "input_sha256": INPUT, "fit_state": "complete", "sampling": sampled(),
        "type_posteriors": [per_type("A"), per_type("B")],
        "group_effect_differences": [{"type_a": "A", "type_b": "B", "difference": summary(0.0)}],
        "patient_type_effects": effect("patient"), "pattern_type_effects": effect("pattern"),
        "node_type_posteriors": [node("A"), node("B")],
    })
}

fn multitype_metadata() -> Value {
    json!({
        "patient_count": 1, "pattern_count": 1, "type_count": 2, "total_node_count": 1,
        "total_node_type_row_count": 2, "total_event_count": 7,
        "groups": ["reference", "comparison"], "reference_type": "A", "cohort_count": 1,
        "statistical_unit": StatisticalUnit::Patient,
        "pattern_unit": "slide_pattern_nested_in_patient",
        "likelihood":
            "independent_type_specific_poisson_intensities_over_one_shared_exact_window",
        "null_model": NullHypothesis::EveryTypeComparisonGroupLogIntensityEffectEqualsZero,
        "assumptions": vec![""; 7], "finite_result_policy": "",
        "claim_status": ClaimStatus::ExperimentalReplicatedPatternHierarchy,
    })
}

fn kernel_posterior() -> Value {
    json!({"kernel_posterior": {
        "field_amplitude": summary(1.0), "field_length_scale_um": summary(5.0),
    }})
}

#[test]
fn cached_replicated_multitype_documents_pass_the_fresh_result_checks() {
    let request = multitype_request();
    let rows = with(
        &multitype_rows(),
        json!({
            "backend": request.backend, "request_sha256": REQUEST, "diagnostics": diagnostics(),
            "pattern_type_posterior_predictive": [type_predictive("A", 3), type_predictive("B", 4)],
        }),
    );
    let metadata = multitype_metadata();
    let mut fit_corruptions = misreported();
    fit_corruptions.extend([
        ("/backend/worker_sha256", json!("other")),
        ("/type_posteriors/1/pattern_sd/sd", json!(-1.0)),
        (
            "/node_type_posteriors/1/expected_count/mcse_mean",
            json!(-1.0),
        ),
    ]);
    let mut document_corruptions = fit_corruptions.clone();
    document_corruptions.extend([
        ("/pattern_count", json!(2)),
        ("/total_event_count", json!(8)),
        ("/groups", json!(["comparison", "reference"])),
        ("/reference_type", json!("B")),
        ("/cohort_count", json!(2)),
        ("/resources/timeout_seconds", json!(61)),
    ]);

    let fit = with(
        &rows,
        json!({
            "format": "marklab.bayesian_replicated_arbitrary_window_multitype_lgcp_fit",
            "version": 1,
        }),
    );
    rejects(
        "multitype fit",
        &fit,
        |result: multitype::WorkerResult| multitype::validate_result(&result, &request, REQUEST),
        &fit_corruptions,
    );
    rejects(
        "multitype document",
        &with(
            &with(&fit, metadata.clone()),
            json!({"priors": request.priors, "resources": request.resources}),
        ),
        |result: multitype::Output| result.validate_for(&request, REQUEST),
        &document_corruptions,
    );

    let source_value = wire(&request);
    let kernel_priors = inferred_multitype::KernelPriors {
        field_amplitude_scale: 1.0,
        field_length_scale_scale_um: 1.0,
        jitter: 1e-6,
    };
    let kernel_resources = inferred_multitype::KernelResources {
        maximum_kernel_cube_work: 1,
        kernel_cube_work: 1,
        maximum_tree_depth: 12,
        timeout_seconds: 60,
    };
    let context = inferred_multitype::ValidationContext {
        source_value: &source_value,
        backend: &request.backend,
        source_backend: &request.backend,
        request_sha256: REQUEST,
        source_request_sha256: SOURCE,
        kernel_priors: &kernel_priors,
        resources: &kernel_resources,
    };
    let inferred = with(
        &with(&rows, kernel_posterior()),
        json!({
            "format":
                "marklab.bayesian_replicated_arbitrary_window_multitype_lgcp_inferred_kernel_fit",
            "version": 1, "source_backend": request.backend, "source_request_sha256": SOURCE,
        }),
    );
    rejects(
        "inferred-kernel multitype fit",
        &with(&inferred, json!({"kernel_cube_work": 1})),
        |result: inferred_multitype::WorkerResult| {
            inferred_multitype::validate_result(&result, &context)
        },
        &fit_corruptions,
    );
    document_corruptions.push(("/kernel_priors/jitter", json!(1.0)));
    rejects(
        "inferred-kernel multitype document",
        &with(
            &with(&inferred, metadata),
            json!({"kernel_priors": kernel_priors, "resources": kernel_resources}),
        ),
        |result: inferred_multitype::Output| result.validate_for(&context),
        &document_corruptions,
    );
}

#[test]
fn multitype_numpyro_refits_reject_invalid_summaries() {
    let backend = contract("numpyro");
    let baseline = with(&multitype_rows(), kernel_posterior());
    let reply = |format: &str| {
        let mut reply = baseline.clone();
        for (field, value) in [
            ("format", json!(format)),
            ("version", json!(1)),
            ("backend", wire(&backend)),
            ("jax_version", json!(JAX_VERSION)),
            ("request_sha256", json!(REQUEST)),
            ("source_request_sha256", json!(SOURCE)),
            ("maximum_tree_depth", json!(12)),
            ("diagnostics", diagnostics()),
        ] {
            reply[field] = value;
        }
        reply
    };
    let mut corruptions = misreported();
    corruptions.extend([
        ("/type_posteriors/1/pattern_sd/sd", json!(-1.0)),
        (
            "/group_effect_differences/0/difference/interval_lower",
            json!(9.0),
        ),
        ("/patient_type_effects/0/effect/mcse_mean", json!(-1.0)),
        ("/pattern_type_effects/1/effect/sd", json!(-1.0)),
        ("/node_type_posteriors/0/latent_effect/sd", json!(-1.0)),
        ("/node_type_posteriors/0/expected_count/sd", json!(-1.0)),
        ("/node_type_posteriors/0/expected_count", summary(-1.0)),
    ]);
    let request = multitype_request();
    let fit = with(
        &with(&multitype_rows(), multitype_metadata()),
        json!({
            "format": "fit", "version": 1, "backend": request.backend,
            "request_sha256": SOURCE, "diagnostics": diagnostics(),
            "pattern_type_posterior_predictive": [], "priors": request.priors,
            "resources": request.resources,
        }),
    );
    let fixed_kernel = without(
        &reply("marklab.numpyro_replicated_arbitrary_window_multitype_lgcp_result"),
        "kernel_posterior",
    );
    // A sensitivity scenario replays a request that is not the baseline's own.
    for (label, baseline_request) in [
        ("multitype refit", SOURCE),
        ("multitype sensitivity scenario", "baseline"),
    ] {
        let pymc = with(&fit, json!({"request_sha256": baseline_request}));
        let pymc = serde_json::from_value(pymc).unwrap();
        rejects(
            label,
            &fixed_kernel,
            |result: multitype_agreement::NumpyroView| {
                multitype_agreement::validate_numpyro(&result, &pymc, &replay(&backend))
            },
            &corruptions,
        );
    }
    corruptions.push(("/kernel_posterior/field_amplitude/sd", json!(-1.0)));
    let inferred = with(
        &with(&without(&fit, "priors"), kernel_posterior()),
        json!({
            "source_backend": request.backend, "source_request_sha256": SOURCE,
            "kernel_priors": inferred_multitype::KernelPriors {
                field_amplitude_scale: 1.0,
                field_length_scale_scale_um: 1.0,
                jitter: 1e-6,
            },
            "resources": inferred_multitype::KernelResources {
                maximum_kernel_cube_work: 1,
                kernel_cube_work: 1,
                maximum_tree_depth: 12,
                timeout_seconds: 60,
            },
        }),
    );
    let pymc = serde_json::from_value(inferred).unwrap();
    rejects(
        "inferred-kernel multitype refit",
        &reply("marklab.numpyro_replicated_arbitrary_window_multitype_lgcp_inferred_kernel_result"),
        |result: inferred_agreement::NumpyroView| {
            inferred_agreement::validate_numpyro(&result, &pymc, &replay(&backend))
        },
        &corruptions,
    );
}

fn mark_result(format: &str, backend: &BackendContract) -> Value {
    json!({
        "format": format, "version": 1, "backend": backend, "input_sha256": INPUT,
        "request_sha256": REQUEST, "fit_state": "complete", "sampling": sampled(),
        "type_intercepts": [
            {"type_id": "A", "intercept": summary(0.0)}, {"type_id": "B", "intercept": summary(0.0)},
        ],
        "pair_potentials": [
            {"type_a": "A", "type_b": "A", "potential": summary(0.0)},
            {"type_a": "A", "type_b": "B", "potential": summary(0.0)},
            {"type_a": "B", "type_b": "B", "potential": summary(0.0)},
        ],
        "pair_affinity_contrasts": [{"type_a": "A", "type_b": "B", "contrast": summary(0.0)}],
        "comparison": {
            "independent_label_composite_log_score": -3.0,
            "spatial_composite_log_score": summary(-2.0),
            "mean_composite_log_score_improvement": 1.0,
        },
        "posterior_predictive": {
            "mode": "one_step_conditionals_given_observed_neighbors",
            "observed_same_type_edges": 2, "expected_same_type_edges": summary(2.0),
            "observed_type_counts": [3, 3], "expected_type_counts": [summary(3.0), summary(3.0)],
        },
        "diagnostics": diagnostics(),
    })
}

#[test]
fn conditional_mark_results_match_the_requested_sampling_and_report_valid_mcse() {
    let backend = contract("pymc");
    let types = vec!["A".to_owned(), "B".to_owned()];
    let request = mark::WorkerRequest {
        format: "request".into(),
        version: 1,
        backend: backend.clone(),
        input_sha256: INPUT.into(),
        type_ids: types.clone(),
        reference_type: "A".into(),
        radius_um: 10.0,
        points: Vec::new(),
        edges: Vec::new(),
        priors: mark::Priors {
            intercept_sd: 1.0,
            interaction_sd: 1.0,
        },
        sampling: sampling(),
        diagnostic_policy: mark::DiagnosticPolicy::default(),
        resources: mark::Resources {
            maximum_points: 6,
            maximum_types: 2,
            maximum_neighbor_visits: 1,
            neighbor_visits: 1,
            maximum_edges: 1,
            maximum_draw_parameter_work: 1,
            draw_parameter_work: 1,
            maximum_working_bytes: 1,
            estimated_working_bytes: 1,
            memory_scope: String::new(),
            maximum_output_bytes: 1,
            maximum_tree_depth: 10,
            timeout_seconds: 60,
        },
    };
    let mut corruptions = misreported();
    corruptions.extend([
        ("/sampling/completed_draws", json!(0)),
        ("/type_intercepts/1/intercept/mcse_mean", json!(-1.0)),
        (
            "/comparison/spatial_composite_log_score/mcse_mean",
            json!(-1.0),
        ),
    ]);
    rejects(
        "conditional mark fit",
        &mark_result("marklab.pymc_conditional_multitype_mark_result", &backend),
        |result: mark::WorkerResult| mark::validate_result(&result, &request, &backend, REQUEST),
        &corruptions,
    );
    let metadata = json!({
        "radius_um": 10.0, "type_ids": types, "reference_type": "A", "point_count": 6,
        "type_count": 2, "edge_count": 2, "finite_result_policy": "",
        "claim_status": ClaimStatus::ExperimentalConditionalMarkPseudolikelihood,
    });
    let document = with(
        &with(
            &mark_result("marklab.conditional_multitype_mark_fit", &backend),
            metadata.clone(),
        ),
        json!({
            "resources": request.resources,
            "statistical_unit": StatisticalUnit::OneFixedLocationPattern,
            "null_model":
                NullHypothesis::FixedLocationIndependentCategoricalLabelsInterceptOnly,
            "assumptions": vec![""; 4],
        }),
    );
    rejects(
        "conditional mark document",
        &document,
        |result: mark::Output| result.validate_for(INPUT, "A", 10.0, &sampling(), &backend),
        &corruptions,
    );

    let replicated_request = replicated_mark::WorkerRequest {
        format: "request".into(),
        version: 1,
        backend: backend.clone(),
        input_sha256: INPUT.into(),
        group_ids: vec!["reference".into(), "comparison".into()],
        reference_group: "reference".into(),
        type_ids: types,
        reference_type: "A".into(),
        radius_um: 10.0,
        patients: (0..4)
            .map(|index| replicated_mark::Patient {
                patient_id: format!("patient-{index}"),
                group_index: index / 2,
            })
            .collect(),
        patterns: (0..8)
            .map(|index| replicated_mark::Pattern {
                pattern_id: format!("pattern-{index}"),
                patient_index: index / 2,
                group_index: index / 4,
                point_count: 6,
                edge_count: 2,
            })
            .collect(),
        points: Vec::new(),
        edges: Vec::new(),
        priors: replicated_mark::Priors {
            intercept_sd: 1.0,
            interaction_sd: 1.0,
            group_effect_sd: 1.0,
            patient_sd_scale: 1.0,
            pattern_sd_scale: 1.0,
        },
        sampling: sampling(),
        diagnostic_policy: replicated_mark::DiagnosticPolicy::default(),
        resources: replicated_mark::Resources {
            maximum_patients: 1,
            maximum_patterns: 1,
            maximum_points: 6,
            maximum_types: 2,
            maximum_neighbor_visits: 1,
            neighbor_visits: 1,
            maximum_edges: 2,
            maximum_draw_parameter_work: 1,
            draw_parameter_work: 1,
            maximum_working_bytes: 1,
            estimated_working_bytes: 1,
            memory_scope: String::new(),
            maximum_output_bytes: 1,
            maximum_tree_depth: 10,
            timeout_seconds: 60,
        },
    };
    let pair = json!([{"type_a": "A", "type_b": "B", "contrast": summary(0.0)}]);
    let scale = json!({"level": "patient", "component": "intercept", "scale": summary(1.0)});
    let fit = json!({
        "format": "marklab.pymc_replicated_conditional_multitype_mark_result", "version": 1,
        "backend": backend, "input_sha256": INPUT, "request_sha256": REQUEST,
        "fit_state": "complete", "sampling": sampled(), "baseline_affinities": pair,
        "group_affinity_shifts": pair,
        "patient_affinities": (0..4).map(|index| json!({
            "patient_id": format!("patient-{index}"), "group": "reference", "type_a": "A",
            "type_b": "B", "contrast": summary(0.0),
        })).collect::<Vec<_>>(),
        "hierarchy_scales": [scale, scale, scale, scale],
        "comparison": {
            "independent_pattern_label_composite_log_score": -3.0,
            "spatial_hierarchical_composite_log_score": summary(-2.0),
            "mean_composite_log_score_improvement": 1.0,
        },
        "pattern_checks": (0..8).map(|index| json!({
            "pattern_id": format!("pattern-{index}"), "observed_same_type_edges": 2,
            "expected_same_type_edges": summary(2.0), "observed_type_counts": [3, 3],
            "expected_type_counts": [summary(3.0), summary(3.0)],
        })).collect::<Vec<_>>(),
        "diagnostics": diagnostics(),
    });
    let mut corruptions = misreported();
    corruptions.extend([
        ("/group_affinity_shifts/0/contrast/mcse_mean", json!(-1.0)),
        ("/hierarchy_scales/2/scale/mcse_mean", json!(-1.0)),
        ("/hierarchy_scales", json!([])),
        (
            "/pattern_checks/7/expected_type_counts",
            json!([summary(3.0)]),
        ),
    ]);
    rejects(
        "replicated conditional mark fit",
        &fit,
        |result: replicated_mark::WorkerResult| {
            replicated_mark::validate_result(&result, &replicated_request, &backend, REQUEST)
        },
        &corruptions,
    );
    let replicated_document = with(
        &with(&fit, metadata),
        json!({
            "format": "marklab.replicated_conditional_multitype_mark_fit",
            "group_ids": ["reference", "comparison"], "reference_group": "reference",
            "patient_count": 4, "pattern_count": 8, "point_count": 48,
            "resources": replicated_request.resources,
            "statistical_unit": StatisticalUnit::Patient,
            "null_model": NullHypothesis::
                ZeroPatientPopulationGroupShiftInFixedLocationConditionalMarkAffinity,
            "assumptions": vec![""; 5],
        }),
    );
    rejects(
        "replicated conditional mark document",
        &replicated_document,
        |result: replicated_mark::Output| {
            result.validate_for(INPUT, "reference", "A", 10.0, &sampling(), &backend)
        },
        &corruptions,
    );

    let numpyro = contract("numpyro");
    let refit = |fit: &Value, format: &str| {
        with(
            fit,
            json!({
                "format": format, "backend": numpyro, "jax_version": JAX_VERSION,
                "source_request_sha256": SOURCE, "maximum_tree_depth": 12,
            }),
        )
    };
    let other_replay = [
        ("/request_sha256", json!("other")),
        ("/source_request_sha256", json!("other")),
        ("/input_sha256", json!("other")),
        ("/maximum_tree_depth", json!(11)),
        ("/backend/worker_sha256", json!("other")),
    ];
    let mut refit_corruptions = misreported();
    refit_corruptions.extend(other_replay.clone());
    refit_corruptions.extend([
        ("/type_intercepts/1/type_id", json!("C")),
        ("/pair_potentials/1/type_b", json!("A")),
        ("/pair_affinity_contrasts/0/contrast/sd", json!(-1.0)),
        ("/posterior_predictive/observed_type_counts", json!([2, 4])),
        (
            "/posterior_predictive/expected_type_counts",
            json!([summary(3.0)]),
        ),
    ]);
    let pymc = serde_json::from_value(document).unwrap();
    rejects(
        "conditional mark refit",
        &refit(
            &mark_result("fit", &backend),
            "marklab.numpyro_conditional_multitype_mark_result",
        ),
        |result: mark_agreement::NumpyroResult| {
            mark_agreement::validate_numpyro(&result, &pymc, &replay(&numpyro))
        },
        &refit_corruptions,
    );
    corruptions.extend(other_replay);
    corruptions.extend([
        ("/patient_affinities/3/patient_id", json!("other")),
        ("/hierarchy_scales/0/level", json!("pattern")),
        ("/pattern_checks/0/observed_same_type_edges", json!(3)),
        (
            "/comparison/independent_pattern_label_composite_log_score",
            json!(-3.5),
        ),
    ]);
    let pymc = serde_json::from_value(replicated_document).unwrap();
    rejects(
        "replicated conditional mark refit",
        &refit(
            &fit,
            "marklab.numpyro_replicated_conditional_multitype_mark_result",
        ),
        |result: replicated_mark_agreement::NumpyroResult| {
            replicated_mark_agreement::validate_numpyro(&result, &pymc, &replay(&numpyro))
        },
        &corruptions,
    );
}

#[test]
fn cached_joint_location_mark_documents_pass_the_fresh_result_checks() {
    let backend = contract("numpyro");
    let sampling = joint_mark::Sampling {
        chains: 2,
        tune: 500,
        draws: 1000,
        target_accept: 0.95,
        seed: 17,
    };
    let resources = joint_mark::Resources {
        maximum_patients: 2,
        maximum_patterns: 4,
        maximum_types: 2,
        maximum_location_rows: 4,
        maximum_mark_points: 4,
        maximum_neighbor_visits: 1,
        neighbor_visits: 1,
        maximum_draw_observation_work: 1,
        draw_observation_work: 1,
        maximum_working_bytes: 1,
        estimated_working_bytes: 1,
        maximum_tree_depth: 10,
        timeout_seconds: 60,
        maximum_output_bytes: 1,
    };
    let interval = |mean: f64| json!({"mean": mean, "sd": 0.2, "interval_lower": mean - 0.1, "interval_upper": mean + 0.1});
    let score =
        |mean: f64| json!({"mean_log_predictive_density": mean, "uncertainty": interval(mean)});
    let metric =
        json!({"observed": 3.0, "replicated_mean": 3.0, "two_sided_tail_probability": 0.5});
    let fit = json!({
        "format": "marklab.numpyro_joint_replicated_location_mark_result", "version": 1,
        "backend": backend, "jax_version": JAX_VERSION, "request_sha256": REQUEST,
        "location_sha256": "location", "mark_sha256": "mark", "patient_count": 2,
        "pattern_count": 4, "training_pattern_count": 2, "heldout_pattern_count": 2,
        "type_ids": ["A", "B"], "training_pattern_ids": ["a", "c"],
        "heldout_pattern_ids": ["b", "d"],
        "joint_posterior": {"patient_ecology_sd": interval(1.0), "mark_loadings": [interval(0.0)]},
        "heldout_comparison": {
            "joint": score(-2.0), "location_only": score(-1.5), "conditional_mark_only": score(-1.0),
            "joint_minus_separate_baselines": interval(0.5),
        },
        "posterior_predictive": {
            "total_count": metric, "mark_proportions": metric, "cross_type_enrichment": metric,
        },
        "diagnostics": {
            "maximum_r_hat": 1.0, "minimum_bulk_ess": 900.0, "minimum_tail_ess": 800.0,
            "minimum_ebfmi": 0.9, "divergences": 0, "max_tree_depth_hits": 0,
        },
        "fit_state": "complete",
    });
    let mut document = fit.clone();
    for (field, value) in [
        (
            "format",
            json!("marklab.joint_replicated_location_mark_fit"),
        ),
        ("sampling", wire(&sampling)),
        ("resources", wire(&resources)),
        ("statistical_unit", wire(StatisticalUnit::Patient)),
        ("location_likelihood", json!("")),
        ("mark_likelihood", json!("")),
        ("holdout_policy", json!("")),
        (
            "null_model",
            wire(NullHypothesis::ZeroSharedPatientEcologyLoadingAndZeroGroupEffects),
        ),
        ("assumptions", json!([])),
        ("failure_policy", json!("")),
        ("finite_result_policy", json!("")),
        (
            "claim_status",
            wire(ClaimStatus::JointSpatialAssociationNotCommunicationOrCausality),
        ),
    ] {
        document[field] = value;
    }
    let context = joint_mark::ValidationContext {
        backend: &backend,
        request_sha256: REQUEST,
        location_sha256: "location",
        mark_sha256: "mark",
        sampling: &sampling,
        resources: &resources,
    };
    let mut corruptions = joint_misreported();
    corruptions.extend([
        ("/diagnostics/divergences", json!(5)),
        ("/backend/worker_sha256", json!("other")),
        ("/jax_version", json!("other")),
        ("/patient_count", json!(3)),
        ("/joint_posterior/patient_ecology_sd/sd", json!(-1.0)),
        ("/joint_posterior/mark_loadings/0/sd", json!(-1.0)),
        ("/joint_posterior/mark_loadings", json!([])),
        (
            "/heldout_comparison/joint/mean_log_predictive_density",
            json!(-9.0),
        ),
        (
            "/heldout_comparison/location_only/uncertainty/sd",
            json!(-1.0),
        ),
        (
            "/posterior_predictive/total_count/two_sided_tail_probability",
            json!(2.0),
        ),
    ]);
    rejects(
        "joint location-mark fit",
        &fit,
        |result: joint_mark::WorkerResult| joint_mark::validate_worker(&result, &context),
        &corruptions,
    );
    rejects(
        "joint location-mark document",
        &document,
        |result: joint_mark::Output| result.validate_for(&context),
        &corruptions,
    );
}

fn joint_misreported() -> Vec<(&'static str, Value)> {
    vec![
        ("/diagnostics/maximum_r_hat", json!(-1.0)),
        ("/diagnostics/minimum_bulk_ess", json!(399.0)),
        ("/diagnostics/minimum_tail_ess", json!(399.0)),
        ("/diagnostics/minimum_ebfmi", json!(0.29)),
    ]
}

#[test]
fn cached_joint_location_embedding_documents_pass_the_fresh_result_checks() {
    let backend = contract("numpyro");
    let sampling = joint_embedding::Sampling {
        chains: 2,
        tune: 500,
        draws: 1000,
        target_accept: 0.95,
        seed: 17,
    };
    let resources = joint_embedding::Resources {
        maximum_patients: 2,
        maximum_patterns: 4,
        maximum_location_rows: 4,
        maximum_embedding_points: 4,
        maximum_embedding_dimension: 2,
        maximum_factor_count: 1,
        location_node_count: 4,
        embedding_point_count: 4,
        embedding_dimension: 2,
        factor_count: 1,
        nearest_node_visits: 1,
        maximum_nearest_node_visits: 1,
        kernel_cube_work: 1,
        maximum_kernel_cube_work: 1,
        draw_observation_work: 1,
        maximum_draw_observation_work: 1,
        estimated_working_bytes: 1,
        maximum_working_bytes: 1,
        maximum_tree_depth: 10,
        timeout_seconds: 60,
        maximum_output_bytes: 1,
    };
    let residual = joint_embedding::EmbeddingResidual {
        family: joint_embedding::EmbeddingResidualFamily::Gaussian,
        student_t_degrees_of_freedom: None,
    };
    let score = |mean: f64| json!({"mean_log_predictive_density": mean, "patient_score_spread": scalar(mean)});
    let metric =
        json!({"observed": 3.0, "replicated_mean": 3.0, "two_sided_tail_probability": 0.5});
    let fit = json!({
        "format": "marklab.numpyro_joint_replicated_location_embedding_result", "version": 2,
        "backend": backend, "jax_version": JAX_VERSION, "request_sha256": REQUEST,
        "location_sha256": "location", "embedding_sha256": "embedding", "patient_count": 2,
        "pattern_count": 4, "training_pattern_count": 2, "heldout_pattern_count": 2,
        "embedding_dimension": 2, "factor_count": 1, "training_pattern_ids": ["a", "c"],
        "heldout_pattern_ids": ["b", "d"],
        "joint_posterior": {
            "field_length_scale_um": scalar(5.0), "patient_factor_scales": [scalar(1.0)],
            "location_factor_loadings": [scalar(0.0)], "embedding_loading_norms": [scalar(1.0)],
            "embedding_noise_scales": [scalar(1.0), scalar(1.0)],
        },
        "heldout_embedding_comparison": {
            "score_definition":
                "pointwise_joint_embedding_vector_log_predictive_density_summed_within_patient",
            "score_version": 2, "score_unit": "heldout_embedding_point_complete_vector",
            "patient_aggregation": "sum_point_scores_within_patient_then_equal_patient_mean",
            "patient_count": 2, "heldout_embedding_point_count": 2,
            "heldout_embedding_point_counts_by_patient": [1, 1], "joint_spatial": score(-1.0),
            "nonspatial": score(-2.0),
            "joint_minus_nonspatial_patient_score_spread": scalar(1.0),
        },
        "posterior_predictive": {
            "total_location_count": metric, "heldout_embedding_rmse": metric,
        },
        "diagnostics": {
            "maximum_r_hat": 1.0, "minimum_bulk_ess": 900.0, "minimum_tail_ess": 800.0,
            "minimum_ebfmi": 0.9, "divergences": 0, "max_tree_depth_hits": 0,
        },
        "fit_state": "complete",
    });
    let document = with(
        &fit,
        json!({
            "format": "marklab.joint_replicated_location_embedding_fit",
            "embedding_projection_identity": "projection", "sampling": sampling,
            "resources": resources, "statistical_unit": StatisticalUnit::Patient,
            "location_likelihood": "", "embedding_likelihood": residual.family.likelihood_name(None),
            "factor_identifiability": "", "embedding_mapping": "", "holdout_policy": "",
            "null_model":
                NullHypothesis::ZeroSpatialFactorEmbeddingIncrementOverNonspatialPatientModel,
            "patient_score_spread_interpretation":
                "descriptive_between_patient_score_spread_not_uncertainty_for_the_mean_advantage",
            "posterior_predictive_interpretation":
                "paired_draw_parameter_dependent_discrepancy_not_a_classically_calibrated_p_value",
            "assumptions": [], "failure_policy": "", "finite_result_policy": "",
            "claim_status":
                ClaimStatus::JointSpatialEmbeddingAssociationNotCommunicationOrCausality,
        }),
    );
    let context = joint_embedding::ValidationContext {
        backend: &backend,
        request_sha256: REQUEST,
        location_sha256: "location",
        embedding_sha256: "embedding",
        embedding_projection_identity: "projection",
        embedding_residual: &residual,
        sampling: &sampling,
        resources: &resources,
    };
    let mut corruptions = joint_misreported();
    corruptions.extend([
        ("/backend/worker_sha256", json!("other")),
        ("/jax_version", json!("other")),
        ("/pattern_count", json!(5)),
        ("/training_pattern_count", json!(3)),
        ("/heldout_pattern_count", json!(3)),
        ("/embedding_dimension", json!(3)),
        ("/factor_count", json!(2)),
        ("/joint_posterior/patient_factor_scales/0/sd", json!(-1.0)),
    ]);
    rejects(
        "joint location-embedding fit",
        &fit,
        |result: joint_embedding::WorkerResult| joint_embedding::validate_worker(&result, &context),
        &corruptions,
    );
    rejects(
        "joint location-embedding document",
        &document,
        |result: joint_embedding::Output| result.validate_for(&context),
        &corruptions,
    );
}

#[test]
fn multitype_sbc_results_check_ranks_coverage_and_fit_state() {
    let backend = contract("numpyro");
    let calibration = multitype_sbc::Calibration {
        scenarios: multitype_sbc::SCENARIOS.map(str::to_owned).to_vec(),
        replicates_per_scenario: 1,
        rank_bins: 2,
        interval_probability: 0.9,
        latent_node_index: 0,
    };
    let resources = multitype_sbc::Resources {
        scenario_replicates: 5,
        simulated_node_type_work: 1,
        maximum_simulated_node_type_work: 1,
        total_iterations: 1,
        maximum_total_iterations: 1,
        ppc_pair_work: 1,
        maximum_ppc_pair_work: 1,
        estimated_working_bytes: 1,
        maximum_working_bytes: 1,
        maximum_output_bytes: 1,
        timeout_seconds: 60,
    };
    let parameters = [
        "intercept_type_a",
        "group_effect_difference",
        "patient_sd_type_a",
        "pattern_sd_type_a",
        "field_amplitude",
        "field_length_scale_um",
        "latent_node_type_a",
    ];
    let per_parameter = |value: Value| {
        Value::Object(
            parameters
                .iter()
                .map(|name| ((*name).to_owned(), value.clone()))
                .collect(),
        )
    };
    let mut truth = per_parameter(json!(0.0));
    truth["intercept_type_b"] = json!(0.0);
    let metric =
        json!({"observed": 3.0, "replicated_mean": 3.0, "two_sided_tail_probability": 0.5});
    let row = |scenario: &str| {
        json!({
            "scenario": scenario, "replicate": 0, "status": "complete", "failure_reason": null,
            "simulated_total_events": 3, "truth": truth, "ranks": per_parameter(json!(10)),
            "coverage_90": per_parameter(json!(true)),
            "posterior_predictive": {
                "counts": metric, "cross_type_enrichment": metric, "mark_proportions": metric,
                "clustering": metric,
            },
            "r_hat": 1.0, "ess_bulk": 900.0, "ess_tail": 800.0, "minimum_ebfmi": 0.9,
            "divergences": 0, "max_tree_depth_hits": 0,
        })
    };
    let source = b"source request";
    let fit = json!({
        "format": "marklab.numpyro_replicated_arbitrary_window_multitype_lgcp_inferred_kernel_sbc_result",
        "version": 1, "backend": backend, "jax_version": JAX_VERSION, "input_sha256": INPUT,
        "request_sha256": REQUEST, "source_request_sha256": sha256_hex(source),
        "fit_state": "complete",
        "scenario_dispositions": multitype_sbc::SCENARIOS.map(row),
        "rank_diagnostics": per_parameter(json!({
            "completed_replicates": 5, "rank_histogram": [5, 0], "coverage_90": 1.0,
            "mean_normalized_rank": 0.005,
        })),
        "pattern_representation": "complete_quadrature_resolved_counting_measure_on_exact_window",
        "cross_type_dependence_estimand":
            "not_estimated_current_model_uses_conditionally_independent_type_fields",
    });
    let mut document = fit.clone();
    for (field, value) in [
        (
            "format",
            json!("marklab.replicated_arbitrary_window_multitype_lgcp_inferred_kernel_sbc"),
        ),
        ("calibration", wire(&calibration)),
        ("resources", wire(&resources)),
        ("statistical_unit", wire(StatisticalUnit::Patient)),
        (
            "null_model",
            wire(NullHypothesis::PriorGenerativeOrDeclaredStressScenarioUnderTheSameQuadratureLikelihood),
        ),
        ("assumptions", json!([])),
        ("failure_policy", json!("")),
        ("finite_result_policy", json!("")),
        (
            "claim_status",
            wire(ClaimStatus::ExperimentalMultitypeSbcDiagnostic),
        ),
    ] {
        document[field] = value;
    }
    let context = multitype_sbc::ValidationContext {
        backend: &backend,
        source_request_bytes: source,
        request_sha256: REQUEST,
        input_sha256: INPUT,
        calibration: &calibration,
        resources: &resources,
        posterior_draws: 2000,
    };
    let mut failed = row("positive");
    failed["status"] = json!("failed");
    failed["failure_reason"] = json!("ValueError:diverged");
    let corruptions = [
        ("/backend/worker_sha256", json!("other")),
        ("/jax_version", json!("other")),
        ("/fit_state", json!("nonconverged")),
        (
            "/rank_diagnostics/field_amplitude/rank_histogram",
            json!([4, 0]),
        ),
        (
            "/rank_diagnostics/field_amplitude/rank_histogram",
            json!([5]),
        ),
        (
            "/rank_diagnostics/field_amplitude/rank_histogram",
            json!([0, 5]),
        ),
        (
            "/rank_diagnostics/field_amplitude/completed_replicates",
            json!(4),
        ),
        (
            "/rank_diagnostics/patient_sd_type_a/coverage_90",
            json!(0.8),
        ),
        (
            "/rank_diagnostics/patient_sd_type_a/mean_normalized_rank",
            json!(0.006),
        ),
        (
            "/scenario_dispositions/0/coverage_90/field_amplitude",
            json!(false),
        ),
        (
            "/scenario_dispositions/0/ranks/field_amplitude",
            json!(2001),
        ),
        (
            "/rank_diagnostics/patient_sd_type_a/coverage_90",
            json!(1.5),
        ),
        (
            "/rank_diagnostics/patient_sd_type_a/mean_normalized_rank",
            json!(-0.5),
        ),
        ("/rank_diagnostics", json!({})),
        ("/scenario_dispositions/0", failed),
    ];
    rejects(
        "multitype SBC result",
        &fit,
        |result: multitype_sbc::WorkerResult| multitype_sbc::validate_worker(&result, &context),
        &corruptions,
    );
    rejects(
        "multitype SBC document",
        &document,
        |result: multitype_sbc::Output| result.validate_for(&context),
        &corruptions,
    );
}

#[test]
fn cached_correlated_multitype_documents_pass_the_fresh_result_checks() {
    let backend = contract("numpyro");
    let source_value = json!({"source_request": multitype_request()});
    let prior = correlated::CorrelationPrior {
        lkj_concentration: 2.0,
        marginal_field_scale: 1.0,
    };
    let resources = correlated::Resources {
        coregionalization_work: 4,
        maximum_coregionalization_work: 4,
        maximum_output_bytes: 1,
        timeout_seconds: 60,
    };
    let rows = multitype_rows();
    let source = b"source request";
    let fit = json!({
        "format": "marklab.numpyro_correlated_replicated_arbitrary_window_multitype_lgcp_result",
        "version": 1, "backend": backend, "jax_version": JAX_VERSION, "input_sha256": INPUT,
        "request_sha256": REQUEST, "source_request_sha256": sha256_hex(source),
        "fit_state": "complete", "sampling": sampled(), "field_length_scale_um": summary(5.0),
        "type_field_scales": [
            {"type_id": "A", "scale": summary(1.0)}, {"type_id": "B", "scale": summary(1.0)},
        ],
        "cross_type_correlations": [{"type_a": "A", "type_b": "B", "correlation": summary(0.2)}],
        "posterior_mean_correlation_matrix": [1.0, 0.2, 0.2, 1.0],
        "type_posteriors": rows["type_posteriors"],
        "group_effect_differences": rows["group_effect_differences"],
        "pattern_type_posterior_predictive": [type_predictive("A", 3), type_predictive("B", 4)],
        "diagnostics": diagnostics(),
        "coregionalization_oracle": {
            "target_correlation_matrix": vec![0.0; 9],
            "reconstructed_correlation_matrix": vec![0.0; 9], "maximum_absolute_error": 0.0,
        },
        "coregionalization_work": 4,
    });
    let mut document = fit.clone();
    document
        .as_object_mut()
        .unwrap()
        .remove("coregionalization_work");
    for (field, value) in [
        (
            "format",
            json!("marklab.correlated_replicated_arbitrary_window_multitype_lgcp"),
        ),
        ("correlation_prior", wire(&prior)),
        ("resources", wire(&resources)),
        ("patient_count", json!(1)),
        ("pattern_count", json!(1)),
        ("type_count", json!(2)),
        ("total_node_count", json!(1)),
        ("total_event_count", json!(7)),
        ("statistical_unit", wire(StatisticalUnit::Patient)),
        ("pattern_unit", json!("slide_pattern_nested_in_patient")),
        ("likelihood", json!("")),
        (
            "null_model",
            wire(NullHypothesis::EveryOffDiagonalLatentFieldCorrelationEqualsZero),
        ),
        (
            "correlation_parameterization",
            json!("lower_triangular_lkj_cholesky_with_positive_marginal_field_scales"),
        ),
        ("assumptions", json!([])),
        ("finite_result_policy", json!("")),
        (
            "claim_status",
            wire(ClaimStatus::ExperimentalCorrelatedMultitypeLatentField),
        ),
    ] {
        document[field] = value;
    }
    let context = correlated::ValidationContext {
        source_value: &source_value,
        backend: &backend,
        source_request_bytes: source,
        request_sha256: REQUEST,
        input_sha256: INPUT,
        correlation_prior: &prior,
        resources: &resources,
    };
    correlated::validate_worker(&serde_json::from_value(fit).unwrap(), &context)
        .expect("genuine fit");
    // The reference type leads the type order even when its name does not sort first.
    let renamed = |value: &Value| -> Value {
        serde_json::from_str(&value.to_string().replace("\"A\"", "\"tumor\"")).unwrap()
    };
    let renamed_source = renamed(&source_value);
    rejects(
        "correlated document with a reference type that sorts last",
        &renamed(&document),
        |result: correlated::Output| {
            result.validate_for(&correlated::ValidationContext {
                source_value: &renamed_source,
                ..context
            })
        },
        &[(
            "/cross_type_correlations",
            json!([{"type_a": "B", "type_b": "tumor", "correlation": summary(0.2)}]),
        )],
    );
    let mut corruptions = misreported();
    corruptions.extend([
        ("/backend/worker_sha256", json!("other")),
        ("/jax_version", json!("other")),
        ("/fit_state", json!("nonconverged")),
        ("/sampling/completed_draws", json!(1)),
        ("/field_length_scale_um/sd", json!(-1.0)),
        ("/type_posteriors/0/intercept/sd", json!(-1.0)),
        ("/pattern_unit", json!("other")),
        ("/patient_count", json!(2)),
        ("/pattern_count", json!(2)),
        ("/total_node_count", json!(2)),
        ("/total_event_count", json!(8)),
    ]);
    rejects(
        "correlated multitype document",
        &document,
        |result: correlated::Output| result.validate_for(&context),
        &corruptions,
    );
}

#[test]
fn replicated_lgcp_sbc_rejects_summaries_that_contradict_the_replicate() {
    let backend = contract("numpyro");
    let source = lgcp_request();
    let request = lgcp_sbc::WorkerRequest::new(
        &lgcp_sbc::FIXED_KERNEL,
        &source,
        &source,
        SOURCE,
        SbcControls {
            replicates: 1,
            minimum_rank_uniformity_p_value: 0.001,
            minimum_coverage: 0.0,
            maximum_coverage: 1.0,
        },
        backend.clone(),
    );
    type Reply = lgcp_sbc::WorkerResult<lgcp_sbc::Replicate, lgcp_sbc::Diagnostics>;
    let histogram = |first: Value| {
        let mut bins = vec![json!(0); 10];
        bins[0] = first;
        Value::Array(bins)
    };
    let diagnostic = json!({
        "rank_histogram": histogram(json!(1)), "rank_uniformity_p_value": 1.0, "coverage_90": 1.0,
        "mean_normalized_rank": 0.1,
    });
    let genuine = json!({
        "format": "marklab.numpyro_replicated_arbitrary_window_lgcp_sbc_result", "version": 1,
        "backend": backend, "jax_version": JAX_VERSION, "input_sha256": INPUT,
        "request_sha256": REQUEST, "source_request_sha256": SOURCE, "fit_state": "complete",
        "replicates": [{
            "replicate": 0, "simulated_total_events": 3, "true_group_effect": 0.0,
            "group_effect_rank": 200, "group_effect_covered": true, "true_patient_sd": 1.0,
            "patient_sd_rank": 200, "patient_sd_covered": true, "true_pattern_sd": 1.0,
            "pattern_sd_rank": 200, "pattern_sd_covered": true, "true_latent_node": 0.0,
            "latent_node_rank": 200, "latent_node_covered": true, "r_hat": 1.0,
            "ess_bulk": 900.0, "ess_tail": 800.0, "minimum_ebfmi": 0.9, "divergences": 0,
            "max_tree_depth_hits": 0,
        }],
        "failures": [],
        "diagnostics": {
            "group_effect": diagnostic, "patient_sd": diagnostic, "pattern_sd": diagnostic,
            "latent_node": diagnostic,
        },
        "physical_latent_pattern_id": "pattern", "physical_latent_node_id": "node",
    });
    // These two counts sum to 1 modulo 2^32, the number of completed replicates.
    let mut wrapping = histogram(json!(u32::MAX));
    wrapping[1] = json!(2);
    rejects(
        "replicated LGCP SBC result",
        &genuine,
        |result: Reply| result.validate(&request, REQUEST),
        &[
            ("/diagnostics/patient_sd/rank_histogram", wrapping),
            (
                "/diagnostics/patient_sd/rank_uniformity_p_value",
                json!(0.5),
            ),
            ("/diagnostics/patient_sd/coverage_90", json!(0.5)),
            ("/diagnostics/patient_sd/mean_normalized_rank", json!(0.2)),
            ("/replicates/0/patient_sd_rank", json!(2001)),
            ("/replicates/0/ess_bulk", json!(399.0)),
            ("/fit_state", json!("nonconverged")),
            ("/input_sha256", json!("other")),
            ("/source_request_sha256", json!("other")),
            ("/physical_latent_node_id", json!("other")),
        ],
    );
    // Counts whose sum is 1 modulo 2^64 do not fit the reply type.
    let mut wide = genuine;
    wide["diagnostics"]["patient_sd"]["rank_histogram"] = json!([1_u64 << 63, (1_u64 << 63) + 1]);
    assert!(serde_json::from_value::<Reply>(wide).is_err());
}

#[test]
fn prior_calibration_results_check_every_verdict_of_their_kernel() {
    use prior_calibration::FieldTolerance;

    let backend = contract("numpy");
    let hierarchy = [
        "intercept",
        "group_effect",
        "covariate_effect",
        "patient_sd",
        "pattern_sd",
    ];
    let covariance =
        json!({"maximum_centering_error": 0.0, "covariance_rmse_scale": 0.05, "passes": true});
    let whitened = json!({
        "maximum_centering_error": 0.0, "whitened_mean": -0.05, "whitened_second_moment": 1.05,
        "passes": true,
    });
    for (kernel, field, kernel_moments, oracle, other_oracle, infix) in [
        (
            &prior_calibration::FIXED_KERNEL,
            FieldTolerance::CovarianceRmse(0.1),
            &[][..],
            &covariance,
            &whitened,
            "",
        ),
        (
            &prior_calibration::INFERRED_KERNEL,
            FieldTolerance::WhitenedMoments(0.1),
            &["field_amplitude", "field_length_scale_um"][..],
            &whitened,
            &covariance,
            "_inferred_kernel",
        ),
    ] {
        let request = prior_calibration::WorkerRequest::new(
            kernel,
            INPUT.into(),
            b"{}",
            prior_calibration::Calibration {
                replicates: 1_024,
                maximum_mean_error_sd: 0.1,
                maximum_relative_sd_error: 0.1,
                field,
                maximum_poisson_residual_mean: 0.1,
                maximum_poisson_residual_second_moment_error: 0.1,
            },
            prior_calibration::Resources {
                node_type_rows: 1,
                simulation_node_type_work: 1_024,
                maximum_simulation_node_type_work: 1_024,
                kernel: None,
                estimated_working_bytes: 1,
                maximum_working_bytes: 1,
                timeout_seconds: 60,
            },
            backend.clone(),
        )
        .unwrap();
        let moments = hierarchy.iter().chain(kernel_moments).map(|component| {
            json!({
                "component": component, "expected_mean": 0.0, "observed_mean": 0.05,
                "mean_error_sd": 0.05, "expected_sd": 1.0, "observed_sd": 0.95,
                "relative_sd_error": 0.05, "passes": true,
            })
        });
        rejects(
            kernel.label,
            &json!({
                "format": format!(
                    "marklab.numpy_replicated_arbitrary_window_multitype_lgcp{infix}_prior_calibration_result"
                ),
                "version": 1, "backend": backend, "numpy_version": NUMPY_VERSION,
                "input_sha256": INPUT, "request_sha256": REQUEST,
                "source_request_sha256": sha256_hex(b"{}"), "fit_state": "complete",
                "moment_checks": moments.collect::<Vec<_>>(), "field_oracle": oracle,
                "poisson_oracle": {
                    "standardized_residual_count": 1_024, "standardized_residual_mean": -0.05,
                    "standardized_residual_second_moment": 0.95, "passes": true,
                },
            }),
            |result: prior_calibration::WorkerResult| result.validate(&request, REQUEST),
            &[
                ("/input_sha256", json!("other")),
                ("/fit_state", json!("nonconverged")),
                ("/moment_checks/4/component", json!("other")),
                ("/moment_checks/4/mean_error_sd", json!(0.2)),
                ("/moment_checks/4/passes", json!(false)),
                ("/moment_checks/4/expected_sd", json!(0.0)),
                ("/field_oracle", other_oracle.clone()),
                ("/field_oracle/maximum_centering_error", json!(1e-3)),
                ("/field_oracle/passes", json!(false)),
                ("/poisson_oracle/standardized_residual_count", json!(1)),
                ("/poisson_oracle/standardized_residual_mean", json!(-0.2)),
                (
                    "/poisson_oracle/standardized_residual_second_moment",
                    json!(1.2),
                ),
            ],
        );
    }
}

fn scalar(mean: f64) -> Value {
    json!({"mean": mean, "sd": 0.2, "interval_lower": mean - 0.1, "interval_upper": mean + 0.1})
}

const OUT_OF_RANGE: [(&str, f64); 6] = [
    ("/diagnostics/r_hat", -1.0),
    ("/diagnostics/ess_bulk", 0.0),
    ("/diagnostics/ess_tail", -1.0),
    ("/diagnostics/mcse_mean", -1.0),
    ("/diagnostics/mcse_sd", -1.0),
    ("/diagnostics/minimum_ebfmi", -1.0),
];

#[test]
fn student_t_results_reject_inverted_intervals_and_out_of_range_diagnostics() {
    let request = StudentTHierarchyWorkerRequest::new(
        StudentTHierarchySpec {
            global_prior_mean: 0.0,
            global_prior_sd: 1.0,
            between_patient_sd_prior: 1.0,
            observation_sd_prior: 1.0,
            degrees_of_freedom_excess_rate: 0.1,
            patients: (0..3_u8)
                .map(|index| HierarchicalPatientData {
                    patient_id: format!("patient-{index}"),
                    observations: vec![f64::from(index), f64::from(index) + 2.0],
                })
                .collect(),
        },
        sampling(),
        "0".repeat(64),
        "1".repeat(64),
        60,
    )
    .unwrap();
    let result = json!({
        "format": "marklab.pymc_student_t_hierarchy_worker_result", "version": 1,
        "backend": request.backend, "request_sha256": REQUEST, "fit_state": "complete",
        "sampling": sampled(),
        "posterior": {
            "global_mean": summary(2.0), "between_patient_sd": summary(1.0),
            "observation_sd": summary(1.0), "degrees_of_freedom": summary(10.0),
        },
        "partial_pooling": (0..3).map(|index| json!({
            "patient_id": format!("patient-{index}"), "observation_count": 2,
            "raw_mean": f64::from(index) + 1.0, "posterior_mean": 2.0, "posterior_sd": 0.2,
            "interval_lower": 1.0, "interval_upper": 3.0, "mcse_mean": 0.01, "shrinkage": 0.5,
            "warning": "shrinkage_is_model_dependent_not_a_quality_score",
        })).collect::<Vec<_>>(),
        "diagnostics": diagnostics(),
        "posterior_predictive": {
            "observed_global_mean": 2.0, "replicated_global_mean_mean": 2.0,
            "replicated_global_mean_sd": 0.5, "observed_patient_mean_sd": 1.0,
            "replicated_patient_mean_sd_mean": 1.0, "observed_maximum_absolute_residual": 1.0,
            "replicated_maximum_absolute_residual_mean": 1.0,
            "probability_replicated_maximum_absolute_residual_at_least_observed": 0.5,
        },
    });
    let mut corruptions = vec![("/partial_pooling/1/interval_lower", json!(9.0))];
    corruptions.extend(OUT_OF_RANGE.map(|(pointer, value)| (pointer, json!(value))));
    rejects(
        "Student-t hierarchy",
        &result,
        |result: StudentTHierarchyWorkerResult| result.validate(&request, REQUEST),
        &corruptions,
    );
}

#[test]
fn gp_results_echo_the_observed_mean_and_sample_sd() {
    let request = AnisotropicGp3dWorkerRequest::new(
        AnisotropicGp3dSpec {
            mean_prior_mean: 0.0,
            mean_prior_sd: 1.0,
            amplitude_prior_sd: 1.0,
            length_scale_prior_sd_um: [1.0; 3],
            noise_prior_sd: 1.0,
            jitter: 1e-6,
            observations: (0..8_u8)
                .map(|index| AnisotropicGp3dObservation {
                    observation_id: format!("o-{index}"),
                    coordinates_um: [index % 2, index / 2 % 2, index / 4].map(f64::from),
                    value: f64::from(index),
                })
                .collect(),
            predictions: vec![AnisotropicGp3dPredictionCoordinate {
                prediction_id: "p".into(),
                coordinates_um: [0.5; 3],
            }],
        },
        sampling(),
        "lock".into(),
        "worker".into(),
        60,
    )
    .unwrap();
    let mut corruptions = vec![
        ("/posterior_predictive/observed_mean", json!(1000.0)),
        ("/posterior_predictive/observed_sd", json!(1000.0)),
    ];
    let observed_echo = corruptions.clone();
    corruptions.extend(OUT_OF_RANGE.map(|(pointer, value)| (pointer, json!(value))));
    rejects(
        "anisotropic 3-D GP",
        &json!({
            "format": "marklab.pymc_anisotropic_gp3d_worker_result", "version": 1,
            "backend": request.backend, "request_sha256": REQUEST, "fit_state": "complete",
            "sampling": sampled(),
            "posterior": {
                "mean": scalar(3.5), "amplitude": scalar(1.0), "length_scale_x_um": scalar(1.0),
                "length_scale_y_um": scalar(1.0), "length_scale_z_um": scalar(1.0),
                "noise_sd": scalar(1.0),
            },
            "predictions": [{
                "prediction_id": "p", "coordinates_um": [0.5, 0.5, 0.5], "mean": 3.5, "sd": 0.2,
                "interval_lower": 3.0, "interval_upper": 4.0,
            }],
            "diagnostics": diagnostics(),
            "posterior_predictive": {
                "observed_mean": 3.5, "replicated_mean": 3.5, "replicated_mean_sd": 0.5,
                "observed_sd": 6.0_f64.sqrt(), "replicated_sd_mean": 2.5,
            },
        }),
        |result: AnisotropicGp3dWorkerResult| result.validate(&request, REQUEST),
        &corruptions,
    );

    let request = VariationalGpWorkerRequest::new(
        VariationalGpSpec {
            mean_prior_mean: 0.0,
            mean_prior_sd: 5.0,
            amplitude_prior_sd: 2.0,
            length_scale_prior_sd_um: 5.0,
            noise_prior_sd: 1.0,
            jitter: 1e-6,
            inducing_points: 4,
            starts: 2,
            iterations: 1_000,
            learning_rate: 0.01,
            posterior_draws: 500,
            seed: 1,
            observations: (0..8_u8)
                .map(|index| GpObservation {
                    observation_id: format!("o-{index}"),
                    x_um: f64::from(index),
                    value: f64::from(index),
                })
                .collect(),
            predictions: vec![GpPredictionCoordinate {
                prediction_id: "p".into(),
                x_um: 0.5,
            }],
        },
        "lock".into(),
        "worker".into(),
        180,
    )
    .unwrap();
    let start = |index: u32| {
        json!({
            "start_index": index, "initial_elbo": -9.0, "final_elbo": -1.0,
            "tail_relative_change": 0.0, "finite": true,
        })
    };
    rejects(
        "variational GP",
        &json!({
            "format": "marklab.pymc_variational_gp_worker_result", "version": 1,
            "backend": request.backend, "request_sha256": REQUEST,
            "fit_state": "approximate_only",
            "posterior": {
                "mean": scalar(3.5), "amplitude": scalar(1.0), "length_scale_um": scalar(1.0),
                "noise_sd": scalar(1.0),
            },
            "inducing_locations_um": [1.0, 2.0, 3.0, 4.0],
            "predictions": [{
                "prediction_id": "p", "x_um": 0.5, "mean": 3.5, "sd": 0.2, "interval_lower": 3.0,
                "interval_upper": 4.0,
            }],
            "diagnostics": {
                "starts": [start(0), start(1)], "selected_start": 0, "all_finite": true,
                "prior_predictive_finite": true, "posterior_finite": true,
                "cross_start_prediction_rmse": 0.0, "gradient_norm_available": false,
                "importance_correction": "not_run",
            },
            "posterior_predictive": {
                "observed_mean": 3.5, "replicated_mean": 3.5, "observed_sd": 6.0_f64.sqrt(),
                "replicated_sd_mean": 2.5,
            },
        }),
        |result: VariationalGpWorkerResult| result.validate(&request, REQUEST),
        &observed_echo,
    );
}

#[test]
fn nonproportional_ordinal_results_need_a_positive_site_sd() {
    let patients = (0..32)
        .map(|index| OrdinalGroupSitePatientData {
            patient_id: format!("patient-{index}"),
            site_id: format!("site-{}", index / 4),
            group: ["reference", "comparison"][index / 2 % 2].into(),
            outcome_code: (index % 2) as u32,
        })
        .collect();
    let request = NonproportionalOrdinalGroupSiteWorkerRequest::new(
        NonproportionalOrdinalGroupSiteSpec {
            reference_group: "reference".into(),
            comparison_group: "comparison".into(),
            ordered_levels: vec!["low".into(), "high".into()],
            cutpoint_prior_sd: 2.0,
            site_intercept_sd_prior_sd: 1.0,
            patients,
        },
        sampling(),
        "0".repeat(64),
        "1".repeat(64),
        60,
    )
    .unwrap();
    let cutpoint = {
        let mut cutpoint = scalar(0.0);
        cutpoint["lower_level"] = json!("low");
        cutpoint["upper_level"] = json!("high");
        cutpoint
    };
    let levels = ["low", "high"];
    let mut corruptions = vec![(
        "/posterior/site_intercept_sd",
        json!({"mean": 0.0, "sd": 0.2, "interval_lower": 0.0, "interval_upper": 0.5}),
    )];
    corruptions.extend(OUT_OF_RANGE.map(|(pointer, value)| (pointer, json!(value))));
    rejects(
        "nonproportional ordinal",
        &json!({
            "format": "marklab.pymc_nonproportional_ordinal_group_site_worker_result", "version": 1,
            "backend": request.backend, "request_sha256": REQUEST, "fit_state": "complete",
            "sampling": sampled(),
            "posterior": {
                "reference_cutpoints": [cutpoint], "comparison_cutpoints": [cutpoint],
                "threshold_group_log_odds_effects": [
                    {"threshold_after_level": "low", "summary": scalar(0.0)},
                ],
                "site_intercept_sd": scalar(1.0),
                "sites": (0..8).map(|site| json!({
                    "site_id": format!("site-{site}"), "intercept": scalar(0.0),
                })).collect::<Vec<_>>(),
                "levels": levels.map(|level| json!({
                    "level": level, "reference_probability": scalar(0.5),
                    "comparison_probability": scalar(0.5),
                    "difference_comparison_minus_reference": scalar(0.0),
                })),
                "reference_expected_code": scalar(0.5), "comparison_expected_code": scalar(0.5),
            },
            "diagnostics": diagnostics(),
            "posterior_predictive": {"levels": levels.map(|level| json!({
                "level": level, "observed_reference_proportion": 0.5,
                "observed_comparison_proportion": 0.5,
                "replicated_reference_proportion_mean": 0.5,
                "replicated_comparison_proportion_mean": 0.5,
                "probability_absolute_replication_error_at_least_observed": 1.0,
            }))},
        }),
        |result: NonproportionalOrdinalGroupSiteWorkerResult| result.validate(&request, REQUEST),
        &corruptions,
    );
}

#[test]
fn scalar_agreement_treats_the_minimum_tolerance_as_a_bound_on_the_difference() {
    let estimate = |mean: f64, mcse_mean: f64| McseScalarSummary {
        mean,
        sd: 1.0,
        interval_lower: mean - 2.0,
        interval_upper: mean + 2.0,
        mcse_mean,
    };
    for (difference, mcse, passes) in [
        (0.1, 0.0, true),
        (0.3, 0.0, false),
        (0.3, 0.01, false),
        (0.3, 0.1, true),
        (0.5, 0.1, false),
    ] {
        let agreement = compare_scalar(&estimate(0.0, mcse), &estimate(difference, 0.0), 4.0, 0.1);
        assert_eq!(
            agreement.passes, passes,
            "difference {difference}, MCSE {mcse}"
        );
    }
}
