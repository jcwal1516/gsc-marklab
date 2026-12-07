use crate::{
    comparison::{
        margin_assessment::curve_margin_assessment,
        pooled_bin_difference::pooled_bin_difference_diagnostic,
    },
    prepost::{
        compare_marked_prepost, compare_marked_prepost_for_patient, compare_multimodal_prepost,
        compare_multimodal_prepost_for_patient, compare_multimodal_prepost_with_margin,
    },
    AnalysisSection, AnalysisStatus, AnisotropySummary, ComponentMode, ComponentModeSelection,
    CrossInteractionCurve, CrossInteractionPoint, CurveComparisonAvailability, FunctionalSummary,
    Interpretation, InterpretationClass, MarkPairCovariancePoint, MarkedPatternResult,
    MultimodalResult, MultiscaleResidualSummary, NeighborhoodTerritory, PatientId, PrimaryEndpoint,
    PrimaryEndpointKind, QcSummary, ResolvedComponentMode, ScaleEnergyPoint, SpectrumNullModel,
    SpectrumPoint, SpectrumSummary, StatusFlag, WindowSummary,
};

fn minimal_analysis_result(case_id: &str, timepoint: &str) -> MarkedPatternResult {
    MarkedPatternResult {
        case_id: case_id.into(),
        timepoint: timepoint.into(),
        protein: "MSH6".into(),
        mark_label: "marked".into(),
        status: AnalysisStatus::Ok,
        status_flags: Vec::new(),
        n_cells: 4,
        n_marked: 2,
        p_hat: 0.5,
        window: WindowSummary {
            area_um2: 100.0,
            analysis_effective_length_um: 10.0,
            d_nn_mean_um: 1.0,
        },
        qc: QcSummary::default(),
        primary_endpoint: PrimaryEndpoint {
            name: PrimaryEndpointKind::LowKExcess,
            value: AnalysisSection::available(1.0),
            p_value: AnalysisSection::available(1.0),
            null: SpectrumNullModel::FixedPositionRandomLabeling,
        },
        spectrum: AnalysisSection::available(SpectrumSummary {
            max_interpretable_scale_um: 10.0,
            k_min: Some(1.0),
            k_max: Some(2.0),
            n_k_modes: 2,
            n_shells: 2,
            n_permutations: 19,
            spectral_curve_test: AnalysisSection::available(FunctionalSummary {
                p_global: Some(1.0),
                erl_depth: Some(1.0),
                n_permutations: 19,
            }),
            xi_um: Some(10.0),
            xi_stability_interval_um: Some([8.0, 12.0]),
            xi_resolution: None,
            low_k_excess: 1.0,
            low_k_excess_p_value: Some(1.0),
            alpha: Some(0.0),
            xi_um_p_value: Some(1.0),
            alpha_p_value: Some(1.0),
        }),
        spectrum_null_sensitivity: AnalysisSection::NotApplicable,
        spectrum_curve: Vec::new(),
        mark_pair_covariance: AnalysisSection::available(FunctionalSummary::default()),
        mark_pair_covariance_curve: Vec::new(),
        anisotropy: AnalysisSection::available(AnisotropySummary {
            index: 1.0,
            theta_deg: None,
            p_value: Some(1.0),
        }),
        multiscale_residual: AnalysisSection::available(MultiscaleResidualSummary {
            local_difference_energy_fraction: 0.0,
            residual_energy_fraction: 0.0,
            block_mean_variance_fraction: 0.0,
            block_mean_to_local_difference_ratio: None,
            territory_count: 0,
            block_mean_variance_fraction_p_value: AnalysisSection::available(1.0),
            territory_count_p_value: AnalysisSection::available(1.0),
        }),
        scale_energy: AnalysisSection::available(FunctionalSummary::default()),
        scale_energy_curve: Vec::<ScaleEnergyPoint>::new(),
        residual_territories: AnalysisSection::available(Vec::new()),
        component_mode_selection: ComponentModeSelection {
            requested: ComponentMode::Pooled,
            selected: ResolvedComponentMode::Pooled,
            reason: "test fixture".into(),
        },
        component_results: AnalysisSection::available(Vec::new()),
        diagnostics: AnalysisSection::Disabled,
        timings: Vec::new(),
        interpretation: Interpretation {
            class: InterpretationClass::RandomLike,
            text: "No unsafe biological mechanism claim.".into(),
        },
    }
}

fn multimodal_result(timepoint: &str, territories: Vec<NeighborhoodTerritory>) -> MultimodalResult {
    MultimodalResult {
        case_id: "case1".into(),
        timepoint: timepoint.into(),
        protein: "MSH6".into(),
        status: AnalysisStatus::Ok,
        registration: AnalysisSection::NotApplicable,
        fused_cell_summary: AnalysisSection::NotApplicable,
        fused_cells: Vec::new(),
        neighborhood_enrichment: AnalysisSection::NotApplicable,
        cross_interaction_curves: AnalysisSection::available(Vec::new()),
        neighborhood_territories: AnalysisSection::available(territories),
        territory_profiles: AnalysisSection::NotApplicable,
        territory_comparisons: AnalysisSection::NotApplicable,
        diagnostics: AnalysisSection::Disabled,
        timings: Vec::new(),
        interpretation: Interpretation {
            class: InterpretationClass::MultimodalSummary,
            text: "test fixture".into(),
        },
    }
}

fn neighborhood_territory(center_x_um: f64, cluster_id: u32) -> NeighborhoodTerritory {
    NeighborhoodTerritory {
        center_x_um,
        center_y_um: 0.0,
        radius_um: 10.0,
        supporting_abnormal_cells: 2,
        cluster_id,
    }
}

#[test]
fn multimodal_prepost_service_uses_only_multimodal_endpoints() {
    let pre = multimodal_result(
        "pre",
        vec![NeighborhoodTerritory {
            center_x_um: 0.0,
            center_y_um: 0.0,
            radius_um: 10.0,
            supporting_abnormal_cells: 2,
            cluster_id: 0,
        }],
    );
    let mut post_territories = pre
        .neighborhood_territories
        .value()
        .expect("pre territories")
        .clone();
    post_territories.push(NeighborhoodTerritory {
        center_x_um: 50.0,
        center_y_um: 0.0,
        radius_um: 8.0,
        supporting_abnormal_cells: 3,
        cluster_id: 1,
    });
    let post = multimodal_result("post", post_territories);

    let comparison = compare_multimodal_prepost(&pre, &post);

    assert_eq!(comparison.delta_territory_count.value(), Some(&1));
    assert!(matches!(
        comparison.delta_xi_um,
        AnalysisSection::NotApplicable
    ));
    assert!(matches!(
        comparison.delta_low_k_excess,
        AnalysisSection::NotApplicable
    ));
    assert!(comparison.status_flags.is_empty());
}

#[test]
fn pooled_bin_difference_and_margin_assessment_have_distinct_interpretations() {
    let pre = [1.0, 1.1, 0.9];
    let post = [1.01, 1.09, 0.91];

    let difference =
        pooled_bin_difference_diagnostic("spectrum", &pre, &post, 19, 123).expect("difference");
    let margin_assessment =
        curve_margin_assessment("spectrum", &pre, &post, Some(0.2)).expect("margin assessment");

    assert!(difference.pooled_bin_p_value.is_some());
    assert_eq!(margin_assessment.within_margin, Some(true));
    assert!(!difference.interpretation.contains("same"));
}

#[test]
fn curve_margin_assessment_has_no_equivalence_p_value() {
    let result = curve_margin_assessment("spectrum", &[1.0, 2.0], &[1.0, 2.1], Some(0.2))
        .expect("margin assessment");
    let value = serde_json::to_value(result).expect("comparison json");

    assert_eq!(value["margin"], 0.2);
    assert_eq!(value["within_margin"], true);
    assert!(value.get("equivalence_margin").is_none());
    assert!(value.get("p_equivalence").is_none());
    assert!(value.get("equivalent").is_none());
}

#[test]
fn multimodal_prepost_applies_prespecified_descriptive_margin() {
    let mut pre = multimodal_result("pre", Vec::new());
    let mut post = multimodal_result("post", Vec::new());
    let curve = CrossInteractionCurve {
        label_a: "lymphocyte".into(),
        label_b: "mmr_abnormal".into(),
        points: vec![CrossInteractionPoint {
            r_min_um: 0.0,
            r_max_um: 10.0,
            value: Some(3.0),
            inference_eligible: true,
            lower_global_envelope: Some(0.0),
            upper_global_envelope: Some(4.0),
            count: 3,
        }],
        p_global: Some(0.25),
    };
    pre.cross_interaction_curves = AnalysisSection::available(vec![curve.clone()]);
    post.cross_interaction_curves = AnalysisSection::available(vec![curve]);

    let comparison = compare_multimodal_prepost_with_margin(&pre, &post, Some(0.15));
    let margin = comparison
        .curve_comparisons
        .iter()
        .find(|comparison| comparison.method == crate::CurveComparisonMethod::DescriptiveMargin)
        .expect("descriptive comparison");

    assert_eq!(margin.margin, Some(0.15));
    assert_eq!(margin.within_margin, Some(true));
}

const DECLARED_SENTENCE: &str =
    " The pair is declared by the caller: both sections sample the same lesion of patient patient_001.";

#[test]
fn declared_patient_replaces_only_the_case_id_match() {
    let pre = minimal_analysis_result("biopsy_001", "pre");
    let post = minimal_analysis_result("resection_002", "post");
    let patient = PatientId::new("patient_001").expect("patient ID");

    let undeclared = compare_marked_prepost(&pre, &post);
    assert_eq!(
        undeclared.status_flags,
        [StatusFlag::PrePostNotAnatomicallyComparable]
    );
    assert_eq!(undeclared.declared_patient_id, None);
    let json = serde_json::to_value(&undeclared).expect("comparison json");
    assert!(json.get("declared_patient_id").is_none());

    let declared = compare_marked_prepost_for_patient(&pre, &post, &patient);
    assert!(declared.status_flags.is_empty());
    assert_eq!(declared.declared_patient_id.as_deref(), Some("patient_001"));
    assert!(declared.interpretation_text.ends_with(DECLARED_SENTENCE));

    let mut other_protein = post.clone();
    other_protein.protein = "MLH1".into();
    let mismatched = compare_marked_prepost_for_patient(&pre, &other_protein, &patient);
    assert_eq!(
        mismatched.status_flags,
        [StatusFlag::PrePostNotAnatomicallyComparable]
    );
    assert_eq!(
        mismatched.declared_patient_id.as_deref(),
        Some("patient_001")
    );
    assert_eq!(
        mismatched.interpretation_text,
        undeclared.interpretation_text
    );
}

#[test]
fn multimodal_declared_patient_pair_is_comparable_across_case_ids() {
    let pre = multimodal_result("pre", Vec::new());
    let mut post = multimodal_result("post", Vec::new());
    post.case_id = "case2".into();
    let patient = PatientId::new("patient_001").expect("patient ID");

    assert_eq!(
        compare_multimodal_prepost(&pre, &post).status_flags,
        [StatusFlag::PrePostNotAnatomicallyComparable]
    );
    let declared = compare_multimodal_prepost_for_patient(&pre, &post, None, &patient);
    assert!(declared.status_flags.is_empty());
    assert_eq!(declared.declared_patient_id.as_deref(), Some("patient_001"));
    assert!(declared.interpretation_text.ends_with(DECLARED_SENTENCE));
}

#[test]
fn pooled_bin_difference_uses_diagnostic_schema() {
    let result = pooled_bin_difference_diagnostic("spectrum", &[1.0, 2.0], &[1.0, 2.5], 19, 123)
        .expect("pooled-bin diagnostic");
    let value = serde_json::to_value(result).expect("comparison json");

    assert!(value["pooled_bin_p_value"].is_number());
    assert_eq!(value["method"], "pooled_bin_permutation");
    assert!(value.get("p_difference").is_none());
}

#[test]
fn prepost_result_includes_curve_comparisons_when_curves_exist() {
    let mut pre = minimal_analysis_result("case1", "pre");
    let mut post = minimal_analysis_result("case1", "post");

    pre.spectrum_curve = vec![
        SpectrumPoint {
            k: 1.0,
            observed_power: 1.0,
            median_permutation_power: 1.0,
            whitened_power: 1.0,
            inference_eligible: true,
            lower_global_envelope: Some(0.8),
            upper_global_envelope: Some(1.2),
        },
        SpectrumPoint {
            k: 2.0,
            observed_power: 1.1,
            median_permutation_power: 1.0,
            whitened_power: 1.1,
            inference_eligible: true,
            lower_global_envelope: Some(0.8),
            upper_global_envelope: Some(1.2),
        },
    ];
    post.spectrum_curve = pre.spectrum_curve.clone();
    post.spectrum_curve[1].whitened_power = 1.12;

    pre.mark_pair_covariance_curve = vec![MarkPairCovariancePoint {
        r_min_um: 0.0,
        r_max_um: 10.0,
        covariance: Some(0.1),
        inference_eligible: true,
        lower_global_envelope: Some(0.0),
        upper_global_envelope: Some(0.2),
        pair_count: 10,
    }];
    pre.mark_pair_covariance
        .value_mut()
        .expect("mark-pair covariance")
        .n_permutations = 7;
    post.mark_pair_covariance_curve = vec![MarkPairCovariancePoint {
        r_min_um: 0.0,
        r_max_um: 10.0,
        covariance: Some(0.11),
        inference_eligible: true,
        lower_global_envelope: Some(0.0),
        upper_global_envelope: Some(0.2),
        pair_count: 10,
    }];
    post.mark_pair_covariance
        .value_mut()
        .expect("mark-pair covariance")
        .n_permutations = 7;

    let delta = compare_marked_prepost(&pre, &post);
    assert!(!delta.curve_comparisons.is_empty());
    for comparison_name in ["spectrum", "mark_pair_covariance"] {
        let comparison_tests: Vec<_> = delta
            .curve_comparisons
            .iter()
            .filter(|test| test.comparison_name == comparison_name)
            .collect();
        assert_eq!(
            comparison_tests.len(),
            2,
            "{comparison_name} should emit difference-diagnostic and margin-assessment rows"
        );
        assert!(comparison_tests
            .iter()
            .any(|test| test.pooled_bin_p_value.is_some()));
        assert!(comparison_tests.iter().any(|test| {
            test.pooled_bin_p_value.is_none()
                && test.margin.is_none()
                && test.within_margin.is_none()
                && test
                    .interpretation
                    .contains("unavailable without a prespecified descriptive margin")
        }));
    }
}

#[test]
fn prepost_result_includes_multimodal_cross_interaction_tests_and_territory_delta() {
    let mut pre = multimodal_result("pre", vec![neighborhood_territory(0.0, 0)]);
    let mut post = multimodal_result(
        "post",
        vec![
            neighborhood_territory(0.0, 0),
            neighborhood_territory(50.0, 1),
        ],
    );

    pre.cross_interaction_curves = AnalysisSection::available(vec![CrossInteractionCurve {
        label_a: "mmr_abnormal".into(),
        label_b: "lymphocyte".into(),
        points: vec![
            CrossInteractionPoint {
                r_min_um: 0.0,
                r_max_um: 10.0,
                value: Some(2.0),
                inference_eligible: true,
                lower_global_envelope: Some(0.0),
                upper_global_envelope: Some(3.0),
                count: 2,
            },
            CrossInteractionPoint {
                r_min_um: 10.0,
                r_max_um: 20.0,
                value: Some(1.0),
                inference_eligible: true,
                lower_global_envelope: Some(0.0),
                upper_global_envelope: Some(3.0),
                count: 1,
            },
        ],
        p_global: Some(0.5),
    }]);
    post.cross_interaction_curves = AnalysisSection::available(vec![CrossInteractionCurve {
        label_a: "mmr_abnormal".into(),
        label_b: "lymphocyte".into(),
        points: vec![
            CrossInteractionPoint {
                r_min_um: 0.0,
                r_max_um: 10.0,
                value: Some(3.0),
                inference_eligible: true,
                lower_global_envelope: Some(0.0),
                upper_global_envelope: Some(4.0),
                count: 3,
            },
            CrossInteractionPoint {
                r_min_um: 10.0,
                r_max_um: 20.0,
                value: Some(1.0),
                inference_eligible: true,
                lower_global_envelope: Some(0.0),
                upper_global_envelope: Some(3.0),
                count: 1,
            },
        ],
        p_global: Some(0.25),
    }]);
    let delta = compare_multimodal_prepost(&pre, &post);

    assert_eq!(delta.delta_territory_count.value(), Some(&1));
    let cross_tests: Vec<_> = delta
        .curve_comparisons
        .iter()
        .filter(|test| test.comparison_name == "cross_interaction:mmr_abnormal/lymphocyte")
        .collect();
    assert_eq!(cross_tests.len(), 2);
    assert!(cross_tests
        .iter()
        .any(|test| test.pooled_bin_p_value.is_some()));
}

#[test]
fn prepost_curve_comparisons_surface_absent_curves_as_diagnostics() {
    let pre = minimal_analysis_result("case1", "pre");
    let post = minimal_analysis_result("case1", "post");

    let delta = compare_marked_prepost(&pre, &post);

    for comparison_name in ["spectrum", "mark_pair_covariance"] {
        let comparison_tests: Vec<_> = delta
            .curve_comparisons
            .iter()
            .filter(|test| test.comparison_name == comparison_name)
            .collect();
        assert_eq!(
            comparison_tests.len(),
            1,
            "{comparison_name} should emit one absent-curve diagnostic"
        );
        let diagnostic = comparison_tests[0];
        assert_eq!(
            diagnostic.availability,
            CurveComparisonAvailability::InsufficientData
        );
        assert_eq!(diagnostic.statistic, None);
        assert!(diagnostic.unavailable_reason.is_some());
        assert_eq!(diagnostic.metric, "curve_availability");
        assert!(diagnostic.pooled_bin_p_value.is_none());
        assert!(diagnostic.margin.is_none());
        assert!(diagnostic.within_margin.is_none());
        let encoded = serde_json::to_value(diagnostic).expect("diagnostic JSON");
        assert_eq!(encoded["availability"], "insufficient_data");
        assert!(encoded["statistic"].is_null());
        assert!(encoded["unavailable_reason"].is_string());
        assert!(diagnostic.interpretation.contains("absent"));
    }
}

#[test]
fn mark_pair_covariance_difference_uses_mark_pair_covariance_permutation_count() {
    let mut pre = minimal_analysis_result("case1", "pre");
    let mut post = minimal_analysis_result("case1", "post");

    pre.spectrum.value_mut().expect("spectrum").n_permutations = 19;
    post.spectrum.value_mut().expect("spectrum").n_permutations = 19;
    pre.mark_pair_covariance
        .value_mut()
        .expect("mark-pair covariance")
        .n_permutations = 0;
    post.mark_pair_covariance
        .value_mut()
        .expect("mark-pair covariance")
        .n_permutations = 0;

    pre.mark_pair_covariance_curve = vec![MarkPairCovariancePoint {
        r_min_um: 0.0,
        r_max_um: 10.0,
        covariance: Some(0.1),
        inference_eligible: true,
        lower_global_envelope: Some(0.0),
        upper_global_envelope: Some(0.2),
        pair_count: 10,
    }];
    post.mark_pair_covariance_curve = vec![MarkPairCovariancePoint {
        r_min_um: 0.0,
        r_max_um: 10.0,
        covariance: Some(0.2),
        inference_eligible: true,
        lower_global_envelope: Some(0.0),
        upper_global_envelope: Some(0.2),
        pair_count: 10,
    }];

    let delta = compare_marked_prepost(&pre, &post);
    let pair_tests: Vec<_> = delta
        .curve_comparisons
        .iter()
        .filter(|test| test.comparison_name == "mark_pair_covariance")
        .collect();

    assert_eq!(pair_tests.len(), 2);
    assert!(pair_tests.iter().any(|test| {
        test.availability == CurveComparisonAvailability::InsufficientData
            && test.statistic.is_none()
            && test.pooled_bin_p_value.is_none()
            && test
                .interpretation
                .contains("permutations must be greater than zero")
    }));
    assert!(pair_tests.iter().any(|test| {
        test.pooled_bin_p_value.is_none()
            && test.margin.is_none()
            && test.within_margin.is_none()
            && test
                .interpretation
                .contains("unavailable without a prespecified descriptive margin")
    }));
}

#[test]
fn prepost_curve_comparisons_surface_unaligned_axis_diagnostics() {
    let mut pre = minimal_analysis_result("case1", "pre");
    let mut post = minimal_analysis_result("case1", "post");

    pre.spectrum_curve = vec![
        SpectrumPoint {
            k: 1.0,
            observed_power: 1.0,
            median_permutation_power: 1.0,
            whitened_power: 1.0,
            inference_eligible: true,
            lower_global_envelope: Some(0.8),
            upper_global_envelope: Some(1.2),
        },
        SpectrumPoint {
            k: 2.0,
            observed_power: 1.1,
            median_permutation_power: 1.0,
            whitened_power: 1.1,
            inference_eligible: true,
            lower_global_envelope: Some(0.8),
            upper_global_envelope: Some(1.2),
        },
    ];
    post.spectrum_curve = vec![
        SpectrumPoint {
            k: 1.0,
            observed_power: 1.0,
            median_permutation_power: 1.0,
            whitened_power: 1.0,
            inference_eligible: true,
            lower_global_envelope: Some(0.8),
            upper_global_envelope: Some(1.2),
        },
        SpectrumPoint {
            k: 3.0,
            observed_power: 1.1,
            median_permutation_power: 1.0,
            whitened_power: 1.1,
            inference_eligible: true,
            lower_global_envelope: Some(0.8),
            upper_global_envelope: Some(1.2),
        },
    ];

    pre.mark_pair_covariance_curve = vec![MarkPairCovariancePoint {
        r_min_um: 0.0,
        r_max_um: 10.0,
        covariance: Some(0.1),
        inference_eligible: true,
        lower_global_envelope: Some(0.0),
        upper_global_envelope: Some(0.2),
        pair_count: 10,
    }];
    post.mark_pair_covariance_curve = vec![MarkPairCovariancePoint {
        r_min_um: 5.0,
        r_max_um: 15.0,
        covariance: Some(0.11),
        inference_eligible: true,
        lower_global_envelope: Some(0.0),
        upper_global_envelope: Some(0.2),
        pair_count: 10,
    }];

    let delta = compare_marked_prepost(&pre, &post);

    for comparison_name in ["spectrum", "mark_pair_covariance"] {
        let comparison_tests: Vec<_> = delta
            .curve_comparisons
            .iter()
            .filter(|test| test.comparison_name == comparison_name)
            .collect();
        assert_eq!(
            comparison_tests.len(),
            1,
            "{comparison_name} should emit one unaligned-axis diagnostic"
        );
        let diagnostic = comparison_tests[0];
        assert_eq!(
            diagnostic.availability,
            CurveComparisonAvailability::InsufficientData
        );
        assert_eq!(diagnostic.statistic, None);
        assert!(diagnostic.pooled_bin_p_value.is_none());
        assert!(diagnostic.margin.is_none());
        assert!(diagnostic.within_margin.is_none());
        assert!(diagnostic.interpretation.contains("axis"));
    }
}

#[test]
fn remediation_prepost_axes_accept_harmless_float_reconstruction() {
    let mut pre = minimal_analysis_result("case1", "pre");
    let mut post = minimal_analysis_result("case1", "post");
    pre.spectrum_curve = vec![SpectrumPoint {
        k: 0.1 + 0.2,
        observed_power: 1.0,
        median_permutation_power: 1.0,
        whitened_power: 1.0,
        inference_eligible: true,
        lower_global_envelope: Some(0.8),
        upper_global_envelope: Some(1.2),
    }];
    post.spectrum_curve = vec![SpectrumPoint {
        k: 0.3,
        observed_power: 1.0,
        median_permutation_power: 1.0,
        whitened_power: 1.01,
        inference_eligible: true,
        lower_global_envelope: Some(0.8),
        upper_global_envelope: Some(1.2),
    }];
    pre.mark_pair_covariance
        .value_mut()
        .expect("mark-pair covariance")
        .n_permutations = 19;
    post.mark_pair_covariance
        .value_mut()
        .expect("mark-pair covariance")
        .n_permutations = 19;
    pre.mark_pair_covariance_curve = vec![MarkPairCovariancePoint {
        r_min_um: 0.1 + 0.2,
        r_max_um: 0.2 + 0.2,
        covariance: Some(0.1),
        inference_eligible: true,
        lower_global_envelope: Some(0.0),
        upper_global_envelope: Some(0.2),
        pair_count: 1,
    }];
    post.mark_pair_covariance_curve = vec![MarkPairCovariancePoint {
        r_min_um: 0.3,
        r_max_um: 0.4,
        covariance: Some(0.11),
        ..pre.mark_pair_covariance_curve[0].clone()
    }];
    let delta = compare_marked_prepost(&pre, &post);
    for comparison_name in ["spectrum", "mark_pair_covariance"] {
        let comparison_tests = delta
            .curve_comparisons
            .iter()
            .filter(|test| test.comparison_name == comparison_name)
            .collect::<Vec<_>>();

        assert_eq!(
            comparison_tests.len(),
            2,
            "matching reconstructed axes should run difference and margin diagnostics: {comparison_tests:?}"
        );
        assert!(comparison_tests
            .iter()
            .all(|test| !test.interpretation.contains("axis")));
    }
}

#[test]
fn multimodal_prepost_axes_accept_harmless_float_reconstruction() {
    let mut pre = multimodal_result("pre", Vec::new());
    let mut post = multimodal_result("post", Vec::new());
    pre.cross_interaction_curves = AnalysisSection::available(vec![CrossInteractionCurve {
        label_a: "mmr_abnormal".into(),
        label_b: "lymphocyte".into(),
        points: vec![CrossInteractionPoint {
            r_min_um: 0.1 + 0.2,
            r_max_um: 0.2 + 0.2,
            value: Some(2.0),
            inference_eligible: true,
            lower_global_envelope: Some(1.0),
            upper_global_envelope: Some(3.0),
            count: 2,
        }],
        p_global: Some(0.5),
    }]);
    post.cross_interaction_curves = AnalysisSection::available(vec![CrossInteractionCurve {
        label_a: "mmr_abnormal".into(),
        label_b: "lymphocyte".into(),
        points: vec![CrossInteractionPoint {
            r_min_um: 0.3,
            r_max_um: 0.4,
            value: Some(2.1),
            ..pre
                .cross_interaction_curves
                .value()
                .expect("cross interaction")[0]
                .points[0]
                .clone()
        }],
        p_global: Some(0.5),
    }]);

    let delta = compare_multimodal_prepost(&pre, &post);
    let comparison_tests = delta
        .curve_comparisons
        .iter()
        .filter(|test| test.comparison_name == "cross_interaction:mmr_abnormal/lymphocyte")
        .collect::<Vec<_>>();

    assert_eq!(comparison_tests.len(), 2);
    assert!(comparison_tests
        .iter()
        .all(|test| !test.interpretation.contains("axis")));
}

#[test]
fn prepost_axes_reject_material_numeric_differences() {
    let mut pre = minimal_analysis_result("case1", "pre");
    let mut post = minimal_analysis_result("case1", "post");
    pre.spectrum_curve = vec![SpectrumPoint {
        k: 0.3,
        observed_power: 1.0,
        median_permutation_power: 1.0,
        whitened_power: 1.0,
        inference_eligible: true,
        lower_global_envelope: Some(0.8),
        upper_global_envelope: Some(1.2),
    }];
    post.spectrum_curve = vec![SpectrumPoint {
        k: 0.3 + 1e-8,
        whitened_power: 1.01,
        ..pre.spectrum_curve[0].clone()
    }];

    let delta = compare_marked_prepost(&pre, &post);
    let spectrum_tests = delta
        .curve_comparisons
        .iter()
        .filter(|test| test.comparison_name == "spectrum")
        .collect::<Vec<_>>();

    assert_eq!(spectrum_tests.len(), 1);
    assert_eq!(
        spectrum_tests[0].availability,
        CurveComparisonAvailability::InsufficientData
    );
    assert!(spectrum_tests[0]
        .unavailable_reason
        .as_deref()
        .is_some_and(|reason| reason.contains("axis differs")));
}
