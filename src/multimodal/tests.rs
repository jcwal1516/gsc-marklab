use crate::{
    geom::spatial_index::{index_build_call_count, reset_index_build_call_count},
    multimodal::{
        cells::{AnalysisMetadata, CellSection, FusedCell, HeCell, IhcCell},
        fusion::{fuse_registered_cells, FusionMeta},
        labels::{
            primary_label, primary_label_encoding_build_call_count,
            reset_primary_label_encoding_build_call_count, PrimaryLabelEncoding,
        },
        load_he_cell_table_csv, load_ihc_cell_table_csv, MultimodalEngine, MultimodalInput,
    },
    neighborhood::{
        cross_curves::{
            cross_interaction_plan_build_call_count, reset_cross_interaction_plan_build_call_count,
        },
        graph::{graph_build_call_count, reset_graph_build_call_count},
    },
    registration::{
        landmarks::LandmarkPair,
        transform::{reset_transform_fit_call_count, transform_fit_call_count, Transform2D},
    },
    AnalysisConfig, NeighborhoodNullModel, RegistrationTransform,
};

#[test]
fn application_builds_transform_once() {
    reset_transform_fit_call_count();

    let run = multimodal_engine()
        .analyze_run(&multimodal_input())
        .expect("multimodal run");

    assert_eq!(transform_fit_call_count(), 1);
    assert_eq!(run.transform.transform_type, crate::TransformKind::Rigid);
}

#[test]
fn application_builds_graph_once() {
    reset_graph_build_call_count();

    let run = multimodal_engine()
        .analyze_run(&multimodal_input())
        .expect("multimodal run");

    assert_eq!(graph_build_call_count(), 1);
    assert_eq!(run.graph.n_nodes, run.result.fused_cells.len());
}

#[test]
fn application_builds_spatial_index_once() {
    reset_index_build_call_count();

    multimodal_engine()
        .analyze_run(&multimodal_input())
        .expect("multimodal run");

    assert_eq!(index_build_call_count(), 1);
}

#[test]
fn application_builds_cross_interaction_plan_once() {
    reset_cross_interaction_plan_build_call_count();

    multimodal_engine()
        .analyze_run(&multimodal_input())
        .expect("multimodal run");

    assert_eq!(cross_interaction_plan_build_call_count(), 1);
}

#[test]
fn application_builds_primary_label_encoding_once() {
    reset_primary_label_encoding_build_call_count();

    multimodal_engine()
        .analyze_run(&multimodal_input())
        .expect("multimodal run");

    assert_eq!(primary_label_encoding_build_call_count(), 1);
}

#[test]
fn all_configured_null_models_are_present_in_the_application_run() {
    let run = multimodal_engine()
        .analyze_run(&multimodal_input())
        .expect("multimodal run");

    assert_eq!(
        run.null_model_sensitivity
            .iter()
            .map(|result| result.null_model)
            .collect::<Vec<_>>(),
        vec![
            NeighborhoodNullModel::SourceSection,
            NeighborhoodNullModel::SourceSectionDensity,
            NeighborhoodNullModel::SourceSectionCellClass,
            NeighborhoodNullModel::SourceSectionRegistrationQc,
        ]
    );
    assert_eq!(
        &run.null_model_sensitivity[0].results,
        run.result
            .neighborhood_enrichment
            .value()
            .expect("primary enrichment")
    );
}

#[test]
fn multimodal_telemetry_populates_every_application_stage_in_order() {
    let run = multimodal_engine()
        .analyze_run(&multimodal_input())
        .expect("multimodal run");
    let names = run
        .result
        .timings
        .iter()
        .map(|stage| stage.stage_name.as_str())
        .collect::<Vec<_>>();

    assert_eq!(
        names,
        vec![
            "validate_input",
            "registration_fit",
            "registration_qc",
            "fusion",
            "label_encoding",
            "spatial_index",
            "graph",
            "artifact_projections",
            "enrichment_primary",
            "enrichment_null_source_section",
            "enrichment_null_source_section_density",
            "enrichment_null_source_section_cell_class",
            "enrichment_null_source_section_registration_qc",
            "cross_interaction_curves",
            "territory_detection",
            "territory_profiles",
            "territory_comparison",
            "diagnostics",
            "result_assembly",
        ]
    );
    assert!(run.result.timings.iter().all(|stage| {
        stage.wall_ms.is_finite()
            && stage.wall_ms >= 0.0
            && stage.cpu_threads == 1
            && stage.n_cells == 4
            && stage.n_marked == 1
            && stage.n_k_modes == 0
            && stage.n_permutations == 39
            && stage.estimated_peak_memory_mib.is_finite()
            && stage.estimated_peak_memory_mib > 0.0
    }));
}

#[test]
fn multimodal_memory_budget_rejects_projected_retained_storage_before_analysis() {
    let mut config = AnalysisConfig::default();
    config.registration.transform = RegistrationTransform::Rigid;
    config.registration.min_landmarks = 2;
    config.permutation.stratified = false;
    config.permutation.b = 39;
    config.performance.memory_budget_mib = 1;
    let engine = MultimodalEngine::new(config).expect("engine");
    let mut input = multimodal_input();
    input.he_cells = (0..8_000)
        .map(|index| HeCell {
            cell_id: format!("he-{index}"),
            x_um: index as f64,
            y_um: 0.0,
            cell_type: Some("lymphocyte".into()),
            cell_type_probability: Some(0.9),
        })
        .collect();
    input.ihc_cells.clear();

    let error = engine
        .analyze_run(&input)
        .expect_err("one MiB cannot retain input and projected fused cells");

    assert!(error.to_string().contains("memory budget"));
    assert!(error.to_string().contains("fused"));
}

#[test]
fn multimodal_memory_telemetry_never_exceeds_the_enforced_budget() {
    let mut config = AnalysisConfig::default();
    config.registration.transform = RegistrationTransform::Rigid;
    config.registration.min_landmarks = 2;
    config.permutation.stratified = false;
    config.permutation.b = 39;
    config.performance.memory_budget_mib = 2;
    let run = MultimodalEngine::new(config)
        .expect("engine")
        .analyze_run(&multimodal_input())
        .expect("run within budget");

    assert!(run
        .result
        .timings
        .iter()
        .all(|stage| stage.estimated_peak_memory_mib <= 2.0));
}

#[test]
fn multimodal_memory_budget_caps_dense_territory_neighborhoods() {
    let mut config = AnalysisConfig::default();
    config.registration.transform = RegistrationTransform::Rigid;
    config.registration.min_landmarks = 2;
    config.permutation.stratified = false;
    config.permutation.b = 39;
    config.performance.memory_budget_mib = 1;
    config.neighborhood.radius_um = 0.001;
    config.neighborhood.k_nearest = 0;
    config.neighborhood.territory_eps_um = 10.0;
    config.neighborhood.territory_min_cells = 2;
    let engine = MultimodalEngine::new(config).expect("engine");
    let mut input = multimodal_input();
    input.he_cells.clear();
    input.ihc_cells = (0..300)
        .map(|index| IhcCell {
            cell_id: format!("ihc-{index}"),
            x_um: index as f64 * 0.01,
            y_um: 0.0,
            mmr_mark: Some(1),
            mmr_probability: Some(0.99),
        })
        .collect();

    let error = engine
        .analyze_run(&input)
        .expect_err("dense territory neighborhoods must honor the budget");

    assert!(error.to_string().contains("territory neighborhood"));
    assert!(error.to_string().contains("memory budget"));
}

#[test]
fn multimodal_config_defaults_are_conservative() {
    let config = AnalysisConfig::default();
    assert!(config.registration.enabled);
    assert_eq!(config.registration.transform, RegistrationTransform::Affine);
    assert_eq!(config.registration.min_landmarks, 6);
    assert_eq!(config.registration.max_rmse_um, 25.0);
    assert_eq!(config.registration.claim_distance_multiplier, 2.0);

    assert!(config.neighborhood.enabled);
    assert_eq!(config.neighborhood.radius_um, 50.0);
    assert_eq!(config.neighborhood.k_nearest, 8);
    assert!(config.comparison.margins.territory_profile.is_none());
    assert!(!config.diagnostics.beta_posterior_groups);
    assert!(!config.diagnostics.graph_smoothing);
}

#[test]
fn he_csv_requires_cell_type_and_accepts_probability() {
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("he.csv");
    std::fs::write(
        &path,
        "cell_id,x_um,y_um,cell_type,cell_type_probability\nh1,1.0,2.0,lymphocyte,0.91\n",
    )
    .expect("write");

    let cells = load_he_cell_table_csv(&path).expect("he cells");
    assert_eq!(cells.len(), 1);
    assert_eq!(cells[0].cell_id, "h1");
    assert_eq!(cells[0].cell_type.as_deref(), Some("lymphocyte"));
    assert_eq!(cells[0].cell_type_probability, Some(0.91));
}

#[test]
fn he_csv_rejects_blank_cell_id() {
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("he_blank_id.csv");
    std::fs::write(
        &path,
        "cell_id,x_um,y_um,cell_type,cell_type_probability\n,1.0,2.0,lymphocyte,0.91\n",
    )
    .expect("write");

    let err = load_he_cell_table_csv(&path).expect_err("blank cell_id should fail");
    assert!(err.to_string().contains(
        "cell_id must be a nonempty identifier of at most 255 bytes without surrounding \
         whitespace or control characters"
    ));
}

#[test]
fn he_csv_rejects_whitespace_only_cell_type() {
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("he_blank_type.csv");
    std::fs::write(
        &path,
        "cell_id,x_um,y_um,cell_type,cell_type_probability\nh1,1.0,2.0,   ,0.91\n",
    )
    .expect("write");

    let err = load_he_cell_table_csv(&path).expect_err("blank cell_type should fail");
    assert!(err.to_string().contains("H&E cell_type is required"));
}

#[test]
fn library_input_rejects_a_padded_cell_type_instead_of_trimming_it() {
    let mut input = multimodal_input();
    input.he_cells[1].cell_type = Some(" tumor".into());

    let err = multimodal_engine()
        .analyze_run(&input)
        .expect_err("a padded cell_type is rejected, never trimmed");

    assert!(
        err.to_string().contains(&format!(
            "he_cells[1].cell_type {}",
            marklab_core::IDENTIFIER_RULE
        )),
        "{err}"
    );
}

#[test]
fn he_csv_rejects_invalid_probability() {
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("he_bad_probability.csv");
    std::fs::write(
        &path,
        "cell_id,x_um,y_um,cell_type,cell_type_probability\nh1,1.0,2.0,lymphocyte,1.2\n",
    )
    .expect("write");

    let err = load_he_cell_table_csv(&path).expect_err("invalid probability should fail");
    assert!(err
        .to_string()
        .contains("cell_type_probability must be in [0, 1]"));
}

#[test]
fn he_csv_rejects_missing_cell_type_probability() {
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("he.csv");
    std::fs::write(
        &path,
        "cell_id,x_um,y_um,cell_type,cell_type_probability\nh1,1.0,2.0,lymphocyte,\n",
    )
    .expect("write");

    let err = load_he_cell_table_csv(&path).expect_err("missing probability should fail");

    assert!(err
        .to_string()
        .contains("cell_type_probability is required"));
}

#[test]
fn ihc_csv_accepts_binary_mark_or_probability() {
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("ihc.csv");
    std::fs::write(
        &path,
        "cell_id,x_um,y_um,mmr_mark,mmr_probability\nm1,5.0,8.0,1,0.97\n",
    )
    .expect("write");

    let cells = load_ihc_cell_table_csv(&path).expect("ihc cells");
    assert_eq!(cells.len(), 1);
    assert_eq!(cells[0].cell_id, "m1");
    assert_eq!(cells[0].mmr_mark, Some(1));
    assert_eq!(cells[0].mmr_probability, Some(0.97));
}

#[test]
fn ihc_csv_rejects_invalid_mmr_mark() {
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("ihc_bad_mark.csv");
    std::fs::write(
        &path,
        "cell_id,x_um,y_um,mmr_mark,mmr_probability\nm1,5.0,8.0,2,0.97\n",
    )
    .expect("write");

    let err = load_ihc_cell_table_csv(&path).expect_err("invalid mmr_mark should fail");
    assert!(err.to_string().contains("mmr_mark must be 0 or 1"));
}

#[test]
fn ihc_csv_rejects_blank_cell_id() {
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("ihc_blank_id.csv");
    std::fs::write(
        &path,
        "cell_id,x_um,y_um,mmr_mark,mmr_probability\n,5.0,8.0,1,0.97\n",
    )
    .expect("write");

    let err = load_ihc_cell_table_csv(&path).expect_err("blank cell_id should fail");
    assert!(err.to_string().contains(
        "cell_id must be a nonempty identifier of at most 255 bytes without surrounding \
         whitespace or control characters"
    ));
}

#[test]
fn ihc_csv_rejects_row_without_mark_or_probability() {
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("ihc_missing_mark_probability.csv");
    std::fs::write(
        &path,
        "cell_id,x_um,y_um,mmr_mark,mmr_probability\nm1,5.0,8.0,,\n",
    )
    .expect("write");

    let err = load_ihc_cell_table_csv(&path).expect_err("missing IHC markers should fail");
    assert!(err
        .to_string()
        .contains("IHC row requires mmr_mark or mmr_probability"));
}

#[test]
fn cell_csvs_reject_a_repeated_cell_id_naming_both_rows() {
    let dir = tempfile::tempdir().expect("tempdir");
    let write = |name: &str, text: &str| {
        let path = dir.path().join(name);
        std::fs::write(&path, text).expect("write");
        path
    };
    let he = write(
        "he.csv",
        "cell_id,x_um,y_um,cell_type,cell_type_probability\n\
         h1,1.0,2.0,lymphocyte,0.9\nh2,2.0,2.0,stroma,0.9\nh1,3.0,2.0,tumor,0.9\n",
    );
    let ihc = write(
        "ihc.csv",
        "cell_id,x_um,y_um,mmr_mark,mmr_probability\n\
         m1,1.0,2.0,1,0.9\nm2,2.0,2.0,0,0.1\nm1,3.0,2.0,0,0.2\n",
    );
    let cellvit = write(
        "cellvit.csv",
        "cell_id,x_centroid_um,y_centroid_um,predicted_class,class_probability\n\
         c1,1.0,2.0,tumor,0.9\nc2,2.0,2.0,stroma,0.9\nc1,3.0,2.0,tumor,0.9\n",
    );
    for (result, id) in [
        (load_he_cell_table_csv(&he).map(drop), "h1"),
        (load_ihc_cell_table_csv(&ihc).map(drop), "m1"),
        (
            crate::multimodal::load_cellvit_he_cell_table_csv(&cellvit, 0.5).map(drop),
            "c1",
        ),
    ] {
        let message = result
            .expect_err("a repeated cell_id makes fused rows ambiguous")
            .to_string();
        assert!(
            message.contains(&format!(
                "row 4, cell_id {id}: cell_id is repeated; it first appears in row 2"
            )),
            "{message}"
        );
    }
}

#[test]
fn custom_validation_error_includes_row_path_and_cell_id_context() {
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("he_context.csv");
    std::fs::write(
        &path,
        "cell_id,x_um,y_um,cell_type,cell_type_probability\nh-context,1.0,2.0,lymphocyte,1.2\n",
    )
    .expect("write");

    let err = load_he_cell_table_csv(&path).expect_err("invalid probability should fail");
    let message = err.to_string();
    assert!(message.contains("row 2"));
    assert!(message.contains(path.to_string_lossy().as_ref()));
    assert!(message.contains("cell_id h-context"));
}

#[test]
fn fused_cell_preserves_serial_section_identity() {
    let fused = FusedCell {
        source_section: CellSection::He,
        source_cell_id: "h1".into(),
        x_um_registered: 1.0,
        y_um_registered: 2.0,
        mmr_mark: None,
        mmr_probability: None,
        cell_type: Some("lymphocyte".into()),
        cell_type_probability: Some(0.91),
        same_section: false,
        registration_error_um: Some(12.0),
    };

    assert_eq!(fused.source_section, CellSection::He);
    assert!(!fused.same_section);
}

#[test]
fn label_access_is_allocation_free_in_hot_path() {
    let cell = FusedCell {
        source_section: CellSection::He,
        source_cell_id: "he-label".into(),
        x_um_registered: 0.0,
        y_um_registered: 0.0,
        mmr_mark: None,
        mmr_probability: None,
        cell_type: Some("lymphocyte".into()),
        cell_type_probability: Some(0.9),
        same_section: false,
        registration_error_um: Some(1.0),
    };

    let label = primary_label(&cell).expect("label");
    let stored = cell.cell_type.as_deref().expect("stored label");

    assert_eq!(label, stored);
    assert!(std::ptr::eq(label.as_ptr(), stored.as_ptr()));
}

#[test]
fn compact_primary_labels_match_the_borrowed_label_policy() {
    let cells = vec![
        FusedCell {
            source_section: CellSection::He,
            source_cell_id: "he-label".into(),
            x_um_registered: 0.0,
            y_um_registered: 0.0,
            mmr_mark: None,
            mmr_probability: None,
            cell_type: Some("lymphocyte".into()),
            cell_type_probability: Some(0.9),
            same_section: false,
            registration_error_um: Some(1.0),
        },
        FusedCell {
            source_section: CellSection::Ihc,
            source_cell_id: "ihc-label".into(),
            x_um_registered: 1.0,
            y_um_registered: 0.0,
            mmr_mark: Some(1),
            mmr_probability: Some(0.9),
            cell_type: None,
            cell_type_probability: None,
            same_section: false,
            registration_error_um: Some(1.0),
        },
    ];

    let labels = PrimaryLabelEncoding::new(&cells).expect("compact labels");

    assert_eq!(labels.len(), cells.len());
    assert_eq!(
        labels.name(labels.id_at(0).expect("H&E label")),
        Some("lymphocyte")
    );
    assert_eq!(
        labels.name(labels.id_at(1).expect("IHC label")),
        Some("mmr_abnormal")
    );
    assert_ne!(labels.id_at(0), labels.id_at(1));
    assert!(labels.estimated_storage_bytes() > 0);
}

#[test]
fn fused_cell_domain_serialization_does_not_repeat_run_metadata() {
    let cell = FusedCell {
        source_section: CellSection::He,
        source_cell_id: "he-metadata".into(),
        x_um_registered: 0.0,
        y_um_registered: 0.0,
        mmr_mark: None,
        mmr_probability: None,
        cell_type: Some("tumor".into()),
        cell_type_probability: Some(0.9),
        same_section: false,
        registration_error_um: Some(1.0),
    };

    let value = serde_json::to_value(cell).expect("fused cell");

    assert!(value.get("case_id").is_none());
    assert!(value.get("timepoint").is_none());
    assert!(value.get("protein").is_none());
}

#[test]
fn fusion_maps_he_cells_into_ihc_coordinate_space() {
    let he = vec![HeCell {
        cell_id: "h1".into(),
        x_um: 2.0,
        y_um: 3.0,
        cell_type: Some("lymphocyte".into()),
        cell_type_probability: Some(0.9),
    }];
    let ihc = vec![IhcCell {
        cell_id: "m1".into(),
        x_um: 10.0,
        y_um: 20.0,
        mmr_mark: Some(1),
        mmr_probability: Some(0.99),
    }];
    let transform = Transform2D {
        transform_type: crate::TransformKind::Identity,
        m00: 1.0,
        m01: 0.0,
        m02: 100.0,
        m10: 0.0,
        m11: 1.0,
        m12: 200.0,
    };
    let meta = FusionMeta {
        analysis: analysis_metadata("case1", "pre", "MSH6"),
        registration_error_um: Some(8.0),
    };

    let fused = fuse_registered_cells(&he, &ihc, &transform, &meta).expect("fused");
    assert_eq!(fused.len(), 2);
    assert_eq!(fused[0].source_section, CellSection::He);
    assert_eq!(fused[0].x_um_registered, 102.0);
    assert_eq!(fused[0].registration_error_um, Some(8.0));
    assert!(!fused[0].same_section);
    assert_eq!(fused[0].mmr_mark, None);
    assert_eq!(fused[0].mmr_probability, None);
    assert_eq!(fused[0].cell_type.as_deref(), Some("lymphocyte"));
    assert_eq!(fused[1].source_section, CellSection::Ihc);
    assert!(fused[1].same_section);
    assert_eq!(fused[1].cell_type, None);
    assert_eq!(fused[1].cell_type_probability, None);
    assert_eq!(fused[1].mmr_mark, Some(1));
    assert_eq!(fused[1].mmr_probability, Some(0.99));
}

#[test]
fn fusion_rejects_blank_metadata_fields() {
    for (field_name, meta) in [
        (
            "case_id",
            FusionMeta {
                analysis: analysis_metadata("   ", "pre", "MSH6"),
                registration_error_um: Some(8.0),
            },
        ),
        (
            "timepoint",
            FusionMeta {
                analysis: analysis_metadata("case1", "\t", "MSH6"),
                registration_error_um: Some(8.0),
            },
        ),
        (
            "protein",
            FusionMeta {
                analysis: analysis_metadata("case1", "pre", " "),
                registration_error_um: Some(8.0),
            },
        ),
        // Padded values are rejected, never trimmed.
        (
            "protein",
            FusionMeta {
                analysis: analysis_metadata("case1", "pre", "MSH6 "),
                registration_error_um: Some(8.0),
            },
        ),
    ] {
        let err = fuse_registered_cells(&[], &[], &Transform2D::identity(), &meta)
            .expect_err("blank metadata field should fail");
        let message = err.to_string();
        assert!(message.contains("input schema error"));
        assert!(message.contains(field_name));
        assert!(message.contains(&format!(
            "FusionMeta.{field_name} {}",
            marklab_core::IDENTIFIER_RULE
        )));
    }
}

#[test]
fn fusion_rejects_non_finite_transform_coefficient() {
    let mut transform = Transform2D::identity();
    transform.m02 = f64::INFINITY;
    let meta = valid_fusion_meta();

    let err = fuse_registered_cells(&[], &[], &transform, &meta)
        .expect_err("non-finite transform should fail");

    assert!(err
        .to_string()
        .contains("registration transform coefficients must be finite"));
}

#[test]
fn fusion_rejects_invalid_registration_error() {
    for registration_error_um in [Some(-0.1), Some(f64::INFINITY), Some(f64::NAN)] {
        let meta = FusionMeta {
            registration_error_um,
            ..valid_fusion_meta()
        };

        let err = fuse_registered_cells(&[], &[], &Transform2D::identity(), &meta)
            .expect_err("invalid registration_error_um should fail");

        assert!(err
            .to_string()
            .contains("registration_error_um must be finite and non-negative"));
    }
}

fn valid_fusion_meta() -> FusionMeta {
    FusionMeta {
        analysis: analysis_metadata("case1", "pre", "MSH6"),
        registration_error_um: Some(8.0),
    }
}

fn analysis_metadata(case_id: &str, timepoint: &str, protein: &str) -> AnalysisMetadata {
    AnalysisMetadata {
        case_id: case_id.into(),
        timepoint: timepoint.into(),
        protein: protein.into(),
    }
}

fn multimodal_engine() -> MultimodalEngine {
    let mut config = AnalysisConfig::default();
    config.registration.transform = RegistrationTransform::Rigid;
    config.registration.min_landmarks = 2;
    config.permutation.stratified = false;
    config.permutation.b = 39;
    MultimodalEngine::new(config).expect("multimodal engine")
}

fn multimodal_input() -> MultimodalInput {
    MultimodalInput {
        he_cells: vec![
            HeCell {
                cell_id: "he-1".into(),
                x_um: 0.0,
                y_um: 0.0,
                cell_type: Some("lymphocyte".into()),
                cell_type_probability: Some(0.9),
            },
            HeCell {
                cell_id: "he-2".into(),
                x_um: 20.0,
                y_um: 0.0,
                cell_type: Some("tumor".into()),
                cell_type_probability: Some(0.9),
            },
        ],
        ihc_cells: vec![
            IhcCell {
                cell_id: "ihc-1".into(),
                x_um: 5.0,
                y_um: 5.0,
                mmr_mark: Some(1),
                mmr_probability: Some(0.95),
            },
            IhcCell {
                cell_id: "ihc-2".into(),
                x_um: 25.0,
                y_um: 5.0,
                mmr_mark: Some(0),
                mmr_probability: Some(0.95),
            },
        ],
        landmarks: vec![
            LandmarkPair::new(0.0, 0.0, 0.0, 0.0),
            LandmarkPair::new(20.0, 0.0, 20.0, 0.0),
        ],
        case_id: "case-run".into(),
        timepoint: "post".into(),
        protein: "MSH6".into(),
    }
}
