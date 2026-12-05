#[path = "support/pattern.rs"]
mod pattern_fixture;
use pattern_fixture::pattern_meta;

use std::fs;

use marklab::{
    compare_marked_prepost, compare_multimodal_prepost, AnalysisConfig, AnalysisEngine, HeCell,
    IhcCell, LandmarkPair, MultimodalEngine, MultimodalInput, Pattern, PatternLoader,
    RegistrationTransform, ResultDocument, StatusFlag, TumorMask,
};

#[test]
fn public_api_exposes_engine_config_pattern_and_flags() {
    let mut config = AnalysisConfig::default();
    config.permutation.stratified = false;
    let engine = AnalysisEngine::new(config.clone()).expect("engine");
    let pattern = Pattern::from_arrays(
        vec![0.0, 10.0, 20.0, 30.0],
        vec![0.0, 0.0, 0.0, 0.0],
        vec![1, 0, 1, 0],
        pattern_meta("case_001".into(), "post".into(), "MSH6".into(), None),
    )
    .expect("pattern");

    let result = engine.analyze_pattern(&pattern).expect("analysis");
    assert_eq!(result.case_id, "case_001");
    assert!(!result
        .status_flags
        .contains(&StatusFlag::SuppressedBiologicInterpretation));
    let comparison = compare_marked_prepost(&result, &result);
    assert!(!comparison.interpretation_text.is_empty());
}

#[test]
fn public_marked_analysis_run_retains_result_and_execution_context() {
    let mut config = AnalysisConfig::default();
    config.permutation.stratified = false;
    config.performance.threads = marklab::ThreadSetting::Count(2);
    config.performance.strict_repro = false;
    config.validation.n_min = 4;
    config.validation.n_marked_min = 1;
    config.validation.n_unmarked_min = 1;
    config.validation.area_min_um2 = 1.0;
    config.validation.k_shell_min = 1;
    config.spectrum.k_shells = 4;
    config.spectrum.low_k_shells = 2;
    config.spectrum.anisotropy_low_k_shells = 2;
    config.permutation.b = 9;
    config.inference.family_wise_alpha = 0.25;
    let mut pattern = Pattern::from_arrays(
        vec![0.0, 1.0, 0.0, 1.0],
        vec![0.0, 0.0, 1.0, 1.0],
        vec![1, 0, 0, 1],
        pattern_meta("case-run".into(), "post".into(), "generic".into(), None),
    )
    .expect("pattern");
    pattern.window.area_um2 = 4.0;
    pattern.window.analysis_effective_length_um = 2.0;
    pattern.window.d_nn_mean_um = 1.0;

    let run = AnalysisEngine::new(config)
        .expect("engine")
        .analyze_pattern_run(&pattern)
        .expect("marked run");

    assert_eq!(run.result.case_id, "case-run");
    assert_eq!(run.result.n_cells, 4);
    assert_eq!(run.actual_thread_count, 2);
    assert!(!run.result.timings.is_empty());
}

#[test]
fn marked_result_uses_multiscale_residual_terms_without_obsolete_aliases() {
    let mut config = AnalysisConfig::default();
    config.permutation.stratified = false;
    config.validation.n_min = 4;
    config.validation.n_marked_min = 1;
    config.validation.n_unmarked_min = 1;
    config.validation.area_min_um2 = 1.0;
    config.validation.k_shell_min = 1;
    config.spectrum.k_shells = 4;
    config.spectrum.low_k_shells = 2;
    config.spectrum.anisotropy_low_k_shells = 2;
    config.permutation.b = 9;
    config.inference.family_wise_alpha = 0.25;
    let engine = AnalysisEngine::new(config).expect("engine");
    let mut pattern = Pattern::from_arrays(
        vec![0.0, 1.0, 0.0, 1.0],
        vec![0.0, 0.0, 1.0, 1.0],
        vec![1, 0, 0, 1],
        pattern_meta("case_terms".into(), "post".into(), "generic".into(), None),
    )
    .expect("pattern");
    pattern.window.area_um2 = 4.0;
    pattern.window.analysis_effective_length_um = 2.0;
    pattern.window.d_nn_mean_um = 1.0;

    let result = engine.analyze_pattern(&pattern).expect("analysis");
    let json = serde_json::to_value(ResultDocument::marked(result)).expect("serialize result");
    let result = &json["analysis"]["result"];

    for accurate_name in [
        "multiscale_residual",
        "scale_energy",
        "scale_energy_curve",
        "residual_territories",
    ] {
        assert!(
            result.get(accurate_name).is_some(),
            "missing {accurate_name}: {result}"
        );
    }
    for obsolete_name in [
        "wavelet",
        "scalogram",
        "scalogram_curve",
        "wavelet_territories",
        "prepost_curve_comparisons",
    ] {
        assert!(
            result.get(obsolete_name).is_none(),
            "obsolete {obsolete_name}"
        );
    }

    let mut obsolete_placeholder = json.clone();
    obsolete_placeholder["analysis"]["result"]["prepost_curve_comparisons"] = serde_json::json!([]);
    assert!(ResultDocument::from_json(&obsolete_placeholder.to_string()).is_err());
}

#[test]
fn public_multimodal_engine_returns_a_distinct_multimodal_result() {
    let mut config = AnalysisConfig::default();
    config.registration.enabled = true;
    config.registration.min_landmarks = 3;
    config.neighborhood.enabled = true;
    config.neighborhood.label_pairs.clear();
    config.permutation.b = 9;
    config.inference.family_wise_alpha = 0.25;
    let input = MultimodalInput {
        he_cells: vec![HeCell {
            cell_id: "he-1".into(),
            x_um: 1.0,
            y_um: 1.0,
            cell_type: Some("tumor".into()),
            cell_type_probability: Some(1.0),
        }],
        ihc_cells: vec![IhcCell {
            cell_id: "ihc-1".into(),
            x_um: 1.0,
            y_um: 1.0,
            mmr_mark: Some(1),
            mmr_probability: Some(1.0),
        }],
        landmarks: vec![
            LandmarkPair::new(0.0, 0.0, 0.0, 0.0),
            LandmarkPair::new(10.0, 0.0, 10.0, 0.0),
            LandmarkPair::new(0.0, 10.0, 0.0, 10.0),
        ],
        case_id: "case-mm".into(),
        timepoint: "post".into(),
        protein: "MSH6".into(),
    };

    let result = MultimodalEngine::new(config)
        .expect("engine")
        .analyze(&input)
        .expect("analysis");

    assert_eq!(result.case_id, "case-mm");
    assert_eq!(result.fused_cells.len(), 2);
    assert!(result.neighborhood_territories.value().is_some());
    let comparison = compare_multimodal_prepost(&result, &result);
    assert!(!comparison.interpretation_text.is_empty());
    let json = serde_json::to_value(ResultDocument::multimodal(result)).expect("serialize");
    assert!(json["analysis"]["result"].get("spectrum").is_none());
    assert!(json["analysis"]["result"]
        .get("multiscale_residual")
        .is_none());
}

#[test]
fn configured_rigid_registration_recovers_rotation() {
    let mut config = AnalysisConfig::default();
    config.registration.transform = RegistrationTransform::Rigid;
    config.registration.min_landmarks = 3;
    config.registration.max_rmse_um = 1.0e-6;
    config.neighborhood.label_pairs.clear();
    config.permutation.b = 9;
    config.inference.family_wise_alpha = 0.25;
    let input = MultimodalInput {
        he_cells: vec![HeCell {
            cell_id: "he-rotated".into(),
            x_um: 1.0,
            y_um: 2.0,
            cell_type: Some("tumor".into()),
            cell_type_probability: Some(1.0),
        }],
        ihc_cells: vec![IhcCell {
            cell_id: "ihc-target".into(),
            x_um: 8.0,
            y_um: -3.0,
            mmr_mark: Some(1),
            mmr_probability: Some(1.0),
        }],
        landmarks: vec![
            LandmarkPair::new(0.0, 0.0, 10.0, -4.0),
            LandmarkPair::new(2.0, 0.0, 10.0, -2.0),
            LandmarkPair::new(0.0, 3.0, 7.0, -4.0),
            LandmarkPair::new(2.0, 3.0, 7.0, -2.0),
        ],
        case_id: "case-rigid".into(),
        timepoint: "post".into(),
        protein: "MSH6".into(),
    };

    let result = MultimodalEngine::new(config)
        .expect("engine")
        .analyze(&input)
        .expect("rigid analysis");
    let registration = result.registration.value().expect("registration");

    assert_eq!(registration.transform_type, marklab::TransformKind::Rigid);
    assert!(registration.rmse_um < 1.0e-9);
    assert!((result.fused_cells[0].x_um_registered - 8.0).abs() < 1.0e-9);
    assert!((result.fused_cells[0].y_um_registered - -3.0).abs() < 1.0e-9);
}

#[test]
fn public_pattern_loader_keeps_filesystem_io_out_of_pattern() {
    let dir = tempfile::tempdir().expect("temp dir");
    let cells = dir.path().join("cells.csv");
    let mask = dir.path().join("mask.geojson");
    fs::write(
        &cells,
        "x_um,y_um,mark,case_id,timepoint,protein,valid_tumor,valid_ihc,slide_id,section_id,stain_batch,block_id,region_id\n\
0.0,0.0,1,case_001,post,MSH6,true,true,slide_a,section_a,batch_a,block_a,region_a\n\
1.0,0.0,0,case_001,post,MSH6,true,true,slide_a,section_a,batch_a,block_a,region_a\n\
2.0,0.0,1,case_001,post,MSH6,true,true,slide_a,section_a,batch_a,block_a,region_a\n\
3.0,0.0,0,case_001,post,MSH6,true,true,slide_a,section_a,batch_a,block_a,region_a\n",
    )
    .expect("write cells");
    fs::write(
        &mask,
        r#"{"type":"MultiPolygon","coordinates":[[[[-1,-1],[4,-1],[4,1],[-1,1],[-1,-1]]]]}"#,
    )
    .expect("write mask");

    let mask_text = fs::read_to_string(mask).expect("read mask");
    let mask = TumorMask::from_geojson_str(&mask_text).expect("parse mask");
    let pattern = PatternLoader::new(&mask)
        .load(&cells)
        .expect("load pattern from input adapter");

    assert_eq!(pattern.len(), 4);
    assert_eq!(pattern.n_marked(), 2);
    assert_eq!(pattern.meta.case_id, "case_001");
    assert_eq!(pattern.meta.slide_id.as_deref(), Some("slide_a"));
    assert_eq!(pattern.meta.section_id.as_deref(), Some("section_a"));
    assert_eq!(pattern.meta.stain_batch.as_deref(), Some("batch_a"));
    assert_eq!(pattern.meta.block_id.as_deref(), Some("block_a"));
    assert_eq!(pattern.meta.region_id.as_deref(), Some("region_a"));

    // A table spanning two slides is rejected, not merged under the first row's slide_id.
    let table = fs::read_to_string(&cells).expect("read cells");
    let second_slide = table
        .lines()
        .nth(3)
        .expect("row 4")
        .replace("slide_a", "slide_b");
    let mut rows = table.lines().collect::<Vec<_>>();
    rows[3] = &second_slide;
    let two_slides = dir.path().join("two_slides.csv");
    fs::write(&two_slides, rows.join("\n")).expect("write cells");
    let error = PatternLoader::new(&mask)
        .load(&two_slides)
        .expect_err("a second slide_id must be rejected");
    assert_eq!(
        error.to_string(),
        "input schema error: CSV input must contain one slide_id; row 4 has slide_b after slide_a"
    );
}
