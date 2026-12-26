#![cfg(feature = "cli")]

use std::{
    fs,
    path::{Path, PathBuf},
};

use crate::support::{
    command::{command, MARKLAB},
    project_cli::{assert_rejected, assert_replays},
};
use assert_cmd::Command;

struct Inputs {
    cells: PathBuf,
    observation: PathBuf,
    negative: PathBuf,
    positive: PathBuf,
}

fn write_inputs(root: &Path) -> Inputs {
    let inputs = Inputs {
        cells: root.join("cells.csv"),
        observation: root.join("observation.geojson"),
        negative: root.join("stroma.geojson"),
        positive: root.join("tumor.geojson"),
    };
    fs::write(
        &inputs.cells,
        "cell_id,x_um,y_um,mark,case_id,timepoint,protein,valid_tumor,valid_ihc,slide_id\n\
slide-1:000000000,2,5,0,case-1,baseline,unmarked,true,true,slide-1\n\
slide-1:000000001,4,5,0,case-1,baseline,unmarked,true,true,slide-1\n\
slide-1:000000002,6,5,0,case-1,baseline,unmarked,true,true,slide-1\n\
slide-1:000000003,8,5,0,case-1,baseline,unmarked,true,true,slide-1\n\
slide-1:000000004,9,5,0,case-1,baseline,unmarked,true,true,slide-1\n",
    )
    .expect("cells");
    fs::write(
        &inputs.observation,
        r#"{"type":"MultiPolygon","coordinates":[[[[0,0],[5,0],[10,0],[10,10],[5,10],[0,10],[0,0]]]]}"#,
    )
    .expect("observation");
    fs::write(
        &inputs.negative,
        r#"{"type":"MultiPolygon","coordinates":[[[[0,0],[5,0],[5,10],[0,10],[0,0]]]]}"#,
    )
    .expect("negative");
    fs::write(
        &inputs.positive,
        r#"{"type":"MultiPolygon","coordinates":[[[[5,0],[10,0],[10,10],[5,10],[5,0]]]]}"#,
    )
    .expect("positive");
    inputs
}

const KL: &str = "piecewise-compartment-spatial --radii-um 1.1,2.1 --simulations 19 \
     --seed 20260829 --alpha 0.05 --memory-budget-mib 16 --max-boundary-segments 64 \
     --max-compartment-queries 16 --max-pair-visits 1000000 --max-null-draws 1000000";

fn on_inputs(line: &str, inputs: &Inputs, project: &Path, output: &Path) -> Command {
    command(
        MARKLAB,
        &format!("project {line} --negative-compartment-id stroma --positive-compartment-id tumor"),
        &[
            ("--project", project),
            ("--cells", &inputs.cells),
            ("--observation-mask", &inputs.observation),
            ("--negative-mask", &inputs.negative),
            ("--positive-mask", &inputs.positive),
            ("--out", output),
        ],
    )
}

#[track_caller]
fn replay(line: &str) -> Vec<u8> {
    let directory = tempfile::tempdir().expect("tempdir");
    let inputs = write_inputs(directory.path());
    let project = directory.path().join("project");
    assert_replays(directory.path(), &project, |output| {
        on_inputs(line, &inputs, &project, output)
    })
}

#[test]
fn piecewise_compartment_kl_runs_durably_across_fresh_cli_processes() {
    let bytes = replay(KL);
    let result: serde_json::Value = serde_json::from_slice(&bytes).expect("result JSON");
    assert_eq!(result["case_id"], "case-1");
    assert_eq!(
        result["intensity"]["estimator"],
        "piecewise_constant_binary_compartment"
    );
    assert_eq!(result["intensity"]["negative"]["event_count"], 2);
    assert_eq!(result["intensity"]["positive"]["event_count"], 3);
    assert_eq!(result["curve"].as_array().expect("curve").len(), 2);
}

#[test]
fn piecewise_compartment_g_runs_durably_across_fresh_cli_processes() {
    let bytes = replay(
        "piecewise-compartment-pair-correlation --radii-um 2 --pair-bandwidth-um 0.5 \
         --simulations 19 --seed 20260829 --alpha 0.05 --memory-budget-mib 16 \
         --max-boundary-segments 64 --max-compartment-queries 16 --max-pair-visits 1000000 \
         --max-null-draws 1000000",
    );
    let result: marklab::spatial::PiecewiseCompartmentPairCorrelationResult =
        marklab::exact_float_json::decode(&bytes).expect("typed result");
    assert_eq!(
        result.intensity.estimator,
        marklab::spatial::IntensityEstimator::PiecewiseConstantBinaryCompartment
    );
    assert_eq!(
        result.kernel,
        marklab::spatial::PairCorrelationKernel::Epanechnikov
    );
    assert_eq!(result.pair_bandwidth_um, 0.5);
    assert_eq!(result.curve.len(), 1);
}

#[test]
fn an_invalid_observation_mask_is_reported_with_one_prefix() {
    let directory = tempfile::tempdir().expect("tempdir");
    let inputs = write_inputs(directory.path());
    fs::write(&inputs.observation, "{}").expect("invalid mask");
    assert_rejected(
        directory.path(),
        |project, output| on_inputs(KL, &inputs, project, output),
        "Error: geometry error: invalid observation-window GeoJSON",
    );
}
