use marklab_bayes::{
    evaluate_normal_mean_prior_sensitivity, json_sha256, NormalMeanPriorSensitivityResult,
    NormalMeanPriorSensitivitySpec, NormalPriorAlternative, PriorSensitivityInputIdentity,
};
use serde::{Deserialize, Serialize};

use super::cli_schema::NormalMeanPriorSensitivityArgs;
use super::{exact_csv_rows, publish_json, read_input, CliError};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ObservationRow {
    observation: f64,
}

#[derive(Serialize)]
struct PriorSensitivityOutput {
    #[serde(flatten)]
    analysis: NormalMeanPriorSensitivityResult,
    input: PriorSensitivityInputIdentity,
}

pub(super) fn run(args: NormalMeanPriorSensitivityArgs) -> Result<(), CliError> {
    let NormalMeanPriorSensitivityArgs {
        input,
        priors,
        base_prior,
        known_sigma,
        decision_threshold,
        decision_probability_threshold,
        material_mean_shift,
        timeout_seconds,
        out,
    } = args;
    let input_path = input;
    let priors_path = priors;
    let output_path = out;
    let observations = read_observations(&input_path)?;
    let mut priors = read_priors(&priors_path)?;
    priors.sort_by(|left, right| left.prior_name.cmp(&right.prior_name));
    let input = PriorSensitivityInputIdentity {
        observations_path: input_path.display().to_string(),
        priors_path: priors_path.display().to_string(),
        observations_sha256: json_sha256(&observations)?,
        priors_sha256: json_sha256(&priors)?,
    };
    let analysis = evaluate_normal_mean_prior_sensitivity(
        NormalMeanPriorSensitivitySpec {
            observations,
            priors,
            base_prior,
            known_sigma,
            decision_threshold,
            decision_probability_threshold,
            material_mean_shift,
        },
        timeout_seconds,
    )?;
    let output = PriorSensitivityOutput { analysis, input };
    if serde_json::to_vec_pretty(&output)?.len() + 1 > 1_048_576 {
        return Err(CliError::Input(
            "prior-sensitivity output exceeds the 1 MiB limit".into(),
        ));
    }
    publish_json(&output_path, &output)
}

const INPUT_FILE_MESSAGE: &str =
    "prior-sensitivity inputs must be regular files within the 16 MiB limit";

fn read_observations(path: &std::path::Path) -> Result<Vec<f64>, CliError> {
    exact_csv_rows(
        &mut csv::Reader::from_reader(read_input(path, INPUT_FILE_MESSAGE)?.as_slice()),
        &["observation"],
        "prior-sensitivity observation header must be exactly: observation",
        Some((
            100_000,
            "prior-sensitivity observation count exceeds 100000",
        )),
        |row: ObservationRow| row.observation,
    )
}

fn read_priors(path: &std::path::Path) -> Result<Vec<NormalPriorAlternative>, CliError> {
    exact_csv_rows(
        &mut csv::Reader::from_reader(read_input(path, INPUT_FILE_MESSAGE)?.as_slice()),
        &["prior_name", "prior_mean", "prior_sd"],
        "prior-sensitivity prior headers must be exactly: prior_name,prior_mean,prior_sd",
        Some((32, "prior-sensitivity prior count exceeds 32")),
        std::convert::identity,
    )
}
