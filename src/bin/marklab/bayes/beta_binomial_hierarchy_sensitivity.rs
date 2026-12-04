use marklab_bayes::{
    BetaBinomialSensitivityResult, BetaBinomialSensitivityScenario,
    BetaBinomialSensitivityScenarioRun,
};

use super::cli_schema::{BetaBinomialHierarchyModelArgs, BetaBinomialHierarchySensitivityArgs};
use super::{beta_binomial_hierarchy, cross_backend, publish_json, CliError};

pub(super) fn run(args: BetaBinomialHierarchySensitivityArgs) -> Result<(), CliError> {
    let BetaBinomialHierarchySensitivityArgs {
        model,
        lower_scale_multiplier,
        upper_scale_multiplier,
        material_standardized_shift,
        out,
    } = args;
    let output_path = out;
    cross_backend::validate_sensitivity_controls(
        lower_scale_multiplier,
        upper_scale_multiplier,
        material_standardized_shift,
        "beta-binomial sensitivity multipliers or material-shift threshold are invalid",
    )?;
    let (input_identity, runs) = cross_backend::sensitivity(
        cross_backend::scale_scenarios(
            ["population_alpha", "population_beta", "concentration_sd"],
            [
                model.population_alpha,
                model.population_beta,
                model.concentration_prior_sd,
            ],
            lower_scale_multiplier,
            upper_scale_multiplier,
        ),
        "beta-binomial input changed across sensitivity scenarios",
        |[alpha, beta, concentration_sd]| {
            beta_binomial_hierarchy::prepare(BetaBinomialHierarchyModelArgs {
                population_alpha: alpha,
                population_beta: beta,
                concentration_prior_sd: concentration_sd,
                ..model.clone()
            })
        },
        |scenario_id, [alpha, beta, concentration_sd], _prepared, result| {
            BetaBinomialSensitivityScenarioRun {
                scenario: BetaBinomialSensitivityScenario {
                    scenario_id,
                    population_alpha: alpha,
                    population_beta: beta,
                    concentration_prior_sd: concentration_sd,
                },
                result,
            }
        },
    )?;
    let result = BetaBinomialSensitivityResult::new(
        input_identity,
        model.nuts.seed,
        material_standardized_shift,
        runs,
    )?;
    publish_json(&output_path, &result)
}
