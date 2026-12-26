use super::cli_schema::{Fit, GroupContrast, OrdinalHeldoutArgs};
use super::{ordinal_group_site_hierarchy::read_patients, publish_json, CliError};
use marklab_bayes::{
    ordinal_site_heldout_comparison, OrdinalSiteHeldoutComparison, OrdinalSiteHeldoutSpec,
};
pub(super) fn run(a: Fit<OrdinalHeldoutArgs>) -> Result<(), CliError> {
    let prepared = prepare(a.model)?;
    publish_json(&a.out, &execute(&prepared)?)
}
pub(crate) struct PreparedOrdinalSiteHeldout {
    pub(crate) spec: OrdinalSiteHeldoutSpec,
}
pub(crate) fn prepare(model: OrdinalHeldoutArgs) -> Result<PreparedOrdinalSiteHeldout, CliError> {
    let OrdinalHeldoutArgs {
        input: input_path,
        groups: GroupContrast {
            reference_group,
            comparison_group,
        },
        ordered_levels,
        smoothing,
        optimizer_tolerance,
        maximum_optimizer_evaluations,
    } = model;

    let bytes = super::read_input(&input_path, "ordinal heldout input exceeds 16 MiB")?;
    let patients = read_patients(&bytes, &ordered_levels, |outcome| {
        format!("outcome {outcome:?} is not ordered")
    })?;
    Ok(PreparedOrdinalSiteHeldout {
        spec: OrdinalSiteHeldoutSpec {
            reference_group,
            comparison_group,
            ordered_levels,
            smoothing,
            optimizer_tolerance,
            maximum_optimizer_evaluations,
            patients,
        },
    })
}
pub(crate) fn execute(
    prepared: &PreparedOrdinalSiteHeldout,
) -> Result<OrdinalSiteHeldoutComparison, CliError> {
    ordinal_site_heldout_comparison(prepared.spec.clone()).map_err(CliError::from)
}
