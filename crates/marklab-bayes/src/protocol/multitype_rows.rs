use super::posterior_validation::summary_valid;
use super::replay_agreement::{rows_match, Comparison, FieldThresholds};
pub use super::replicated_arbitrary_window_multitype_lgcp::{
    HierarchyEffect as EffectRow, NodeTypePosterior as NodeRow, PairDifference as DifferenceRow,
    TypePosterior as TypeRow,
};
use crate::McseScalarSummary;

impl TypeRow {
    pub(super) fn summaries(&self) -> [&McseScalarSummary; 5] {
        [
            &self.intercept,
            &self.group_effect,
            &self.covariate_effect,
            &self.patient_sd,
            &self.pattern_sd,
        ]
    }
}

pub(super) struct Rows<'a> {
    pub(super) types: &'a [TypeRow],
    pub(super) differences: &'a [DifferenceRow],
    pub(super) patients: &'a [EffectRow],
    pub(super) patterns: &'a [EffectRow],
    pub(super) nodes: &'a [NodeRow],
}

macro_rules! rows {
    ($view:expr) => {
        $crate::protocol::multitype_rows::Rows {
            types: &$view.type_posteriors,
            differences: &$view.group_effect_differences,
            patients: &$view.patient_type_effects,
            patterns: &$view.pattern_type_effects,
            nodes: &$view.node_type_posteriors,
        }
    };
}
pub(super) use rows;

impl Rows<'_> {
    /// Every summary is valid and every row names the same quantity as `baseline`.
    pub(super) fn valid_against(&self, baseline: &Self) -> bool {
        let effects_match = |left, right| {
            rows_match(left, right, |a: &EffectRow, b| {
                a.owner_id == b.owner_id && a.type_id == b.type_id
            })
        };
        let effects = self.patients.iter().chain(self.patterns);
        self.types
            .iter()
            .flat_map(TypeRow::summaries)
            .chain(self.differences.iter().map(|row| &row.difference))
            .chain(effects.map(|row| &row.effect))
            .chain(
                self.nodes
                    .iter()
                    .flat_map(|row| [&row.latent_effect, &row.expected_count]),
            )
            .all(summary_valid)
            && self.nodes.iter().all(|row| row.expected_count.mean > 0.0)
            && rows_match(self.types, baseline.types, |a, b| a.type_id == b.type_id)
            && rows_match(self.differences, baseline.differences, |a, b| {
                a.type_a == b.type_a && a.type_b == b.type_b
            })
            && effects_match(self.patients, baseline.patients)
            && effects_match(self.patterns, baseline.patterns)
            && rows_match(self.nodes, baseline.nodes, |a, b| {
                a.pattern_id == b.pattern_id && a.node_id == b.node_id && a.type_id == b.type_id
            })
    }

    /// `add_parameters` adds the parameters that only one model has, after those of the types.
    pub(super) fn compare(
        pymc: Self,
        numpyro: Self,
        thresholds: &FieldThresholds,
        add_parameters: impl FnOnce(&mut Comparison),
    ) -> Comparison {
        let parameter = thresholds.minimum_parameter_tolerance;
        let field = thresholds.minimum_field_tolerance;
        let mut comparison = Comparison::new(thresholds.maximum_standardized_difference);
        let types = [pymc.types, numpyro.types];
        comparison.vector("type_parameters", types, TypeRow::summaries, parameter);
        add_parameters(&mut comparison);
        let differences = [pymc.differences, numpyro.differences];
        comparison.vector(
            "group_effect_differences",
            differences,
            |row| [&row.difference],
            parameter,
        );
        let patients = [pymc.patients, numpyro.patients];
        comparison.vector(
            "patient_type_effects",
            patients,
            |row| [&row.effect],
            parameter,
        );
        let patterns = [pymc.patterns, numpyro.patterns];
        comparison.vector(
            "pattern_type_effects",
            patterns,
            |row| [&row.effect],
            parameter,
        );
        let nodes = [pymc.nodes, numpyro.nodes];
        comparison.vector("latent_effects", nodes, |row| [&row.latent_effect], field);
        comparison.vector("expected_counts", nodes, |row| [&row.expected_count], field);
        comparison.report_thresholds(thresholds);
        comparison
    }
}
