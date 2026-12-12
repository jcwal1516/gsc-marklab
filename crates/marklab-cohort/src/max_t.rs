use std::{collections::HashSet, ops::Range};

use super::{
    inference_design::{
        compile_blocked_population_independence, validate_permutation_count,
        validate_two_group_labels,
    },
    welch_contrast, CohortInferenceError, InferenceAlternative, InferenceDesign,
    InferenceNullFamily, PatientExchangeabilityBlock, MAXIMUM_PATIENTS,
};

const MAX_T_NAMESPACE: u64 = 0x6d61_785f_745f_7065;
const HIERARCHICAL_MAX_T_NAMESPACE: u64 = 0x6869_6572_6d61_7874;
const MAXIMUM_MAX_T_EVALUATIONS: usize = 100_000_000;

/// One complete prespecified endpoint vector for one independent patient.
#[derive(Clone, Debug)]
pub struct PatientEndpointVector {
    /// Stable patient identifier.
    pub patient_id: String,
    /// Exact declared group label.
    pub group: String,
    /// Exact ordered endpoint names shared by all patients.
    pub endpoints: Vec<String>,
    /// Finite values aligned to `endpoints`.
    pub values: Vec<f64>,
}

/// Frozen independent-groups Max-T permutation design.
#[derive(Clone, Debug)]
pub struct MaxTPermutationSpec {
    /// First group label; effects are group A minus group B.
    pub group_a: String,
    /// Second group label.
    pub group_b: String,
    /// Positive bounded permutation count.
    pub permutations: usize,
    /// Base deterministic seed.
    pub seed: u64,
    /// Family-wise error rate used for the critical value.
    pub alpha: f64,
}

/// One endpoint's observed and family-wise adjusted result.
#[derive(Clone, Debug, PartialEq)]
pub struct MaxTEndpointResult {
    /// Exact endpoint name.
    pub endpoint: String,
    /// Signed group-A-minus-group-B mean effect.
    pub effect_group_a_minus_group_b: f64,
    /// Welch-style observed statistic.
    pub studentized_statistic: f64,
    /// Inclusive-plus-one Max-T adjusted p-value under the declared correction.
    pub adjusted_p_value: f64,
}

/// Multiplicity correction applied to the complete endpoint family.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MaxTCorrection {
    /// Compare every endpoint with the maximum over the complete family.
    SingleStep,
    /// Remove more extreme hypotheses successively while preserving monotone adjusted p-values.
    StepDown,
}

impl MaxTCorrection {
    /// Stable result identity used by the version-one CLI document.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::SingleStep => "single_step_max_t",
            Self::StepDown => "step_down_max_t",
        }
    }
}

/// Patient-level Max-T family result.
#[derive(Clone, Debug, PartialEq)]
pub struct MaxTPermutationResult {
    /// Exact whole-patient multiplicity design.
    pub inference_design: InferenceDesign,
    /// Exact family-wise multiplicity correction.
    pub correction: MaxTCorrection,
    /// Group A patient count.
    pub group_a_count: usize,
    /// Group B patient count.
    pub group_b_count: usize,
    /// Ordered endpoint results.
    pub endpoints: Vec<MaxTEndpointResult>,
    /// Conservative empirical `(1-alpha)` complete-family null maximum threshold.
    pub critical_value: f64,
    /// Family-wise alpha.
    pub alpha: f64,
    /// Requested replicate count.
    pub permutations_requested: usize,
    /// Base seed.
    pub seed: u64,
}

/// One prespecified ordered endpoint family in a serial gatekeeping procedure.
#[derive(Clone, Debug)]
pub struct OrderedEndpointFamily {
    /// Exact unique family name.
    pub family: String,
    /// Nonempty exact endpoints belonging only to this family.
    pub endpoints: Vec<String>,
}

/// One endpoint's local Max-T result and gated rejection decision.
#[derive(Clone, Debug, PartialEq)]
pub struct HierarchicalMaxTEndpointResult {
    /// Exact endpoint name.
    pub endpoint: String,
    /// Signed group-A-minus-group-B mean effect.
    pub effect_group_a_minus_group_b: f64,
    /// Welch-style observed statistic.
    pub studentized_statistic: f64,
    /// Max-T adjusted p-value within this endpoint's opened local family.
    pub local_adjusted_p_value: f64,
    /// Whether the family was open and this endpoint passed the family-wise alpha.
    pub rejected: bool,
}

/// One ordered local family and its serial gatekeeping state.
#[derive(Clone, Debug, PartialEq)]
pub struct HierarchicalMaxTFamilyResult {
    /// Zero-based prespecified family position.
    pub order: usize,
    /// Exact family name.
    pub family: String,
    /// Whether every preceding family rejected every one of its endpoints.
    pub opened: bool,
    /// Whether this opened family rejected every endpoint and therefore opened its successor.
    pub all_endpoints_rejected: bool,
    /// Local complete-family Max-T critical value.
    pub critical_value: f64,
    /// Ordered endpoint results.
    pub endpoints: Vec<HierarchicalMaxTEndpointResult>,
}

/// Serial gatekeeping result over prespecified ordered endpoint families.
#[derive(Clone, Debug, PartialEq)]
pub struct HierarchicalMaxTResult {
    /// Shared whole-patient label-permutation design.
    pub inference_design: InferenceDesign,
    /// Local Max-T correction used identically within every family.
    pub correction: MaxTCorrection,
    /// Group A patient count.
    pub group_a_count: usize,
    /// Group B patient count.
    pub group_b_count: usize,
    /// Ordered family results, including closed-family local diagnostics.
    pub families: Vec<HierarchicalMaxTFamilyResult>,
    /// Number of serially opened families.
    pub opened_family_count: usize,
    /// Family-wise alpha used at every opened local family.
    pub alpha: f64,
    /// Requested replicate count.
    pub permutations_requested: usize,
    /// Base deterministic seed.
    pub seed: u64,
}

/// Apply strong-FWER serial gatekeeping to prespecified complete endpoint families.
pub fn hierarchical_gatekeeping_max_t(
    patients: &[PatientEndpointVector],
    families: &[OrderedEndpointFamily],
    spec: &MaxTPermutationSpec,
    correction: MaxTCorrection,
) -> Result<HierarchicalMaxTResult, CohortInferenceError> {
    let groups = IndependentGroups::new(patients, spec)?;
    validate_ordered_families(&patients[0].endpoints, families)?;
    let design = InferenceDesign::population_independence_with_alternative(
        patients.len(),
        spec.permutations,
        spec.seed,
        HIERARCHICAL_MAX_T_NAMESPACE,
        InferenceAlternative::TwoSided,
    )
    .map_err(|error| CohortInferenceError::InvalidInput(error.to_string()))?
    .declare_ordered_family_gatekeeping_max_t();
    let mut offset = 0usize;
    let mut opened = true;
    let mut results = Vec::with_capacity(families.len());
    for (order, family) in families.iter().enumerate() {
        let end = offset + family.endpoints.len();
        let (local, critical_value) =
            groups.test_family(offset..end, &design, spec.alpha, correction)?;
        let endpoints = local
            .into_iter()
            .map(|endpoint| HierarchicalMaxTEndpointResult {
                rejected: opened && endpoint.adjusted_p_value <= spec.alpha,
                endpoint: endpoint.endpoint,
                effect_group_a_minus_group_b: endpoint.effect_group_a_minus_group_b,
                studentized_statistic: endpoint.studentized_statistic,
                local_adjusted_p_value: endpoint.adjusted_p_value,
            })
            .collect::<Vec<_>>();
        let all_endpoints_rejected = opened && endpoints.iter().all(|endpoint| endpoint.rejected);
        results.push(HierarchicalMaxTFamilyResult {
            order,
            family: family.family.clone(),
            opened,
            all_endpoints_rejected,
            critical_value,
            endpoints,
        });
        opened = all_endpoints_rejected;
        offset = end;
    }
    let opened_family_count = results.iter().filter(|family| family.opened).count();
    Ok(HierarchicalMaxTResult {
        inference_design: design,
        correction,
        group_a_count: groups.group_a_count,
        group_b_count: patients.len() - groups.group_a_count,
        families: results,
        opened_family_count,
        alpha: spec.alpha,
        permutations_requested: spec.permutations,
        seed: spec.seed,
    })
}

fn validate_ordered_families(
    endpoints: &[String],
    families: &[OrderedEndpointFamily],
) -> Result<(), CohortInferenceError> {
    if families.len() < 2 {
        return Err(CohortInferenceError::InvalidInput(
            "hierarchical Max-T requires at least two ordered endpoint families".into(),
        ));
    }
    let mut names = HashSet::with_capacity(families.len());
    for family in families {
        crate::require_identifier("ordered endpoint family name", &family.family)?;
        if !names.insert(family.family.as_str()) || family.endpoints.is_empty() {
            return Err(CohortInferenceError::InvalidInput(
                "ordered endpoint families require exact unique names and nonempty members".into(),
            ));
        }
    }
    if families
        .iter()
        .flat_map(|family| &family.endpoints)
        .ne(endpoints)
    {
        return Err(CohortInferenceError::InvalidInput(
            "ordered endpoint families must exactly partition the complete endpoint vector".into(),
        ));
    }
    Ok(())
}

/// Jointly test a complete scalar endpoint family using whole-patient Max-T permutations.
pub fn max_t_multiple_endpoint_permutation(
    patients: &[PatientEndpointVector],
    spec: &MaxTPermutationSpec,
) -> Result<MaxTPermutationResult, CohortInferenceError> {
    complete_family(patients, None, spec, MaxTCorrection::SingleStep)
}

/// Jointly test a complete scalar endpoint family using step-down whole-patient Max-T.
pub fn max_t_multiple_endpoint_step_down_permutation(
    patients: &[PatientEndpointVector],
    spec: &MaxTPermutationSpec,
) -> Result<MaxTPermutationResult, CohortInferenceError> {
    complete_family(patients, None, spec, MaxTCorrection::StepDown)
}

/// Jointly test an endpoint family while moving patient labels only within exact blocks.
pub fn max_t_multiple_endpoint_blocked_permutation(
    patients: &[PatientEndpointVector],
    assignments: &[PatientExchangeabilityBlock],
    spec: &MaxTPermutationSpec,
) -> Result<MaxTPermutationResult, CohortInferenceError> {
    complete_family(
        patients,
        Some(assignments),
        spec,
        MaxTCorrection::SingleStep,
    )
}

/// Apply step-down Max-T while moving patient labels only within exact blocks.
pub fn max_t_multiple_endpoint_blocked_step_down_permutation(
    patients: &[PatientEndpointVector],
    assignments: &[PatientExchangeabilityBlock],
    spec: &MaxTPermutationSpec,
) -> Result<MaxTPermutationResult, CohortInferenceError> {
    complete_family(patients, Some(assignments), spec, MaxTCorrection::StepDown)
}

fn complete_family(
    patients: &[PatientEndpointVector],
    assignments: Option<&[PatientExchangeabilityBlock]>,
    spec: &MaxTPermutationSpec,
    correction: MaxTCorrection,
) -> Result<MaxTPermutationResult, CohortInferenceError> {
    let groups = IndependentGroups::new(patients, spec)?;
    let design = match assignments {
        Some(assignments) => {
            let ids = patients
                .iter()
                .map(|p| p.patient_id.clone())
                .collect::<Vec<_>>();
            compile_blocked_population_independence(
                &ids,
                &groups.labels,
                assignments,
                spec.permutations,
                spec.seed,
                MAX_T_NAMESPACE,
                InferenceAlternative::TwoSided,
            )?
        }
        None => InferenceDesign::population_independence_with_alternative(
            patients.len(),
            spec.permutations,
            spec.seed,
            MAX_T_NAMESPACE,
            InferenceAlternative::TwoSided,
        )
        .map_err(|error| CohortInferenceError::InvalidInput(error.to_string()))?,
    }
    .declare_complete_endpoint_family_max_t();
    let (endpoints, critical_value) = groups.test_family(
        0..patients[0].endpoints.len(),
        &design,
        spec.alpha,
        correction,
    )?;
    Ok(MaxTPermutationResult {
        inference_design: design,
        correction,
        group_a_count: groups.group_a_count,
        group_b_count: patients.len() - groups.group_a_count,
        endpoints,
        critical_value,
        alpha: spec.alpha,
        permutations_requested: spec.permutations,
        seed: spec.seed,
    })
}

struct IndependentGroups<'a> {
    patients: &'a [PatientEndpointVector],
    labels: Vec<bool>,
    group_a_count: usize,
}

impl<'a> IndependentGroups<'a> {
    fn new(
        patients: &'a [PatientEndpointVector],
        spec: &MaxTPermutationSpec,
    ) -> Result<Self, CohortInferenceError> {
        validate_two_group_labels(&spec.group_a, &spec.group_b)?;
        validate_permutation_count(spec.permutations)?;
        validate_alpha(spec.alpha, "Max-T")?;
        if patients.is_empty() || patients.len() > MAXIMUM_PATIENTS {
            return Err(CohortInferenceError::InvalidInput(format!(
                "Max-T requires 1 to {MAXIMUM_PATIENTS} patient vectors"
            )));
        }
        let endpoints = &patients[0].endpoints;
        validate_endpoint_names(endpoints, "Max-T")?;
        let mut patient_ids = HashSet::with_capacity(patients.len());
        let mut group_a_count = 0usize;
        let mut labels = Vec::with_capacity(patients.len());
        for patient in patients {
            crate::require_identifier("patient_id", &patient.patient_id)?;
            if !patient_ids.insert(patient.patient_id.as_str()) {
                return Err(CohortInferenceError::InvalidInput(format!(
                    "duplicate patient vector: {}",
                    patient.patient_id
                )));
            }
            if patient.group == spec.group_a {
                labels.push(true);
                group_a_count += 1;
            } else if patient.group == spec.group_b {
                labels.push(false);
            } else {
                return Err(CohortInferenceError::InvalidInput(format!(
                    "patient {} has undeclared group {:?}",
                    patient.patient_id, patient.group
                )));
            }
            if patient.endpoints != *endpoints || patient.values.len() != endpoints.len() {
                return Err(CohortInferenceError::InvalidInput(format!(
                    "patient {} does not have the exact complete endpoint family",
                    patient.patient_id
                )));
            }
            if patient.values.iter().any(|value| !value.is_finite()) {
                return Err(CohortInferenceError::InvalidInput(format!(
                    "patient {} has a non-finite endpoint value",
                    patient.patient_id
                )));
            }
        }
        if group_a_count < 2 || patients.len() - group_a_count < 2 {
            return Err(CohortInferenceError::InvalidInput(
                "each group must contain at least two patients".into(),
            ));
        }
        validate_work(
            patients.len(),
            endpoints.len(),
            spec.permutations,
            "Max-T patient",
        )?;
        Ok(Self {
            patients,
            labels,
            group_a_count,
        })
    }

    fn test_family(
        &self,
        family: Range<usize>,
        design: &InferenceDesign,
        alpha: f64,
        correction: MaxTCorrection,
    ) -> Result<(Vec<MaxTEndpointResult>, f64), CohortInferenceError> {
        let mut values = Vec::with_capacity(self.patients.len());
        let mut contrast = |endpoint: usize, labels: &[bool]| {
            values.clear();
            values.extend(self.patients.iter().map(|p| p.values[endpoint]));
            welch_contrast(&values, labels)
        };
        let observed = family
            .clone()
            .map(|endpoint| contrast(endpoint, &self.labels))
            .collect::<Result<Vec<_>, _>>()?;
        let statistics = observed.iter().map(|c| c.studentized).collect::<Vec<_>>();
        let mut labels = vec![false; self.patients.len()];
        let (adjusted, critical_value) =
            adjust_max_t(&statistics, design, alpha, correction, |replicate, null| {
                let indices = design
                    .permuted_indices(replicate)
                    .map_err(|error| CohortInferenceError::InvalidInput(error.to_string()))?;
                for (label, &source) in labels.iter_mut().zip(indices.iter()) {
                    *label = self.labels[source];
                }
                for (statistic, endpoint) in null.iter_mut().zip(family.clone()) {
                    *statistic = contrast(endpoint, &labels)?.studentized;
                }
                Ok(())
            })?;
        let endpoints = self.patients[0].endpoints[family]
            .iter()
            .zip(observed.into_iter().zip(adjusted))
            .map(
                |(endpoint, (contrast, adjusted_p_value))| MaxTEndpointResult {
                    endpoint: endpoint.clone(),
                    effect_group_a_minus_group_b: contrast.effect,
                    studentized_statistic: contrast.studentized,
                    adjusted_p_value,
                },
            )
            .collect();
        Ok((endpoints, critical_value))
    }
}

/// Each replicate supplies one signed statistic per endpoint in the original family order.
pub(super) fn adjust_max_t(
    observed: &[f64],
    design: &InferenceDesign,
    alpha: f64,
    correction: MaxTCorrection,
    mut fill_null: impl FnMut(usize, &mut [f64]) -> Result<(), CohortInferenceError>,
) -> Result<(Vec<f64>, f64), CohortInferenceError> {
    let permutations = design.permutations();
    let order = (correction == MaxTCorrection::StepDown).then(|| max_t_observed_order(observed));
    let mut exceedances = vec![0usize; observed.len()];
    let mut maxima = Vec::with_capacity(permutations);
    let mut null = vec![0.0; observed.len()];
    for replicate in 0..permutations {
        fill_null(replicate, &mut null)?;
        let maximum = null.iter().map(|value| value.abs()).fold(0.0_f64, f64::max);
        // A zero-spread sign flip counts as an exceedance. Its critical value is checked below.
        if !maximum.is_finite() && design.null_family() != InferenceNullFamily::PairedSignFlip {
            return Err(CohortInferenceError::NumericalFailure(
                "Max-T null maximum is non-finite".into(),
            ));
        }
        maxima.push(maximum);
        if let Some(order) = &order {
            accumulate_step_down_exceedances(observed, order, &null, &mut exceedances);
        } else {
            for (count, statistic) in exceedances.iter_mut().zip(observed) {
                *count += usize::from(maximum >= statistic.abs());
            }
        }
    }
    maxima.sort_by(f64::total_cmp);
    let denominator = (permutations + 1) as f64;
    let rank = ((1.0 - alpha) * denominator).ceil() as usize;
    let critical_value = maxima[rank.saturating_sub(1).min(maxima.len() - 1)];
    if !critical_value.is_finite() {
        return Err(CohortInferenceError::NumericalFailure(
            "paired Max-T critical value is infinite because too many sign-flip replicates have zero spread".into(),
        ));
    }
    let mut adjusted = exceedances
        .into_iter()
        .map(|count| (count as f64 + 1.0) / denominator)
        .collect::<Vec<_>>();
    if let Some(order) = order {
        let mut previous = 0.0_f64;
        for index in order {
            previous = previous.max(adjusted[index]);
            adjusted[index] = previous;
        }
    }
    Ok((adjusted, critical_value))
}

pub(crate) fn max_t_observed_order(observed_statistics: &[f64]) -> Vec<usize> {
    let mut order = (0..observed_statistics.len()).collect::<Vec<_>>();
    order.sort_by(|left, right| {
        observed_statistics[*right]
            .abs()
            .total_cmp(&observed_statistics[*left].abs())
            .then_with(|| left.cmp(right))
    });
    order
}

fn accumulate_step_down_exceedances(
    observed_statistics: &[f64],
    observed_order: &[usize],
    null_statistics: &[f64],
    exceedances: &mut [usize],
) {
    let mut running_maximum = 0.0_f64;
    let mut tied_end = observed_order.len();
    while tied_end > 0 {
        let observed_statistic = observed_statistics[observed_order[tied_end - 1]].abs();
        let mut tied_start = tied_end - 1;
        while tied_start > 0
            && observed_statistics[observed_order[tied_start - 1]]
                .abs()
                .total_cmp(&observed_statistic)
                .is_eq()
        {
            tied_start -= 1;
        }
        for endpoint_index in &observed_order[tied_start..tied_end] {
            running_maximum = running_maximum.max(null_statistics[*endpoint_index].abs());
        }
        let exceeds = running_maximum >= observed_statistic;
        for endpoint_index in &observed_order[tied_start..tied_end] {
            exceedances[*endpoint_index] += usize::from(exceeds);
        }
        tied_end = tied_start;
    }
}

pub(super) fn validate_alpha(alpha: f64, method: &str) -> Result<(), CohortInferenceError> {
    if !(alpha.is_finite() && alpha > 0.0 && alpha < 1.0) {
        return Err(CohortInferenceError::InvalidInput(format!(
            "{method} alpha must be finite and strictly between zero and one"
        )));
    }
    Ok(())
}

pub(super) fn validate_endpoint_names(
    endpoints: &[String],
    method: &str,
) -> Result<(), CohortInferenceError> {
    if endpoints.is_empty() {
        return Err(CohortInferenceError::InvalidInput(format!(
            "{method} requires non-empty endpoint names"
        )));
    }
    let subject = format!("{method} endpoint name");
    for endpoint in endpoints {
        crate::require_identifier(&subject, endpoint)?;
    }
    if endpoints.iter().collect::<HashSet<_>>().len() != endpoints.len() {
        return Err(CohortInferenceError::InvalidInput(format!(
            "{method} endpoint names must be unique"
        )));
    }
    Ok(())
}

pub(super) fn validate_work(
    units: usize,
    endpoints: usize,
    permutations: usize,
    unit: &str,
) -> Result<(), CohortInferenceError> {
    let work = units
        .checked_mul(endpoints)
        .and_then(|value| value.checked_mul(permutations + 1));
    if work.is_none_or(|value| value > MAXIMUM_MAX_T_EVALUATIONS) {
        return Err(CohortInferenceError::InvalidInput(format!(
            "{unit}-by-endpoint-by-permutation work exceeds the {MAXIMUM_MAX_T_EVALUATIONS}-evaluation limit"
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn observed_statistics_match_hand_oracle() {
        let patients = [
            ("a-1", "A", [8.0, 4.0]),
            ("a-2", "A", [9.0, 7.0]),
            ("b-1", "B", [1.0, 2.0]),
            ("b-2", "B", [2.0, 3.0]),
        ]
        .into_iter()
        .map(|(patient, group, values)| PatientEndpointVector {
            patient_id: patient.into(),
            group: group.into(),
            endpoints: vec!["e1".into(), "e2".into()],
            values: values.into(),
        })
        .collect::<Vec<_>>();
        let result = max_t_multiple_endpoint_permutation(
            &patients,
            &MaxTPermutationSpec {
                group_a: "A".into(),
                group_b: "B".into(),
                permutations: 99,
                seed: 41,
                alpha: 0.05,
            },
        )
        .expect("Max-T result");
        assert_eq!(result.endpoints[0].effect_group_a_minus_group_b, 7.0);
        assert!((result.endpoints[0].studentized_statistic - 9.899_494_936_611_665).abs() < 1e-12);
        assert_eq!(result.endpoints[1].effect_group_a_minus_group_b, 3.0);
        assert!(
            (result.endpoints[1].studentized_statistic - 1.897_366_596_101_027_5).abs() < 1e-12
        );
    }
}
