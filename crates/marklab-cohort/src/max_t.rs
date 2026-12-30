use std::{collections::HashSet, ops::Range};

use marklab_core::Enclosure;

use super::{
    inference_design::{
        compile_population_independence, design_error, is_group_a, validate_permutation_count,
        validate_two_group_labels,
    },
    numeric::{largest_magnitude, Studentized},
    welch_contrast, CohortInferenceError, InferenceAlternative, InferenceDesign,
    InferenceNullFamily, PatientExchangeabilityBlock, MAXIMUM_PATIENTS,
};

const MAX_T_NAMESPACE: u64 = 0x6d61_785f_745f_7065;
const HIERARCHICAL_MAX_T_NAMESPACE: u64 = 0x6869_6572_6d61_7874;
const MAXIMUM_MAX_T_EVALUATIONS: usize = 100_000_000;

#[derive(Clone, Debug)]
pub struct PatientEndpointVector {
    pub patient_id: String,
    pub group: String,
    pub endpoints: Vec<String>,
    pub values: Vec<f64>,
}

#[derive(Clone, Debug)]
pub struct MaxTPermutationSpec {
    pub group_a: String,
    pub group_b: String,
    pub permutations: usize,
    pub seed: u64,
    pub alpha: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct MaxTEndpointResult {
    pub endpoint: String,
    pub effect_group_a_minus_group_b: f64,
    pub studentized_statistic: f64,
    pub adjusted_p_value: f64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MaxTCorrection {
    SingleStep,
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

#[derive(Clone, Debug, PartialEq)]
pub struct MaxTPermutationResult {
    pub inference_design: InferenceDesign,
    pub correction: MaxTCorrection,
    pub group_a_count: usize,
    pub group_b_count: usize,
    pub endpoints: Vec<MaxTEndpointResult>,
    pub critical_value: f64,
    pub alpha: f64,
    pub permutations_requested: usize,
    pub seed: u64,
}

#[derive(Clone, Debug)]
pub struct OrderedEndpointFamily {
    pub family: String,
    pub endpoints: Vec<String>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct HierarchicalMaxTEndpointResult {
    pub endpoint: String,
    pub effect_group_a_minus_group_b: f64,
    pub studentized_statistic: f64,
    /// Local Max-T adjusted p-value, also reported for closed families.
    pub local_adjusted_p_value: f64,
    /// Whether the family was open and this endpoint passed the family-wise alpha.
    pub rejected: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub struct HierarchicalMaxTFamilyResult {
    pub order: usize,
    pub family: String,
    /// Whether every preceding family rejected every one of its endpoints.
    pub opened: bool,
    /// Whether this family was open and rejected every endpoint, opening any successor.
    pub all_endpoints_rejected: bool,
    pub critical_value: f64,
    pub endpoints: Vec<HierarchicalMaxTEndpointResult>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct HierarchicalMaxTResult {
    pub inference_design: InferenceDesign,
    pub correction: MaxTCorrection,
    pub group_a_count: usize,
    pub group_b_count: usize,
    pub families: Vec<HierarchicalMaxTFamilyResult>,
    pub opened_family_count: usize,
    pub alpha: f64,
    pub permutations_requested: usize,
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
    let design = InferenceDesign::population_independence(
        patients.len(),
        spec.permutations,
        spec.seed,
        HIERARCHICAL_MAX_T_NAMESPACE,
        InferenceAlternative::TwoSided,
    )
    .map_err(design_error)?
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

pub fn max_t_multiple_endpoint_permutation(
    patients: &[PatientEndpointVector],
    spec: &MaxTPermutationSpec,
) -> Result<MaxTPermutationResult, CohortInferenceError> {
    complete_family(patients, None, None, spec, MaxTCorrection::SingleStep)
}

pub fn max_t_multiple_endpoint_step_down_permutation(
    patients: &[PatientEndpointVector],
    spec: &MaxTPermutationSpec,
) -> Result<MaxTPermutationResult, CohortInferenceError> {
    complete_family(patients, None, None, spec, MaxTCorrection::StepDown)
}

pub fn max_t_multiple_endpoint_blocked_permutation(
    patients: &[PatientEndpointVector],
    assignments: &[PatientExchangeabilityBlock],
    spec: &MaxTPermutationSpec,
) -> Result<MaxTPermutationResult, CohortInferenceError> {
    complete_family(
        patients,
        None,
        Some(assignments),
        spec,
        MaxTCorrection::SingleStep,
    )
}

pub fn max_t_multiple_endpoint_blocked_step_down_permutation(
    patients: &[PatientEndpointVector],
    assignments: &[PatientExchangeabilityBlock],
    spec: &MaxTPermutationSpec,
) -> Result<MaxTPermutationResult, CohortInferenceError> {
    complete_family(
        patients,
        None,
        Some(assignments),
        spec,
        MaxTCorrection::StepDown,
    )
}

/// `magnitudes` replaces the largest patient value per endpoint when patient values are
/// themselves sums of larger terms.
pub(super) fn complete_family(
    patients: &[PatientEndpointVector],
    magnitudes: Option<Vec<f64>>,
    assignments: Option<&[PatientExchangeabilityBlock]>,
    spec: &MaxTPermutationSpec,
    correction: MaxTCorrection,
) -> Result<MaxTPermutationResult, CohortInferenceError> {
    let mut groups = IndependentGroups::new(patients, spec)?;
    if let Some(magnitudes) = magnitudes {
        groups.magnitudes = magnitudes;
    }
    let design = compile_population_independence(
        patients.iter().map(|p| p.patient_id.as_str()),
        &groups.labels,
        assignments,
        "endpoint",
        spec.permutations,
        spec.seed,
        MAX_T_NAMESPACE,
        InferenceAlternative::TwoSided,
    )?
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
    magnitudes: Vec<f64>,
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
            let in_group_a = is_group_a(
                &patient.patient_id,
                &patient.group,
                &spec.group_a,
                &spec.group_b,
            )?;
            group_a_count += usize::from(in_group_a);
            labels.push(in_group_a);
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
            magnitudes: (0..endpoints.len())
                .map(|endpoint| largest_magnitude(patients.iter().map(|p| p.values[endpoint])))
                .collect(),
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
        let statistics = observed
            .iter()
            .zip(&self.magnitudes[family.clone()])
            .map(|(contrast, magnitude)| contrast.studentized(*magnitude))
            .collect::<Vec<_>>();
        let mut labels = vec![false; self.patients.len()];
        let (adjusted, critical_value) =
            adjust_max_t(&statistics, design, alpha, correction, |replicate, null| {
                design.permute_labels_into(&self.labels, replicate, &mut labels)?;
                for (statistic, endpoint) in null.iter_mut().zip(family.clone()) {
                    *statistic =
                        contrast(endpoint, &labels)?.studentized(self.magnitudes[endpoint]);
                }
                Ok(())
            })?;
        let endpoints = self.patients[0].endpoints[family]
            .iter()
            .zip(observed.into_iter().zip(statistics).zip(adjusted))
            .map(
                |(endpoint, ((contrast, statistic), adjusted_p_value))| MaxTEndpointResult {
                    endpoint: endpoint.clone(),
                    effect_group_a_minus_group_b: contrast.effect,
                    studentized_statistic: statistic.value,
                    adjusted_p_value,
                },
            )
            .collect();
        Ok((endpoints, critical_value))
    }
}

/// Each replicate supplies one signed statistic per endpoint in the original family order.
pub(super) fn adjust_max_t(
    observed: &[Studentized],
    design: &InferenceDesign,
    alpha: f64,
    correction: MaxTCorrection,
    mut fill_null: impl FnMut(usize, &mut [Studentized]) -> Result<(), CohortInferenceError>,
) -> Result<(Vec<f64>, f64), CohortInferenceError> {
    let permutations = design.permutations();
    let order = (correction == MaxTCorrection::StepDown)
        .then(|| descending_order(observed.iter().map(|statistic| statistic.value.abs())));
    let mut exceedances = vec![0usize; observed.len()];
    let mut maxima = Vec::with_capacity(permutations);
    let mut null = observed.to_vec();
    for replicate in 0..permutations {
        fill_null(replicate, &mut null)?;
        let maximum = null
            .iter()
            .map(|statistic| statistic.value.abs())
            .fold(0.0_f64, f64::max);
        // Zero-spread sign flips count as exceedances.
        if !maximum.is_finite() && design.null_family() != InferenceNullFamily::PairedSignFlip {
            return Err(CohortInferenceError::NumericalFailure(
                "Max-T null maximum is non-finite".into(),
            ));
        }
        maxima.push(maximum);
        if let Some(order) = &order {
            accumulate_step_down_exceedances(observed, order, &null, &mut exceedances);
        } else {
            let maximum = largest_bounds(null.iter().map(|statistic| statistic.bounds));
            for (count, statistic) in exceedances.iter_mut().zip(observed) {
                *count += usize::from(maximum.at_least(statistic.bounds.abs()));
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

/// Indices from the largest value to the smallest. Equal values keep their input order.
pub(crate) fn descending_order(values: impl Iterator<Item = f64>) -> Vec<usize> {
    let values = values.collect::<Vec<_>>();
    let mut order = (0..values.len()).collect::<Vec<_>>();
    order.sort_by(|left, right| values[*right].total_cmp(&values[*left]));
    order
}

/// Bounds of the largest magnitude.
pub(crate) fn largest_bounds(statistics: impl Iterator<Item = Enclosure>) -> Enclosure {
    statistics.fold(Enclosure::around(0.0, 0.0), |largest, statistic| {
        largest.max(statistic.abs())
    })
}

fn accumulate_step_down_exceedances(
    observed: &[Studentized],
    observed_order: &[usize],
    null: &[Studentized],
    exceedances: &mut [usize],
) {
    let mut running_maximum = Enclosure::around(0.0, 0.0);
    let mut tied_end = observed_order.len();
    while tied_end > 0 {
        let observed_statistic = observed[observed_order[tied_end - 1]];
        let mut tied_start = tied_end - 1;
        while tied_start > 0
            && observed[observed_order[tied_start - 1]]
                .value
                .abs()
                .total_cmp(&observed_statistic.value.abs())
                .is_eq()
        {
            tied_start -= 1;
        }
        for endpoint_index in &observed_order[tied_start..tied_end] {
            running_maximum = running_maximum.max(null[*endpoint_index].bounds.abs());
        }
        let exceeds = running_maximum.at_least(observed_statistic.bounds.abs());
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
