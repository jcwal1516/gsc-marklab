use super::{
    max_t::{adjust_max_t, validate_alpha, validate_endpoint_names, validate_work},
    numeric::{mean_standard_error, sign_flip_replicate_statistic},
    paired::{pair_by_patient, validate_conditions, PairMember},
    CohortInferenceError, InferenceDesign, MaxTCorrection, MAXIMUM_PATIENTS,
};

const PAIRED_MAX_T_NAMESPACE: u64 = 0x7061_6972_6d61_7874;

/// One complete condition-specific endpoint vector belonging to one patient pair.
#[derive(Clone, Debug)]
pub struct PairedPatientEndpointVector {
    /// Stable patient-pair identifier.
    pub patient_id: String,
    /// Exact declared condition label.
    pub condition: String,
    /// Exact ordered endpoint names shared by every condition vector.
    pub endpoints: Vec<String>,
    /// Finite values aligned to `endpoints`.
    pub values: Vec<f64>,
}

/// Frozen paired endpoint-family Max-T design.
#[derive(Clone, Debug)]
pub struct PairedMaxTPermutationSpec {
    /// First condition label; effects are condition B minus condition A.
    pub condition_a: String,
    /// Second condition label.
    pub condition_b: String,
    /// Positive bounded sign-flip count.
    pub permutations: usize,
    /// Base deterministic seed.
    pub seed: u64,
    /// Family-wise error rate used for the initial complete-family critical value.
    pub alpha: f64,
    /// Single-step or step-down Max-T adjustment.
    pub correction: MaxTCorrection,
}

/// One paired endpoint's observed and family-wise adjusted result.
#[derive(Clone, Debug, PartialEq)]
pub struct PairedMaxTEndpointResult {
    /// Exact endpoint name.
    pub endpoint: String,
    /// Mean exact condition-B-minus-condition-A patient difference.
    pub effect_condition_b_minus_condition_a: f64,
    /// Studentized mean paired difference.
    pub studentized_statistic: f64,
    /// Inclusive-plus-one Max-T adjusted p-value.
    pub adjusted_p_value: f64,
}

/// Patient-paired endpoint-family Max-T result.
#[derive(Clone, Debug, PartialEq)]
pub struct PairedMaxTPermutationResult {
    /// Exact paired vector sign-flip design.
    pub inference_design: InferenceDesign,
    /// Exact multiplicity correction.
    pub correction: MaxTCorrection,
    /// Number of complete independent patient pairs.
    pub pair_count: usize,
    /// Exact first condition label.
    pub condition_a: String,
    /// Exact second condition label.
    pub condition_b: String,
    /// Ordered endpoint results.
    pub endpoints: Vec<PairedMaxTEndpointResult>,
    /// Conservative empirical complete-family `(1-alpha)` null maximum threshold.
    pub critical_value: f64,
    /// Family-wise alpha.
    pub alpha: f64,
    /// Requested sign-flip count.
    pub permutations_requested: usize,
    /// Base seed.
    pub seed: u64,
}

/// Test a complete paired endpoint family while signing each patient's difference vector once.
///
/// A replicate in which an endpoint's flipped differences have zero spread has an infinite
/// maximum and exceeds every observed statistic; the test fails only when such replicates
/// make the reported critical value infinite.
pub fn paired_max_t_permutation(
    records: &[PairedPatientEndpointVector],
    spec: &PairedMaxTPermutationSpec,
) -> Result<PairedMaxTPermutationResult, CohortInferenceError> {
    validate_conditions(&spec.condition_a, &spec.condition_b, spec.permutations)?;
    validate_alpha(spec.alpha, "paired Max-T")?;
    if records.is_empty() || records.len() > MAXIMUM_PATIENTS.saturating_mul(2) {
        return Err(CohortInferenceError::InvalidInput(format!(
            "paired Max-T requires 1 to {} condition vectors",
            MAXIMUM_PATIENTS * 2
        )));
    }
    let endpoints = &records[0].endpoints;
    validate_endpoint_names(endpoints, "paired Max-T")?;
    let pairs = pair_by_patient(records, &spec.condition_a, &spec.condition_b)?;
    let endpoint_count = endpoints.len();
    validate_work(
        pairs.len(),
        endpoint_count,
        spec.permutations,
        "paired Max-T pair",
    )?;

    let differences = (0..endpoint_count)
        .map(|endpoint| {
            pairs
                .iter()
                .map(|pair| pair.condition_b.values[endpoint] - pair.condition_a.values[endpoint])
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    if differences.iter().flatten().any(|value| !value.is_finite()) {
        return Err(CohortInferenceError::NumericalFailure(
            "paired endpoint subtraction produced a non-finite difference".into(),
        ));
    }
    let observed = differences
        .iter()
        .map(|values| mean_standard_error(values))
        .collect::<Result<Vec<_>, _>>()?;
    let observed_statistics = observed
        .iter()
        .map(|summary| summary.mean / summary.standard_error)
        .collect::<Vec<_>>();
    let design = InferenceDesign::paired_vector_sign_flip(
        pairs.len(),
        spec.permutations,
        spec.seed,
        PAIRED_MAX_T_NAMESPACE,
    )
    .map_err(|error| CohortInferenceError::InvalidInput(error.to_string()))?
    .declare_complete_endpoint_family_max_t();

    let mut signed = vec![0.0; pairs.len()];
    let (adjusted, critical_value) = adjust_max_t(
        &observed_statistics,
        &design,
        spec.alpha,
        spec.correction,
        |replicate, null| {
            let signs = design
                .paired_difference_vector_signs(replicate)
                .map_err(|error| CohortInferenceError::InvalidInput(error.to_string()))?;
            for (statistic, endpoint_differences) in null.iter_mut().zip(&differences) {
                for ((target, difference), sign) in signed
                    .iter_mut()
                    .zip(endpoint_differences)
                    .zip(signs.iter())
                {
                    *target = *difference * f64::from(*sign);
                }
                *statistic = sign_flip_replicate_statistic(&signed)?;
            }
            Ok(())
        },
    )?;
    let endpoints = endpoints
        .iter()
        .enumerate()
        .map(|(index, endpoint)| PairedMaxTEndpointResult {
            endpoint: endpoint.clone(),
            effect_condition_b_minus_condition_a: observed[index].mean,
            studentized_statistic: observed_statistics[index],
            adjusted_p_value: adjusted[index],
        })
        .collect();

    Ok(PairedMaxTPermutationResult {
        inference_design: design,
        correction: spec.correction,
        pair_count: pairs.len(),
        condition_a: spec.condition_a.clone(),
        condition_b: spec.condition_b.clone(),
        endpoints,
        critical_value,
        alpha: spec.alpha,
        permutations_requested: spec.permutations,
        seed: spec.seed,
    })
}

impl PairMember for PairedPatientEndpointVector {
    const TOO_FEW: &'static str = "paired Max-T requires at least two complete patient pairs";
    const DUPLICATE: &'static str = "a duplicate condition vector";
    const MISSING: &'static str = "a declared condition vector";

    fn checked_key(&self, first: &Self) -> Result<(&str, &str), CohortInferenceError> {
        crate::require_identifier("patient_id", &self.patient_id)?;
        if self.endpoints != first.endpoints || self.values.len() != first.endpoints.len() {
            return Err(CohortInferenceError::InvalidInput(format!(
                "patient {} does not have the exact complete paired endpoint family",
                self.patient_id
            )));
        }
        if self.values.iter().any(|value| !value.is_finite()) {
            return Err(CohortInferenceError::InvalidInput(format!(
                "patient {} has a non-finite paired endpoint value",
                self.patient_id
            )));
        }
        Ok((&self.patient_id, &self.condition))
    }
}
