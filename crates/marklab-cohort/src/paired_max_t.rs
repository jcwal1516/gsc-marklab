use super::{
    inference_design::design_error,
    max_t::{adjust_max_t, validate_alpha, validate_endpoint_names, validate_work},
    numeric::{largest_magnitude, mean_standard_error, sign_flip_replicate_statistic, Studentized},
    paired::{pair_by_patient, validate_conditions, PairMember},
    CohortInferenceError, InferenceDesign, MaxTCorrection, MAXIMUM_PATIENTS,
};

const PAIRED_MAX_T_NAMESPACE: u64 = 0x7061_6972_6d61_7874;

#[derive(Clone, Debug)]
pub struct PairedPatientEndpointVector {
    pub patient_id: String,
    pub condition: String,
    pub endpoints: Vec<String>,
    pub values: Vec<f64>,
}

#[derive(Clone, Debug)]
pub struct PairedMaxTPermutationSpec {
    pub condition_a: String,
    pub condition_b: String,
    pub permutations: usize,
    pub seed: u64,
    pub alpha: f64,
    pub correction: MaxTCorrection,
}

#[derive(Clone, Debug, PartialEq)]
pub struct PairedMaxTEndpointResult {
    pub endpoint: String,
    pub effect_condition_b_minus_condition_a: f64,
    pub studentized_statistic: f64,
    pub adjusted_p_value: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct PairedMaxTPermutationResult {
    pub inference_design: InferenceDesign,
    pub correction: MaxTCorrection,
    pub pair_count: usize,
    pub condition_a: String,
    pub condition_b: String,
    pub endpoints: Vec<PairedMaxTEndpointResult>,
    pub critical_value: f64,
    pub alpha: f64,
    pub permutations_requested: usize,
    pub seed: u64,
}

/// Zero-spread sign flips contribute infinite statistics to maxima that include the
/// endpoint. An infinite critical value prevents reporting the test.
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
    let magnitudes = (0..endpoint_count)
        .map(|endpoint| {
            largest_magnitude(pairs.iter().flat_map(|pair| {
                [
                    pair.condition_a.values[endpoint],
                    pair.condition_b.values[endpoint],
                ]
            }))
        })
        .collect::<Vec<_>>();
    let observed_statistics = observed
        .iter()
        .zip(&magnitudes)
        .map(|(summary, magnitude)| {
            Studentized::new(summary.mean, summary.standard_error, *magnitude)
        })
        .collect::<Vec<_>>();
    let design = InferenceDesign::paired_vector_sign_flip(
        pairs.len(),
        spec.permutations,
        spec.seed,
        PAIRED_MAX_T_NAMESPACE,
    )
    .map_err(design_error)?
    .declare_complete_endpoint_family_max_t();

    let mut signed = vec![0.0; pairs.len()];
    let (adjusted, critical_value) = adjust_max_t(
        &observed_statistics,
        &design,
        spec.alpha,
        spec.correction,
        |replicate, null| {
            let signs = design
                .paired_difference_signs(replicate)
                .map_err(design_error)?;
            for ((statistic, endpoint_differences), magnitude) in
                null.iter_mut().zip(&differences).zip(&magnitudes)
            {
                for ((target, difference), sign) in signed
                    .iter_mut()
                    .zip(endpoint_differences)
                    .zip(signs.iter())
                {
                    *target = *difference * f64::from(*sign);
                }
                *statistic = sign_flip_replicate_statistic(&signed, *magnitude)?;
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
            studentized_statistic: observed_statistics[index].value,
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
