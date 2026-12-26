use super::*;

#[allow(clippy::too_many_arguments)]
pub(crate) fn compile_population_independence<'id>(
    patient_ids: impl ExactSizeIterator<Item = &'id str>,
    observed_labels: &[bool],
    assignments: Option<&[PatientExchangeabilityBlock]>,
    subject: &str,
    permutations: usize,
    seed: u64,
    seed_namespace: u64,
    alternative: InferenceAlternative,
) -> Result<InferenceDesign, CohortInferenceError> {
    let Some(assignments) = assignments else {
        return InferenceDesign::population_independence(
            observed_labels.len(),
            permutations,
            seed,
            seed_namespace,
            alternative,
        )
        .map_err(design_error);
    };
    if patient_ids.len() != observed_labels.len() {
        return Err(CohortInferenceError::InvalidInput(format!(
            "blocked {subject} design requires exactly one assignment per patient"
        )));
    }
    let blocks = align_patient_blocks(patient_ids, assignments, subject)?;
    let design = InferenceDesign::blocked_population_independence(
        &blocks,
        permutations,
        seed,
        seed_namespace,
        alternative,
    )
    .map_err(design_error)?;
    design.require_mixed_block(observed_labels, subject)?;
    Ok(design)
}

pub(crate) fn compile_patient_labels(
    blocks: &[Option<String>],
    observed_labels: &[bool],
    permutations: usize,
    seed: u64,
    alternative: InferenceAlternative,
) -> Result<InferenceDesign, CohortInferenceError> {
    let design =
        InferenceDesign::patient_label_permutation(blocks, permutations, seed, alternative)
            .map_err(design_error)?;
    if blocks.iter().any(Option::is_some) {
        design.require_mixed_block(observed_labels, "declared")?;
    }
    Ok(design)
}

pub(crate) fn align_patient_blocks<'id, 'block>(
    patient_ids: impl ExactSizeIterator<Item = &'id str>,
    assignments: &'block [PatientExchangeabilityBlock],
    context: &str,
) -> Result<Vec<&'block str>, CohortInferenceError> {
    if assignments.len() != patient_ids.len() {
        return Err(CohortInferenceError::InvalidInput(format!(
            "blocked {context} design requires exactly one assignment per patient"
        )));
    }
    let mut by_patient = BTreeMap::<&str, &str>::new();
    for assignment in assignments {
        if by_patient
            .insert(assignment.patient_id(), assignment.block())
            .is_some()
        {
            return Err(CohortInferenceError::InvalidInput(format!(
                "duplicate {context} block assignment for patient {}",
                assignment.patient_id()
            )));
        }
    }
    let mut blocks = Vec::new();
    blocks
        .try_reserve_exact(patient_ids.len())
        .map_err(|_| CohortInferenceError::InvalidInput("block allocation failed".into()))?;
    for patient_id in patient_ids {
        let block = by_patient.remove(patient_id).ok_or_else(|| {
            CohortInferenceError::InvalidInput(format!(
                "missing {context} block assignment for patient {patient_id}"
            ))
        })?;
        blocks.push(block);
    }
    if let Some(patient_id) = by_patient.keys().next() {
        return Err(CohortInferenceError::InvalidInput(format!(
            "{context} block assignment names unknown patient {patient_id}"
        )));
    }
    Ok(blocks)
}

impl InferenceDesign {
    /// Blocks that never mix the two groups leave no label permutation that changes the contrast.
    fn require_mixed_block(
        &self,
        labels: &[bool],
        subject: &str,
    ) -> Result<(), CohortInferenceError> {
        if self.blocks().iter().any(|indices| {
            indices.iter().any(|index| labels[*index])
                && indices.iter().any(|index| !labels[*index])
        }) {
            Ok(())
        } else {
            Err(CohortInferenceError::InvalidInput(format!(
                "{subject} blocks are fully confounded with group"
            )))
        }
    }

    pub(crate) fn permute_labels_into(
        &self,
        observed: &[bool],
        replicate: usize,
        labels: &mut [bool],
    ) -> Result<(), CohortInferenceError> {
        let indices = self.permuted_indices(replicate).map_err(design_error)?;
        for (label, &source) in labels.iter_mut().zip(indices.iter()) {
            *label = observed[source];
        }
        Ok(())
    }

    pub(crate) fn label_p_value(
        &self,
        observed_labels: &[bool],
        observed_statistic: f64,
        mut statistic: impl FnMut(&[bool]) -> Result<f64, CohortInferenceError>,
    ) -> Result<f64, CohortInferenceError> {
        let mut labels = vec![false; observed_labels.len()];
        let mut tails = TailCounts::default();
        for replicate in 0..self.permutations() {
            self.permute_labels_into(observed_labels, replicate, &mut labels)?;
            tails.record(statistic(&labels)?, observed_statistic);
        }
        Ok(tails.p_value(self))
    }
}
