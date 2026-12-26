use super::*;

/// Block label order and within-block patient order fix the seeded permutation stream.
fn patient_blocks(blocks: &[&str]) -> Result<Vec<Vec<usize>>, InferenceDesignError> {
    let mut by_block = BTreeMap::<&str, Vec<usize>>::new();
    for (index, &block) in blocks.iter().enumerate() {
        if !marklab_core::is_valid_identifier(block) {
            return Err(InferenceDesignError::InvalidBlockLabel);
        }
        by_block.entry(block).or_default().push(index);
    }
    Ok(by_block.into_values().collect())
}

fn stratum_blocks(strata: &[u32]) -> Vec<Vec<usize>> {
    let mut by_stratum = BTreeMap::<u32, Vec<usize>>::new();
    for (index, stratum) in strata.iter().copied().enumerate() {
        by_stratum.entry(stratum).or_default().push(index);
    }
    by_stratum.into_values().collect()
}

impl InferenceDesign {
    pub(crate) fn declare_complete_endpoint_family_max_t(mut self) -> Self {
        self.multiplicity = InferenceMultiplicity::CompleteEndpointFamilyMaxT;
        self
    }

    pub(crate) fn declare_ordered_family_gatekeeping_max_t(mut self) -> Self {
        self.multiplicity = InferenceMultiplicity::OrderedFamilyGatekeepingMaxT;
        self
    }

    pub fn random_labeling(
        unit_count: usize,
        permutations: usize,
        seed: u64,
        alternative: InferenceAlternative,
    ) -> Result<Self, InferenceDesignError> {
        Self::build(
            InferenceAnalysisLevel::Cell,
            InferenceNullFamily::RandomLabeling,
            InferencePermutationUnit::CompleteScalarMark,
            vec![(0..unit_count).collect()],
            unit_count,
            permutations,
            seed,
            RANDOM_LABELING_NAMESPACE,
            alternative,
        )
    }

    pub fn stratified_random_labeling(
        strata: &[u32],
        permutations: usize,
        seed: u64,
        alternative: InferenceAlternative,
    ) -> Result<Self, InferenceDesignError> {
        Self::build(
            InferenceAnalysisLevel::Cell,
            InferenceNullFamily::StratifiedRandomLabeling,
            InferencePermutationUnit::CompleteScalarMark,
            stratum_blocks(strata),
            strata.len(),
            permutations,
            seed,
            STRATIFIED_RANDOM_LABELING_NAMESPACE,
            alternative,
        )
    }

    pub fn stratified_multivariate_random_labeling_max_t(
        strata: &[u32],
        permutations: usize,
        seed: u64,
    ) -> Result<Self, InferenceDesignError> {
        let mut design = Self::build(
            InferenceAnalysisLevel::Cell,
            InferenceNullFamily::StratifiedRandomLabeling,
            InferencePermutationUnit::CompleteMultivariateMark,
            stratum_blocks(strata),
            strata.len(),
            permutations,
            seed,
            STRATIFIED_RANDOM_LABELING_NAMESPACE ^ 0x6d75_6c74_6976_6172,
            InferenceAlternative::TwoSided,
        )?;
        design.multiplicity = InferenceMultiplicity::CompleteEndpointFamilyMaxT;
        Ok(design)
    }

    pub fn patient_label_permutation(
        blocks: &[Option<String>],
        permutations: usize,
        seed: u64,
        alternative: InferenceAlternative,
    ) -> Result<Self, InferenceDesignError> {
        let declared = blocks
            .iter()
            .filter(|block| block.as_deref().is_some_and(|value| !value.is_empty()))
            .count();
        if declared != 0 && declared != blocks.len() {
            return Err(InferenceDesignError::PartialBlockDeclaration);
        }
        let mut by_block = BTreeMap::<&str, Vec<usize>>::new();
        for (index, block) in blocks.iter().enumerate() {
            by_block
                .entry(block.as_deref().unwrap_or_default())
                .or_default()
                .push(index);
        }
        Self::build(
            InferenceAnalysisLevel::Patient,
            InferenceNullFamily::PatientLabelPermutation,
            InferencePermutationUnit::PatientLabel,
            by_block.into_values().collect(),
            blocks.len(),
            permutations,
            seed,
            PATIENT_PERMUTATION_NAMESPACE,
            alternative,
        )
    }

    pub(crate) fn population_independence(
        unit_count: usize,
        permutations: usize,
        seed: u64,
        seed_namespace: u64,
        alternative: InferenceAlternative,
    ) -> Result<Self, InferenceDesignError> {
        Self::build(
            InferenceAnalysisLevel::Patient,
            InferenceNullFamily::PopulationIndependence,
            InferencePermutationUnit::PatientLabel,
            vec![(0..unit_count).collect()],
            unit_count,
            permutations,
            seed,
            seed_namespace,
            alternative,
        )
    }

    pub(crate) fn blocked_population_independence(
        blocks: &[&str],
        permutations: usize,
        seed: u64,
        seed_namespace: u64,
        alternative: InferenceAlternative,
    ) -> Result<Self, InferenceDesignError> {
        Self::build(
            InferenceAnalysisLevel::Patient,
            InferenceNullFamily::PopulationIndependence,
            InferencePermutationUnit::PatientLabel,
            patient_blocks(blocks)?,
            blocks.len(),
            permutations,
            seed,
            seed_namespace,
            alternative,
        )
    }

    pub(crate) fn subject_residual_sign_symmetry(
        subject_count: usize,
        permutations: usize,
        seed: u64,
        seed_namespace: u64,
    ) -> Result<Self, InferenceDesignError> {
        Self::build(
            InferenceAnalysisLevel::Patient,
            InferenceNullFamily::SubjectResidualSignSymmetry,
            InferencePermutationUnit::CompleteSubjectResidualVector,
            vec![(0..subject_count).collect()],
            subject_count,
            permutations,
            seed,
            seed_namespace,
            InferenceAlternative::TwoSided,
        )
    }

    pub(crate) fn covariate_conditional_residual_permutation(
        patient_count: usize,
        permutations: usize,
        seed: u64,
        seed_namespace: u64,
        alternative: InferenceAlternative,
    ) -> Result<Self, InferenceDesignError> {
        Self::build(
            InferenceAnalysisLevel::Patient,
            InferenceNullFamily::CovariateConditionalResidualPermutation,
            InferencePermutationUnit::CompletePatientResidual,
            vec![(0..patient_count).collect()],
            patient_count,
            permutations,
            seed,
            seed_namespace,
            alternative,
        )
    }

    pub(crate) fn blocked_covariate_conditional_residual_permutation(
        blocks: &[&str],
        permutations: usize,
        seed: u64,
        seed_namespace: u64,
        alternative: InferenceAlternative,
    ) -> Result<Self, InferenceDesignError> {
        Self::build(
            InferenceAnalysisLevel::Patient,
            InferenceNullFamily::CovariateConditionalResidualPermutation,
            InferencePermutationUnit::CompletePatientResidual,
            patient_blocks(blocks)?,
            blocks.len(),
            permutations,
            seed,
            seed_namespace,
            alternative,
        )
    }

    pub(crate) fn paired_sign_flip(
        pair_count: usize,
        permutations: usize,
        seed: u64,
        seed_namespace: u64,
        alternative: InferenceAlternative,
    ) -> Result<Self, InferenceDesignError> {
        Self::build(
            InferenceAnalysisLevel::Patient,
            InferenceNullFamily::PairedSignFlip,
            InferencePermutationUnit::CompletePatientPairDifference,
            vec![(0..pair_count).collect()],
            pair_count,
            permutations,
            seed,
            seed_namespace,
            alternative,
        )
    }

    pub(crate) fn paired_vector_sign_flip(
        pair_count: usize,
        permutations: usize,
        seed: u64,
        seed_namespace: u64,
    ) -> Result<Self, InferenceDesignError> {
        Self::build(
            InferenceAnalysisLevel::Patient,
            InferenceNullFamily::PairedSignFlip,
            InferencePermutationUnit::CompletePatientPairDifferenceVector,
            vec![(0..pair_count).collect()],
            pair_count,
            permutations,
            seed,
            seed_namespace,
            InferenceAlternative::TwoSided,
        )
    }

    pub(crate) fn hierarchical_bootstrap(
        specimen_counts: &[usize],
        replicates: usize,
        seed: u64,
        seed_namespace: u64,
    ) -> Result<Self, InferenceDesignError> {
        let mut blocks = Vec::with_capacity(specimen_counts.len());
        let mut offset = 0usize;
        for count in specimen_counts {
            if *count == 0 {
                return Err(InferenceDesignError::EmptyHierarchicalBlock);
            }
            let end = offset
                .checked_add(*count)
                .ok_or(InferenceDesignError::InvalidBlockMembership)?;
            blocks.push((offset..end).collect());
            offset = end;
        }
        Self::build(
            InferenceAnalysisLevel::Patient,
            InferenceNullFamily::HierarchicalBootstrap,
            InferencePermutationUnit::PatientThenNestedSpecimen,
            blocks,
            offset,
            replicates,
            seed,
            seed_namespace,
            InferenceAlternative::TwoSided,
        )
    }

    pub(crate) fn cluster_label_permutation(
        cluster_count: usize,
        permutations: usize,
        seed: u64,
        seed_namespace: u64,
        alternative: InferenceAlternative,
    ) -> Result<Self, InferenceDesignError> {
        Self::build(
            InferenceAnalysisLevel::Cluster,
            InferenceNullFamily::ClusterLabelPermutation,
            InferencePermutationUnit::CompleteClusterEndpoint,
            vec![(0..cluster_count).collect()],
            cluster_count,
            permutations,
            seed,
            seed_namespace,
            alternative,
        )
    }

    pub(crate) fn cluster_covariate_residual_permutation(
        cluster_count: usize,
        permutations: usize,
        seed: u64,
        seed_namespace: u64,
        alternative: InferenceAlternative,
    ) -> Result<Self, InferenceDesignError> {
        Self::build(
            InferenceAnalysisLevel::Cluster,
            InferenceNullFamily::ClusterCovariateResidualPermutation,
            InferencePermutationUnit::CompleteClusterResidual,
            vec![(0..cluster_count).collect()],
            cluster_count,
            permutations,
            seed,
            seed_namespace,
            alternative,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn build(
        analysis_level: InferenceAnalysisLevel,
        null_family: InferenceNullFamily,
        permutation_unit: InferencePermutationUnit,
        blocks: Vec<Vec<usize>>,
        unit_count: usize,
        permutations: usize,
        seed: u64,
        seed_namespace: u64,
        alternative: InferenceAlternative,
    ) -> Result<Self, InferenceDesignError> {
        if unit_count == 0 {
            return Err(InferenceDesignError::NoUnits);
        }
        if permutations == 0 {
            return Err(InferenceDesignError::NoPermutations);
        }
        if (null_family == InferenceNullFamily::HierarchicalBootstrap && blocks.len() < 2)
            || (null_family != InferenceNullFamily::HierarchicalBootstrap
                && !blocks.iter().any(|block| block.len() > 1))
        {
            return Err(InferenceDesignError::NoExchangeableUnits);
        }
        let mut observed = blocks.iter().flatten().copied().collect::<Vec<_>>();
        observed.sort_unstable();
        if observed != (0..unit_count).collect::<Vec<_>>() {
            return Err(InferenceDesignError::InvalidBlockMembership);
        }
        Ok(Self {
            analysis_level,
            null_family,
            permutation_unit,
            blocks,
            unit_count,
            permutations,
            seed,
            seed_namespace,
            alternative,
            multiplicity: InferenceMultiplicity::SingleEndpoint,
        })
    }

    pub fn analysis_level(&self) -> InferenceAnalysisLevel {
        self.analysis_level
    }

    pub fn null_family(&self) -> InferenceNullFamily {
        self.null_family
    }

    pub fn permutation_unit(&self) -> InferencePermutationUnit {
        self.permutation_unit
    }

    pub fn block_count(&self) -> usize {
        self.blocks.len()
    }

    pub fn unit_count(&self) -> usize {
        self.unit_count
    }

    pub fn permutations(&self) -> usize {
        self.permutations
    }

    pub fn seed(&self) -> u64 {
        self.seed
    }

    pub fn seed_namespace(&self) -> u64 {
        self.seed_namespace
    }

    pub fn alternative(&self) -> InferenceAlternative {
        self.alternative
    }

    pub fn multiplicity(&self) -> InferenceMultiplicity {
        self.multiplicity
    }

    /// Deterministic mapping from each output position to one whole source unit.
    pub fn permuted_indices(&self, replicate: usize) -> Result<Box<[usize]>, InferenceDesignError> {
        if matches!(
            self.permutation_unit,
            InferencePermutationUnit::CompletePatientPairDifference
                | InferencePermutationUnit::CompletePatientPairDifferenceVector
                | InferencePermutationUnit::CompleteSubjectResidualVector
                | InferencePermutationUnit::PatientThenNestedSpecimen
        ) {
            return Err(InferenceDesignError::UnsupportedIndexOperation);
        }
        let mut state = self.replicate_state(replicate)?;
        let mut indices = (0..self.unit_count).collect::<Vec<_>>();
        for block in &self.blocks {
            let mut shuffled = block.clone();
            for index in (1..shuffled.len()).rev() {
                state = splitmix64(state ^ index as u64);
                let other = (state % (index as u64 + 1)) as usize;
                shuffled.swap(index, other);
            }
            for (position, source) in block.iter().zip(shuffled) {
                indices[*position] = source;
            }
        }
        Ok(indices.into_boxed_slice())
    }

    fn replicate_state(&self, replicate: usize) -> Result<u64, InferenceDesignError> {
        if replicate >= self.permutations {
            return Err(InferenceDesignError::ReplicateOutOfRange {
                replicate,
                permutations: self.permutations,
            });
        }
        Ok(derive_seed_in_namespace(
            self.seed,
            self.seed_namespace,
            replicate,
        ))
    }

    pub(crate) fn subject_residual_signs(
        &self,
        replicate: usize,
    ) -> Result<Box<[i8]>, InferenceDesignError> {
        if self.null_family != InferenceNullFamily::SubjectResidualSignSymmetry
            || self.permutation_unit != InferencePermutationUnit::CompleteSubjectResidualVector
        {
            return Err(InferenceDesignError::UnsupportedSignOperation);
        }
        self.independent_signs(replicate)
    }

    pub(crate) fn paired_difference_signs(
        &self,
        replicate: usize,
    ) -> Result<Box<[i8]>, InferenceDesignError> {
        if self.null_family != InferenceNullFamily::PairedSignFlip {
            return Err(InferenceDesignError::UnsupportedPairedSignOperation);
        }
        self.independent_signs(replicate)
    }

    fn independent_signs(&self, replicate: usize) -> Result<Box<[i8]>, InferenceDesignError> {
        let mut state = self.replicate_state(replicate)?;
        Ok((0..self.unit_count)
            .map(|subject| {
                state = splitmix64(state ^ subject as u64);
                if state & 1 == 0 {
                    1
                } else {
                    -1
                }
            })
            .collect::<Vec<_>>()
            .into_boxed_slice())
    }

    pub(crate) fn hierarchical_resample_indices(
        &self,
        replicate: usize,
    ) -> Result<Box<[usize]>, InferenceDesignError> {
        if self.null_family != InferenceNullFamily::HierarchicalBootstrap
            || self.permutation_unit != InferencePermutationUnit::PatientThenNestedSpecimen
        {
            return Err(InferenceDesignError::UnsupportedHierarchicalOperation);
        }
        let mut state = self.replicate_state(replicate)?;
        let maximum = self
            .blocks
            .len()
            .checked_mul(self.blocks.iter().map(Vec::len).max().unwrap_or(0))
            .ok_or(InferenceDesignError::InvalidBlockMembership)?;
        let mut sampled = Vec::with_capacity(maximum);
        let mut draw_index = 0usize;
        for _ in 0..self.blocks.len() {
            state = splitmix64(state ^ draw_index as u64);
            draw_index += 1;
            let specimens = &self.blocks[state as usize % self.blocks.len()];
            for _ in 0..specimens.len() {
                state = splitmix64(state ^ draw_index as u64);
                draw_index += 1;
                sampled.push(specimens[state as usize % specimens.len()]);
            }
        }
        Ok(sampled.into_boxed_slice())
    }

    pub(crate) fn blocks(&self) -> &[Vec<usize>] {
        &self.blocks
    }
}
