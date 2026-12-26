use super::*;

pub type InferenceAlternative = PermutationAlternative;

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PatientExchangeabilityBlock {
    patient_id: String,
    block: String,
}

impl PatientExchangeabilityBlock {
    pub fn new(
        patient_id: impl Into<String>,
        block: impl Into<String>,
    ) -> Result<Self, InferenceDesignError> {
        let patient_id = patient_id.into();
        let block = block.into();
        if !marklab_core::is_valid_identifier(&patient_id) {
            return Err(InferenceDesignError::InvalidPatientIdentity);
        }
        if !marklab_core::is_valid_identifier(&block) {
            return Err(InferenceDesignError::InvalidBlockLabel);
        }
        Ok(Self { patient_id, block })
    }

    pub fn patient_id(&self) -> &str {
        &self.patient_id
    }

    pub fn block(&self) -> &str {
        &self.block
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum InferenceAnalysisLevel {
    Cell,
    Patient,
    Cluster,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum InferenceNullFamily {
    RandomLabeling,
    StratifiedRandomLabeling,
    PatientLabelPermutation,
    PopulationIndependence,
    PairedSignFlip,
    HierarchicalBootstrap,
    ClusterLabelPermutation,
    ClusterCovariateResidualPermutation,
    SubjectResidualSignSymmetry,
    CovariateConditionalResidualPermutation,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum InferencePermutationUnit {
    CompleteScalarMark,
    CompleteMultivariateMark,
    PatientLabel,
    CompletePatientPairDifference,
    CompletePatientPairDifferenceVector,
    PatientThenNestedSpecimen,
    CompleteClusterEndpoint,
    CompleteClusterResidual,
    CompleteSubjectResidualVector,
    CompletePatientResidual,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum InferenceMultiplicity {
    SingleEndpoint,
    CompleteEndpointFamilyMaxT,
    OrderedFamilyGatekeepingMaxT,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct InferenceDesign {
    pub(super) analysis_level: InferenceAnalysisLevel,
    pub(super) null_family: InferenceNullFamily,
    pub(super) permutation_unit: InferencePermutationUnit,
    pub(super) blocks: Vec<Vec<usize>>,
    pub(super) unit_count: usize,
    pub(super) permutations: usize,
    pub(super) seed: u64,
    pub(super) seed_namespace: u64,
    pub(super) alternative: InferenceAlternative,
    pub(super) multiplicity: InferenceMultiplicity,
}

#[derive(Clone, Debug, Error, Eq, PartialEq)]
pub enum InferenceDesignError {
    #[error("patient exchangeability identity {}", marklab_core::IDENTIFIER_RULE)]
    InvalidPatientIdentity,
    #[error("exchangeability block {}", marklab_core::IDENTIFIER_RULE)]
    InvalidBlockLabel,
    #[error("inference design requires at least one unit")]
    NoUnits,
    #[error("inference design requires at least one permutation")]
    NoPermutations,
    #[error("exchangeability blocks must be declared for every patient or no patients")]
    PartialBlockDeclaration,
    #[error("inference design has no exchangeable units")]
    NoExchangeableUnits,
    #[error("inference design block membership is not a complete exact partition")]
    InvalidBlockMembership,
    #[error("hierarchical bootstrap patient blocks must contain at least one specimen")]
    EmptyHierarchicalBlock,
    #[error("index permutation is unavailable for a subject-residual sign-symmetry design")]
    UnsupportedIndexOperation,
    #[error("paired-difference signs require a paired sign-flip design")]
    UnsupportedPairedSignOperation,
    #[error("hierarchical draws require a patient-then-nested-specimen bootstrap design")]
    UnsupportedHierarchicalOperation,
    #[error("subject residual signs require a subject-residual sign-symmetry design")]
    UnsupportedSignOperation,
    #[error("inference replicate {replicate} is outside 0..{permutations}")]
    ReplicateOutOfRange {
        replicate: usize,
        permutations: usize,
    },
}
