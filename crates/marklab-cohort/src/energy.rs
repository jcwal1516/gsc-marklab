use super::{
    pairwise::PairwiseStatistic, BlockedResult, CohortInferenceError, Fingerprint,
    PatientExchangeabilityBlock,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EnergyMetric {
    Euclidean,
}

#[derive(Clone, Debug)]
pub struct EnergyDistanceSpec {
    pub group_a: String,
    pub group_b: String,
    pub metric: EnergyMetric,
    pub permutations: usize,
    pub seed: u64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct EnergyDistanceResult {
    pub group_a_count: usize,
    pub group_b_count: usize,
    pub feature_count: usize,
    pub metric: EnergyMetric,
    pub energy_distance: f64,
    pub p_value: f64,
    pub permutations_requested: usize,
    pub seed: u64,
}

pub fn patient_level_energy_distance(
    fingerprints: &[Fingerprint],
    spec: &EnergyDistanceSpec,
) -> Result<EnergyDistanceResult, CohortInferenceError> {
    run(fingerprints, None, spec).map(|test| test.result)
}

pub fn patient_level_blocked_energy_distance(
    fingerprints: &[Fingerprint],
    assignments: &[PatientExchangeabilityBlock],
    spec: &EnergyDistanceSpec,
) -> Result<BlockedResult<EnergyDistanceResult>, CohortInferenceError> {
    run(fingerprints, Some(assignments), spec)
}

fn run(
    fingerprints: &[Fingerprint],
    assignments: Option<&[PatientExchangeabilityBlock]>,
    spec: &EnergyDistanceSpec,
) -> Result<BlockedResult<EnergyDistanceResult>, CohortInferenceError> {
    let comparison = PairwiseStatistic::Energy(spec.metric).test(
        fingerprints,
        assignments,
        &spec.group_a,
        &spec.group_b,
        spec.permutations,
        spec.seed,
    )?;
    let result = EnergyDistanceResult {
        group_a_count: comparison.group_a_count,
        group_b_count: fingerprints.len() - comparison.group_a_count,
        feature_count: fingerprints[0].features.len(),
        metric: spec.metric,
        energy_distance: comparison.observed,
        p_value: comparison.p_value,
        permutations_requested: spec.permutations,
        seed: spec.seed,
    };
    Ok(BlockedResult {
        result,
        design: comparison.design,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn euclidean_energy_matches_hand_oracle() {
        let fingerprints = [
            ("a-1", "A", 3.0),
            ("a-2", "A", 5.0),
            ("b-1", "B", 0.0),
            ("b-2", "B", 1.0),
        ]
        .into_iter()
        .map(|(patient, group, x)| Fingerprint {
            patient_id: patient.into(),
            group: group.into(),
            features: vec!["x".into()],
            values: vec![x],
        })
        .collect::<Vec<_>>();
        let result = patient_level_energy_distance(
            &fingerprints,
            &EnergyDistanceSpec {
                group_a: "A".into(),
                group_b: "B".into(),
                metric: EnergyMetric::Euclidean,
                permutations: 99,
                seed: 53,
            },
        )
        .expect("energy result");
        assert_eq!(result.energy_distance, 5.5);
    }
}
