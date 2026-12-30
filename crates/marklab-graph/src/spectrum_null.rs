use std::collections::BTreeMap;

use marklab_numerics::{extreme_rank_length_envelope, tie_classes};
use rand::SeedableRng;
use rand_chacha::ChaCha20Rng;
use serde::{Deserialize, Serialize};

use crate::{
    filter::{dot, matrix_vector},
    graph_spectral_workflow, permute_within_strata,
    spectral::{mode_error_bounds, resolved_band_eigenvalues},
    FrequencyBandSpec, GraphError, GraphSpectralResult, GraphSpectralSpec,
};
use marklab_core::backend::ClaimStatus;

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GraphNullNodeStratum {
    pub node_id: String,
    pub stratum: String,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GraphSpectrumNullSpec {
    pub graph: GraphSpectralSpec,
    pub node_strata: Vec<GraphNullNodeStratum>,
    pub permutations: usize,
    pub alpha: f64,
    pub seed: u64,
}

#[derive(Clone, Debug, Serialize)]
pub struct GraphSpectrumNullBand {
    pub id: String,
    pub minimum: f64,
    pub maximum: f64,
    pub observed: f64,
    pub lower: f64,
    pub upper: f64,
}

#[derive(Clone, Debug, Serialize)]
pub struct GraphSpectrumNullResult {
    pub format: &'static str,
    pub version: u32,
    pub graph_digest: String,
    pub permutation_unit: &'static str,
    pub stratum_count: usize,
    pub bands: Vec<GraphSpectrumNullBand>,
    pub null_band_energies: Vec<Vec<f64>>,
    pub p_global: f64,
    pub low_frequency_p_value: f64,
    pub observed_erl_depth: f64,
    pub critical_erl_depth: f64,
    pub permutations_completed: usize,
    pub alpha: f64,
    pub seed: u64,
    pub spectral_projection_work: u64,
    pub claim_status: ClaimStatus,
}

pub fn graph_spectrum_null_test(
    spec: GraphSpectrumNullSpec,
) -> Result<GraphSpectrumNullResult, GraphError> {
    if !(20..=10_000).contains(&spec.permutations)
        || !spec.alpha.is_finite()
        || spec.alpha <= 0.0
        || spec.alpha >= 1.0
        || (spec.permutations + 1) as f64 * spec.alpha < 1.0
    {
        return Err(GraphError::Invalid(
            "spectrum null requires 20-10000 permutations and resolvable alpha in (0,1)".into(),
        ));
    }
    let graph = graph_spectral_workflow(spec.graph)?;
    if spec.node_strata.len() != graph.nodes.len() {
        return Err(GraphError::Invalid(
            "node strata must cover every canonical graph node exactly once".into(),
        ));
    }
    let declared = spec
        .node_strata
        .iter()
        .map(|row| (row.node_id.as_str(), row.stratum.as_str()))
        .collect::<BTreeMap<_, _>>();
    if declared
        .values()
        .any(|stratum| !marklab_core::is_valid_identifier(stratum))
    {
        return Err(GraphError::Invalid(crate::identifier_error(
            "graph node stratum",
        )));
    }
    if declared.len() != graph.nodes.len() || declared.keys().any(|node| node.is_empty()) {
        return Err(GraphError::Invalid(
            "node strata require unique exact node IDs and nonempty exact labels".into(),
        ));
    }
    let mut groups = BTreeMap::<&str, Vec<usize>>::new();
    for (index, node) in graph.nodes.iter().enumerate() {
        let stratum = declared.get(node.id.as_str()).ok_or_else(|| {
            GraphError::Invalid(format!("missing stratum for graph node {}", node.id))
        })?;
        groups.entry(*stratum).or_default().push(index);
    }
    let observed_signal = graph
        .nodes
        .iter()
        .map(|node| node.signal)
        .collect::<Vec<_>>();
    let band_specs = graph
        .frequency_bands
        .iter()
        .map(|band| FrequencyBandSpec {
            id: band.id.clone(),
            minimum: band.minimum,
            maximum: band.maximum,
        })
        .collect::<Vec<_>>();
    let resolved_eigenvalues = resolved_band_eigenvalues(
        &band_specs,
        &graph.laplacian,
        &graph.spectrum.eigenvalues,
        &graph.spectrum.eigenvectors_by_mode,
    )?;
    let project = |signal: &[f64]| matrix_vector(&graph.spectrum.eigenvectors_by_mode, signal);
    let energies =
        |coefficients: &[f64]| band_energies(&graph, coefficients, &resolved_eigenvalues);
    // WHY: a constant shift changes a band's energy by the same amount for every permutation, but
    // a large one would bury the differences between permutations in rounding error.
    let center = observed_signal.iter().sum::<f64>() / observed_signal.len() as f64;
    let constant = project(&vec![center; observed_signal.len()]);
    let centered_energies = |coefficients: &[f64]| {
        let centered = coefficients
            .iter()
            .zip(&constant)
            .map(|(coefficient, shift)| coefficient - shift)
            .collect::<Vec<_>>();
        energies(&centered)
    };
    let coefficients = project(&observed_signal);
    let observed = energies(&coefficients);
    let mut compared = Vec::with_capacity(spec.permutations + 1);
    compared.push(centered_energies(&coefficients));
    let mut rng = ChaCha20Rng::seed_from_u64(spec.seed);
    let mut permuted_signal = observed_signal.clone();
    let mut null = Vec::with_capacity(spec.permutations);
    for _ in 0..spec.permutations {
        permute_within_strata(
            &observed_signal,
            groups.values(),
            &mut permuted_signal,
            &mut rng,
        );
        let coefficients = project(&permuted_signal);
        null.push(energies(&coefficients));
        compared.push(centered_energies(&coefficients));
    }
    let signal_norm = dot(&observed_signal, &observed_signal).sqrt();
    let centered_norm = observed_signal
        .iter()
        .map(|value| (value - center).powi(2))
        .sum::<f64>()
        .sqrt();
    let errors = band_projection_errors(&graph, &resolved_eigenvalues);
    // Curves carry the position of their tie class in each band, which ranks like the energy.
    let mut classes = vec![vec![0.0; observed.len()]; compared.len()];
    let mut class_energies = Vec::with_capacity(observed.len());
    for (band, error) in errors.into_iter().enumerate() {
        let norms = compared
            .iter()
            .map(|curve| curve[band].sqrt())
            .collect::<Vec<_>>();
        let tied = tie_classes(
            &norms,
            error.subspace * centered_norm + error.summation * signal_norm,
        );
        let mut energies = Vec::with_capacity(tied.len());
        for (class, members) in tied.iter().enumerate() {
            for curve in members {
                classes[*curve][band] = class as f64;
            }
            // Curve zero is the observed one, and its energy stands for its class.
            energies.push(if members.contains(&0) {
                observed[band]
            } else {
                null[members[0] - 1][band]
            });
        }
        class_energies.push(energies);
    }
    let envelope = extreme_rank_length_envelope(&classes[0], &classes[1..], spec.alpha)
        .map_err(|error| GraphError::Numerical(error.to_string()))?;
    let low_frequency_p_value = (1 + classes[1..]
        .iter()
        .filter(|curve| curve[0] >= classes[0][0])
        .count()) as f64
        / (spec.permutations + 1) as f64;
    let bands = graph
        .frequency_bands
        .iter()
        .enumerate()
        .map(|(index, band)| GraphSpectrumNullBand {
            id: band.id.clone(),
            minimum: band.minimum,
            maximum: band.maximum,
            observed: observed[index],
            lower: class_energies[index][envelope.lower[index] as usize],
            upper: class_energies[index][envelope.upper[index] as usize],
        })
        .collect();
    let spectral_projection_work = (spec.permutations as u64 + 1)
        .checked_mul(graph.nodes.len() as u64)
        .and_then(|value| value.checked_mul(graph.nodes.len() as u64))
        .ok_or_else(|| GraphError::Invalid("spectrum-null work overflow".into()))?;
    Ok(GraphSpectrumNullResult {
        format: "marklab.graph_spectrum_null",
        version: 1,
        graph_digest: graph.graph_digest,
        permutation_unit: "complete_signal_rows_within_declared_strata",
        stratum_count: groups.len(),
        bands,
        null_band_energies: null,
        p_global: envelope.p_global,
        low_frequency_p_value,
        observed_erl_depth: envelope.observed_depth,
        critical_erl_depth: envelope.critical_depth,
        permutations_completed: spec.permutations,
        alpha: spec.alpha,
        seed: spec.seed,
        spectral_projection_work,
        claim_status: ClaimStatus::ExperimentalRestrictedGraphSpectrumNull,
    })
}

fn band_energies(
    graph: &GraphSpectralResult,
    coefficients: &[f64],
    resolved_eigenvalues: &[f64],
) -> Vec<f64> {
    graph
        .frequency_bands
        .iter()
        .map(|band| {
            resolved_eigenvalues
                .iter()
                .zip(coefficients)
                .filter(|(value, _)| **value >= band.minimum && **value < band.maximum)
                .map(|(_, value)| value.powi(2))
                .sum()
        })
        .collect()
}

/// Bounds on the error in the norm of a band's projection, relative to a signal norm.
struct ProjectionError {
    /// Distance between computed modes and the exact band subspace, for the centered signal.
    subspace: f64,
    /// Reading the signal, summing the projections and removing the center, for the raw signal.
    summation: f64,
}

/// Projection errors of each band.
///
/// WHY: let V hold a band's computed modes with values W, R = LV - VW and D = V'V - I. If the
/// exact eigenvalues outside the band stay a distance g from W, the part of V outside the exact
/// band subspace has norm at most e = |R| / g. The rest of V has singular values within
/// |D| + e^2 of one, so the projected norm moves by at most |D| + e^2 + e. By the Bauer-Fike
/// theorem every exact eigenvalue lies within |R| / sqrt(1 - |D|), over all modes, of a computed
/// one. All norms are Frobenius norms, measured from the computed modes.
fn band_projection_errors(
    graph: &GraphSpectralResult,
    resolved_eigenvalues: &[f64],
) -> Vec<ProjectionError> {
    let modes = &graph.spectrum.eigenvectors_by_mode;
    let eigenvalues = &graph.spectrum.eigenvalues;
    let nodes = modes.len() as f64;
    let largest_degree = graph
        .nodes
        .iter()
        .map(|node| node.degree)
        .fold(0.0, f64::max);
    // Evaluating a residual sums up to one term per neighbor.
    let residual_rounding = 2.0 * largest_degree * (largest_degree + 8.0) * f64::EPSILON;
    let mode_errors = mode_error_bounds(&graph.laplacian, eigenvalues, modes);
    let residual = |members: &[usize]| {
        members
            .iter()
            .map(|mode| (mode_errors[*mode] + residual_rounding).powi(2))
            .sum::<f64>()
            .sqrt()
    };
    let orthogonality_defect = |members: &[usize]| {
        let mut squares = 0.0_f64;
        for left in members {
            for right in members {
                let expected = f64::from(u8::from(left == right));
                let defect = (dot(&modes[*left], &modes[*right]) - expected).abs();
                squares += (defect + (nodes + 1.0) * f64::EPSILON).powi(2);
            }
        }
        squares.sqrt()
    };
    let every_mode = (0..modes.len()).collect::<Vec<_>>();
    let eigenvalue_error =
        residual(&every_mode) / (1.0 - orthogonality_defect(&every_mode)).max(0.0).sqrt();
    graph
        .frequency_bands
        .iter()
        .map(|band| {
            let (inside, outside) = every_mode.iter().partition::<Vec<usize>, _>(|mode| {
                (band.minimum..band.maximum).contains(&resolved_eigenvalues[**mode])
            });
            let gap = inside
                .iter()
                .flat_map(|left| {
                    outside
                        .iter()
                        .map(|right| (eigenvalues[*left] - eigenvalues[*right]).abs())
                })
                .fold(f64::INFINITY, f64::min);
            let leakage = if gap > 2.0 * eigenvalue_error {
                residual(&inside) / (gap - eigenvalue_error)
            } else {
                f64::INFINITY
            };
            let size = inside.len() as f64;
            ProjectionError {
                subspace: orthogonality_defect(&inside)
                    + leakage.powi(2)
                    + leakage
                    + (size + 2.0) * f64::EPSILON,
                summation: ((nodes + 2.0) * size.sqrt() + 1.0) * f64::EPSILON,
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        spectral::tests::repeated_eigenspace_spec, GraphNodeInput, GraphWeightSpec, LaplacianSpec,
    };

    #[test]
    fn a_band_holding_only_the_constant_mode_ties_every_permutation() {
        // On a connected graph the constant mode's energy is n times the squared signal mean,
        // which no permutation changes. The other band holds the rest of a fixed total.
        for (columns, rows) in [(6, 5), (40, 1)] {
            let ids = (0..columns * rows)
                .map(|index| format!("n{index:02}"))
                .collect::<Vec<_>>();
            for seed in 1..=4 {
                let result = graph_spectrum_null_test(GraphSpectrumNullSpec {
                    graph: GraphSpectralSpec {
                        nodes: ids
                            .iter()
                            .enumerate()
                            .map(|(index, id)| GraphNodeInput {
                                id: id.clone(),
                                coordinates_um: [
                                    (index % columns) as f64,
                                    (index / columns) as f64,
                                ],
                                signal: 10.0 + ((index * index) % 17) as f64 / 10.0,
                            })
                            .collect(),
                        radius_um: 1.1,
                        weight: GraphWeightSpec::Binary,
                        laplacian: LaplacianSpec::Combinatorial,
                        bands: vec![
                            FrequencyBandSpec {
                                id: "constant".into(),
                                minimum: 0.0,
                                maximum: 0.001,
                            },
                            FrequencyBandSpec {
                                id: "rest".into(),
                                minimum: 0.001,
                                maximum: 9.0,
                            },
                        ],
                        maximum_pairs: 1_000,
                    },
                    node_strata: ids
                        .iter()
                        .map(|id| GraphNullNodeStratum {
                            node_id: id.clone(),
                            stratum: "all".into(),
                        })
                        .collect(),
                    permutations: 199,
                    alpha: 0.05,
                    seed,
                })
                .expect("spectrum null");
                assert_eq!(result.low_frequency_p_value, 1.0, "seed {seed}");
                assert_eq!(result.p_global, 1.0, "seed {seed}");
            }
        }
    }

    #[test]
    fn distinct_band_energies_are_counted_apart() {
        // A path of three nodes has eigenvalues 0, 1 and 3. The mode at 1 is (1, 0, -1) / sqrt(2),
        // so its energy is half the squared difference of the end signals.
        let tenths = [31_i64, 10, 14];
        let ids = ["a", "b", "c"];
        let (seed, permutations) = (5, 299);
        let result = graph_spectrum_null_test(GraphSpectrumNullSpec {
            graph: GraphSpectralSpec {
                nodes: ids
                    .iter()
                    .enumerate()
                    .map(|(index, id)| GraphNodeInput {
                        id: (*id).into(),
                        coordinates_um: [index as f64, 0.0],
                        signal: tenths[index] as f64 / 10.0,
                    })
                    .collect(),
                radius_um: 1.1,
                weight: GraphWeightSpec::Binary,
                laplacian: LaplacianSpec::Combinatorial,
                bands: vec![FrequencyBandSpec {
                    id: "antisymmetric".into(),
                    minimum: 0.5,
                    maximum: 2.0,
                }],
                maximum_pairs: 3,
            },
            node_strata: ids
                .iter()
                .map(|id| GraphNullNodeStratum {
                    node_id: (*id).into(),
                    stratum: "all".into(),
                })
                .collect(),
            permutations,
            alpha: 0.05,
            seed,
        })
        .expect("spectrum null");

        let energy = |order: &[usize]| (tenths[order[0]] - tenths[order[2]]).pow(2);
        let identity = vec![0, 1, 2];
        let mut rng = ChaCha20Rng::seed_from_u64(seed);
        let mut order = identity.clone();
        let energies = (0..permutations)
            .map(|_| {
                permute_within_strata(&identity, [&identity].into_iter(), &mut order, &mut rng);
                energy(&order)
            })
            .collect::<Vec<_>>();
        // The end differences are 0.4, 1.7 and 2.1, and the observed one is in the middle.
        let observed = energy(&identity);
        let below = energies.iter().filter(|value| **value < observed).count();
        let above = energies.iter().filter(|value| **value > observed).count();
        assert!(below > 50 && above > 50 && below + above < 250);
        assert_eq!(
            result.low_frequency_p_value,
            (permutations - below + 1) as f64 / (permutations + 1) as f64
        );
        assert_eq!(result.spectral_projection_work, 300 * 9);
    }

    #[test]
    fn repeated_eigenspace_membership_is_reused_for_every_null_curve() {
        let ids = ["a", "d", "f", "c", "b", "e"];
        let result = graph_spectrum_null_test(GraphSpectrumNullSpec {
            graph: repeated_eigenspace_spec(ids),
            node_strata: ids
                .into_iter()
                .map(|id| GraphNullNodeStratum {
                    node_id: id.into(),
                    stratum: id.into(),
                })
                .collect(),
            permutations: 20,
            alpha: 0.05,
            seed: 17,
        })
        .expect("spectrum null");

        assert!(result.bands[0].observed.abs() <= 1e-10);
        assert!((result.bands[1].observed - 2.0).abs() <= 1e-10);
        assert!(result
            .null_band_energies
            .iter()
            .all(|curve| { curve[0].abs() <= 1e-10 && (curve[1] - 2.0).abs() <= 1e-10 }));
    }
}
