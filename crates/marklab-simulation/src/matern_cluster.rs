use marklab_data::RectangularWindow;
use std::f64::consts::TAU;

use rand::Rng;
use rand_chacha::ChaCha20Rng;
use serde::Serialize;
use thiserror::Error;

use crate::{
    thomas::{NeymanScottError, NeymanScottSpec},
    NeymanScottCounts, NeymanScottOffspring, NeymanScottParent,
};
use marklab_core::backend::ClaimStatus;

#[derive(Clone, Debug)]
pub struct MaternClusterProcessSpec {
    pub window: RectangularWindow,
    pub kappa_parent_per_um2: f64,
    pub mu_offspring: f64,
    pub radius_um: f64,
    pub seed: u64,
    pub maximum_parents: u64,
    pub maximum_offspring: u64,
}

#[derive(Debug, Error)]
pub enum MaternClusterProcessError {
    #[error("invalid Matérn-cluster specification: {0}")]
    InvalidSpec(String),
    #[error("Matérn-cluster resource limit exceeded: {0}")]
    Resource(String),
    #[error("Matérn-cluster numerical failure: {0}")]
    Numerical(String),
}

#[derive(Debug, Serialize)]
pub struct MaternClusterBoundary {
    pub rule: &'static str,
    pub radius_um: f64,
    pub expanded_area_um2: f64,
    pub parent_window_sampling: &'static str,
    pub displacement_rule: &'static str,
    pub exact_for_bounded_offspring: bool,
}

#[derive(Debug, Serialize)]
pub struct MaternClusterProcessResult {
    pub format: &'static str,
    pub version: u32,
    pub coordinate_unit: &'static str,
    pub window: RectangularWindow,
    pub kappa_parent_per_um2: f64,
    pub mu_offspring: f64,
    pub radius_um: f64,
    pub seed: u64,
    pub rng: &'static str,
    pub poisson_sampler: &'static str,
    pub uniform_sampler: &'static str,
    pub maximum_parents: u64,
    pub maximum_offspring: u64,
    pub boundary: MaternClusterBoundary,
    pub counts: NeymanScottCounts,
    pub parents: Vec<NeymanScottParent>,
    pub offspring: Vec<NeymanScottOffspring>,
    pub claim_status: ClaimStatus,
}

pub fn simulate_matern_cluster_process(
    spec: MaternClusterProcessSpec,
) -> Result<MaternClusterProcessResult, MaternClusterProcessError> {
    let process = NeymanScottSpec {
        window: &spec.window,
        kappa_parent_per_um2: spec.kappa_parent_per_um2,
        mu_offspring: spec.mu_offspring,
        offspring_scale_um: spec.radius_um,
        seed: spec.seed,
        maximum_parents: spec.maximum_parents,
        maximum_offspring: spec.maximum_offspring,
    };
    let sample = process
        .simulate(
            b"marklab-matern-cluster-v1\0",
            spec.radius_um,
            "expanded area or process expectation is non-finite",
            || {
                Ok(move |rng: &mut ChaCha20Rng, parent_x: f64, parent_y: f64| {
                    let radial = spec.radius_um * rng.gen::<f64>().sqrt();
                    let angle = TAU * rng.gen::<f64>();
                    let (sin, cos) = angle.sin_cos();
                    let x = parent_x + radial * cos;
                    let y = parent_y + radial * sin;
                    (x, y)
                })
            },
        )
        .map_err(|error| match error {
            NeymanScottError::InvalidSpec(reason) => MaternClusterProcessError::InvalidSpec(reason),
            NeymanScottError::Resource(reason) => MaternClusterProcessError::Resource(reason),
            NeymanScottError::Numerical(reason) => MaternClusterProcessError::Numerical(reason),
        })?;
    Ok(MaternClusterProcessResult {
        format: "marklab.matern_cluster_process_simulation",
        version: 1,
        coordinate_unit: "micrometer",
        window: spec.window,
        kappa_parent_per_um2: spec.kappa_parent_per_um2,
        mu_offspring: spec.mu_offspring,
        radius_um: spec.radius_um,
        seed: spec.seed,
        rng: "rand_chacha_0.3.1_chacha20",
        poisson_sampler: "rand_distr_0.4.3_poisson",
        uniform_sampler: "rand_0.8.6_closed_open_unit_transform",
        maximum_parents: spec.maximum_parents,
        maximum_offspring: spec.maximum_offspring,
        boundary: MaternClusterBoundary {
            rule: "exact_rectangle_minkowski_dilation",
            radius_um: spec.radius_um,
            expanded_area_um2: sample.expanded_area_um2,
            parent_window_sampling: "bounding_rectangle_rejection_to_exact_dilation",
            displacement_rule: "uniform_disc_radius_R_sqrt_U_angle_2pi_V",
            exact_for_bounded_offspring: true,
        },
        counts: sample.counts,
        parents: sample.parents,
        offspring: sample.offspring,
        claim_status: ClaimStatus::ExperimentalSimulation,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_nonpositive_offspring_radius() {
        let result = simulate_matern_cluster_process(MaternClusterProcessSpec {
            window: RectangularWindow {
                xmin_um: 0.0,
                ymin_um: 0.0,
                xmax_um: 10.0,
                ymax_um: 10.0,
            },
            kappa_parent_per_um2: 0.1,
            mu_offspring: 2.0,
            radius_um: 0.0,
            seed: 1,
            maximum_parents: 100,
            maximum_offspring: 100,
        });
        assert!(matches!(
            result,
            Err(MaternClusterProcessError::InvalidSpec(_))
        ));
    }
}
