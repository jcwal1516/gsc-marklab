//! Help lists options in field order, so a group holds only options that are consecutive in every
//! command flattening it.

use std::path::PathBuf;

use crate::{
    marks::CategoricalPairLimits,
    spatial::{
        InhomogeneousSpatialConfig, InhomogeneousSpatialLimits, IsotropicSpatialLimits,
        TranslationSpatialLimits,
    },
    MarklabError, Result,
};

// Clap would use a doc comment on a flattened group as the help text of the whole command.
#[derive(clap::Args, Debug)]
pub struct ProjectSourceArgs {
    /// Durable project directory that caches results.
    #[arg(long)]
    pub project: PathBuf,
    /// Cell table (CSV or Parquet).
    #[arg(long)]
    pub cells: PathBuf,
    /// Tissue mask (GeoJSON).
    #[arg(long)]
    pub mask: PathBuf,
    /// New JSON file for the result; it must not already exist.
    #[arg(long)]
    pub out: PathBuf,
}

#[derive(clap::Args, Debug)]
pub struct SimulationArgs {
    /// Number of simulated null patterns.
    #[arg(long)]
    pub simulations: usize,
    /// Random seed; the same seed gives the same result.
    #[arg(long)]
    pub seed: u64,
    /// Significance level.
    #[arg(long)]
    pub alpha: f64,
    /// Memory budget in MiB.
    #[arg(long)]
    pub memory_budget_mib: usize,
}

#[derive(clap::Args, Debug)]
pub struct ArcLimitArgs {
    /// Upper bound on visible arc evaluations.
    #[arg(
        long = "max-visible-arc-evaluations",
        value_name = "MAX_VISIBLE_ARC_EVALUATIONS"
    )]
    pub maximum_visible_arc_evaluations: usize,
    /// Upper bound on arc segment tests.
    #[arg(long = "max-arc-segment-tests", value_name = "MAX_ARC_SEGMENT_TESTS")]
    pub maximum_arc_segment_tests: usize,
    /// Upper bound on arc membership queries.
    #[arg(
        long = "max-arc-membership-queries",
        value_name = "MAX_ARC_MEMBERSHIP_QUERIES"
    )]
    pub maximum_arc_membership_queries: usize,
}

impl ArcLimitArgs {
    pub(super) fn limits(
        &self,
        points: usize,
        radii: usize,
        maximum_pair_visits: usize,
        maximum_csr_draws: usize,
        maximum_retained_bytes: usize,
    ) -> Result<IsotropicSpatialLimits> {
        IsotropicSpatialLimits {
            maximum_points: points.max(1),
            maximum_radii: radii.max(1),
            maximum_pair_visits,
            maximum_visible_arc_evaluations: self.maximum_visible_arc_evaluations,
            maximum_arc_segment_tests: self.maximum_arc_segment_tests,
            maximum_arc_membership_queries: self.maximum_arc_membership_queries,
            maximum_csr_draws,
            maximum_retained_bytes,
        }
        .checked()
        .map_err(|error| MarklabError::Validation(error.to_string()))
    }
}

#[derive(clap::Args, Debug)]
pub struct OverlapLimitArgs {
    /// Upper bound on overlap evaluations.
    #[arg(
        long = "max-overlap-evaluations",
        value_name = "MAX_OVERLAP_EVALUATIONS"
    )]
    pub maximum_overlap_evaluations: usize,
    /// Upper bound on overlap candidate work.
    #[arg(
        long = "max-overlap-candidate-work",
        value_name = "MAX_OVERLAP_CANDIDATE_WORK"
    )]
    pub maximum_overlap_candidate_work: usize,
    /// Upper bound on overlap output vertices.
    #[arg(
        long = "max-overlap-output-vertices",
        value_name = "MAX_OVERLAP_OUTPUT_VERTICES"
    )]
    pub maximum_overlap_output_vertices: usize,
}

impl OverlapLimitArgs {
    pub(super) fn limits(
        &self,
        points: usize,
        radii: usize,
        maximum_pair_visits: usize,
        maximum_csr_draws: usize,
        maximum_retained_bytes: usize,
    ) -> Result<TranslationSpatialLimits> {
        TranslationSpatialLimits {
            maximum_points: points.max(1),
            maximum_radii: radii.max(1),
            maximum_pair_visits,
            maximum_overlap_evaluations: self.maximum_overlap_evaluations,
            maximum_overlap_candidate_work: self.maximum_overlap_candidate_work,
            maximum_overlap_output_vertices: self.maximum_overlap_output_vertices,
            maximum_csr_draws,
            maximum_retained_bytes,
        }
        .checked()
        .map_err(|error| MarklabError::Validation(error.to_string()))
    }
}

#[derive(clap::Args, Debug)]
pub struct IsotropicCsrArgs {
    #[command(flatten)]
    pub simulation: SimulationArgs,
    /// Maximum number of cell pairs visited.
    #[arg(long = "max-pair-visits", value_name = "MAX_PAIR_VISITS")]
    pub maximum_pair_visits: usize,
    #[command(flatten)]
    pub arcs: ArcLimitArgs,
    /// Maximum number of random points drawn for CSR simulations.
    #[arg(long = "max-csr-draws", value_name = "MAX_CSR_DRAWS")]
    pub maximum_csr_draws: usize,
}

impl IsotropicCsrArgs {
    pub(super) fn limits(
        &self,
        points: usize,
        radii: usize,
        maximum_retained_bytes: usize,
    ) -> Result<IsotropicSpatialLimits> {
        self.arcs.limits(
            points,
            radii,
            self.maximum_pair_visits,
            self.maximum_csr_draws,
            maximum_retained_bytes,
        )
    }
}

#[derive(clap::Args, Debug)]
pub struct TranslationCsrArgs {
    #[command(flatten)]
    pub simulation: SimulationArgs,
    /// Maximum number of cell pairs visited.
    #[arg(long = "max-pair-visits", value_name = "MAX_PAIR_VISITS")]
    pub maximum_pair_visits: usize,
    #[command(flatten)]
    pub overlaps: OverlapLimitArgs,
    /// Maximum number of random points drawn for CSR simulations.
    #[arg(long = "max-csr-draws", value_name = "MAX_CSR_DRAWS")]
    pub maximum_csr_draws: usize,
}

impl TranslationCsrArgs {
    pub(super) fn limits(
        &self,
        points: usize,
        radii: usize,
        maximum_retained_bytes: usize,
    ) -> Result<TranslationSpatialLimits> {
        self.overlaps.limits(
            points,
            radii,
            self.maximum_pair_visits,
            self.maximum_csr_draws,
            maximum_retained_bytes,
        )
    }
}

#[derive(clap::Args, Debug)]
pub struct IntensityNullArgs {
    /// Number of quadrature or simulation grid cells along x.
    #[arg(long)]
    pub grid_x: usize,
    /// Number of quadrature or simulation grid cells along y.
    #[arg(long)]
    pub grid_y: usize,
    /// Number of simulated null patterns.
    #[arg(long)]
    pub simulations: usize,
    /// Random seed; the same seed gives the same result.
    #[arg(long)]
    pub seed: u64,
    /// Significance level.
    #[arg(long)]
    pub alpha: f64,
    /// Lower bound on admitted intensity per square micrometer.
    #[arg(long)]
    pub minimum_intensity_per_um2: f64,
    /// Memory budget in MiB.
    #[arg(long)]
    pub memory_budget_mib: usize,
    /// Upper bound on probes.
    #[arg(long = "max-probes", value_name = "MAX_PROBES")]
    pub maximum_probes: usize,
    /// Upper bound on intensity evaluations.
    #[arg(
        long = "max-intensity-evaluations",
        value_name = "MAX_INTENSITY_EVALUATIONS"
    )]
    pub maximum_intensity_evaluations: usize,
    /// Maximum number of cell pairs visited.
    #[arg(long = "max-pair-visits", value_name = "MAX_PAIR_VISITS")]
    pub maximum_pair_visits: usize,
    /// Maximum number of points drawn for null simulations.
    #[arg(long = "max-null-draws", value_name = "MAX_NULL_DRAWS")]
    pub maximum_null_draws: usize,
}

impl IntensityNullArgs {
    pub(super) fn limits(
        &self,
        maximum_points: usize,
        maximum_radii: usize,
        maximum_retained_bytes: usize,
    ) -> Result<InhomogeneousSpatialLimits> {
        InhomogeneousSpatialLimits {
            maximum_points,
            maximum_radii,
            maximum_probes: self.maximum_probes,
            maximum_intensity_evaluations: self.maximum_intensity_evaluations,
            maximum_pair_visits: self.maximum_pair_visits,
            maximum_null_draws: self.maximum_null_draws,
            maximum_retained_bytes,
        }
        .checked()
        .map_err(|error| MarklabError::Validation(error.to_string()))
    }

    pub(super) fn config(
        &self,
        radii_um: Vec<f64>,
        bandwidth_um: f64,
        cross_fit_folds: Option<usize>,
        points: usize,
        maximum_retained_bytes: usize,
    ) -> Result<InhomogeneousSpatialConfig> {
        let limits = self.limits(points, radii_um.len(), maximum_retained_bytes)?;
        let integration_grid = [self.grid_x, self.grid_y];
        match cross_fit_folds {
            Some(folds) => InhomogeneousSpatialConfig::new_cross_fitted(
                radii_um,
                bandwidth_um,
                integration_grid,
                folds,
                self.simulations,
                self.seed,
                self.alpha,
                self.minimum_intensity_per_um2,
                limits,
            ),
            None => InhomogeneousSpatialConfig::new(
                radii_um,
                bandwidth_um,
                integration_grid,
                self.simulations,
                self.seed,
                self.alpha,
                self.minimum_intensity_per_um2,
                limits,
            ),
        }
        .map_err(|error| MarklabError::Validation(error.to_string()))
    }
}

#[derive(clap::Args, Debug)]
pub struct CompartmentPairArgs {
    #[command(flatten)]
    pub source: ProjectSourceArgs,
    /// Compartment level of the source cells.
    #[arg(long)]
    pub source_level: String,
    /// Compartment level of the target cells.
    #[arg(long)]
    pub target_level: String,
    /// Comma-separated radii in µm.
    #[arg(long, value_delimiter = ',')]
    pub radii_um: Vec<f64>,
}

#[derive(clap::Args, Debug)]
pub struct LabelPermutationArgs {
    /// Number of label permutations.
    #[arg(long)]
    pub permutations: usize,
    /// Random seed; the same seed gives the same result.
    #[arg(long)]
    pub seed: u64,
    /// Significance level.
    #[arg(long)]
    pub alpha: f64,
    /// Memory budget in MiB.
    #[arg(long)]
    pub memory_budget_mib: usize,
    /// Maximum number of cell pairs visited.
    #[arg(long = "max-pair-visits", value_name = "MAX_PAIR_VISITS")]
    pub maximum_pair_visits: usize,
}

impl LabelPermutationArgs {
    pub(super) fn categorical_limits(
        &self,
        maximum_points: usize,
        maximum_radii: usize,
        maximum_permutation_pair_evaluations: usize,
        maximum_retained_bytes: usize,
    ) -> Result<CategoricalPairLimits> {
        CategoricalPairLimits {
            maximum_points,
            maximum_radii,
            maximum_directed_pairs: self.maximum_pair_visits,
            maximum_permutation_pair_evaluations,
            maximum_retained_bytes,
        }
        .checked()
        .map_err(|error| MarklabError::Validation(error.to_string()))
    }
}
