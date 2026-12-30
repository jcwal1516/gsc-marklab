use std::time::{Duration, Instant};

use crate::{
    config::AnalysisConfig,
    data::Pattern,
    diagnostics::beta_posterior::beta_posterior_group_summary,
    errors::{MarklabError, Result},
    geom::length_scales::maximum_interpretable_scale_for_points_um,
    memory_budget::{estimate_peak_memory, MemoryEstimate, MemoryInputs},
    output::{
        AnalysisStatus, Interpretation, InterpretationClass, MarkedPatternResult, StatusFlag,
        TimingStage, XiResolution,
    },
    scalar_mark::{
        DeclaredMarkUse, DeclaredScalarIdentity, DeclaredScalarInputError,
        DeclaredScalarPatternInput,
    },
};

mod assembly;
mod components;
mod diagnostics;
mod interpretation;
mod mark_pair_stage;
mod multiscale_stage;
mod qc_pipeline;
mod spatial_stage;
mod spectrum_stage;

use components::component_analysis_plan;
use interpretation::interpretation_for;
use qc_pipeline::validate_pattern;
use spatial_stage::estimated_raster_pixels;

pub struct AnalysisEngine {
    config: AnalysisConfig,
    #[cfg(feature = "parallel")]
    pool: rayon::ThreadPool,
}

#[derive(Clone, Debug, PartialEq)]
pub struct MarkedAnalysisRun {
    pub result: MarkedPatternResult,
    pub actual_thread_count: usize,
}

#[derive(Clone, Debug, PartialEq)]
pub struct DeclaredMarkedAnalysisRun {
    pub result: MarkedPatternResult,
    pub actual_thread_count: usize,
    /// Runtime-only scalar declarations and endpoint routing.
    pub mark_use: DeclaredMarkUse,
    /// Runtime-only row, slide, frame, declaration, status, and provenance identity.
    pub scalar_identity: DeclaredScalarIdentity,
}

impl AnalysisEngine {
    pub fn new(config: AnalysisConfig) -> Result<Self> {
        config.validate()?;
        if config.diagnostics.graph_smoothing {
            return Err(MarklabError::Config(
                "graph_smoothing diagnostic requires multimodal analyze with a fused-cell graph"
                    .into(),
            ));
        }

        #[cfg(feature = "parallel")]
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(config.performance.thread_count())
            .thread_name(|i| format!("marklab-{i}"))
            .build()
            .map_err(|err| MarklabError::Compute(err.to_string()))?;
        Ok(Self {
            config,
            #[cfg(feature = "parallel")]
            pool,
        })
    }

    pub fn analyze_pattern(&self, pattern: &Pattern) -> Result<MarkedPatternResult> {
        Ok(self.analyze_pattern_run(pattern)?.result)
    }

    pub fn analyze_pattern_run(&self, pattern: &Pattern) -> Result<MarkedAnalysisRun> {
        #[cfg(feature = "parallel")]
        // WHY: asking the running pool, not the configuration, exposes a run in another pool.
        return self
            .pool
            .install(|| self.analyze_pattern_inner(pattern, rayon::current_num_threads()));

        #[cfg(not(feature = "parallel"))]
        self.analyze_pattern_inner(pattern, self.config.performance.thread_count())
    }

    pub fn analyze_declared_scalar_pattern(
        &self,
        input: &DeclaredScalarPatternInput<'_>,
    ) -> std::result::Result<DeclaredMarkedAnalysisRun, DeclaredScalarInputError> {
        let mark_use = input.mark_use_for_config(
            &self.config.analysis.mark_label,
            self.config.analysis.use_probabilistic_marks,
        )?;
        let run = self
            .analyze_pattern_run(input.pattern())
            .map_err(DeclaredScalarInputError::analysis)?;
        Ok(DeclaredMarkedAnalysisRun {
            result: run.result,
            actual_thread_count: run.actual_thread_count,
            mark_use,
            scalar_identity: input.scalar_identity().clone(),
        })
    }

    fn analyze_pattern_inner(
        &self,
        pattern: &Pattern,
        threads: usize,
    ) -> Result<MarkedAnalysisRun> {
        let memory_estimate = estimate_analysis_memory(pattern, &self.config, threads);
        memory_estimate.enforce_budget_mib(self.config.performance.memory_budget_mib)?;
        let configured_memory_bytes = self
            .config
            .performance
            .memory_budget_mib
            .saturating_mul(1024 * 1024);
        let geometry_budget_bytes =
            configured_memory_bytes.saturating_sub(memory_estimate.total_bytes);

        let mut timings = Vec::new();

        let component_plan = component_analysis_plan(&self.config, pattern);
        let includes_pooled = component_plan.includes_pooled();
        let (mut status_flags, configured_strata) =
            timed_stage(&mut timings, "validate", threads, || -> Result<_> {
                let validated = validate_pattern(&self.config, pattern)?;
                spatial_stage::admit_geometry(
                    &self.config,
                    pattern,
                    includes_pooled,
                    geometry_budget_bytes,
                )?;
                Ok(validated)
            })?;

        let spectrum_stage::Output {
            spectrum,
            null_sensitivity: spectrum_null_sensitivity,
            unavailable_reason: spectrum_unavailable_reason,
        } = spectrum_stage::run(
            &self.config,
            pattern,
            includes_pooled,
            configured_strata.as_deref(),
            &mut timings,
            threads,
        )?;

        timed_stage(&mut timings, "inference", threads, || {
            spectrum_stage::apply_null_sensitivity_status(
                spectrum_null_sensitivity,
                &mut status_flags,
            );
        });

        let low_k_excess = spectrum
            .as_ref()
            .map(|value| value.low_k_excess)
            .filter(|value| value.is_finite());

        let spatial = spatial_stage::run(
            &self.config,
            pattern,
            includes_pooled,
            configured_strata.as_deref(),
            low_k_excess,
            spatial_stage::ExecutionContext {
                geometry_budget_bytes,
                timings: &mut timings,
                threads,
            },
        )?;
        if spatial
            .periodogram
            .as_ref()
            .is_some_and(|value| value.artifact_suspect())
        {
            status_flags.push(StatusFlag::WindowOrGriddingArtifactSuspect);
        }
        let status = if status_flags.is_empty() {
            AnalysisStatus::Ok
        } else {
            AnalysisStatus::Suppressed
        };
        let n_k_modes = spectrum.as_ref().map_or(0, |spectrum| spectrum.n_modes);
        let n_permutations = spectrum
            .as_ref()
            .map_or(0, |spectrum| spectrum.n_permutations);
        let mut interpretation = if includes_pooled {
            interpretation_for(&status_flags, status, low_k_excess)
        } else {
            Interpretation {
                class: InterpretationClass::SeparateComponents,
                text: "Component spectra are reported separately; no pooled primary endpoint or pooled interpretation was calculated.".into(),
            }
        };

        if let Some(periodogram) = &spatial.periodogram {
            interpretation.text.push_str(&periodogram.description());
        } else if includes_pooled && self.config.periodogram.enabled {
            interpretation.text.push_str(" Fourier comparison unavailable because the pooled point spectrum is unavailable; no agreement conclusion is available.");
        }

        let diagnostics = diagnostics::run(&self.config, pattern, &mut timings, threads)?;
        let estimated_peak_memory_mib = memory_estimate
            .total_bytes
            .saturating_add(spatial.estimated_geometry_storage_bytes)
            as f64
            / (1024.0 * 1024.0);
        annotate_timings(
            &mut timings,
            pattern,
            n_k_modes,
            n_permutations,
            estimated_peak_memory_mib,
        );

        let result = assembly::assemble(
            &self.config,
            pattern,
            assembly::Inputs {
                configured_strata,
                status,
                status_flags,
                spectrum,
                spectrum_null_sensitivity,
                spectrum_unavailable_reason,
                mark_pair_covariance: spatial.mark_pair_covariance,
                mark_pair_covariance_curve: spatial.mark_pair_covariance_curve,
                anisotropy: spatial.anisotropy,
                multiscale_residual: spatial.multiscale_residual,
                scale_energy: spatial.scale_energy,
                scale_energy_curve: spatial.scale_energy_curve,
                territories: spatial.territories,
                diagnostics,
                timings,
                interpretation,
                component_plan,
            },
        )?;
        Ok(MarkedAnalysisRun {
            result,
            actual_thread_count: threads,
        })
    }
}

fn timed_stage<T>(
    timings: &mut Vec<TimingStage>,
    stage_name: &'static str,
    threads: usize,
    f: impl FnOnce() -> T,
) -> T {
    let span = tracing::info_span!("marklab_stage", stage_name);
    let _enter = span.enter();
    let stage_start = Instant::now();
    let result = f();
    push_timing(timings, stage_name, stage_start.elapsed(), threads);
    result
}

fn push_timing(
    timings: &mut Vec<TimingStage>,
    stage_name: impl Into<String>,
    elapsed: Duration,
    threads: usize,
) {
    timings.push(TimingStage {
        stage_name: stage_name.into(),
        wall_ms: elapsed.as_secs_f64() * 1000.0,
        cpu_threads: threads.max(1),
        n_cells: 0,
        n_marked: 0,
        n_k_modes: 0,
        n_permutations: 0,
        estimated_peak_memory_mib: 0.0,
    });
}

fn annotate_timings(
    timings: &mut [TimingStage],
    pattern: &Pattern,
    n_k_modes: usize,
    n_permutations: usize,
    estimated_peak_memory_mib: f64,
) {
    let n_marked = pattern.n_marked();
    for timing in timings {
        timing.n_cells = pattern.len();
        timing.n_marked = n_marked;
        timing.n_k_modes = n_k_modes;
        timing.n_permutations = n_permutations;
        timing.estimated_peak_memory_mib = estimated_peak_memory_mib;
    }
}

fn estimate_analysis_memory(
    pattern: &Pattern,
    config: &AnalysisConfig,
    worker_threads: usize,
) -> MemoryEstimate {
    estimate_peak_memory(MemoryInputs {
        n_points: pattern.len(),
        optional_point_bytes: optional_point_bytes(pattern)
            + usize::from(config.multiscale_residual.enabled) * std::mem::size_of::<usize>(),
        raster_pixels: estimated_raster_pixels(pattern),
        raster_bytes_per_pixel: 4,
        active_raster_buffers: 3,
        n_shells: config.spectrum.k_shells,
        n_outputs: 4,
        n_permutations: config.permutation.b,
        n_scalar_stats: 6,
        k_chunk_modes: config.performance.k_chunk_modes,
        scratch_per_mode_bytes: 32,
        worker_threads,
    })
}

fn optional_point_bytes(pattern: &Pattern) -> usize {
    usize::from(pattern.mark_prob.is_some()) * 4
        + usize::from(pattern.tumor_probability.is_some()) * 4
        + usize::from(pattern.nucleus_area_um2.is_some()) * 4
        + usize::from(pattern.component_id.is_some()) * 4
        + usize::from(pattern.qc_bin.is_some()) * 2
        + pattern.categorical_strata.len() * 4
        + usize::from(pattern.local_dab_od.is_some()) * 4
        + usize::from(pattern.local_hematoxylin_od.is_some()) * 4
}

/// Zero when no scale is interpretable.
fn max_scale_um(config: &AnalysisConfig, pattern: &Pattern) -> f64 {
    maximum_interpretable_scale_for_points_um(
        pattern.window.analysis_effective_length_um,
        &pattern.x_um,
        &pattern.y_um,
        config.validation.largest_interpretable_scale_fraction,
    )
    .unwrap_or(0.0)
}

fn finite_option(value: f64) -> Option<f64> {
    value.is_finite().then_some(value)
}

fn xi_resolution(
    spectrum: &crate::spectra::structure_factor::PermutationWhitenedSpectrum,
) -> Option<XiResolution> {
    spectrum.xi_um.and_then(finite_option).map(|_| {
        XiResolution::from_neighbours(
            spectrum.xi_lower_um.and_then(finite_option),
            spectrum.xi_upper_um.and_then(finite_option),
        )
    })
}
