use std::path::Path;
use std::thread;

use marklab_bayes::cross_check::{AgreementReport, CheckedModel, ScenarioRun, SensitivityReport};
use marklab_bayes::*;
use serde::{de::DeserializeOwned, Serialize};

use super::cli_schema::{Agreement, Sbc, Sensitivity};
use super::{exchange, publish_json, worker_identity, worker_process::WorkerIdentity, CliError};

pub(super) trait ValidatedWorkerRequest: Serialize + Sized {
    const WORKER: &'static str;
    type Response: DeserializeOwned;
    type Value;

    fn identity(repository: &Path) -> Result<WorkerIdentity, CliError> {
        worker_identity(repository, Self::WORKER)
    }

    fn validate_result(
        self,
        response: Self::Response,
        request_sha256: &str,
    ) -> Result<Self::Value, CliError>;
}

pub(super) trait CrossBackendModel: Sized {
    type Request;
    type InputIdentity: Clone;
    type Fit;
    type NumpyroRequest: ValidatedWorkerRequest;

    fn input_identity(&self) -> &Self::InputIdentity;
    fn same_input(left: &Self::InputIdentity, right: &Self::InputIdentity) -> bool;
    fn timeout_seconds(&self) -> u64;
    fn execute(&self) -> Result<Self::Fit, CliError>;
    fn numpyro_request(&self, identity: WorkerIdentity) -> Result<Self::NumpyroRequest, CliError>;
    fn into_parts(self) -> (Self::Request, Self::InputIdentity);
}

fn execute_worker<R: ValidatedWorkerRequest>(
    repository: &Path,
    request: R,
    timeout_seconds: u64,
) -> Result<R::Value, CliError> {
    let (response, request_sha256) = exchange(repository, R::WORKER, &request, timeout_seconds)?;
    request.validate_result(response, &request_sha256)
}

pub(super) fn agreement<M: CrossBackendModel, Output: Serialize>(
    prepared: M,
    output_path: &Path,
    finish: impl FnOnce(
        M::Request,
        M::InputIdentity,
        M::Fit,
        <M::NumpyroRequest as ValidatedWorkerRequest>::Value,
    ) -> Result<Output, CliError>,
) -> Result<(), CliError> {
    let pymc = prepared.execute()?;
    let repository = marklab::backend::python_backend_assets_root()?;
    let identity = M::NumpyroRequest::identity(&repository)?;
    let request = prepared.numpyro_request(identity)?;
    let numpyro = execute_worker(&repository, request, prepared.timeout_seconds())?;
    let (request, input_identity) = prepared.into_parts();
    let result = finish(request, input_identity, pymc, numpyro)?;
    publish_json(output_path, &result)
}

pub(super) fn sbc<R: ValidatedWorkerRequest>(
    timeout_seconds: u64,
    output_path: &Path,
    request: impl FnOnce(WorkerIdentity) -> Result<R, CliError>,
) -> Result<(), CliError>
where
    R::Value: Serialize,
{
    let repository = marklab::backend::python_backend_assets_root()?;
    let request = request(R::identity(&repository)?)?;
    let result = execute_worker(&repository, request, timeout_seconds)?;
    publish_json(output_path, &result)
}

/// Calibrate a model whose request embeds its fit request.
pub(super) fn run_sbc<A: CheckedModelArgs, R>(
    args: Sbc<A>,
    request: impl FnOnce(
        <A::Model as CheckedModel>::Request,
        SbcControls,
        String,
        String,
        u64,
    ) -> Result<R, BayesError>,
) -> Result<(), CliError>
where
    R: ValidatedWorkerRequest,
    R::Value: Serialize,
{
    let controls = args.acceptance.controls(args.replicates);
    let prepared = args.model.prepare()?;
    let timeout_seconds = prepared.timeout_seconds();
    sbc(timeout_seconds, &args.out, |identity| {
        Ok(request(
            prepared.into_parts().0,
            controls,
            identity.environment_lock_sha256,
            identity.worker_sha256,
            timeout_seconds,
        )?)
    })
}

fn validate_sensitivity_controls(
    lower: f64,
    upper: f64,
    shift: f64,
    message: &str,
) -> Result<(), CliError> {
    if !lower.is_finite()
        || !(0.0..1.0).contains(&lower)
        || !upper.is_finite()
        || !(1.0..=10.0).contains(&upper)
        || !shift.is_finite()
        || shift <= 0.0
    {
        return Err(CliError::Input(message.into()));
    }
    Ok(())
}

/// `model` as `baseline`, then `model` with one prior scale at a time multiplied by each of `sides`.
/// `names` are in the order of `scales`.
pub(super) fn scale_scenarios<M: Clone>(
    model: &M,
    names: &[&str],
    sides: [(&str, f64); 2],
    scales: impl Fn(&mut M) -> Vec<&mut f64>,
) -> Vec<(String, M)> {
    let mut scenarios = vec![("baseline".to_owned(), model.clone())];
    for (index, name) in names.iter().enumerate() {
        for (side, multiplier) in sides {
            let mut scenario = model.clone();
            *scales(&mut scenario)[index] *= multiplier;
            scenarios.push((format!("{name}_{side}"), scenario));
        }
    }
    scenarios
}

/// The grid of the models whose sensitivity command has no multiplier options.
pub(super) const HALF_TO_DOUBLE: [(&str, f64); 2] = [("lower", 0.5), ("upper", 2.0)];

/// Work of `fits` fits, refused above `maximum`.
pub(super) fn total_work(
    label: &str,
    work_per_fit: u64,
    fits: usize,
    maximum: u64,
) -> Result<u64, CliError> {
    work_per_fit
        .checked_mul(fits as u64)
        .filter(|total| *total <= maximum)
        .ok_or_else(|| {
            CliError::Input(format!(
                "{label} sensitivity work exceeds maximum: {fits} fits of {work_per_fit} > {maximum}"
            ))
        })
}

/// Fit every scenario, `processes` at a time, and return the fits in scenario order. Fails if the
/// input changes between scenarios or before the caller can publish.
pub(super) fn fit_scenarios<M, P: Send, I: PartialEq, F: Send>(
    label: &str,
    scenarios: &[(String, M)],
    processes: usize,
    mut prepare: impl FnMut(&M) -> Result<P, CliError>,
    input: impl Fn(&P) -> I,
    fit: impl Fn(P) -> Result<F, CliError> + Sync,
) -> Result<Vec<F>, CliError> {
    let mut first_input = None;
    let mut fits = Vec::with_capacity(scenarios.len());
    for wave in scenarios.chunks(processes) {
        let mut prepared = Vec::with_capacity(wave.len());
        for (_, model) in wave {
            let scenario = prepare(model)?;
            let current = input(&scenario);
            if first_input.as_ref().is_some_and(|first| *first != current) {
                return Err(CliError::Input(format!(
                    "{label} input changed across sensitivity scenarios"
                )));
            }
            first_input = Some(current);
            prepared.push(scenario);
        }
        let fit = &fit;
        thread::scope(|scope| {
            let handles = prepared
                .into_iter()
                .map(|scenario| scope.spawn(move || fit(scenario)))
                .collect::<Vec<_>>();
            for handle in handles {
                fits.push(handle.join().map_err(|_| {
                    CliError::Backend(format!("{label} sensitivity worker panicked"))
                })??);
            }
            Ok::<_, CliError>(())
        })?;
    }
    if first_input != Some(input(&prepare(&scenarios[0].1)?)) {
        return Err(CliError::Input(format!(
            "{label} input changed before sensitivity publication"
        )));
    }
    Ok(fits)
}

/// Compares only the fields that identify the input.
struct SameInput<M: CrossBackendModel>(M::InputIdentity);

impl<M: CrossBackendModel> PartialEq for SameInput<M> {
    fn eq(&self, other: &Self) -> bool {
        M::same_input(&self.0, &other.0)
    }
}

/// The arguments of a model whose agreement and sensitivity reports come from
/// `marklab_bayes::cross_check`.
pub(super) trait CheckedModelArgs: clap::Args + Clone {
    type Model: CheckedModel;
    type Prepared: CrossBackendModel<
            Request = <Self::Model as CheckedModel>::Request,
            InputIdentity = <Self::Model as CheckedModel>::Input,
            Fit = <Self::Model as CheckedModel>::Fit,
            NumpyroRequest: ValidatedWorkerRequest<Value = <Self::Model as CheckedModel>::Fit>,
        > + Send;
    /// Names each prior scale in a scenario ID, in the order of `CheckedModel::PRIOR_SCALES`.
    const SCENARIOS: &'static [&'static str];

    fn prepare(self) -> Result<Self::Prepared, CliError>;
    fn prior_scales(&mut self) -> Vec<&mut f64>;
}

/// `scenario => prior scale field`, in the order of `CheckedModel::PRIOR_SCALES`.
macro_rules! checked_model_args {
    ($args:ty, $model:ident, $prepared:ty, |$self:ident| $prepare:expr,
     { $($scenario:literal => $($field:ident).+),+ $(,)? }) => {
        impl $crate::bayes::cross_backend::CheckedModelArgs for $args {
            type Model = marklab_bayes::$model;
            type Prepared = $prepared;
            const SCENARIOS: &'static [&'static str] = &[$($scenario),+];

            fn prepare($self) -> Result<Self::Prepared, $crate::bayes::CliError> {
                $prepare
            }

            fn prior_scales(&mut self) -> Vec<&mut f64> {
                vec![$(&mut self.$($field).+),+]
            }
        }
    };
}
pub(super) use checked_model_args;

/// Absolute tolerances in the order of `CheckedModel::TOLERANCES`.
macro_rules! tolerance_values {
    ($args:ty: $($field:ident),+) => {
        impl $crate::bayes::cross_backend::ToleranceArgs for $args {
            fn values(&self) -> Vec<f64> {
                vec![$(self.$field),+]
            }
        }
    };
}
pub(super) use tolerance_values;

pub(super) trait ToleranceArgs: clap::Args {
    fn values(&self) -> Vec<f64>;
}

pub(super) fn run_agreement<A: CheckedModelArgs, T: ToleranceArgs>(
    args: Agreement<A, T>,
) -> Result<(), CliError> {
    let prepared = args.model.prepare()?;
    agreement(prepared, &args.out, |request, input, pymc, numpyro| {
        Ok(AgreementReport::<A::Model>::new(
            request,
            input,
            pymc,
            numpyro,
            args.maximum_standardized_difference,
            &args.tolerances.values(),
        )?)
    })
}

pub(super) fn run_sensitivity<A: CheckedModelArgs>(args: Sensitivity<A>) -> Result<(), CliError> {
    let label = A::Model::LABEL;
    let (lower, upper) = (args.lower_scale_multiplier, args.upper_scale_multiplier);
    validate_sensitivity_controls(
        lower,
        upper,
        args.material_standardized_shift,
        &format!("{label} sensitivity multipliers or material-shift threshold are invalid"),
    )?;
    let scenarios = scale_scenarios(
        &args.model,
        A::SCENARIOS,
        [("lower", lower), ("upper", upper)],
        A::prior_scales,
    );
    let fits = fit_scenarios(
        label,
        &scenarios,
        1,
        |model| model.clone().prepare(),
        |prepared| SameInput::<A::Prepared>(prepared.input_identity().clone()),
        |prepared| {
            let fit = prepared.execute()?;
            Ok((prepared.into_parts(), fit))
        },
    )?;
    let input = fits[0].0 .1.clone();
    let runs = scenarios
        .into_iter()
        .zip(fits)
        .map(|((scenario_id, mut model), ((request, _), fit))| {
            let prior_scales = model.prior_scales().into_iter().map(|scale| *scale);
            ScenarioRun {
                scenario_id,
                prior_scales: prior_scales.collect(),
                request,
                fit,
            }
        })
        .collect();
    let report = SensitivityReport::<A::Model>::new(input, args.material_standardized_shift, runs)?;
    publish_json(&args.out, &report)
}

macro_rules! model {
    ($module:ident, $prepared:ident, $request:ty, $identity:ty, $fit:ty, $numpyro:ty, $($input_field:ident),+) => {
        impl CrossBackendModel for super::$module::$prepared {
            type Request = $request;
            type InputIdentity = $identity;
            type Fit = $fit;
            type NumpyroRequest = $numpyro;
            fn input_identity(&self) -> &Self::InputIdentity { &self.input_identity }
            fn same_input(left: &Self::InputIdentity, right: &Self::InputIdentity) -> bool { $(left.$input_field == right.$input_field)&&+ }
            fn timeout_seconds(&self) -> u64 { self.timeout_seconds }
            fn execute(&self) -> Result<Self::Fit, CliError> { super::$module::execute(self) }
            fn numpyro_request(&self, identity: WorkerIdentity) -> Result<Self::NumpyroRequest, CliError> {
                Ok(<$numpyro>::new(self.request.clone(), identity.environment_lock_sha256, identity.worker_sha256)?)
            }
            fn into_parts(self) -> (Self::Request, Self::InputIdentity) { (self.request, self.input_identity) }
        }
    };
}

model!(
    hierarchical,
    PreparedGaussianHierarchy,
    GaussianHierarchyWorkerRequest,
    GaussianHierarchyInputIdentity,
    HierarchicalWorkerResult,
    NumpyroHierarchyWorkerRequest,
    patient_data_sha256
);
model!(
    gridded_lgcp_fit,
    PreparedGriddedLgcpFit,
    GriddedLgcpFitWorkerRequest,
    GriddedLgcpFitInputIdentity,
    GriddedLgcpFitWorkerResult,
    NumpyroGriddedLgcpWorkerRequest,
    events_sha256,
    grid_sha256
);
model!(
    beta_binomial_hierarchy,
    PreparedBetaBinomialHierarchy,
    BetaBinomialHierarchyWorkerRequest,
    BetaBinomialHierarchyInputIdentity,
    BetaBinomialHierarchyWorkerResult,
    NumpyroBetaBinomialHierarchyWorkerRequest,
    patient_data_sha256
);
model!(
    beta_binomial_group_regression,
    PreparedBetaBinomialGroupRegression,
    BetaBinomialGroupRegressionWorkerRequest,
    BetaBinomialGroupRegressionInputIdentity,
    BetaBinomialGroupRegressionWorkerResult,
    NumpyroBetaBinomialGroupRegressionWorkerRequest,
    patient_data_sha256
);
model!(
    beta_binomial_group_gender_regression,
    PreparedBetaBinomialGroupGenderRegression,
    BetaBinomialGroupGenderRegressionWorkerRequest,
    BetaBinomialGroupGenderRegressionInputIdentity,
    BetaBinomialGroupGenderRegressionWorkerResult,
    NumpyroBetaBinomialGroupGenderWorkerRequest,
    patient_data_sha256
);
model!(
    beta_binomial_group_gender_slide_hierarchy,
    PreparedBetaBinomialGroupGenderSlideHierarchy,
    BetaBinomialGroupGenderSlideHierarchyWorkerRequest,
    BetaBinomialGroupGenderSlideHierarchyInputIdentity,
    BetaBinomialGroupGenderSlideHierarchyWorkerResult,
    NumpyroBetaBinomialGroupGenderSlideHierarchyWorkerRequest,
    slide_data_sha256
);
model!(
    dirichlet_multinomial_group,
    PreparedDirichletMultinomialGroup,
    DirichletMultinomialGroupWorkerRequest,
    DirichletMultinomialGroupInputIdentity,
    DirichletMultinomialGroupWorkerResult,
    NumpyroDirichletMultinomialGroupWorkerRequest,
    patient_data_sha256
);
model!(
    student_t_hierarchy,
    PreparedStudentTHierarchy,
    StudentTHierarchyWorkerRequest,
    GaussianHierarchyInputIdentity,
    StudentTHierarchyWorkerResult,
    NumpyroStudentTHierarchyWorkerRequest,
    patient_data_sha256
);

macro_rules! agreement_worker {
    ($request:ty, $response:ty, $value:ty, $worker:literal) => {
        impl ValidatedWorkerRequest for $request {
            const WORKER: &'static str = $worker;
            type Response = $response;
            type Value = $value;
            fn validate_result(
                self,
                response: Self::Response,
                request_sha256: &str,
            ) -> Result<Self::Value, CliError> {
                Ok(response.into_validated_payload(&self, request_sha256)?)
            }
        }
    };
}

agreement_worker!(
    NumpyroHierarchyWorkerRequest,
    NumpyroHierarchyWorkerResult,
    HierarchicalWorkerResult,
    "marklab_numpyro_hierarchical_worker.py"
);
agreement_worker!(
    NumpyroGriddedLgcpWorkerRequest,
    NumpyroGriddedLgcpWorkerResult,
    GriddedLgcpFitWorkerResult,
    "marklab_numpyro_gridded_lgcp_worker.py"
);
agreement_worker!(
    NumpyroBetaBinomialHierarchyWorkerRequest,
    NumpyroBetaBinomialHierarchyWorkerResult,
    BetaBinomialHierarchyWorkerResult,
    "marklab_numpyro_beta_binomial_hierarchy_worker.py"
);
agreement_worker!(
    NumpyroBetaBinomialGroupRegressionWorkerRequest,
    NumpyroBetaBinomialGroupRegressionWorkerResult,
    BetaBinomialGroupRegressionWorkerResult,
    "marklab_numpyro_beta_binomial_group_regression_worker.py"
);
agreement_worker!(
    NumpyroBetaBinomialGroupGenderWorkerRequest,
    NumpyroBetaBinomialGroupGenderWorkerResult,
    BetaBinomialGroupGenderRegressionWorkerResult,
    "marklab_numpyro_beta_binomial_group_gender_worker.py"
);
agreement_worker!(
    NumpyroBetaBinomialGroupGenderSlideHierarchyWorkerRequest,
    NumpyroBetaBinomialGroupGenderSlideHierarchyWorkerResult,
    BetaBinomialGroupGenderSlideHierarchyWorkerResult,
    "marklab_numpyro_beta_binomial_group_gender_slide_hierarchy_worker.py"
);
agreement_worker!(
    NumpyroDirichletMultinomialGroupWorkerRequest,
    NumpyroDirichletMultinomialGroupWorkerResult,
    DirichletMultinomialGroupWorkerResult,
    "marklab_numpyro_dirichlet_multinomial_group_worker.py"
);
agreement_worker!(
    NumpyroStudentTHierarchyWorkerRequest,
    NumpyroStudentTHierarchyWorkerResult,
    StudentTHierarchyWorkerResult,
    "marklab_numpyro_student_t_hierarchy_worker.py"
);

macro_rules! sbc_worker {
    ($request:ty, $response:ty, $value:ty, $worker:literal) => {
        impl $crate::bayes::cross_backend::ValidatedWorkerRequest for $request {
            const WORKER: &'static str = $worker;
            type Response = $response;
            type Value = $value;
            fn validate_result(
                self,
                response: Self::Response,
                request_sha256: &str,
            ) -> Result<Self::Value, $crate::bayes::CliError> {
                response.validate(&self, request_sha256)?;
                Ok(response.into_result(self))
            }
        }
    };
}
pub(super) use sbc_worker;

sbc_worker!(
    NumpyroHierarchySbcWorkerRequest,
    NumpyroHierarchySbcWorkerResult,
    HierarchicalSbcResult,
    "marklab_numpyro_hierarchical_sbc_worker.py"
);
sbc_worker!(
    NumpyroGriddedLgcpSbcWorkerRequest,
    NumpyroGriddedLgcpSbcWorkerResult,
    GriddedLgcpSbcResult,
    "marklab_numpyro_gridded_lgcp_sbc_worker.py"
);
sbc_worker!(
    NumpyroBetaBinomialSbcWorkerRequest,
    NumpyroBetaBinomialSbcWorkerResult,
    BetaBinomialSbcResult,
    "marklab_numpyro_beta_binomial_hierarchy_sbc_worker.py"
);
sbc_worker!(
    NumpyroBetaBinomialGroupSbcWorkerRequest,
    NumpyroBetaBinomialGroupSbcWorkerResult,
    BetaBinomialGroupSbcResult,
    "marklab_numpyro_beta_binomial_group_regression_sbc_worker.py"
);
sbc_worker!(
    NumpyroBetaBinomialGroupGenderSbcWorkerRequest,
    NumpyroBetaBinomialGroupGenderSbcWorkerResult,
    BetaBinomialGroupGenderSbcResult,
    "marklab_numpyro_beta_binomial_group_gender_sbc_worker.py"
);
sbc_worker!(
    NumpyroBetaBinomialGroupGenderSlideSbcWorkerRequest,
    NumpyroBetaBinomialGroupGenderSlideSbcWorkerResult,
    BetaBinomialGroupGenderSlideSbcResult,
    "marklab_numpyro_beta_binomial_group_gender_slide_hierarchy_sbc_worker.py"
);
sbc_worker!(
    NumpyroDirichletMultinomialGroupSbcWorkerRequest,
    NumpyroDirichletMultinomialGroupSbcWorkerResult,
    DirichletMultinomialGroupSbcResult,
    "marklab_numpyro_dirichlet_multinomial_group_sbc_worker.py"
);
sbc_worker!(
    NumpyroStudentTSbcWorkerRequest,
    NumpyroStudentTSbcWorkerResult,
    StudentTSbcResult,
    "marklab_numpyro_student_t_hierarchy_sbc_worker.py"
);

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::time::Duration;

    use super::*;

    fn sensitivity_with_input_changed_at(
        change: usize,
        processes: usize,
    ) -> Result<Vec<usize>, String> {
        let mut preparations = 0;
        let scenarios = [0, 1, 2].map(|scenario| (String::new(), scenario));
        fit_scenarios(
            "scale",
            &scenarios,
            processes,
            |scenario| {
                let input = usize::from(preparations >= change);
                preparations += 1;
                Ok((input, *scenario))
            },
            |(input, _)| *input,
            |(_, scenario)| {
                // Later scenarios finish first.
                thread::sleep(Duration::from_millis(20 * (2 - scenario) as u64));
                Ok(scenario)
            },
        )
        .map_err(|error| error.to_string())
    }

    #[test]
    fn sensitivity_rejects_an_input_that_changes_before_publication() {
        for processes in 1..=4 {
            assert_eq!(
                sensitivity_with_input_changed_at(usize::MAX, processes),
                Ok(vec![0, 1, 2])
            );
            for (change, message) in [
                (1, "changed across sensitivity scenarios"),
                (2, "changed across sensitivity scenarios"),
                (3, "changed before sensitivity publication"),
            ] {
                let error =
                    sensitivity_with_input_changed_at(change, processes).expect_err(message);
                assert!(error.contains(message), "{error}");
            }
        }
    }

    #[test]
    fn sensitivity_never_runs_more_fits_than_the_process_limit() {
        for processes in 1..=4 {
            let running = AtomicUsize::new(0);
            let most = AtomicUsize::new(0);
            let scenarios = (0..8).map(|scenario| (String::new(), scenario));
            fit_scenarios(
                "scale",
                &scenarios.collect::<Vec<_>>(),
                processes,
                |scenario| Ok(*scenario),
                |_| (),
                |_: usize| {
                    most.fetch_max(running.fetch_add(1, Ordering::SeqCst) + 1, Ordering::SeqCst);
                    thread::sleep(Duration::from_millis(5));
                    running.fetch_sub(1, Ordering::SeqCst);
                    Ok(())
                },
            )
            .expect("fits");
            assert!(most.into_inner() <= processes);
        }
    }
}
