//! Backend agreement and prior sensitivity for every model that PyMC and NumPyro both fit. A model
//! supplies its names, tolerances and quantities through [`CheckedModel`]; the rules live here.

use std::ops::RangeInclusive;

use serde::{ser::SerializeMap, Serialize, Serializer};

use crate::agreement_metric::{
    check_prior_scale_runs, compare_parameter, AgreementVerdict, MatchedPatients, ScalarAgreement,
    SensitivityVerdict, VectorAgreement,
};
use crate::{
    AgreementStatus, BayesError, ClaimStatus, ElementwiseAgreement, FitState, McseScalarSummary,
    ParameterAgreement, PatientAgreement, SensitivityStatus,
};

pub use crate::agreement_metric::SensitivityKind;

pub const PROBABILITY: RangeInclusive<f64> = 0.0..=0.25;
pub const UNIT: RangeInclusive<f64> = 0.0..=1.0;
/// Every finite value above zero.
pub const POSITIVE: RangeInclusive<f64> = f64::from_bits(1)..=f64::MAX;

/// A scalar posterior quantity. `tolerance` indexes [`CheckedModel::TOLERANCES`].
pub struct Parameter {
    pub name: &'static str,
    pub shift_name: &'static str,
    pub tolerance: usize,
    pub summary: McseScalarSummary,
}

/// Parameters whose agreement and shift names are the posterior's own field names.
macro_rules! parameters_by_field {
    ($posterior:expr; $($tolerance:literal: [$($field:ident),+ $(,)?]),+ $(,)?) => {
        vec![$($($crate::cross_check::Parameter {
            name: stringify!($field),
            shift_name: stringify!($field),
            tolerance: $tolerance,
            summary: $posterior.$field,
        }),+),+]
    };
}
pub(crate) use parameters_by_field;

impl Parameter {
    /// Rows of agreement name, shift name, tolerance and summary.
    pub(crate) fn table<const N: usize>(
        rows: [(&'static str, &'static str, usize, McseScalarSummary); N],
    ) -> Vec<Self> {
        rows.map(|(name, shift_name, tolerance, summary)| Self {
            name,
            shift_name,
            tolerance,
            summary,
        })
        .into()
    }
}

/// A posterior quantity that every patient, or every other unit of the model, has.
pub struct PatientEffect<P: 'static> {
    pub name: &'static str,
    /// `None` leaves the effect out of the sensitivity report.
    pub shift_name: Option<&'static str>,
    pub tolerance: usize,
    pub summary: fn(&P) -> McseScalarSummary,
}

/// One backend's validated fit.
pub trait BackendFit {
    /// The fit as a report repeats it, without its document format and version.
    type Summary: Serialize;

    fn fit_state(&self) -> FitState;
    fn into_summary(self) -> Self::Summary;
}

pub trait CheckedModel: Sized {
    /// Names the model in error messages.
    const LABEL: &'static str;
    const AGREEMENT_FORMAT: &'static str;
    const SENSITIVITY_FORMAT: &'static str;
    const SENSITIVITY_KIND: SensitivityKind;
    /// Some formats name this field `sensitivity_state`.
    const SENSITIVITY_FIELD: &'static str = "sensitivity_status";
    /// Report field and accepted range of each absolute tolerance.
    const TOLERANCES: &'static [(&'static str, RangeInclusive<f64>)];
    /// Report field of each prior scale that a sensitivity scenario varies.
    const PRIOR_SCALES: &'static [&'static str];
    /// Report the parameters, sorted by name, under one key instead of beside the other fields.
    const NEST_PARAMETERS: bool = false;
    const PATIENT_EFFECTS: &'static [PatientEffect<Self::Patient>] = &[];
    /// Report the number of units once under this name, not as `patient_count` in every effect.
    const UNIT_COUNT_FIELD: Option<&'static str> = None;

    type Request: Send;
    type ModelIr: Serialize;
    type Input: Clone + Send + Serialize;
    type Fit: BackendFit + Send;
    type Patient: 'static;

    fn into_model_and_seed(request: Self::Request) -> (Self::ModelIr, u64);
    fn parameters(fit: &Self::Fit) -> Vec<Parameter>;
    fn patients(fit: &Self::Fit) -> &[Self::Patient];
    fn same_patient(left: &Self::Patient, right: &Self::Patient) -> bool;

    /// Fields that follow `input` in the agreement report.
    fn agreement_fields(_: &Self::Request) -> Fields {
        Fields::default()
    }
    /// Fields that follow `input` in the sensitivity report.
    fn sensitivity_fields(_: &Self::Request) -> Fields {
        Fields::default()
    }
    /// Fields that follow the prior scales of one scenario.
    fn scenario_fields(_: &Self::Request) -> Fields {
        Fields::default()
    }

    /// The compared quantities and whether all of them agree.
    fn compare(
        comparison: &BackendComparison<'_, Self::Fit>,
    ) -> Result<(Fields, bool), BayesError> {
        let BackendComparison { pymc, numpyro, .. } = comparison;
        let matched = MatchedPatients::new(
            Self::LABEL,
            Self::patients(pymc),
            Self::patients(numpyro),
            comparison.maximum_standardized_difference,
            Self::same_patient,
        )?;
        let mut passes = true;
        let parameters = Self::parameters(pymc)
            .into_iter()
            .zip(Self::parameters(numpyro))
            .map(|(left, right)| {
                let agreement = comparison.parameter(&left.summary, &right.summary, left.tolerance);
                passes &= agreement.passes;
                (left.name, Field::Parameter(agreement))
            })
            .collect();
        let mut fields = nested::<Self>("parameters", parameters);
        for effect in Self::PATIENT_EFFECTS {
            let agreement =
                matched.compare(effect.summary, comparison.tolerances[effect.tolerance]);
            passes &= agreement.agreement.passes;
            let field = match Self::UNIT_COUNT_FIELD {
                Some(_) => Field::Elements(agreement.agreement),
                None => Field::Patients(agreement),
            };
            fields.0.push((effect.name, field));
        }
        if let Some(name) = Self::UNIT_COUNT_FIELD {
            fields
                .0
                .push((name, Field::Count(Self::patients(pymc).len())));
        }
        Ok((fields, passes))
    }

    /// Shifts of `current` from `baseline` in baseline posterior SDs, and the largest one.
    fn shifts(baseline: &Self::Fit, current: &Self::Fit) -> Result<(Fields, f64), BayesError> {
        let (before, after) = (Self::patients(baseline), Self::patients(current));
        let mut maximum = 0.0_f64;
        let mut scaled = |from: McseScalarSummary, to: McseScalarSummary| {
            let shift = standardized_shift::<Self>(&from, &to)?;
            maximum = maximum.max(shift.abs());
            Ok::<_, BayesError>(shift)
        };
        let parameters = Self::parameters(baseline)
            .into_iter()
            .zip(Self::parameters(current))
            .map(|(from, to)| {
                Ok((
                    from.shift_name,
                    Field::Number(scaled(from.summary, to.summary)?),
                ))
            })
            .collect::<Result<_, BayesError>>()?;
        let mut fields = nested::<Self>("parameter_standardized_shifts", parameters);
        for effect in Self::PATIENT_EFFECTS {
            let Some(name) = effect.shift_name else {
                continue;
            };
            let same = before.len() == after.len()
                && before
                    .iter()
                    .zip(after)
                    .all(|(a, b)| Self::same_patient(a, b));
            if !same {
                return Err(contract::<Self>("sensitivity patients differ"));
            }
            let pairs = before.iter().zip(after);
            let pairs = pairs.map(|(a, b)| ((effect.summary)(a), (effect.summary)(b)));
            let shift = rms_shift::<Self>(pairs)?;
            maximum = maximum.max(shift);
            fields.0.push((name, Field::Number(shift)));
        }
        Ok((fields, maximum))
    }
}

fn contract<M: CheckedModel>(problem: &str) -> BayesError {
    BayesError::WorkerContract(format!("{} {problem}", M::LABEL))
}

fn nested<M: CheckedModel>(name: &'static str, mut fields: Vec<(&'static str, Field)>) -> Fields {
    if !M::NEST_PARAMETERS {
        return Fields(fields);
    }
    fields.sort_by_key(|(name, _)| *name);
    Fields(vec![(name, Field::Group(Fields(fields)))])
}

pub fn standardized_shift<M: CheckedModel>(
    baseline: &McseScalarSummary,
    current: &McseScalarSummary,
) -> Result<f64, BayesError> {
    if !baseline.sd.is_finite() || baseline.sd <= 0.0 {
        return Err(contract::<M>("baseline cannot scale sensitivity"));
    }
    Ok((current.mean - baseline.mean) / baseline.sd)
}

/// Root mean square of the standardized shifts of (baseline, current) pairs.
pub fn rms_shift<M: CheckedModel>(
    pairs: impl ExactSizeIterator<Item = (McseScalarSummary, McseScalarSummary)>,
) -> Result<f64, BayesError> {
    let count = pairs.len();
    let mut squared = 0.0;
    for (baseline, current) in pairs {
        squared += standardized_shift::<M>(&baseline, &current)?.powi(2);
    }
    Ok((squared / count as f64).sqrt())
}

pub struct BackendComparison<'a, Fit> {
    pub pymc: &'a Fit,
    pub numpyro: &'a Fit,
    pub maximum_standardized_difference: f64,
    pub tolerances: &'a [f64],
}

impl<Fit> BackendComparison<'_, Fit> {
    pub fn parameter(
        &self,
        pymc: &McseScalarSummary,
        numpyro: &McseScalarSummary,
        tolerance: usize,
    ) -> ParameterAgreement {
        compare_parameter(
            pymc,
            numpyro,
            self.maximum_standardized_difference,
            self.tolerances[tolerance],
        )
    }
}

/// Report fields whose names are only known per model, in the order the format fixes.
#[derive(Debug, Default)]
pub struct Fields(pub Vec<(&'static str, Field)>);

#[derive(Debug, Serialize)]
#[serde(untagged)]
pub enum Field {
    Parameter(ParameterAgreement),
    Elements(ElementwiseAgreement),
    Patients(PatientAgreement),
    Scalar(ScalarAgreement),
    Vector(VectorAgreement),
    Status(SensitivityStatus),
    Number(f64),
    Count(usize),
    Text(String),
    Group(Fields),
    Rows(Vec<Fields>),
}

impl Fields {
    fn numbers(
        names: impl Iterator<Item = &'static str>,
        values: impl IntoIterator<Item = f64>,
    ) -> Self {
        Self(names.zip(values.into_iter().map(Field::Number)).collect())
    }
}

impl Serialize for Fields {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let mut map = serializer.serialize_map(Some(self.0.len()))?;
        for (name, value) in &self.0 {
            map.serialize_entry(name, value)?;
        }
        map.end()
    }
}

#[derive(Debug, Serialize)]
struct Comparison {
    #[serde(flatten)]
    quantities: Fields,
    maximum_standardized_difference: f64,
    #[serde(flatten)]
    tolerances: Fields,
}

#[derive(Serialize)]
pub struct AgreementReport<M: CheckedModel> {
    format: &'static str,
    version: u32,
    model: M::ModelIr,
    input: M::Input,
    #[serde(flatten)]
    fields: Fields,
    fit_state: FitState,
    agreement_status: AgreementStatus,
    pymc: <M::Fit as BackendFit>::Summary,
    numpyro: <M::Fit as BackendFit>::Summary,
    comparison: Comparison,
    seed: u64,
    claim_status: ClaimStatus,
}

impl<M: CheckedModel> AgreementReport<M> {
    /// `tolerances` are in the order of [`CheckedModel::TOLERANCES`].
    pub fn new(
        request: M::Request,
        input: M::Input,
        pymc: M::Fit,
        numpyro: M::Fit,
        maximum_standardized_difference: f64,
        tolerances: &[f64],
    ) -> Result<Self, BayesError> {
        if !(1.0..=10.0).contains(&maximum_standardized_difference)
            || tolerances.len() != M::TOLERANCES.len()
            || tolerances
                .iter()
                .zip(M::TOLERANCES)
                .any(|(value, (_, accepted))| !accepted.contains(value))
        {
            return Err(BayesError::InvalidSpec(format!(
                "{} agreement controls are invalid",
                M::LABEL
            )));
        }
        let (quantities, agrees) = M::compare(&BackendComparison {
            pymc: &pymc,
            numpyro: &numpyro,
            maximum_standardized_difference,
            tolerances,
        })?;
        let verdict = AgreementVerdict::new(pymc.fit_state(), numpyro.fit_state(), agrees);
        let fields = M::agreement_fields(&request);
        let (model, seed) = M::into_model_and_seed(request);
        let names = M::TOLERANCES.iter().map(|(name, _)| *name);
        Ok(Self {
            format: M::AGREEMENT_FORMAT,
            version: 1,
            model,
            input,
            fields,
            fit_state: verdict.fit_state,
            agreement_status: verdict.agreement_status,
            pymc: pymc.into_summary(),
            numpyro: numpyro.into_summary(),
            comparison: Comparison {
                quantities,
                maximum_standardized_difference,
                tolerances: Fields::numbers(names, tolerances.iter().copied()),
            },
            seed,
            claim_status: verdict.claim_status,
        })
    }
}

/// One fit of a sensitivity grid. `prior_scales` are in the order of [`CheckedModel::PRIOR_SCALES`].
pub struct ScenarioRun<M: CheckedModel> {
    pub scenario_id: String,
    pub prior_scales: Vec<f64>,
    pub request: M::Request,
    pub fit: M::Fit,
}

#[derive(Debug, Serialize)]
struct ScenarioReport<Summary> {
    scenario_id: String,
    #[serde(flatten)]
    prior_scales: Fields,
    #[serde(flatten)]
    fields: Fields,
    #[serde(flatten)]
    fit: Summary,
    #[serde(flatten)]
    shifts: Fields,
    maximum_absolute_standardized_shift: f64,
    material_shift: bool,
}

#[derive(Serialize)]
pub struct SensitivityReport<M: CheckedModel> {
    format: &'static str,
    version: u32,
    input: M::Input,
    #[serde(flatten)]
    fields: Fields,
    base_scenario: &'static str,
    material_standardized_shift: f64,
    fit_state: FitState,
    #[serde(flatten)]
    status: Fields,
    scenarios: Vec<ScenarioReport<<M::Fit as BackendFit>::Summary>>,
    material_shift_scenarios: Vec<String>,
    seed: u64,
    claim_status: ClaimStatus,
}

impl<M: CheckedModel> SensitivityReport<M> {
    /// The first run is the baseline.
    pub fn new(
        input: M::Input,
        material_standardized_shift: f64,
        runs: Vec<ScenarioRun<M>>,
    ) -> Result<Self, BayesError> {
        check_prior_scale_runs(
            M::LABEL,
            material_standardized_shift,
            2 * M::PRIOR_SCALES.len() + 1,
            runs.iter()
                .map(|run| (run.scenario_id.as_str(), run.prior_scales.as_slice())),
        )?;
        let shifts = runs
            .iter()
            .map(|run| M::shifts(&runs[0].fit, &run.fit))
            .collect::<Result<Vec<_>, _>>()?;
        let fields = M::sensitivity_fields(&runs[0].request);
        let mut all_complete = true;
        let mut seed = None;
        let mut material_shift_scenarios = Vec::new();
        let mut scenarios = Vec::with_capacity(runs.len());
        for (run, (shifts, maximum)) in runs.into_iter().zip(shifts) {
            let complete = run.fit.fit_state() == FitState::Complete;
            let material_shift = complete && maximum >= material_standardized_shift;
            all_complete &= complete;
            if material_shift {
                material_shift_scenarios.push(run.scenario_id.clone());
            }
            scenarios.push(ScenarioReport {
                scenario_id: run.scenario_id,
                prior_scales: Fields::numbers(M::PRIOR_SCALES.iter().copied(), run.prior_scales),
                fields: M::scenario_fields(&run.request),
                fit: run.fit.into_summary(),
                shifts,
                maximum_absolute_standardized_shift: maximum,
                material_shift,
            });
            seed.get_or_insert(M::into_model_and_seed(run.request).1);
        }
        let verdict = SensitivityVerdict::new(
            all_complete,
            !material_shift_scenarios.is_empty(),
            M::SENSITIVITY_KIND,
        );
        Ok(Self {
            format: M::SENSITIVITY_FORMAT,
            version: 1,
            input,
            fields,
            base_scenario: "baseline",
            material_standardized_shift,
            fit_state: verdict.fit_state,
            status: Fields(vec![(M::SENSITIVITY_FIELD, Field::Status(verdict.status))]),
            scenarios,
            material_shift_scenarios,
            seed: seed.expect("a baseline run"),
            claim_status: verdict.claim_status,
        })
    }
}
