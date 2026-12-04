//! `marklab classifier fit` and `predict`: a calibrated logistic regression ensemble with
//! conformal calls, predicting a binary label from a feature table of any modality.

use std::{
    collections::{BTreeMap, BTreeSet, HashMap},
    io::{BufReader, Read},
    path::{Path, PathBuf},
};

use marklab_prediction::{
    fit_and_evaluate_logistic_ensemble, CallCounts, ConformalCall, EnsembleCvFold,
    LogisticEnsemble, LogisticEnsembleSpec, LogisticError, ReliabilityBin,
};
use serde::{Deserialize, Serialize};

use super::feature_table::{read_feature_table, write_new_json, FeatureTable};
use crate::{
    bounded_file::{self, BoundedFileError, BoundedReader},
    common::{bounded_label, identifier_error},
    MarklabError, Result,
};

const MODEL_FORMAT: &str = "marklab.classifier";
const MAXIMUM_MODEL_BYTES: u64 = 1024 * 1024 * 1024;

/// Arguments of `marklab classifier fit`.
#[derive(clap::Args, Debug)]
pub struct FitArgs {
    /// Feature table (Parquet) with one row per unit.
    #[arg(long)]
    features: PathBuf,
    /// CSV table with a header row holding each row's ID and label, and optionally a subset
    /// column and a group.
    #[arg(long)]
    labels: PathBuf,
    /// JSON configuration naming the columns, label values and fitting settings.
    #[arg(long)]
    config: PathBuf,
    /// File to write the fitted model to; it must not already exist.
    #[arg(long)]
    model: PathBuf,
    /// File to write the evaluation report to; it must not already exist.
    #[arg(long)]
    report: PathBuf,
}

/// Arguments of `marklab classifier predict`.
#[derive(clap::Args, Debug)]
pub struct PredictArgs {
    /// Model written by `marklab classifier fit`.
    #[arg(long)]
    model: PathBuf,
    /// Feature table (Parquet) made the same way as the model's training table.
    #[arg(long)]
    features: PathBuf,
    /// File to write the predictions to; it must not already exist.
    #[arg(long)]
    out: PathBuf,
}

/// Which rows are modelled and how their labels become classes.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Target {
    /// Label-table column matching the feature table's `id`.
    id_column: String,
    /// Column of the unit kept within one fold, such as the patient; each row is its own group
    /// when absent.
    #[serde(default)]
    group_column: Option<String>,
    /// Model only rows whose `column` equals `value`, such as one species.
    #[serde(default)]
    subset: Option<Subset>,
    label_column: String,
    /// Label values of the positive class, such as `["R", "I"]`.
    positive: Vec<String>,
    /// Label values of the negative class, such as `["S"]`.
    negative: Vec<String>,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Subset {
    column: String,
    value: String,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct FitConfig {
    target: Target,
    model: LogisticEnsembleSpec,
}

/// What a model accepts: tables of the same modality, unit, provenance and columns.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
struct FeatureSchema {
    modality: String,
    unit: String,
    provenance: serde_json::Value,
    columns: Vec<String>,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct ClassifierModel {
    format: String,
    version: u32,
    features: FeatureSchema,
    target: Target,
    training: LabelSummary,
    settings: LogisticEnsembleSpec,
    ensemble: LogisticEnsemble,
    /// Feature columns inactive on the training rows of every member, in column order. Every
    /// member's coefficient of each is exactly zero. Absent when there is none, as in models
    /// written before the key existed.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    inactive_features: Vec<String>,
}

struct Labelled {
    id: String,
    group: Option<String>,
    positive: bool,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct LabelSummary {
    rows: usize,
    outside_subset: usize,
    missing_label: usize,
    labelled: usize,
    positive: usize,
    negative: usize,
    groups: usize,
    unlabelled_feature_rows: usize,
}

/// A conformal prediction.
#[derive(Clone, Copy, Debug, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
enum Call {
    Positive,
    Negative,
    /// Both classes remain plausible: abstain and decide another way.
    Uncertain,
    /// Neither class is plausible: the row is unlike the training rows.
    Neither,
}

impl From<ConformalCall> for Call {
    fn from(call: ConformalCall) -> Self {
        match call {
            ConformalCall::Positive => Self::Positive,
            ConformalCall::Negative => Self::Negative,
            ConformalCall::Both => Self::Uncertain,
            ConformalCall::Neither => Self::Neither,
        }
    }
}

#[derive(Serialize)]
struct CallsOfClass {
    called_positive: usize,
    called_negative: usize,
    uncertain: usize,
    neither: usize,
}

impl From<&CallCounts> for CallsOfClass {
    fn from(counts: &CallCounts) -> Self {
        Self {
            called_positive: counts.positive,
            called_negative: counts.negative,
            uncertain: counts.both,
            neither: counts.neither,
        }
    }
}

#[derive(Serialize)]
struct ErrorRates {
    accuracy: Option<f64>,
    false_negatives: usize,
    false_negative_rate: f64,
    false_positives: usize,
    false_positive_rate: f64,
}

#[derive(Serialize)]
struct ConformalSummary {
    significance: f64,
    positive_rows: CallsOfClass,
    negative_rows: CallsOfClass,
    #[serde(flatten)]
    errors: ErrorRates,
    abstention_rate: f64,
    positive_coverage: f64,
    negative_coverage: f64,
}

#[derive(Serialize)]
struct RowPrediction<'a> {
    id: &'a str,
    probability_positive: f64,
    p_value_positive: f64,
    p_value_negative: f64,
    call: Call,
}

#[derive(Serialize)]
struct EvaluatedPrediction<'a> {
    #[serde(flatten)]
    prediction: RowPrediction<'a>,
    group: Option<&'a str>,
    fold: usize,
    positive: bool,
}

#[derive(Serialize)]
struct Evaluation<'a> {
    folds: Vec<EnsembleCvFold>,
    mean_fold_auroc: f64,
    mean_fold_average_precision: f64,
    pooled_auroc: f64,
    pooled_average_precision: f64,
    brier_score: f64,
    reliability: Vec<ReliabilityBin>,
    /// Calls at calibrated probability 0.5, without abstention.
    threshold_0_5: ErrorRates,
    conformal: ConformalSummary,
    predictions: Vec<EvaluatedPrediction<'a>>,
}

#[derive(Serialize)]
struct FinalFit {
    selected_c: f64,
    heldout_mean_auroc: Vec<f64>,
    members: usize,
    /// The model's `inactive_features`.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    inactive_features: Vec<String>,
}

#[derive(Serialize)]
struct FitReport<'a> {
    config: &'a FitConfig,
    features: &'a FeatureSchema,
    labels: &'a LabelSummary,
    evaluation: Evaluation<'a>,
    final_ensemble: FinalFit,
}

#[derive(Serialize)]
struct PredictOutput<'a> {
    modality: &'a str,
    unit: &'a str,
    label_column: &'a str,
    subset: Option<&'a Subset>,
    significance: f64,
    predictions: Vec<RowPrediction<'a>>,
}

pub(super) fn run_fit(args: FitArgs) -> Result<()> {
    let bytes = super::simulate::read_input(&args.config, "classifier configuration")?;
    let config: FitConfig = serde_json::from_slice(&bytes)?;
    validate_target(&config.target)?;
    let table = read_feature_table(&args.features)?;
    let labels_bytes = super::simulate::read_input(&args.labels, "label table")?;
    let (labelled, mut summary) = read_labels(&labels_bytes, &config.target)?;
    let row_of: HashMap<&str, usize> = table
        .ids
        .iter()
        .enumerate()
        .map(|(row, id)| (id.as_str(), row))
        .collect();
    let missing: Vec<&str> = labelled
        .iter()
        .filter(|row| !row_of.contains_key(row.id.as_str()))
        .map(|row| row.id.as_str())
        .collect();
    if !missing.is_empty() {
        bail!(
            "{} labelled IDs are not in the feature table, such as `{}`",
            missing.len(),
            missing[0]
        );
    }
    let width = table.columns.len();
    let mut features = Vec::with_capacity(labelled.len() * width);
    for row in &labelled {
        let start = row_of[row.id.as_str()] * width;
        features.extend_from_slice(&table.values[start..start + width]);
    }
    summary.unlabelled_feature_rows = table.ids.len() - labelled.len();
    let classes: Vec<bool> = labelled.iter().map(|row| row.positive).collect();
    let mut group_index = BTreeMap::new();
    let groups: Vec<usize> = labelled
        .iter()
        .map(|row| {
            let key = row.group.as_deref().unwrap_or(&row.id);
            let next = group_index.len();
            *group_index.entry(key).or_insert(next)
        })
        .collect();
    summary.groups = group_index.len();
    let (evaluation, final_fit) =
        fit_and_evaluate_logistic_ensemble(&features, width, &classes, &groups, &config.model)
            .map_err(logistic_error)?;

    let schema = schema_of(&table);
    let inactive_features: Vec<String> = final_fit
        .inactive_columns
        .iter()
        .map(|&column| table.columns[column].clone())
        .collect();
    let model = ClassifierModel {
        format: MODEL_FORMAT.to_owned(),
        version: 1,
        features: schema.clone(),
        target: config.target.clone(),
        training: summary.clone(),
        settings: config.model.clone(),
        ensemble: final_fit.ensemble,
        inactive_features: inactive_features.clone(),
    };
    let positive = summary.positive;
    let negative = summary.negative;
    let conformal_positive = &evaluation.conformal_positive_rows;
    let conformal_negative = &evaluation.conformal_negative_rows;
    let threshold = &evaluation.threshold;
    let report = FitReport {
        config: &config,
        features: &schema,
        labels: &summary,
        evaluation: Evaluation {
            mean_fold_auroc: evaluation.mean_fold_auroc,
            mean_fold_average_precision: evaluation.mean_fold_average_precision,
            pooled_auroc: evaluation.pooled_auroc,
            pooled_average_precision: evaluation.pooled_average_precision,
            brier_score: evaluation.brier_score,
            reliability: evaluation.reliability.clone(),
            threshold_0_5: error_rates(
                Some(threshold.true_positive + threshold.true_negative),
                threshold.false_negative,
                threshold.false_positive,
                positive,
                negative,
            ),
            conformal: ConformalSummary {
                significance: config.model.significance,
                positive_rows: conformal_positive.into(),
                negative_rows: conformal_negative.into(),
                errors: error_rates(
                    None,
                    conformal_positive.negative,
                    conformal_negative.positive,
                    positive,
                    negative,
                ),
                abstention_rate: (conformal_positive.both
                    + conformal_positive.neither
                    + conformal_negative.both
                    + conformal_negative.neither) as f64
                    / labelled.len() as f64,
                positive_coverage: (conformal_positive.positive + conformal_positive.both) as f64
                    / positive as f64,
                negative_coverage: (conformal_negative.negative + conformal_negative.both) as f64
                    / negative as f64,
            },
            predictions: evaluation
                .predictions
                .iter()
                .map(|prediction| {
                    let row = &labelled[prediction.row];
                    EvaluatedPrediction {
                        prediction: row_prediction(&row.id, &prediction.prediction),
                        group: row.group.as_deref(),
                        fold: prediction.fold,
                        positive: row.positive,
                    }
                })
                .collect(),
            folds: evaluation.folds.clone(),
        },
        final_ensemble: FinalFit {
            selected_c: model.ensemble.selected_c(),
            heldout_mean_auroc: final_fit.heldout_mean_auroc,
            members: model.ensemble.members(),
            inactive_features,
        },
    };
    write_new_json(&args.model, &model)?;
    write_new_json(&args.report, &report)
}

pub(super) fn run_predict(args: PredictArgs) -> Result<()> {
    let model = read_model(&args.model)?;
    let table = read_feature_table(&args.features)?;
    let schema = schema_of(&table);
    let expected = &model.features;
    let mismatch = if schema.modality != expected.modality || schema.unit != expected.unit {
        Some("modality or unit")
    } else if schema.provenance != expected.provenance {
        Some("provenance (how the features were made)")
    } else if schema.columns != expected.columns {
        Some("feature columns")
    } else {
        None
    };
    if let Some(what) = mismatch {
        bail!(
            "feature table {}: its {what} differs from the model's training table",
            args.features.display()
        );
    }
    let width = table.columns.len();
    let predictions = table
        .ids
        .iter()
        .zip(table.values.chunks_exact(width))
        .map(|(id, row)| {
            let prediction = model.ensemble.predict(row).map_err(logistic_error)?;
            Ok(row_prediction(id, &prediction))
        })
        .collect::<Result<Vec<_>>>()?;
    let output = PredictOutput {
        modality: &expected.modality,
        unit: &expected.unit,
        label_column: &model.target.label_column,
        subset: model.target.subset.as_ref(),
        significance: model.ensemble.significance(),
        predictions,
    };
    write_new_json(&args.out, &output)
}

fn row_prediction<'a>(
    id: &'a str,
    prediction: &marklab_prediction::EnsemblePrediction,
) -> RowPrediction<'a> {
    RowPrediction {
        id,
        probability_positive: prediction.probability,
        p_value_positive: prediction.p_value_positive,
        p_value_negative: prediction.p_value_negative,
        call: prediction.call.into(),
    }
}

/// False negatives call a positive row negative; false positives call a negative row positive.
/// Rates are per positive and per negative row.
fn error_rates(
    agreeing: Option<usize>,
    false_negatives: usize,
    false_positives: usize,
    positive: usize,
    negative: usize,
) -> ErrorRates {
    ErrorRates {
        accuracy: agreeing.map(|count| count as f64 / (positive + negative) as f64),
        false_negatives,
        false_negative_rate: false_negatives as f64 / positive as f64,
        false_positives,
        false_positive_rate: false_positives as f64 / negative as f64,
    }
}

fn schema_of(table: &FeatureTable) -> FeatureSchema {
    FeatureSchema {
        modality: table.meta.modality.clone(),
        unit: table.meta.unit.clone(),
        provenance: table.meta.provenance.clone(),
        columns: table.columns.clone(),
    }
}

fn read_model(path: &Path) -> Result<ClassifierModel> {
    let reader =
        bounded_file::open_stream(path, MAXIMUM_MODEL_BYTES).map_err(|error| match error {
            BoundedFileError::NotRegular => MarklabError::Validation(format!(
                "{}: a model must be a regular file",
                path.display()
            )),
            BoundedFileError::TooLarge { .. } => model_too_large(path),
            BoundedFileError::Io(source) => MarklabError::io(path, source),
        })?;
    let model = parse_model(path, reader)?;
    if model.format != MODEL_FORMAT || model.version != 1 {
        bail!("{}: not a version 1 `{MODEL_FORMAT}` file", path.display());
    }
    if model.features.columns.len() != model.ensemble.columns() {
        bail!(
            "{}: the model's feature columns and ensemble disagree",
            path.display()
        );
    }
    if !model.inactive_features.is_empty() {
        let column_of: HashMap<&str, usize> = model
            .features
            .columns
            .iter()
            .enumerate()
            .map(|(column, name)| (name.as_str(), column))
            .collect();
        let mut listed = BTreeSet::new();
        for name in &model.inactive_features {
            let ignored = column_of.get(name.as_str()).is_some_and(|&column| {
                listed.insert(column) && model.ensemble.ignores_column(column)
            });
            if !ignored {
                bail!(
                    "{}: every inactive feature must be a distinct feature column with a zero \
                     coefficient in every member",
                    path.display()
                );
            }
        }
    }
    Ok(model)
}

/// Parse a model, reporting a source that grew past its limit as too large rather than as the
/// JSON error its truncation would cause.
fn parse_model(path: &Path, mut reader: BoundedReader<impl Read>) -> Result<ClassifierModel> {
    let parsed = serde_json::from_reader(BufReader::new(&mut reader));
    if reader.exceeded() {
        return Err(model_too_large(path));
    }
    parsed.map_err(|error| MarklabError::Validation(format!("{}: {error}", path.display())))
}

fn model_too_large(path: &Path) -> MarklabError {
    MarklabError::Validation(format!("{}: a model may be at most 1 GiB", path.display()))
}

fn logistic_error(error: LogisticError) -> MarklabError {
    MarklabError::Validation(error.to_string())
}

fn validate_target(target: &Target) -> Result<()> {
    if target
        .subset
        .as_ref()
        .is_some_and(|subset| !bounded_label(&subset.value))
    {
        return Err(MarklabError::Validation(identifier_error(
            "classifier configuration: the subset value",
        )));
    }
    if target.positive.is_empty() || target.negative.is_empty() {
        bail!(
            "classifier configuration: positive and negative must each list at least one label \
             value"
        );
    }
    let mut values = target.positive.iter().chain(&target.negative);
    if values.any(|value| !bounded_label(value)) {
        return Err(MarklabError::Validation(identifier_error(
            "classifier configuration: every positive and negative label value",
        )));
    }
    if target
        .positive
        .iter()
        .any(|value| target.negative.contains(value))
    {
        bail!("classifier configuration: a label value cannot be both positive and negative");
    }
    Ok(())
}

fn read_labels(table: &[u8], target: &Target) -> Result<(Vec<Labelled>, LabelSummary)> {
    let failed = |error: csv::Error| MarklabError::Validation(format!("label table: {error}"));
    let mut reader = csv::ReaderBuilder::new().from_reader(table);
    let headers = reader.headers().map_err(failed)?.clone();
    let column = |name: &str| {
        headers
            .iter()
            .position(|header| header == name)
            .ok_or_else(|| MarklabError::Validation(format!("label table has no column `{name}`")))
    };
    let id_column = column(&target.id_column)?;
    let label_column = column(&target.label_column)?;
    let subset_column = target
        .subset
        .as_ref()
        .map(|subset| column(&subset.column))
        .transpose()?;
    let group_column = target.group_column.as_deref().map(column).transpose()?;
    let mut summary = LabelSummary {
        rows: 0,
        outside_subset: 0,
        missing_label: 0,
        labelled: 0,
        positive: 0,
        negative: 0,
        groups: 0,
        unlabelled_feature_rows: 0,
    };
    let mut labelled = Vec::new();
    let mut seen = BTreeSet::new();
    for record in reader.records() {
        let record = record.map_err(failed)?;
        summary.rows += 1;
        let line = record.position().map_or(0, |position| position.line());
        if let (Some(index), Some(subset)) = (subset_column, target.subset.as_ref()) {
            if label_cell(&record, index, line, &subset.column)? != subset.value {
                summary.outside_subset += 1;
                continue;
            }
        }
        let label = label_cell(&record, label_column, line, &target.label_column)?;
        if label.is_empty() {
            summary.missing_label += 1;
            continue;
        }
        let positive = if target.positive.iter().any(|value| value == label) {
            true
        } else if target.negative.iter().any(|value| value == label) {
            false
        } else {
            bail!(
                "label table line {line}: `{}` value `{label}` is listed as neither positive \
                 nor negative",
                target.label_column
            );
        };
        let id = label_cell(&record, id_column, line, &target.id_column)?;
        if id.is_empty() {
            bail!("label table line {line}: the ID is empty");
        }
        if !seen.insert(id.to_owned()) {
            bail!("label table line {line}: ID `{id}` appears more than once");
        }
        let group = match (group_column, target.group_column.as_deref()) {
            (Some(index), Some(column)) => match label_cell(&record, index, line, column)? {
                "" => bail!("label table line {line}: ID `{id}` has no group"),
                group => Some(group.to_owned()),
            },
            _ => None,
        };
        if positive {
            summary.positive += 1;
        } else {
            summary.negative += 1;
        }
        labelled.push(Labelled {
            id: id.to_owned(),
            group,
            positive,
        });
    }
    summary.labelled = labelled.len();
    if labelled.is_empty() {
        bail!("label table: no row has a listed label value");
    }
    Ok((labelled, summary))
}

/// One label-table cell: empty when missing, otherwise an identifier compared exactly and never
/// trimmed.
fn label_cell<'a>(
    record: &'a csv::StringRecord,
    index: usize,
    line: u64,
    column: &str,
) -> Result<&'a str> {
    let value = &record[index];
    if !value.is_empty() && !bounded_label(value) {
        return Err(MarklabError::Validation(identifier_error(format_args!(
            "label table line {line}: `{column}` value"
        ))));
    }
    Ok(value)
}

#[cfg(test)]
mod tests {
    use std::{io::Cursor, path::Path};

    use super::{parse_model, read_model};
    use crate::bounded_file::BoundedReader;

    #[test]
    fn a_model_that_grows_past_the_limit_is_too_large_not_a_json_error() {
        // The size check passed; the source then yields more than the limit, and truncating it
        // at the limit would leave invalid JSON.
        let source = br#"{"format":"marklab.classifier","version":1}"#.to_vec();
        let reader = BoundedReader::new(Cursor::new(source), 12);

        let Err(error) = parse_model(Path::new("model.json"), reader) else {
            panic!("a source over the limit must be rejected");
        };
        let error = error.to_string();

        assert!(
            error.contains("model.json: a model may be at most 1 GiB"),
            "{error}"
        );
    }

    /// A model written by `classifier fit` before models could list inactive features: eight
    /// isolates whose two feature columns both vary.
    const MODEL_WITHOUT_INACTIVE_FEATURES: &str = r#"{
  "format": "marklab.classifier",
  "version": 1,
  "features": {
    "modality": "maldi_tof",
    "unit": "isolate",
    "provenance": {
      "binning": {
        "bins": 2,
        "max_mz": 2010.0,
        "min_mz": 2000.0
      },
      "steps": []
    },
    "columns": [
      "bin_0",
      "bin_1"
    ]
  },
  "target": {
    "id_column": "code",
    "group_column": null,
    "subset": {
      "column": "species",
      "value": "Escherichia coli"
    },
    "label_column": "Ceftriaxone",
    "positive": [
      "R",
      "I"
    ],
    "negative": [
      "S"
    ]
  },
  "training": {
    "rows": 8,
    "outside_subset": 0,
    "missing_label": 0,
    "labelled": 8,
    "positive": 4,
    "negative": 4,
    "groups": 8,
    "unlabelled_feature_rows": 2
  },
  "settings": {
    "c_values": [
      0.1,
      1.0,
      10.0
    ],
    "class_weight": "balanced",
    "folds": 2,
    "inner_folds": 2,
    "seed": 3,
    "significance": 0.2
  },
  "ensemble": {
    "selected_c": 0.1,
    "members": [
      {
        "mean": [
          53.75,
          70.0
        ],
        "scale": [
          1.479019945774904,
          20.0
        ],
        "coefficients": [
          0.02797512178582069,
          0.1814401962838535
        ],
        "intercept": 0.00003112892873210431
      },
      {
        "mean": [
          54.0,
          70.0
        ],
        "scale": [
          1.5811388300841898,
          20.0
        ],
        "coefficients": [
          8.833415441708398e-34,
          0.1818635999686387
        ],
        "intercept": -1.399285419828708e-16
      }
    ],
    "platt": {
      "slope": 8.801319495880497,
      "intercept": -0.027854914654090415
    },
    "significance": 0.2,
    "positive_margins": [
      [
        0.16728534929028474,
        0.20511461841642037
      ],
      [
        0.18186359996863857,
        0.18186359996863857
      ]
    ],
    "negative_margins": [
      [
        -0.21450967784049005,
        -0.1388511395882188
      ],
      [
        -0.18186359996863885,
        -0.18186359996863885
      ]
    ]
  }
}
"#;

    #[test]
    fn a_model_without_inactive_features_loads_and_is_written_with_the_same_bytes() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("model.json");
        std::fs::write(&path, MODEL_WITHOUT_INACTIVE_FEATURES).unwrap();
        let model = read_model(&path).unwrap();
        // `classifier fit` writes a model as `write_new_json` does.
        let mut written = serde_json::to_vec_pretty(&model).unwrap();
        written.push(b'\n');
        assert_eq!(
            String::from_utf8(written).unwrap(),
            MODEL_WITHOUT_INACTIVE_FEATURES
        );

        // A listed inactive feature must be a model column with a zero coefficient in every
        // member; `bin_0`'s coefficients are not zero.
        for listed in ["bin_0", "bin_9"] {
            let mut model: serde_json::Value =
                serde_json::from_str(MODEL_WITHOUT_INACTIVE_FEATURES).unwrap();
            model["inactive_features"] = serde_json::json!([listed]);
            std::fs::write(&path, model.to_string()).unwrap();
            let Err(error) = read_model(&path) else {
                panic!("`{listed}` cannot be an inactive feature");
            };
            let error = error.to_string();
            assert!(
                error.contains("zero coefficient in every member"),
                "{error}"
            );
        }
    }
}
