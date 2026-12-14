# Calibrated binary classifier

`marklab classifier fit` fits an ensemble of L2-penalized logistic regressions to a binary label,
with calibrated probabilities and conformal calls, and evaluates the procedure by cross-validation.
`marklab classifier predict` applies the model to new rows. Features can be of any modality;
[Pipelines](../examples/README.md) chains the commands.

```sh
marklab classifier fit --features features.parquet --labels labels.csv \
  --config examples/maldi-ast-fit.json --model model.json --report report.json
marklab classifier predict --model model.json --features new-rows.parquet --out predictions.json
```

## Feature tables

A feature table is a Parquet file with a first column `id` (unique text, 1 to 256 bytes), one or
more `double` or `float` feature columns without missing or non-finite values, and file metadata
`marklab.feature_table` holding JSON `{"version": 1, "modality": …, "unit": …, "provenance": …}`:
the kind of data, what one row is, and any JSON that determines the features. `classifier predict`
accepts only tables whose modality, unit, provenance and column names equal the model's.

`marklab spectrum feature-table --spectra <dir> --modality <name> --unit <name> --out <file>`
writes one from binned spectra. From Python, add the metadata key to a pyarrow table with
`table.replace_schema_metadata(...)` before `pq.write_table`.

## Labels and settings

`--labels` is a CSV with a header; `--config` is JSON ([example](../examples/maldi-ast-fit.json)).

| Field | Meaning |
|---|---|
| `target.id_column`, `target.label_column` | Label-table columns holding the feature table's `id` and the label |
| `target.positive`, `target.negative` | Label values of each class, such as `["R", "I"]` and `["S"]` |
| `target.subset`, `target.group_column` | Optional. `{"column": …, "value": …}` models only matching rows, such as one species; the group column names a unit kept within one fold, such as the patient |
| `model.c_values`, `model.class_weight` | Candidate inverse penalty strengths `C`, strictly increasing, at most 32; `balanced` (row weight `n / (2 n_class)`) or `uniform` |
| `model.folds`, `model.inner_folds` | Outer folds that evaluate the procedure; folds within each fit, also the number of ensemble members. 2 to 20 each. |
| `model.seed`, `model.significance` | Seed of the fold shuffles; conformal significance `ε`, strictly between 0 and 1 |

## Method

1. **Fit.** Groups are dealt whole to `inner_folds` folds. Every candidate `C` is fitted on each
   fold's complement and scored on the held-out fold. The smallest `C` with the highest mean
   held-out AUROC is kept, and its fold models are the ensemble members. Each member minimizes
   `½‖β‖² + C Σᵢ sᵢ [log(1 + exp(mᵢ)) − yᵢ mᵢ]` with margins `mᵢ = x̃ᵢ·β + b`, where `x̃` are the
   features standardized on the training rows and `sᵢ` is the class weight: scikit-learn's
   `StandardScaler` followed by `LogisticRegression(C)`.
2. **Calibrate.** Platt scaling, `P(positive | m) = σ(a m + b)`, is fitted to all members' held-out
   margins. A row's probability is the mean of the members' calibrated probabilities.
3. **Call.** Write `m_k(i)(x)` for a new row's margin under the member that did not see held-out
   row `i`, whose own margin is `mᵢ`. The class-conditional p-values are
   `p₊ = (1 + #{positive held-out rows i : mᵢ ≤ m_k(i)(x)}) / (N₊ + 1)` and
   `p₋ = (1 + #{negative held-out rows i : mᵢ ≥ m_k(i)(x)}) / (N₋ + 1)`. A class is kept when its
   p-value exceeds `ε`. The call is `positive` or `negative` when one class is kept, `uncertain`
   when both are and `neither` when none is. Coverage is bounded below by about `1 − 2ε` (Barber
   et al., *Ann Stat* 2021) and in practice is close to `1 − ε`.
4. **Evaluate.** The same fit runs on each of `folds` outer training sets and predicts the
   held-out rows. The final model is then fitted on every row.

## Antimicrobial susceptibility terms

Make resistance the positive class (`"positive": ["R", "I"]`, `"negative": ["S"]`).

| Susceptibility term | Report field |
|---|---|
| Very major error rate (resistant called susceptible, per resistant isolate) | `false_negative_rate` |
| Major error rate (susceptible called resistant, per susceptible isolate) | `false_positive_rate` |
| Categorical agreement | `threshold_0_5.accuracy` |
| Uncertain call | confirm with conventional AST |

## Outputs

| File | Content |
|---|---|
| `--model` | JSON with `format` `marklab.classifier`, `version` 1: feature schema, settings, label counts and the ensemble. It holds no IDs. |
| `--report` | Label counts, `evaluation` (per-fold and pooled AUROC and average precision, `brier_score`, `reliability`, `threshold_0_5`, `conformal`, each labeled row's out-of-fold prediction) and `final_ensemble` |
| `predict --out` | For every row: `id`, `probability_positive`, `p_value_positive`, `p_value_negative` and `call` |

## Evidence

Fitted probabilities agree with scikit-learn 1.9.0 within 1e-7, and Platt scaling with a 50-digit
Newton solution within 1e-12. Tables written by pyarrow 21, pandas 2.3 and polars 1.33 predict
identically. Run `cargo +1.99.0 test --locked --package marklab-prediction --test logistic`.

## Limits

- A model's only evidence is the report's cross-validation on its training rows. Coverage assumes
  new rows resemble them, so test a model on another instrument, site or year before using it there.
- Categories are taken as given: the model does not read MICs or apply breakpoints.
- One binary label per fit, logistic regression only, no temporal or site-based splits.
