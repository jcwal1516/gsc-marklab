# Calibrated binary classifier

```sh
marklab classifier fit --features features.parquet --labels labels.csv \
  --config examples/maldi-ast-fit.json --model model.json --report report.json
marklab classifier predict --model model.json --features new-rows.parquet --out predictions.json
```

## Feature tables

Start the Parquet table with unique text `id`, 1–255 UTF-8 bytes, no surrounding whitespace
or controls. Add ≥1 finite, complete float/double feature.
Set `marklab.feature_table` metadata to JSON
`{"version": 1, "modality": …, "unit": …, "provenance": …}`.
Prediction requires matching modality, row unit, feature-defining JSON and column names.

Use `table.replace_schema_metadata(...)` before `pq.write_table` or
`marklab spectrum feature-table --spectra <dir> --modality <name> --unit <name> --out <file>`.

## Labels and settings

[Config example](../examples/maldi-ast-fit.json). Map CSV header fields with
`target.id_column` and `label_column`. Define `positive` and `negative` labels,
optional `subset` (`{"column": …, "value": …}`) and `group_column` to keep groups intact.
`model` requires increasing `c_values` (≤32), `class_weight` (uniform or balanced
`n/(2 n_class)`), `folds` and `inner_folds` (2–20 each), `seed` and `significance` ε∈(0,1).

## Method

1. Shuffle groups separately by presence of positives. Deal groups containing positives first,
   then negatives round-robin. Choose smallest C maximizing mean inner held-out
   AUROC. Retain those fold models. Each minimizes
   `½‖β‖²+C Σ sᵢ[log(1+exp(mᵢ))−yᵢmᵢ]` with class weights s, margins `m=x̃β+b`,
   unpenalized intercept and training mean/population SD scaling (scikit-learn
   `StandardScaler` + `LogisticRegression(C=C)`). Set coefficients to zero when
   `max|x−mean|≤1e-12 max|x|`. Optional `inactive_features` lists columns inactive throughout.
2. Fit Platt `σ(am+b)` on held-out margins. Average calibrated member probabilities.
3. For Mondrian cross-conformal calls compare each held-out margin mᵢ with new margin Mᵢ
   from that same member. `p₊=(1+#{positive mᵢ≤Mᵢ})/(N₊+1)`,
   `p₋=(1+#{negative mᵢ≥Mᵢ})/(N₋+1)`. Retain classes with p>ε.
   Calls are `positive`, `negative`, `uncertain` (both), `neither`.
   Approximate coverage floor 1−2ε (Barber et al. 2021), typically near 1−ε.
4. Repeat within each outer training fold, predict held-out rows, then refit all.

## Antimicrobial susceptibility terms

[Pipeline](../examples/README.md#maldi-tof-spectra-to-antimicrobial-susceptibility).
R/I positive, S negative. The reported `false_negative_rate` (very major) uses **all R/I isolates**.
`false_positive_rate` (major) uses S isolates. Agreement = `threshold_0_5.accuracy`.
Confirm uncertain calls by conventional AST. No MIC or breakpoint interpretation.

## Outputs

- `--model` writes `marklab.classifier` v1 JSON, schema, settings, label counts, ensemble, no IDs.
- `--report` gives counts, `final_ensemble` and `evaluation` (fold/pooled AUROC and average
  precision, `brier_score`, `reliability`, `threshold_0_5`, `conformal`, held-out predictions).
- `predict --out` gives `id`, `probability_positive`, `p_value_positive`, `p_value_negative`, `call`.

## Evidence

`cargo +1.99.0 test --locked --package marklab-prediction --test logistic`.
Probabilities within 1e-7 of scikit-learn 1.9.0, Platt within 1e-12 of 50-digit Newton.
Identical predictions for pyarrow 21, pandas 2.3 and polars 1.33 tables.
Single binary logistic task, internal CV only. Validate new instruments, sites and years separately.
