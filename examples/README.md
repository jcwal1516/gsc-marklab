# Pipelines

[Joint embeddings](../docs/joint-embedding.md) · [Synthetic pilot](joint_embedding_pilot.py) ·
[Uncertain marks](../docs/uncertain-marks.md)

## Predict a binary label from any features

[Feature table and label CSV](../docs/classifier.md#feature-tables) · [Config](maldi-ast-fit.json).
Works with spectra or lab values.

```sh
marklab classifier fit --features features.parquet --labels labels.csv \
  --config fit.json --model model.json --report report.json
marklab classifier predict --model model.json --features new.parquet --out predictions.json
```

Under `evaluation` read `mean_fold_auroc`, `brier_score`, `reliability` and `conformal`.
[Prediction fields](../docs/classifier.md#outputs).

## MALDI-TOF spectra to antimicrobial susceptibility

```sh
mkdir -p spectra
for file in raw/*.txt; do
  marklab spectrum preprocess --text "$file" --config examples/maldi-preprocess.json \
    --out "spectra/$(basename "$file" .txt).json"
done
marklab spectrum feature-table --spectra spectra --modality maldi_tof --unit isolate --out maldi.parquet
```

Fit above with [E. coli/ceftriaxone config](maldi-ast-fit.json).
Set `group_column` for repeated patients. Use `--bruker <acquisition directory>` for flex,
[area bins](../docs/spectrum-preprocessing.md#configuration) for differing spacings.
[Susceptibility terms](../docs/classifier.md#antimicrobial-susceptibility-terms).

## Compare two groups or sites

One row per unit/feature. `patient_id` identifies the unit (e.g. isolate).
Max-T uses `patient_id,group,endpoint,value`. MMD uses `patient_id,group,feature,value`,
standardized across pooled units. `cohort energy` substitutes energy distance.

```sh
marklab cohort max-t --input features-long.csv --group-a R --group-b S \
  --permutations 1999 --seed 1 --alpha 0.05 --step-down --out max-t.json
marklab cohort mmd --input sites-long.csv --group-a A --group-b B --kernel rbf \
  --bandwidth <median pairwise distance> --estimator unbiased --permutations 199 --seed 1 \
  --out mmd.json
```

Max-T gives A−B and step-down adjusted p per endpoint. MMD gives `mmd_squared` and
`p_value` for overall site differences. Cap units × endpoints × (B+1) or MMD
units² × (B+1) at 10⁸. Subsample above 707 units for B=199 MMD.

## Whether a label clusters among similar rows

Write nearest-neighbor graph CSVs with `node_id,permutation_stratum,signal_0` (binary)
and `left_node_id,right_node_id,weight`.

```sh
marklab project graph-smoothness-permutation-test --project project --nodes nodes.csv \
  --edges edges.csv --laplacian combinatorial --permutations 9999 --seed 1 \
  --maximum-nodes <units> --maximum-edges <edges> --maximum-dimension 1 \
  --maximum-component-edge-visits <edges × 10000> --memory-budget-mib 256 --out smoothness.json
```

Small `p_low` means fewer label changes than shuffled. Lineage and shared
label-associated features can both cause clustering.

## Matching peaks between spectra

Normalize heights to unit mass. Supply `source_id,mass` and `target_id,mass` plus
all `source_id,target_id,cost` (e.g. squared log m/z difference over squared tolerance).

```sh
marklab bayes unbalanced-sinkhorn --source peaks.csv --target reference.csv --cost cost.csv \
  --epsilon 0.05 --tau-source 1 --tau-target 1 --tolerance 1e-9 --maximum-iterations 10000 \
  --out plan.json
```

Check `converged` before interpreting `plan` pair masses. Peaks may remain unmatched.
