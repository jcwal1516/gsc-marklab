# Pipelines

Recipes that chain Marklab commands. The commands are named for what they do, not for the data
they were first written for: the classifier that fits MALDI-TOF spectra fits lab values the same
way. See also [paired feature representations](../docs/joint-embedding.md), with a synthetic pilot
in [`joint_embedding_pilot.py`](joint_embedding_pilot.py), and
[class probabilities in spatial interactions](../docs/uncertain-marks.md).

## Predict a binary label from any features

Make a [feature table](../docs/classifier.md#feature-tables) and a label CSV, name the positive and
negative label values in the configuration ([example](maldi-ast-fit.json)), then fit and predict:

```sh
marklab classifier fit --features features.parquet --labels labels.csv \
  --config fit.json --model model.json --report report.json
marklab classifier predict --model model.json --features new.parquet --out predictions.json
```

In the report read `evaluation.mean_fold_auroc`, `brier_score`, `reliability` and
`evaluation.conformal`. Each predicted row gets `probability_positive` and a `call`. Fields, method
and limits: [calibrated binary classifier](../docs/classifier.md).

## MALDI-TOF spectra to antimicrobial susceptibility

The same pipeline with [preprocessed spectra](../docs/spectrum-preprocessing.md) as the features
and resistance as the positive class:

```sh
mkdir -p spectra
for file in raw/*.txt; do
  marklab spectrum preprocess --text "$file" --config examples/maldi-preprocess.json \
    --out "spectra/$(basename "$file" .txt).json"
done
marklab spectrum feature-table --spectra spectra --modality maldi_tof --unit isolate --out maldi.parquet
```

Then fit and predict as above with [`maldi-ast-fit.json`](maldi-ast-fit.json), which models
*E. coli* and ceftriaxone; add `"group_column"` when one patient contributes several isolates. Use
`--bruker <acquisition directory>` for Bruker flex data and
[area bins](../docs/spectrum-preprocessing.md#configuration) when instruments sample m/z at different
spacings. The report maps to [susceptibility terms](../docs/classifier.md#antimicrobial-susceptibility-terms).

## Compare two groups or sites

`cohort max-t` finds which features differ between two groups, with family-wise error control.
`cohort mmd` tests whether two sites or batches differ overall, for example before carrying a model
to another site; `cohort energy` is the energy-distance version. Both read a long CSV, one row per
unit and feature: `patient_id,group,endpoint,value` for `max-t`, `patient_id,group,feature,value`
(standardized over the pooled sample) for `mmd`. `patient_id` holds your unit, such as an isolate.

```sh
marklab cohort max-t --input features-long.csv --group-a R --group-b S \
  --permutations 1999 --seed 1 --alpha 0.05 --step-down --out max-t.json
marklab cohort mmd --input sites-long.csv --group-a A --group-b B --kernel rbf \
  --bandwidth <median pairwise distance> --estimator unbiased --permutations 199 --seed 1 \
  --out mmd.json
```

`max-t` gives each endpoint the group A minus group B effect and a step-down adjusted p-value, with
units × endpoints × (permutations + 1) ≤ 10⁸. `mmd` reports `mmd_squared` and its `p_value`, with
units² × (permutations + 1) ≤ 10⁸: 707 units at 199 permutations, so subsample larger sites.

## Whether a label clusters among similar rows

Build a nearest-neighbor graph of the units and write `node_id,permutation_stratum,signal_0` with
the 0/1 label, and `left_node_id,right_node_id,weight`:

```sh
marklab project graph-smoothness-permutation-test --project project --nodes nodes.csv \
  --edges edges.csv --laplacian combinatorial --permutations 9999 --seed 1 \
  --maximum-nodes <units> --maximum-edges <edges> --maximum-dimension 1 \
  --maximum-component-edge-visits <edges × 10000> --memory-budget-mib 256 --out smoothness.json
```

A small `p_low` means the label changes along fewer edges than under permutation: it clusters.
Shared lineage produces that, and so do shared label-associated features.

## Matching peaks between spectra

Write the peak lists as `source_id,mass` and `target_id,mass` (heights divided by their sum) and a
full `source_id,target_id,cost` table, such as squared ln(m/z) difference over a squared tolerance:

```sh
marklab bayes unbalanced-sinkhorn --source peaks.csv --target reference.csv --cost cost.csv \
  --epsilon 0.05 --tau-source 1 --tau-target 1 --tolerance 1e-9 --maximum-iterations 10000 \
  --out plan.json
```

`plan` gives the mass moved between each pair; unpartnered peaks stay unmatched. Check `converged`.
