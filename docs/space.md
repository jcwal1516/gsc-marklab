# SPACE: ensembles of cell types and markers

**Research** tier. `marklab space` ranks every combination ("ensemble") of up to `depth` cell
types and per-cell values by how non-randomly it is patterned: within one specimen (cisMI) or
between groups of specimens (transMI). It ports the R package SPACE by Edward Schrom
([github.com/eschrom/SPACE](https://github.com/eschrom/SPACE), commit
`94f0a0f9311e2ee2b406ebc45c84a4e93f2f38f8`, Apache-2.0; Schrom et al., *PNAS* 2025,
[doi:10.1073/pnas.2412146122](https://doi.org/10.1073/pnas.2412146122)) to cell tables. It is
not affiliated with or endorsed by the SPACE authors.

`marklab space describe` prints the request profile and defaults. Every other subcommand writes
a new JSON file (`--out`) and an optional CSV (`--table`). Options mirror the R arguments;
`marklab space <subcommand> --help` lists them.

## Request

A request (`marklab.space_request`, version 1) names a `source` of cells, the variables and the
`census`. Paths resolve relative to the request file.

| Source `kind` | Cells |
|---|---|
| `inline` | Written in the request: `channels`, and per specimen `specimen_id`, optional `groups` (factor → level), `coordinate_frame_id`, GeoJSON `window`, `cell_ids`, `coordinates_um`, `observations` and optional `z_um` (discs become spheres) |
| `multiplex_study_recipe` | A [multiplex study recipe](multiplex-study.md), version 1 or 2, at `path`. Each slide is a specimen and its group is the factor `group`. |
| `cellvit_he_csv` | CellViT H&E classification tables, with `path` and `window_path` per specimen. The class becomes the channel `cellvit_class` and the probability `class_probability`. |
| `raster` | Label or intensity images (`wsi` feature). Every `stride_px`-th pixel is a point. Randomized censuses shuffle 8-connected patches, as R does for images. |

An optional `rasters` list adds label or intensity images as channels of any source: each cell
takes the value of the pixel under its centroid. Images are 8- or 16-bit grayscale PNG files,
placed by `pixel_size_um` and `origin_um`. TIFF and whole-slide rasters are not supported.

| Variable | Value in a disc |
|---|---|
| `objects` (categorical channels) | Percentage of the disc's classified cells in each class; named `channel.class` |
| `linked_scalars` (`{channel, class, scalar}`) | Mean of the scalar over the disc's cells of that class, or 0 if none; named `channel.class_scalar` |
| `independent_scalars` | Mean of the scalar over every cell in the disc |
| `merge` (`{channel, classes, into}`) | Merges classes before the census |

`census` sets `radii_um`, `sample_size` (discs per radius, drawn without replacement) and `seed`,
and optionally `seed_classes` (which cells may be disc centers) or `seed_cell_ids` (the centers
themselves). A disc holds every cell within the radius of its center, the radius included. Discs
are not corrected for the window edge, as in SPACE. A scalar used as a variable must be observed
on every cell.

## Subcommands

```sh
marklab space census --request request.json --out census.json
marklab space cis --request request.json --out cis.json
marklab space trans --request request.json --out trans.json
marklab space dist --request request.json --variables cell_type.T --radius 30 --out dist.json
marklab space rank --result cis.json --radius 30 --out rank.json
marklab space pattern --request request.json --variables cell_type.T,cell_type.B --radius 30 \
  --out pattern.json
marklab space map --pattern pattern.json --request request.json --regions 0:30,70:100 \
  --out map.json
marklab space diversity --request request.json --channel cell_type --out diversity.json
marklab space suggest --request request.json --coverage 5 --out suggest.json
```

| Subcommand | Returns |
|---|---|
| `census` | The discs around the sampled centers and each variable's value in them (R `census_table`) |
| `cis` | [cisMI](#cismi) of every ensemble, per specimen and radius (R `measure_cisMI`) |
| `trans` | [transMI](#transmi) of every ensemble, per radius and grouping factor (R `measure_transMI`) |
| `dist` | R `plot_dist` data: each disc's values of one or two variables in one specimen, or with `--bins` their smoothed joint distribution. `--randomized` describes one randomized census. |
| `rank` | R `plot_MI_rank` and `plot_MI_radius` data: the ensembles of a `cis` or `trans` result that pass `--p-threshold` and `--mi-threshold`, by decreasing \|Z\|; each variable's summed \|Z\| over its kept ensembles, divided by the number kept; or with `--ensemble`, one ensemble across radii |
| `pattern` | R `learn_pattern` data: a one-dimensional self-organizing map of up to 1,000 nodes orders the discs along a path. Each variable's rolling mean and `--conf-int` band along it, at positions 0 to 100, and the log-ratio enrichment against `--reference` levels or a randomized census (`--randomized-reference`). |
| `map` | R `map_pattern` for cells: each disc goes to its nearest point on the pattern's mean curves and votes for that point's region in every cell it contains. A cell joins the region with the most votes. Positions outside the `--regions` ranges form one more region, numbered last. |
| `diversity` | R `alpha_diversity` and `beta_diversity` for cells: each specimen's class shares in percent and their Shannon entropy in bits. With `--parent-channel` or `--map`, the weighted mean KL divergence, in bits, of the parents' shares from their weighted mean. `--scalars` measures the independent scalars instead of a channel. |
| `suggest` | R `suggest_number`: discs per specimen and radius, `ceiling(coverage × C / m)`. `C` counts the cells with a class or a nonzero independent scalar; `m` is their mean number per disc. The request may omit `sample_size`. Coverage above 5 draws a warning, as in SPACE. |

## cisMI

For each specimen and radius:

1. Draw `bootstraps` randomized censuses. Each object channel's disc members are pooled across
   discs, shuffled and re-split at the original disc sizes; each independent scalar likewise.
   Linked scalars move with their cell.
2. Bin every variable onto `b = min(floor(((ss + 1)/10)^(1/depth)), max_bins)` equally spaced
   points over its range in the observed and randomized censuses. `ss` is the smallest disc count
   over the analyzed radii.
3. Compute plug-in joint entropy in bits for every ensemble of up to `depth` variables, then
   co-information by inclusion–exclusion (entropy, mutual information, interaction information).

The result holds `observed_mi`, `null_mean_mi`, `null_sd_mi`, `cis_mi = observed − null mean`,
`z_score = cis_mi / null sd`, `p_value_normal = 2Φ(−|Z|)`, its Benjamini–Hochberg adjustment
`p_adjust_bh` over the radius's ensembles, and
`p_value_monte_carlo = (1 + #{b: |null_b − mean| ≥ |cis_mi|})/(1 + B)`.

## transMI

For each radius and each grouping factor in the specimens' `groups`:

1. Round each variable onto `b` points (as for cisMI) over each specimen's own range.
2. Build each specimen's joint distribution over the `b^k` grid cells of every ensemble. Cells
   where objects of one channel would sum above 100% are removed, and empty cells share a
   Chao–Jost estimate of the unseen mass (R `build_dist`, `smooth_dist`).
3. Average the two Kullback–Leibler divergences, in bits, for every pair of specimens.
4. Turn divergences into similarities `1 − D/max(D)` and score the factor's groups by igraph's
   directed weighted modularity on that network. This is `trans_mi`.
5. Shuffle the pairwise divergences `bootstraps` times for the null.

The result holds `trans_mi`, `null_mean`, `null_sd`, `z_score`, the one-sided
`p_value_normal = 1 − Φ(Z)`, `p_adjust_bh` per radius and factor, and
`p_value_monte_carlo = (1 + #{b: null_b ≥ trans_mi})/(1 + B)`.

## Limits

- cisMI measures any departure from a well-mixed tissue, including large-scale regional
  structure. It is not a test of direct cell–cell interaction, and it describes one specimen.
- Discs overlap and share cells, so read P values as a ranking. The Monte Carlo P value cannot
  fall below `1/(1 + B)`.
- Each layer is shuffled separately, so a per-cell association between two channels counts as
  co-patterning. Link a scalar to its class to treat it as a property of that class.
- A variable present in few discs is unstable: another seed can move its observed MI between
  discrete values, as in R SPACE. Check `variable_ranges`.
- transMI rounds each specimen on its own range, so it compares the shape of distributions, not
  their levels. Its null shuffles only the `n(n − 1)/2` pairwise divergences: it is coarse with
  few specimens and is not calibrated patient-level inference.

## Differences from R SPACE

- `p_value_monte_carlo` is added beside SPACE's normal-approximation P value.
- `observed_mi` is the plain plug-in value. R adds `B/(1.5n)` to every entropy; it cancels in
  cisMI, Z and P.
- A degenerate null (`degenerate_null`) reports P = 0 as R does, but no Z where R reports ±Inf.
  `rank` puts such ensembles first and counts them per variable (`unbounded_ensembles`).
- Too few discs for two bins per variable (`10·2^depth − 1` are needed) is an error; R reports
  MI = 0. Unknown names in `all`, `alo` and `not` are errors; R ignores them.
- Variables are the classes present in the specimen, not those in the sampled discs.
- transMI fixes two defects of R `measure_transMI` (grid maximum taken from the wrong census;
  drop list collapsed when `all` and `alo` fill the depth). It applies `max_bins`, sums only
  object percentages of one channel for the 100% rule, and gives `trans_mi = 0` instead of `NaN`
  for identical distributions.
- `dist` and `rank` return plot data, not plots. With no more distinct values than bins, `dist`
  uses the distinct values; R lays an even grid and drops values off it.
- `pattern` re-implements kohonen 3.0.13's online algorithm from its documented behavior.
  kohonen is GPL, and none of its code is used.
- `map`, `diversity` and `suggest` work on cells where R works on image pixels.
- Raster discs are circles in micrometers over pixel centers (R rounds per-axis pixel radii),
  centers are drawn per radius, and IsoData runs over every level of 16-bit images.

## Validation

Four scripts in `tests/fixtures/space` compare Marklab with R SPACE at the pinned commit
(R 4.5.2) on SPACE's tutorial cell table (9,757 cells, 20 classes). Each script's header gives
the download and run commands.

| Script | Result |
|---|---|
| `compare_space.R` | Census identical. Observed co-information within 1.4e-15 for 1,350 ensembles at each of two radii; BH and normal P within 1.3e-13. Randomized results agree as closely as two R runs do (Spearman of Z 0.9954 against 0.9956 at 10 µm). At 20 µm rare classes change grid between runs in both implementations; the criteria were revised twice for that, as the script header records. |
| `compare_space_trans.R` | Six tiles of the table: `trans_mi` within 6.0e-16 of R with its two defects fixed. Spearman of Z 0.9980, against 0.9979 between two R runs. |
| `compare_space_views.R` | `dist` and `rank` data equal R's `plot_dist`, `plot_MI_rank` and `plot_MI_radius` exactly. |
| `compare_space_pattern.R` | With Marklab's trained map, R's curves, bands and enrichment match within 1.4e-13. End to end, curves differ from R's by 3.2 percentage points, inside the criterion of 1.5 times R's own seed-to-seed difference (2.3) plus 0.5. |

`map` has no R counterpart for cell tables; `tests/pathology/space.rs` checks it.
