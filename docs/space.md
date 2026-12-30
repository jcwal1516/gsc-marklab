# SPACE: ensembles of cell types and markers

`marklab space` (Research) ports the R package SPACE by Edward Schrom
([github.com/eschrom/SPACE](https://github.com/eschrom/SPACE), commit
`94f0a0f9311e2ee2b406ebc45c84a4e93f2f38f8`, Apache-2.0; Schrom et al., *PNAS* 2025,
[doi:10.1073/pnas.2412146122](https://doi.org/10.1073/pnas.2412146122)) to cell tables and rasters. It is
not affiliated with or endorsed by the SPACE authors.

`marklab space describe` prints defaults. Other subcommands write new JSON (`--out`)
and optional CSV (`--table`). See `marklab space <subcommand> --help` for R-style options.

## Request

[`marklab.space_request` v1](../src/space/input.rs). Resolve paths relative to request. Choose one `source.kind`.

- `inline` needs `channels` and per specimen `specimen_id`, optional `groups` (factor → level),
  `coordinate_frame_id`, GeoJSON `window`, `cell_ids`, `coordinates_um`, `observations`.
  Adding `z_um` turns discs into spheres.
- `multiplex_study_recipe` takes [v1/v2](multiplex-study.md) `path`. Slide becomes specimen,
  group becomes factor `group`.
- `cellvit_he_csv` takes `path` and `window_path` per specimen. Channels are
  `cellvit_class` and `class_probability`.
- `raster` (build feature `wsi`) samples every `stride_px`-th pixel. Shuffle 8-connected patches,
  preserving disc sizes. Optional `rasters` add centroid-sampled channels to any source.
  Use grayscale PNG (8/16-bit), `pixel_size_um` and `origin_um`. No TIFF or WSI rasters.

`census` takes `radii_um`, `sample_size` per radius without replacement, `seed` and optional
`seed_classes` or explicit `seed_cell_ids`. Include cells on the radius. No edge correction.
Require complete scalars. Apply `merge` (`channel, classes, into`) before counting.

- `objects` → `channel.class` percentage among classified cells.
- `linked_scalars` (`channel, class, scalar`) → `channel.class_scalar` class mean, zero if absent.
- `independent_scalars` → whole-disc means.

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

- `census` gives discs and variables by center (R `census_table`).
- `cis`/`trans` (R `measure_cisMI`/`measure_transMI`) score ensembles up to `depth`.
- `dist` gives one specimen's disc values for 1–2 variables, smoothed with `--bins`.
  `--randomized` takes one random census.
- `rank` filters on `--p-threshold` and `--mi-threshold` and sorts by descending |Z|.
  Sum finite |Z| per variable and divide by all kept ensembles.
  `--ensemble` follows one across radii.
- `pattern` (R `learn_pattern`) orders discs along a 1-D SOM (≤1,000 nodes).
  Reports rolling means, `--conf-int` bands on 0–100 and log-ratio enrichment against
  `--reference` levels or `--randomized-reference`.
- `map` assigns discs to nearest mean-curve points. Discs cast distance-weighted votes
  on member cells. The first tied region wins, including ties with background. Gaps in `--regions` share the last region.
- `diversity` gives class percentages and Shannon bits per specimen. `--parent-channel`
  or `--map` adds weighted mean KL bits from the parents’ weighted mean.
  `--scalars` uses independent scalars.
- `suggest` permits missing `sample_size`. Discs per specimen/radius =
  `ceil(coverage × C/m)` for C classified or nonzero-independent cells, mean m per disc.
  Coverage >5 warns of pseudoreplication.

## cisMI

Per specimen/radius, shuffle pooled disc memberships separately per object channel and
independent scalar, restoring disc sizes. Linked scalars follow cells. Bin over pooled
observed and randomized ranges with `b=min(floor(((ss+1)/10)^(1/depth)),max_bins)`
equally spaced points, ss the minimum disc count across radii. Use plug-in joint entropy
(bits) and inclusion–exclusion for co-information.

`cis_mi = observed_mi − null_mean_mi`, `z_score = cis_mi/null_sd_mi`.
`p_value_normal=2Φ(−|Z|)`. BH (`p_adjust_bh`) per radius.
`p_value_monte_carlo=(1+#{|null−mean|≥|cis_mi|})/(1+B)` for B bootstraps.

## transMI

Bin on each specimen's own range, comparing shapes rather than levels.
On the `b^k` grid exclude single-channel compositions above 100% and split Chao–Jost
unseen mass among empty cells (R `build_dist`, `smooth_dist`). Average both KL directions
in bits per specimen pair. `trans_mi` is igraph directed weighted modularity of
`1−D/max(D)` by grouping factor. Shuffle the `n(n−1)/2` divergences B times.
A factor with one level is reported as `degenerate_null`.

Report `null_mean`, `null_sd`, `z_score`, `p_value_normal=1−Φ(Z)`,
`p_adjust_bh` per radius/factor and `p_value_monte_carlo=(1+#{null≥trans_mi})/(1+B)`.

## Limits

Overlapping discs support ranking only. cisMI includes regional structure and per-cell
coupling across independently shuffled channels. Link a scalar to condition on class.
Rare variables can change grids across seeds (check `variable_ranges`).
transMI has coarse nulls with few specimens and lacks patient calibration.

## Differences from R SPACE

- `observed_mi` omits [R’s entropy offset](https://github.com/eschrom/SPACE/blob/94f0a0f9311e2ee2b406ebc45c84a4e93f2f38f8/R/measure_mutual_info.R#L125-L148)
  (at depth one, bins divided by 1.5 times the disc count). It cancels in cisMI, Z and P.
- For `degenerate_null`, cisMI reports Z=0 and normal P=1 on an exact match.
  Otherwise Z is null, normal P=0 and `rank` puts these ensembles first
  (`unbounded_ensembles`). transMI uses Z=0 and normal P=0.5.
  Monte Carlo p-values still use the plus-one formulas.
- Reject fewer than `10·2^depth−1` discs (R gives MI=0) or unknown `all`, `alo`, `not`
  names (R ignores them). Use specimen classes even if absent from sampled discs.
- transMI uses the correct census maximum, preserves exclusions when `all` and `alo`
  fill depth, enforces `max_bins` and per-channel totals, and returns 0 for identical
  distributions (R gives NaN).
- `dist` and `rank` return plot data. When unique values fit the bins, `dist` keeps
  them all. R drops off-grid values.
- `pattern` independently implements kohonen 3.0.13 online behavior. No GPL code reused.
- `map_pattern`, `alpha_diversity`, `beta_diversity` and `suggest_number` operate on cells.
  Raster discs use physical circles over pixel centers instead of R's rounded pixel radii.
  Draw centers per radius. IsoData separates bright from dim scalar pixels up to
  the highest observed intensity, including 16-bit data.

## Validation

[Script headers and commands](../tests/fixtures/space), R 4.5.2, 9,757 tutorial cells, 20 classes.

- `compare_space.R` matched censuses exactly. Across 1,350 ensembles × two radii,
  co-information error ≤1.4e-15, BH/normal P ≤1.3e-13. At 10 µm Spearman Z
  0.9954 vs 0.9956 between R runs. Rare classes changed grids in both implementations
  at 20 µm. The script records two criterion revisions.
- `compare_space_trans.R` on six tiles exercised only the grid-maximum fix.
  Error ≤6.0e-16 against corrected R, Spearman Z
  0.9980 vs 0.9979 between R runs.
- `compare_space_views.R` matched `plot_dist`, `plot_MI_rank` and `plot_MI_radius` exactly.
- `compare_space_pattern.R` matched curves, bands and enrichment within 1.4e-13
  given Marklab's map. End-to-end difference 3.2 percentage points passed
  `1.5 × 2.3` (R seed variation) `+ 0.5`.
- [Map tests](../tests/pathology/space.rs) replace an absent R cell-table oracle.
  Perpendicular stripes with seeds 1–4 (test uses 4) gave patch |Z|≤1.1 vs pixel Z=3.2–5.8.
- Normal tails vs R on [0,38] had maximum relative error 1.9e-13 at z=37.
  Rolling means matched zoo 1.9-1 exactly. Seven of ten differed from window `mean()`.
