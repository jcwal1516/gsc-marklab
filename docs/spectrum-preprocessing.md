# Spectrum preprocessing

Bacterial MALDI-TOF, one spectrum/run. [Feature table and classifier](../examples/README.md#maldi-tof-spectra-to-antimicrobial-susceptibility).

```sh
marklab spectrum preprocess --bruker run/0_A1/1/1SLin \
  --config examples/maldi-preprocess.json --out out/0_A1.json
marklab spectrum preprocess --text raw/<code>.txt \
  --config examples/maldi-preprocess.json --out out/<code>.json
```

- Bruker flex needs `fid` with `acqu` or `acqus`. Clip negative counts to zero.
  Solve `DELAY+i DW = ML2+√(1e12/ML1)√m+ML3 m` for m/z as readBrukerFlexData does.
- Text needs whitespace-separated m/z and intensity with increasing m/z.
  Skip blanks, `#` comments and one header.

## Configuration

Strict, ordered `steps`. Optional `binning`.

```json
{
  "steps": [
    {"step": "sqrt"},
    {"step": "savitzky_golay", "half_window": 10, "polynomial_order": 3},
    {"step": "snip_baseline", "iterations": 20, "decreasing": true},
    {"step": "total_ion_current"},
    {"step": "trim", "min_mz": 2000, "max_mz": 20000}
  ],
  "binning": {"min_mz": 2000, "max_mz": 20000, "bins": 6000}
}
```

## MALDIquant equivalents

- `sqrt` → `transformIntensity(method = "sqrt")`.
- `savitzky_golay` → `smoothIntensity(method = "SavitzkyGolay", halfWindowSize = h, polynomialOrder = p)`.
  Fit least squares of degree `polynomial_order` ([R default 3](https://github.com/cran/MALDIquant/blob/1.22.3/man/smoothIntensity-methods.Rd#L25-L27)) over 2h+1 points.
  Evaluate endpoints in the nearest full window. Clip negatives to zero.
- `snip_baseline` → `removeBaseline(method = "SNIP", iterations, decreasing)`.
  For w=iterations down to 1 (reverse if false), update
  `b_j=min(b_j,(b_{j−w}+b_{j+w})/2)` from previous pass for `w≤j<n−w`. Subtract b.
- `total_ion_current` → `calibrateIntensity(method = "TIC")`.
  Divide by trapezoid area before or after trimming according to order.
- `trim` → `trim(range = c(min_mz, max_mz))` inclusive.

Equal-width bins include left edges and final maximum. Default `aggregate="sum"`
matches DRIAMS `binned_6000` boundaries (2,000–20,000 Da, 6,000 × 3 Da).
For differing sample spacing use `"area"`, the piecewise-linear integral.
Tables and models cannot mix modes.

## Output

[Output schema](../src/cli/spectrum.rs). `source` reports format (`bruker_flex` or `text`), acquisition metadata and clipping
or point count. `steps` records execution order. `spectrum` holds `mz` and `intensity`.
`binned` is null unless requested, then reports bounds, count, `points_outside` and
intensities. Only area output includes `aggregate`.

## Evidence

- [Two linear examples](../tests/fixtures/maldi/compare_maldiquant.R) gave
  readBrukerFlexData 1.9.3 m/z relative error ≤2e-12. MALDIquant 1.22.3 step errors
  ≤2.8e-12 of spectrum maximum (tolerance 1e-9).
- All 11,055 RKI v4.2 linear acquisitions read (Zenodo 14562231). Median m/z error
  0.00015 ppm across 72,983 flexAnalysis peaks (limit 1 ppm).
  [Python](../tests/fixtures/maldi/rki_checks.py) · [R](../tests/fixtures/maldi/rki_readbrukerflex.R).
- The [E. coli mass check](../tests/fixtures/maldi/ecoli_k12_ribosomal_masses.tsv) failed.
  12 proteins −169 to +147 ppm median, S20 −1,508 ppm. No independent area-bin check.

Marklab rejects high-precision calibration, LIFT and PSD. No mzML/mzXML, replicate averaging,
peak detection, alignment or species prediction.
