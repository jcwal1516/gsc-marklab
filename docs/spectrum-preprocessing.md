# Spectrum preprocessing

`marklab spectrum preprocess` reads one spectrum, applies the preprocessing steps you list in
order, and can bin the result into fixed m/z bins. It is built and checked for MALDI-TOF mass
spectra of bacterial isolates. `marklab spectrum feature-table` collects binned results into a
feature table for [`classifier fit`](classifier.md); [Pipelines](../examples/README.md) shows the
chain.

```sh
marklab spectrum preprocess --bruker run/0_A1/1/1SLin \
  --config examples/maldi-preprocess.json --out out/0_A1.json
marklab spectrum preprocess --text raw/<code>.txt \
  --config examples/maldi-preprocess.json --out out/<code>.json
```

| Input | Meaning |
|---|---|
| `--bruker <dir>` | Bruker flex-series directory holding `fid` and `acqu` (or `acqus`). Times of flight `tof_i = DELAY + i DW` are converted to m/z by solving `tof = ML2 + sqrt(1e12 / ML1) sqrt(m) + ML3 m`, as readBrukerFlexData does. Negative counts are set to zero. |
| `--text <file>` | Two whitespace-separated columns, m/z and intensity, with m/z increasing. `#` lines, blank lines and one header line are skipped. |

## Configuration

`steps` run in the order listed; `binning` is optional. Unknown steps and fields are rejected.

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

| Step | Definition | MALDIquant equivalent |
|---|---|---|
| `sqrt` | `I ← √I` | `transformIntensity(method = "sqrt")` |
| `savitzky_golay` | Least-squares polynomial of degree `polynomial_order` over `2 half_window + 1` points; the first and last `half_window` points use the first or last full window, evaluated at their own position. Negative results become zero. | `smoothIntensity(method = "SavitzkyGolay", halfWindowSize = h)` |
| `snip_baseline` | For each half-window `w` from `iterations` down to 1 (from 1 up when `decreasing` is false): `b_j ← min(b_j, (b_{j−w} + b_{j+w}) / 2)` for `w ≤ j < n − w`, from the previous pass. Then `I ← I − b`. | `removeBaseline(method = "SNIP", iterations, decreasing)` |
| `total_ion_current` | `I ← I / A`, with `A = Σ (I_j + I_{j+1}) / 2 · (m_{j+1} − m_j)` | `calibrateIntensity(method = "TIC")` |
| `trim` | Keep points with `min_mz ≤ m ≤ max_mz` | `trim(range = c(min_mz, max_mz))` |

Total ion current before `trim` divides by the area of the whole spectrum; after `trim`, by the
area inside the range.

Bin edges are `e_i = min_mz + i (max_mz − min_mz) / bins`. The `binning` key `aggregate` sets
each bin's value:

- `"sum"` (default): the sum of the points in `[e_i, e_{i+1})`; the last bin includes `max_mz`.
  These are the bin boundaries of the DRIAMS `binned_6000` files, whose layout (2,000–20,000 Da,
  6,000 bins of 3 Da) the example configuration uses.
- `"area"`: the integral over the bin of the straight lines joining consecutive points. Unlike a
  sum, it does not grow with the number of points in the bin, so use it when instruments sample
  m/z at different spacings.

Summed and area results cannot share a feature table, and a model fitted on one kind refuses
tables of the other.

## Output

| Field | Content |
|---|---|
| `source` | `format` (`bruker_flex` or `text`) and what was read: `time_points`, `byte_order`, `laser_shots`, `tof_mode`, `negative_intensities_clipped`, or `points` |
| `steps` | The steps as run |
| `spectrum` | The preprocessed `mz` and `intensity` arrays |
| `binned` | `min_mz`, `max_mz`, `bins`, `aggregate` (only when `"area"`), `points_outside` and `intensity`; `null` without `binning` |

## Evidence

On the two linear example acquisitions of readBrukerFlexData 1.9.3, m/z agrees with that package
within 2.0e-12 relative, and intensities after every step agree with MALDIquant 1.22.3 within
2.8e-12 of the spectrum maximum (tolerance 1e-9). Reproduce with
[`compare_maldiquant.R`](../tests/fixtures/maldi/compare_maldiquant.R).

On the RKI MALDI-TOF database v4.2 (Zenodo 14562231), all 11,055 linear-mode acquisitions are
read, and m/z at 72,983 flexAnalysis peaks differs by a median of 0.00015 ppm (criterion: at most
1 ppm). Reproduce with [`rki_checks.py`](../tests/fixtures/maldi/rki_checks.py) and
[`rki_readbrukerflex.R`](../tests/fixtures/maldi/rki_readbrukerflex.R).

## Limits

- A check against *E. coli* [ribosomal-protein masses](../tests/fixtures/maldi/ecoli_k12_ribosomal_masses.tsv)
  failed its criterion: median errors of −169 to +147 ppm for 12 proteins and −1,508 ppm for S20.
- Area bins have not been compared with another implementation.
- Bruker high-precision calibration, LIFT and PSD acquisitions are rejected, not approximated.
- One spectrum per run. No replicate averaging, peak detection or alignment, and no mzML or mzXML.
- The command does not identify species or predict anything.
