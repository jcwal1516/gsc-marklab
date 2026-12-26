use serde::{Deserialize, Serialize};

use super::{invalid, parse_request};
use crate::common::stats::CenteredSums;
use crate::errors::Result;

pub const LACUNARITY_FRACTAL_DIMENSION_FORMAT: &str = "marklab.lacunarity_fractal_dimension";

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Request {
    format: String,
    version: u32,
    mask_id: String,
    pixel_size_um: f64,
    foreground_definition: String,
    rows: Vec<String>,
    box_sizes_px: Vec<usize>,
    limits: Limits,
}

#[derive(Clone, Copy, Deserialize)]
#[serde(deny_unknown_fields)]
struct Limits {
    maximum_pixels: usize,
    maximum_box_sizes: usize,
}

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct BoxScale {
    pub box_size_px: usize,
    pub box_size_um: f64,
    /// Boxes of the corner-anchored tiling that hold at least one foreground pixel.
    pub occupied_boxes: u64,
    /// Gliding-box positions wholly inside the raster.
    pub gliding_positions: u64,
    pub mean_mass: Option<f64>,
    pub lacunarity: Option<f64>,
}

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct LacunarityFractalDimensionResult {
    pub format: String,
    pub version: u32,
    pub mask_id: String,
    pub pixel_size_um: f64,
    pub foreground_definition: String,
    pub width_px: usize,
    pub height_px: usize,
    pub foreground_pixels: u64,
    pub scales: Vec<BoxScale>,
    /// `−slope` of `ln N` on `ln s`; unavailable with fewer than two occupied scales.
    pub box_counting_dimension: Option<f64>,
    pub regression_intercept: Option<f64>,
    /// Unavailable also when `N` is the same at every occupied scale.
    pub regression_r_squared: Option<f64>,
    pub claim_scope: String,
}

pub fn lacunarity_fractal_dimension_from_json(
    input: &[u8],
) -> Result<LacunarityFractalDimensionResult> {
    let request: Request = parse_request(input, "lacunarity")?;
    let height = request.rows.len();
    let width = request.rows.first().map_or(0, String::len);
    let pixels = width.saturating_mul(height);
    let sizes = &request.box_sizes_px;
    if request.format != "marklab.lacunarity_fractal_dimension_request"
        || request.version != 1
        || request.foreground_definition.trim().is_empty()
        || !request.pixel_size_um.is_finite()
        || request.pixel_size_um <= 0.0
        || width == 0
        || pixels > request.limits.maximum_pixels
        || !request
            .rows
            .iter()
            .all(|row| row.len() == width && row.bytes().all(|byte| byte == b'0' || byte == b'1'))
        || sizes.is_empty()
        || sizes.len() > request.limits.maximum_box_sizes
        || sizes.windows(2).any(|pair| pair[0] >= pair[1])
        || sizes[0] == 0
        || sizes[sizes.len() - 1] > width.min(height)
    {
        return Err(invalid(
            "lacunarity mask, box sizes (increasing, 1..=min side) or limits are invalid",
        ));
    }
    super::require_identifiers([("mask_id", request.mask_id.as_str())])?;
    // Summed-area table with one zero row and column: sum over [r0, r1) x [c0, c1).
    let stride = width + 1;
    let mut summed = vec![0_u64; (height + 1) * stride];
    for (row, text) in request.rows.iter().enumerate() {
        let mut running = 0_u64;
        for (column, byte) in text.bytes().enumerate() {
            running += u64::from(byte == b'1');
            summed[(row + 1) * stride + column + 1] = summed[row * stride + column + 1] + running;
        }
    }
    let mass = |r0: usize, c0: usize, r1: usize, c1: usize| {
        summed[r1 * stride + c1] + summed[r0 * stride + c0]
            - summed[r0 * stride + c1]
            - summed[r1 * stride + c0]
    };
    let foreground_pixels = mass(0, 0, height, width);
    let scales = sizes
        .iter()
        .map(|&size| {
            let mut occupied = 0_u64;
            for r0 in (0..height).step_by(size) {
                for c0 in (0..width).step_by(size) {
                    occupied += u64::from(
                        mass(r0, c0, (r0 + size).min(height), (c0 + size).min(width)) > 0,
                    );
                }
            }
            let (mut first, mut second, mut positions) = (0_u128, 0_u128, 0_u64);
            for r0 in 0..=height - size {
                for c0 in 0..=width - size {
                    let value = u128::from(mass(r0, c0, r0 + size, c0 + size));
                    first += value;
                    second += value * value;
                    positions += 1;
                }
            }
            let mean = first as f64 / positions as f64;
            BoxScale {
                box_size_px: size,
                box_size_um: size as f64 * request.pixel_size_um,
                occupied_boxes: occupied,
                gliding_positions: positions,
                mean_mass: Some(mean),
                lacunarity: (first > 0)
                    .then(|| second as f64 * positions as f64 / (first as f64 * first as f64)),
            }
        })
        .collect::<Vec<_>>();
    let points = scales
        .iter()
        .filter(|scale| scale.occupied_boxes > 0)
        .map(|scale| {
            (
                (scale.box_size_px as f64).ln(),
                (scale.occupied_boxes as f64).ln(),
            )
        })
        .collect::<Vec<_>>();
    let (dimension, intercept, r_squared) = regression(&points);
    Ok(LacunarityFractalDimensionResult {
        format: LACUNARITY_FRACTAL_DIMENSION_FORMAT.into(),
        version: 1,
        mask_id: request.mask_id,
        pixel_size_um: request.pixel_size_um,
        foreground_definition: request.foreground_definition,
        width_px: width,
        height_px: height,
        foreground_pixels,
        scales,
        box_counting_dimension: dimension,
        regression_intercept: intercept,
        regression_r_squared: r_squared,
        claim_scope: "descriptive_declared_mask_scaling".into(),
    })
}

/// Ordinary least squares of `y` on `x`: (`−slope`, intercept, `R²`).
fn regression(points: &[(f64, f64)]) -> (Option<f64>, Option<f64>, Option<f64>) {
    if points.len() < 2 {
        return (None, None, None);
    }
    let sums = CenteredSums::new(points);
    let slope = sums.xy / sums.xx;
    let r_squared = (sums.yy > 0.0).then(|| sums.xy * sums.xy / (sums.xx * sums.yy));
    (
        Some(-slope),
        Some(sums.mean_y - slope * sums.mean_x),
        r_squared,
    )
}
