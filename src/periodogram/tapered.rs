pub fn hann_weight(index: usize, len: usize) -> f64 {
    if len <= 1 {
        return 1.0;
    }
    0.5 * (1.0 - (2.0 * std::f64::consts::PI * index as f64 / (len - 1) as f64).cos())
}

pub(crate) fn apply_separable_hann_taper(
    field: &mut [f32],
    width: usize,
    height: usize,
) -> Option<()> {
    if width < 3 || height < 3 || field.len() != width.checked_mul(height)? {
        return None;
    }
    let wx = (0..width)
        .map(|x| hann_weight(x, width))
        .collect::<Vec<_>>();
    let mut energy = 0.0_f64;
    for y in 0..height {
        let wy = hann_weight(y, height);
        for (x, wx) in wx.iter().enumerate() {
            let value = &mut field[y * width + x];
            *value *= (wx * wy) as f32;
            energy += f64::from(*value).powi(2);
        }
    }
    (energy.is_finite() && energy > 0.0).then_some(())
}
