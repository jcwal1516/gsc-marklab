use crate::output::{CrossInteractionCurve, MarkedPatternResult};

const AXIS_ABSOLUTE_TOLERANCE: f64 = 1e-12;
const AXIS_RELATIVE_TOLERANCE: f64 = 1e-12;

pub(super) fn spectrum_axes_aligned(
    pre: &MarkedPatternResult,
    post: &MarkedPatternResult,
) -> Result<(), String> {
    if pre.spectrum_curve.len() != post.spectrum_curve.len() {
        return Err(format!(
            "spectrum k-axis lengths differ: {} vs {}",
            pre.spectrum_curve.len(),
            post.spectrum_curve.len()
        ));
    }

    for (index, (pre_point, post_point)) in pre
        .spectrum_curve
        .iter()
        .zip(&post.spectrum_curve)
        .enumerate()
    {
        if !pre_point.k.is_finite() || !post_point.k.is_finite() {
            return Err(format!(
                "spectrum k-axis contains non-finite value at index {index}"
            ));
        }
        if !axis_values_match(pre_point.k, post_point.k) {
            return Err(format!(
                "spectrum k-axis differs at index {index}: {} vs {}",
                pre_point.k, post_point.k
            ));
        }
    }
    Ok(())
}

pub(super) fn mark_pair_covariance_axes_aligned(
    pre: &MarkedPatternResult,
    post: &MarkedPatternResult,
) -> Result<(), String> {
    binned_axes_aligned(
        "mark-pair-covariance",
        &pre.mark_pair_covariance_curve,
        &post.mark_pair_covariance_curve,
        |point| (point.r_min_um, point.r_max_um, point.covariance.is_some()),
    )
}

pub(super) fn cross_interaction_axes_aligned(
    pre: &CrossInteractionCurve,
    post: &CrossInteractionCurve,
) -> Result<(), String> {
    binned_axes_aligned("cross-interaction", &pre.points, &post.points, |point| {
        (point.r_min_um, point.r_max_um, point.value.is_some())
    })
}

/// `bin` returns the lower edge, upper edge and whether the bin has a value.
fn binned_axes_aligned<T>(
    curve: &str,
    pre: &[T],
    post: &[T],
    bin: impl Fn(&T) -> (f64, f64, bool),
) -> Result<(), String> {
    if pre.len() != post.len() {
        return Err(format!(
            "{curve} bin counts differ: {} vs {}",
            pre.len(),
            post.len()
        ));
    }
    for (index, (pre, post)) in pre.iter().zip(post).enumerate() {
        let (pre_min, pre_max, pre_available) = bin(pre);
        let (post_min, post_max, post_available) = bin(post);
        if ![pre_min, pre_max, post_min, post_max]
            .into_iter()
            .all(f64::is_finite)
        {
            return Err(format!(
                "{curve} axis contains non-finite bin edge at index {index}"
            ));
        }
        if !axis_values_match(pre_min, post_min) || !axis_values_match(pre_max, post_max) {
            return Err(format!(
                "{curve} axis differs at index {index}: [{pre_min}, {pre_max}) vs [{post_min}, {post_max})"
            ));
        }
        if pre_available != post_available {
            return Err(format!("{curve} availability differs at index {index}"));
        }
    }
    Ok(())
}

fn axis_values_match(left: f64, right: f64) -> bool {
    let tolerance = AXIS_ABSOLUTE_TOLERANCE + AXIS_RELATIVE_TOLERANCE * left.abs().max(right.abs());
    (left - right).abs() <= tolerance
}
