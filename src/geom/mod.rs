pub mod components;
pub(crate) mod convex_hull;
pub(crate) mod length_scales;
pub mod mask;
pub mod spatial_index;
pub mod window;

pub(crate) fn band_index(distance: f64, edges: &[f64]) -> Option<usize> {
    let bands = edges.len() - 1;
    if distance < edges[0] || distance > edges[bands] {
        return None;
    }
    Some(
        edges
            .partition_point(|edge| *edge <= distance)
            .saturating_sub(1)
            .min(bands - 1),
    )
}

#[cfg(test)]
mod tests;
