use geo::{
    algorithm::buffer::{BufferStyle, LineJoin},
    Area, BooleanOps, Buffer,
};

use super::{bounded_vertices, ObservationWindow2D, ObservationWindowError};

pub(crate) const PROFILE_BUFFER_ANGLE: f64 = 0.05;

/// Largest radial gap between a round offset arc and its polygonal approximation.
///
/// The overlay engine splits a join turning by `a` into `floor(a / step)` chords, or one
/// bevel, so a single chord can subtend almost twice the requested angular step.
pub(crate) fn buffer_chord_error_bound_um(distance_um: f64) -> f64 {
    distance_um.abs() * (1.0 - PROFILE_BUFFER_ANGLE.cos())
}

impl ObservationWindow2D {
    /// The area and the most that rounding can have moved it.
    pub(crate) fn clipped_annotation_offset_area(
        &self,
        annotation: &Self,
        distance_um: f64,
        maximum_vertices: usize,
    ) -> Result<(f64, f64), ObservationWindowError> {
        let offset = if distance_um == 0.0 {
            annotation.translation_geometry.clone()
        } else {
            annotation.translation_geometry.buffer_with_style(
                BufferStyle::new(distance_um).line_join(LineJoin::Round(PROFILE_BUFFER_ANGLE)),
            )
        };
        bounded_vertices(&offset, maximum_vertices)?;
        let clipped = self.translation_geometry.intersection(&offset);
        bounded_vertices(&clipped, maximum_vertices)?;
        let area = clipped.unsigned_area();
        let rounding = self.clip_area_rounding_um2(&offset, &clipped);
        if !area.is_finite() || area < 0.0 || area > self.area_um2() + rounding {
            return Err(ObservationWindowError::InvalidTopology {
                reason: "nonfinite or inconsistent clipped annotation offset area".into(),
            });
        }
        Ok((area.min(self.area_um2()), rounding))
    }
}
