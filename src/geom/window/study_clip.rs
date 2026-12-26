use geo::{Area, BooleanOps, Coord, LineString, MultiPolygon, Polygon, Rect};
use rstar::AABB;

use super::{bounded_vertices, overlay_area_error, ObservationWindow2D, ObservationWindowError};

pub(crate) enum StudyTile {
    Outside,
    Inside {
        area: f64,
        geometry: MultiPolygon<f64>,
    },
    Boundary,
}

impl ObservationWindow2D {
    /// How far rounding can move the area of `clipped`, the part of this window inside `clip`.
    pub(crate) fn clip_area_rounding_um2(
        &self,
        clip: &MultiPolygon<f64>,
        clipped: &MultiPolygon<f64>,
    ) -> f64 {
        1e-10 * self.area_um2() + overlay_area_error(&self.translation_geometry, clip, clipped)
    }

    pub(crate) fn clip_study_polygon(
        &self,
        polygon: &Polygon<f64>,
        maximum_vertices: usize,
    ) -> Result<(f64, MultiPolygon<f64>), ObservationWindowError> {
        let polygon = MultiPolygon(vec![polygon.clone()]);
        let clipped = self.translation_geometry.intersection(&polygon);
        bounded_vertices(&clipped, maximum_vertices)?;
        let area = clipped.unsigned_area();
        if !area.is_finite()
            || area < 0.0
            || area > self.area_um2() + self.clip_area_rounding_um2(&polygon, &clipped)
        {
            return Err(ObservationWindowError::InvalidTopology {
                reason: "invalid clipped study area".into(),
            });
        }
        Ok((area, clipped))
    }

    /// A closed tile disjoint from the boundary lies on one side, so its centre decides
    /// membership. Even edge or corner contacts require clipping. Interior tiles follow the
    /// clipper's counterclockwise order from upper left but avoid nanometre-scale
    /// quantization.
    pub(crate) fn classify_study_tile(&self, tile: &Rect<f64>) -> StudyTile {
        let (min, max) = (tile.min(), tile.max());
        if self
            .boundary
            .locate_in_envelope_intersecting(AABB::from_corners([min.x, min.y], [max.x, max.y]))
            .next()
            .is_some()
        {
            return StudyTile::Boundary;
        }
        if !self.contains(0.5 * (min.x + max.x), 0.5 * (min.y + max.y)) {
            return StudyTile::Outside;
        }
        let ring = [
            (min.x, max.y),
            (min.x, min.y),
            (max.x, min.y),
            (max.x, max.y),
            (min.x, max.y),
        ];
        let geometry = MultiPolygon(vec![Polygon::new(
            LineString(ring.into_iter().map(|(x, y)| Coord { x, y }).collect()),
            Vec::new(),
        )]);
        StudyTile::Inside {
            area: geometry.unsigned_area(),
            geometry,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unclipped_tiles_match_the_exact_clip() {
        let window = ObservationWindow2D::from_geojson_str(
            r#"{"type":"MultiPolygon","coordinates":[[
                [[0,0],[100,0],[100,40],[40,40],[40,100],[0,100],[0,0]],
                [[10,10],[25,10],[25,25],[10,25],[10,10]]
            ]]}"#,
            crate::ObservationWindowLimits::default(),
        )
        .expect("window");
        let mut counts = [0_usize; 3];
        for row in 0..15 {
            for column in 0..15 {
                let (x, y) = (-4.0 + column as f64 * 7.5, -4.0 + row as f64 * 7.5);
                let tile = Rect::new(
                    Coord { x, y },
                    Coord {
                        x: x + 7.5,
                        y: y + 7.5,
                    },
                );
                let (area, clipped) = window
                    .clip_study_polygon(&tile.to_polygon(), 1_000)
                    .expect("exact clip");
                match window.classify_study_tile(&tile) {
                    StudyTile::Outside => {
                        counts[0] += 1;
                        assert_eq!(area, 0.0, "{tile:?}");
                    }
                    StudyTile::Inside {
                        area: inside_area,
                        geometry,
                    } => {
                        counts[1] += 1;
                        assert_eq!(inside_area.to_bits(), area.to_bits(), "{tile:?}");
                        assert_eq!(geometry, clipped, "{tile:?}");
                    }
                    StudyTile::Boundary => counts[2] += 1,
                }
            }
        }
        assert!(counts.iter().all(|count| *count > 0), "{counts:?}");
    }
}
