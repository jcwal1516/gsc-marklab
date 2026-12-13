//! One slide's cells: patient and slide identity, a window bound to the slide's coordinate
//! frame, physical coordinates and the cells' marks, all in the mark table's row order.

use crate::{marks::MarkTable, CellId, CoordinateFrameId, ObservationWindow2D, PatientId, SlideId};

/// One slide's cells in micrometres, keyed by strictly increasing [`CellId`]s.
///
/// Construction checks that the window is bound to `frame_id` and that there is one finite
/// `x` and `y` per mark-table row. The mark table brings its own rules: strictly increasing
/// cell IDs within the caller's row and ID-text limits, and 1 to 256 uniquely named columns.
/// Cells are not required to lie inside the window; readers that need that check it.
pub(crate) struct SlideCells {
    patient_id: PatientId,
    slide_id: SlideId,
    frame_id: CoordinateFrameId,
    window: ObservationWindow2D,
    x_um: Box<[f64]>,
    y_um: Box<[f64]>,
    marks: MarkTable,
}

/// Why one slide's parts do not form a [`SlideCells`].
#[derive(Debug, thiserror::Error)]
pub(crate) enum SlideCellsError {
    #[error("slide {slide} window is not bound to the slide's coordinate frame")]
    WindowFrameMismatch { slide: SlideId },
    #[error("{cells} cells but {x} x and {y} y coordinates")]
    RowCountMismatch { cells: usize, x: usize, y: usize },
    #[error("cell row {row} has a non-finite coordinate")]
    NonFiniteCoordinate { row: usize },
}

impl SlideCells {
    pub(crate) fn new(
        patient_id: PatientId,
        slide_id: SlideId,
        frame_id: CoordinateFrameId,
        window: ObservationWindow2D,
        x_um: Vec<f64>,
        y_um: Vec<f64>,
        marks: MarkTable,
    ) -> Result<Self, SlideCellsError> {
        if window.coordinate_frame_id() != Some(&frame_id) {
            return Err(SlideCellsError::WindowFrameMismatch { slide: slide_id });
        }
        let cells = marks.cell_ids().len();
        if x_um.len() != cells || y_um.len() != cells {
            return Err(SlideCellsError::RowCountMismatch {
                cells,
                x: x_um.len(),
                y: y_um.len(),
            });
        }
        if let Some(row) = x_um
            .iter()
            .zip(&y_um)
            .position(|(x, y)| !x.is_finite() || !y.is_finite())
        {
            return Err(SlideCellsError::NonFiniteCoordinate { row });
        }
        Ok(Self {
            patient_id,
            slide_id,
            frame_id,
            window,
            x_um: x_um.into_boxed_slice(),
            y_um: y_um.into_boxed_slice(),
            marks,
        })
    }

    pub(crate) fn patient_id(&self) -> &PatientId {
        &self.patient_id
    }

    pub(crate) fn slide_id(&self) -> &SlideId {
        &self.slide_id
    }

    pub(crate) fn frame_id(&self) -> &CoordinateFrameId {
        &self.frame_id
    }

    pub(crate) fn window(&self) -> &ObservationWindow2D {
        &self.window
    }

    /// Row identities, the mark table's own.
    pub(crate) fn cell_ids(&self) -> &[CellId] {
        self.marks.cell_ids()
    }

    pub(crate) fn x_um(&self) -> &[f64] {
        &self.x_um
    }

    pub(crate) fn y_um(&self) -> &[f64] {
        &self.y_um
    }

    pub(crate) fn marks(&self) -> &MarkTable {
        &self.marks
    }
}
