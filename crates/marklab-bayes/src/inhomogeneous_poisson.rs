use crate::validation::{identifier_error, is_valid_identifier};
pub use marklab_data::RectangularWindow;
use marklab_numerics::summation::{FiniteNeumaierError, FiniteNeumaierSum};
use serde::Serialize;
use thiserror::Error;

#[derive(Clone, Debug, Serialize)]
pub struct InhomogeneousPoissonEvent {
    pub event_id: String,
    pub x_um: f64,
    pub y_um: f64,
    pub covariate: f64,
    pub offset: f64,
}

#[derive(Clone, Debug, Serialize)]
pub struct MidpointQuadratureValue {
    pub ix: u32,
    pub iy: u32,
    pub covariate: f64,
    pub offset: f64,
}

#[derive(Clone, Debug)]
pub struct InhomogeneousPoissonSpec {
    pub window: RectangularWindow,
    pub grid_x: u32,
    pub grid_y: u32,
    pub events: Vec<InhomogeneousPoissonEvent>,
    pub quadrature: Vec<MidpointQuadratureValue>,
    pub intercept: f64,
    pub coefficient: f64,
}

#[derive(Clone, Debug)]
pub struct InhomogeneousPoissonLikelihoodResult {
    pub event_count: usize,
    pub quadrature_node_count: usize,
    pub window_area_um2: f64,
    pub cell_width_um: f64,
    pub cell_height_um: f64,
    pub cell_area_um2: f64,
    pub event_term: f64,
    pub integral_term: f64,
    pub log_likelihood: f64,
}

#[derive(Debug, Error)]
pub enum InhomogeneousPoissonError {
    #[error("invalid inhomogeneous Poisson input: {0}")]
    InvalidInput(String),
    #[error("inhomogeneous Poisson numerical failure: {0}")]
    Numerical(String),
}

pub fn inhomogeneous_poisson_log_likelihood(
    mut spec: InhomogeneousPoissonSpec,
) -> Result<InhomogeneousPoissonLikelihoodResult, InhomogeneousPoissonError> {
    validate_and_canonicalize(&mut spec)?;
    let width = spec.window.xmax_um - spec.window.xmin_um;
    let height = spec.window.ymax_um - spec.window.ymin_um;
    let window_area = width * height;
    let cell_width = width / f64::from(spec.grid_x);
    let cell_height = height / f64::from(spec.grid_y);
    let cell_area = cell_width * cell_height;
    if !window_area.is_finite()
        || !cell_width.is_finite()
        || !cell_height.is_finite()
        || !cell_area.is_finite()
        || cell_area <= 0.0
    {
        return Err(InhomogeneousPoissonError::Numerical(
            "rectangle or cell area is non-finite".into(),
        ));
    }
    let event_term = stable_sum(
        spec.events
            .iter()
            .map(|event| spec.intercept + spec.coefficient * event.covariate + event.offset),
    )?;
    let integral_term = stable_sum(spec.quadrature.iter().map(|node| {
        let linear_predictor = spec.intercept + spec.coefficient * node.covariate + node.offset;
        cell_area * linear_predictor.exp()
    }))?;
    let log_likelihood = event_term - integral_term;
    if !log_likelihood.is_finite() {
        return Err(InhomogeneousPoissonError::Numerical(
            "likelihood difference is non-finite".into(),
        ));
    }
    Ok(InhomogeneousPoissonLikelihoodResult {
        event_count: spec.events.len(),
        quadrature_node_count: spec.quadrature.len(),
        window_area_um2: window_area,
        cell_width_um: cell_width,
        cell_height_um: cell_height,
        cell_area_um2: cell_area,
        event_term,
        integral_term,
        log_likelihood,
    })
}

pub(crate) fn validate_and_canonicalize(
    spec: &mut InhomogeneousPoissonSpec,
) -> Result<(), InhomogeneousPoissonError> {
    let window = spec.window;
    if ![
        window.xmin_um,
        window.ymin_um,
        window.xmax_um,
        window.ymax_um,
        spec.intercept,
        spec.coefficient,
    ]
    .into_iter()
    .all(f64::is_finite)
        || window.xmin_um >= window.xmax_um
        || window.ymin_um >= window.ymax_um
        || !(1..=1_024).contains(&spec.grid_x)
        || !(1..=1_024).contains(&spec.grid_y)
    {
        return Err(InhomogeneousPoissonError::InvalidInput(
            "rectangle, grid, intercept, or coefficient is invalid".into(),
        ));
    }
    let node_count = usize::try_from(spec.grid_x.checked_mul(spec.grid_y).ok_or_else(|| {
        InhomogeneousPoissonError::InvalidInput("quadrature grid size overflows".into())
    })?)
    .map_err(|_| {
        InhomogeneousPoissonError::InvalidInput("quadrature grid does not fit memory bounds".into())
    })?;
    if node_count > 1_000_000 || spec.quadrature.len() != node_count {
        return Err(InhomogeneousPoissonError::InvalidInput(
            "quadrature must contain every grid cell exactly once within 1000000 nodes".into(),
        ));
    }
    if !(1..=100_000).contains(&spec.events.len()) {
        return Err(InhomogeneousPoissonError::InvalidInput(
            "inhomogeneous Poisson likelihood requires 1-100000 events".into(),
        ));
    }
    spec.events
        .sort_by(|left, right| left.event_id.cmp(&right.event_id));
    for (index, event) in spec.events.iter().enumerate() {
        if !is_valid_identifier(&event.event_id) {
            return Err(InhomogeneousPoissonError::InvalidInput(identifier_error(
                "inhomogeneous Poisson event_id",
            )));
        }
        if (index > 0 && spec.events[index - 1].event_id == event.event_id)
            || ![event.x_um, event.y_um, event.covariate, event.offset]
                .into_iter()
                .all(f64::is_finite)
            || event.x_um < window.xmin_um
            || event.x_um >= window.xmax_um
            || event.y_um < window.ymin_um
            || event.y_um >= window.ymax_um
        {
            return Err(InhomogeneousPoissonError::InvalidInput(
                "events require unique exact IDs, finite values, and half-open window membership"
                    .into(),
            ));
        }
    }
    spec.quadrature.sort_by_key(|node| (node.iy, node.ix));
    for (index, node) in spec.quadrature.iter().enumerate() {
        let expected_ix = index as u32 % spec.grid_x;
        let expected_iy = index as u32 / spec.grid_x;
        if node.ix != expected_ix
            || node.iy != expected_iy
            || !node.covariate.is_finite()
            || !node.offset.is_finite()
        {
            return Err(InhomogeneousPoissonError::InvalidInput(
                "quadrature requires one finite value for every zero-based cell".into(),
            ));
        }
    }
    Ok(())
}

/// Row-major index of the grid cell that holds a point of the half-open window.
pub(crate) fn cell_index(
    window: &RectangularWindow,
    [grid_x, grid_y]: [u32; 2],
    [x_um, y_um]: [f64; 2],
) -> usize {
    let along = |value: f64, minimum: f64, maximum: f64, cells: u32| {
        let cell = (value - minimum) / ((maximum - minimum) / f64::from(cells));
        // WHY: the quotient rounds up to `cells` for some values just below `maximum`.
        (cell.floor() as usize).min(cells as usize - 1)
    };
    along(y_um, window.ymin_um, window.ymax_um, grid_y) * grid_x as usize
        + along(x_um, window.xmin_um, window.xmax_um, grid_x)
}

fn stable_sum(values: impl Iterator<Item = f64>) -> Result<f64, InhomogeneousPoissonError> {
    let mut sum = FiniteNeumaierSum::default();
    for value in values {
        sum.add(value).map_err(summation_error)?;
    }
    sum.total().map_err(summation_error)
}

fn summation_error(error: FiniteNeumaierError) -> InhomogeneousPoissonError {
    let message = match error {
        FiniteNeumaierError::NonFiniteInput => {
            "linear predictor or integrated intensity is non-finite"
        }
        FiniteNeumaierError::SumOverflow
        | FiniteNeumaierError::CorrectionOverflow
        | FiniteNeumaierError::TotalOverflow => "likelihood accumulation is non-finite",
    };
    InhomogeneousPoissonError::Numerical(message.into())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn constant_spec() -> InhomogeneousPoissonSpec {
        InhomogeneousPoissonSpec {
            window: RectangularWindow {
                xmin_um: 0.0,
                ymin_um: 0.0,
                xmax_um: 2.0,
                ymax_um: 1.0,
            },
            grid_x: 2,
            grid_y: 1,
            events: vec![
                InhomogeneousPoissonEvent {
                    event_id: "a".into(),
                    x_um: 0.25,
                    y_um: 0.25,
                    covariate: 0.0,
                    offset: 0.0,
                },
                InhomogeneousPoissonEvent {
                    event_id: "b".into(),
                    x_um: 1.75,
                    y_um: 0.75,
                    covariate: 0.0,
                    offset: 0.0,
                },
            ],
            quadrature: vec![
                MidpointQuadratureValue {
                    ix: 0,
                    iy: 0,
                    covariate: 0.0,
                    offset: 0.0,
                },
                MidpointQuadratureValue {
                    ix: 1,
                    iy: 0,
                    covariate: 0.0,
                    offset: 0.0,
                },
            ],
            intercept: std::f64::consts::LN_2,
            coefficient: 0.0,
        }
    }

    #[test]
    fn incomplete_quadrature_is_rejected() {
        let mut spec = constant_spec();
        spec.quadrature.pop();
        assert!(matches!(
            inhomogeneous_poisson_log_likelihood(spec),
            Err(InhomogeneousPoissonError::InvalidInput(_))
        ));
    }
}
