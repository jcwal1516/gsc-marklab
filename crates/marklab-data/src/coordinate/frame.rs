use marklab_core::CoordinateFrameId;

use super::CoordinateError;

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum SpatialAxis {
    X,
    Y,
    Z,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SpatialDimension {
    Two,
    Three,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CoordinateUnit {
    /// Continuous pixel or voxel coordinates.
    Pixel,
    Nanometer,
    Micrometer,
    Millimeter,
}

impl CoordinateUnit {
    pub fn is_physical(self) -> bool {
        !matches!(self, Self::Pixel)
    }
}

/// Relationship between integer image indices and continuous pixel coordinates.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ImageCoordinateConvention {
    /// The sample centered at index zero has continuous coordinate zero.
    PixelCenterAtInteger,
    /// Integer coordinates denote pixel corners; the first center is at 0.5.
    PixelCornerAtInteger,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CoordinateSpace {
    Image(ImageCoordinateConvention),
    Physical,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CoordinateFrame {
    id: CoordinateFrameId,
    axes: Box<[SpatialAxis]>,
    dimension: SpatialDimension,
    unit: CoordinateUnit,
    space: CoordinateSpace,
}

/// A finite two-dimensional coordinate whose values follow its frame's axis order.
#[derive(Clone, Debug, PartialEq)]
pub struct Coordinate2D {
    frame: CoordinateFrameId,
    values: [f64; 2],
}

impl Coordinate2D {
    pub(crate) fn new(frame: CoordinateFrameId, values: [f64; 2]) -> Self {
        Self { frame, values }
    }

    pub fn frame(&self) -> &CoordinateFrameId {
        &self.frame
    }

    pub fn values(&self) -> &[f64; 2] {
        &self.values
    }
}

/// A finite three-dimensional coordinate whose values follow its frame's axis order.
#[derive(Clone, Debug, PartialEq)]
pub struct Coordinate3D {
    frame: CoordinateFrameId,
    values: [f64; 3],
}

impl Coordinate3D {
    pub(crate) fn new(frame: CoordinateFrameId, values: [f64; 3]) -> Self {
        Self { frame, values }
    }

    pub fn frame(&self) -> &CoordinateFrameId {
        &self.frame
    }

    pub fn values(&self) -> &[f64; 3] {
        &self.values
    }
}

impl CoordinateFrame {
    pub fn new(
        id: CoordinateFrameId,
        axes: Vec<SpatialAxis>,
        unit: CoordinateUnit,
        space: CoordinateSpace,
    ) -> Result<Self, CoordinateError> {
        let dimension = validate_axes(&id, &axes)?;
        let units_agree = match space {
            CoordinateSpace::Image(_) => unit == CoordinateUnit::Pixel,
            CoordinateSpace::Physical => unit.is_physical(),
        };
        if !units_agree {
            return Err(CoordinateError::UnitSpaceMismatch {
                frame: id,
                unit,
                space,
            });
        }
        Ok(Self {
            id,
            axes: axes.into_boxed_slice(),
            dimension,
            unit,
            space,
        })
    }

    pub fn id(&self) -> &CoordinateFrameId {
        &self.id
    }

    pub fn axes(&self) -> &[SpatialAxis] {
        &self.axes
    }

    pub fn dimension(&self) -> SpatialDimension {
        self.dimension
    }

    pub fn unit(&self) -> CoordinateUnit {
        self.unit
    }

    pub fn space(&self) -> CoordinateSpace {
        self.space
    }
}

fn validate_axes(
    frame: &CoordinateFrameId,
    axes: &[SpatialAxis],
) -> Result<SpatialDimension, CoordinateError> {
    let has_exactly_once = |axis| axes.iter().filter(|observed| **observed == axis).count() == 1;
    match axes.len() {
        2 if has_exactly_once(SpatialAxis::X) && has_exactly_once(SpatialAxis::Y) => {
            Ok(SpatialDimension::Two)
        }
        3 if has_exactly_once(SpatialAxis::X)
            && has_exactly_once(SpatialAxis::Y)
            && has_exactly_once(SpatialAxis::Z) =>
        {
            Ok(SpatialDimension::Three)
        }
        _ => Err(CoordinateError::InvalidAxisSet {
            frame: frame.clone(),
        }),
    }
}
