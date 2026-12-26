use marklab_data::{
    CoordinateFrameId, CoordinateRegistry, CoordinateSpace, CoordinateUnit,
    ImageCoordinateConvention, SpatialAxis, TransformId,
};

use crate::{rational::greatest_common_divisor, EmbeddingError};

mod wire;
pub(crate) use wire::{parse_bits, WireRational};

pub(crate) fn image_coordinate_convention_name(value: ImageCoordinateConvention) -> &'static str {
    match value {
        ImageCoordinateConvention::PixelCenterAtInteger => "pixel_center_at_integer",
        ImageCoordinateConvention::PixelCornerAtInteger => "pixel_corner_at_integer",
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PositiveRational {
    numerator: u64,
    denominator: u64,
}

impl PositiveRational {
    pub fn new(numerator: u64, denominator: u64) -> Result<Self, EmbeddingError> {
        if numerator == 0
            || denominator == 0
            || greatest_common_divisor(numerator, denominator) != 1
        {
            return Err(EmbeddingError::InvalidPositiveRational);
        }
        Ok(Self {
            numerator,
            denominator,
        })
    }

    pub fn numerator(self) -> u64 {
        self.numerator
    }

    pub fn denominator(self) -> u64 {
        self.denominator
    }

    fn as_f64(self) -> f64 {
        self.numerator as f64 / self.denominator as f64
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PatchBoundaryPolicy {
    FullyContainedOnly,
    Reflect,
    ConstantRgb([u8; 3]),
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct EmbeddingSpatialContext {
    image_frame_id: CoordinateFrameId,
    physical_frame_id: CoordinateFrameId,
    pixel_convention: ImageCoordinateConvention,
    transform_id: TransformId,
    matrix_bits: [u64; 6],
    mpp_x: PositiveRational,
    mpp_y: PositiveRational,
    patch_px: [u32; 2],
    overlap_px: [u32; 2],
    stride_px: [u32; 2],
    token_patch_px: [u32; 2],
    boundary_policy: PatchBoundaryPolicy,
}

impl EmbeddingSpatialContext {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        registry: &CoordinateRegistry,
        image_frame_id: CoordinateFrameId,
        physical_frame_id: CoordinateFrameId,
        transform_id: TransformId,
        mpp_x: PositiveRational,
        mpp_y: PositiveRational,
        patch_px: [u32; 2],
        overlap_px: [u32; 2],
        token_patch_px: [u32; 2],
        boundary_policy: PatchBoundaryPolicy,
    ) -> Result<Self, EmbeddingError> {
        if patch_px.contains(&0) || token_patch_px.contains(&0) {
            return Err(EmbeddingError::ZeroDimension);
        }
        if overlap_px[0] >= patch_px[0] || overlap_px[1] >= patch_px[1] {
            return Err(EmbeddingError::InvalidSpatialContext);
        }
        let (pixel_convention, coefficients) = calibrated_pixel_transform(
            registry,
            &image_frame_id,
            &physical_frame_id,
            &transform_id,
            [mpp_x, mpp_y],
        )
        .ok_or(EmbeddingError::InvalidSpatialContext)?;
        let matrix_bits = coefficients.map(f64::to_bits);
        let stride_px = [patch_px[0] - overlap_px[0], patch_px[1] - overlap_px[1]];
        Ok(Self {
            image_frame_id,
            physical_frame_id,
            pixel_convention,
            transform_id,
            matrix_bits,
            mpp_x,
            mpp_y,
            patch_px,
            overlap_px,
            stride_px,
            token_patch_px,
            boundary_policy,
        })
    }

    pub fn image_frame_id(&self) -> &CoordinateFrameId {
        &self.image_frame_id
    }

    pub fn physical_frame_id(&self) -> &CoordinateFrameId {
        &self.physical_frame_id
    }

    pub fn transform_id(&self) -> &TransformId {
        &self.transform_id
    }

    /// Derived X/Y stride in pixels.
    pub fn stride_px(&self) -> [u32; 2] {
        self.stride_px
    }

    pub fn boundary_policy(&self) -> PatchBoundaryPolicy {
        self.boundary_policy
    }
}

/// Pixel convention and row-major 2x3 matrix of an exact, axis-aligned X/Y pixel-to-micrometer
/// transform whose scales are bit-equal to `mpp`, or `None` if the registry holds anything else.
pub(crate) fn calibrated_pixel_transform(
    registry: &CoordinateRegistry,
    image_frame_id: &CoordinateFrameId,
    physical_frame_id: &CoordinateFrameId,
    transform_id: &TransformId,
    [mpp_x, mpp_y]: [PositiveRational; 2],
) -> Option<(ImageCoordinateConvention, [f64; 6])> {
    let image = registry.frame(image_frame_id)?;
    let CoordinateSpace::Image(pixel_convention) = image.space() else {
        return None;
    };
    let physical = registry.frame(physical_frame_id)?;
    let transform = registry.transform(transform_id)?;
    let coefficients: [f64; 6] = transform.matrix().coefficients().try_into().ok()?;
    let xy = [SpatialAxis::X, SpatialAxis::Y];
    let valid = image.axes() == xy
        && image.unit() == CoordinateUnit::Pixel
        && physical.axes() == xy
        && physical.space() == CoordinateSpace::Physical
        && physical.unit() == CoordinateUnit::Micrometer
        && transform.source() == image_frame_id
        && transform.target() == physical_frame_id
        && transform.uncertainty().is_none()
        && coefficients[1].to_bits() == 0
        && coefficients[3].to_bits() == 0
        && coefficients[0] > 0.0
        && coefficients[4] > 0.0
        && coefficients[0].to_bits() == mpp_x.as_f64().to_bits()
        && coefficients[4].to_bits() == mpp_y.as_f64().to_bits();
    valid.then_some((pixel_convention, coefficients))
}
