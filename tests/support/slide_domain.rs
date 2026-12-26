#![allow(dead_code, reason = "each test binary uses a different part")]

use marklab::{
    embeddings::{
        EffectiveReceptiveField, ExpectedCellSet, PatchBoundaryPolicy, PatchEmbeddingContext,
        PositiveRational,
    },
    CohortHierarchy, CoordinateFrame, CoordinateFrameId, CoordinateRegistry, CoordinateSpace,
    CoordinateUnit, FrameTransform, HierarchyId, HierarchyNode, ImageCoordinateConvention,
    PatientId, ReplicationRole, SlideId, SpatialAxis, TransformId, TransformMatrix,
};

pub(crate) fn slide_hierarchy(
    patient: &str,
    slide: &SlideId,
    leaves: impl IntoIterator<Item = impl Into<HierarchyId>>,
) -> CohortHierarchy {
    let patient = HierarchyId::from(PatientId::new(patient).expect("patient ID"));
    let slide = HierarchyId::from(slide.clone());
    let mut nodes = vec![
        HierarchyNode::new(patient.clone(), None, ReplicationRole::BiologicalUnit),
        HierarchyNode::new(
            slide.clone(),
            None,
            ReplicationRole::TechnicalReplicate {
                biological_source: patient,
            },
        ),
    ];
    nodes.extend(leaves.into_iter().map(|leaf| {
        HierarchyNode::new(
            leaf.into(),
            Some(slide.clone()),
            ReplicationRole::Structural,
        )
    }));
    CohortHierarchy::new(nodes, Vec::new()).expect("slide hierarchy")
}

pub(crate) fn cell_hierarchy(expected: &ExpectedCellSet) -> CohortHierarchy {
    slide_hierarchy(
        "patient",
        &SlideId::new("slide").expect("slide ID"),
        expected.cells().iter().cloned(),
    )
}

pub(crate) struct PixelRegistry {
    pub(crate) registry: CoordinateRegistry,
    pub(crate) image: CoordinateFrameId,
    pub(crate) physical: CoordinateFrameId,
    pub(crate) transform: TransformId,
}

pub(crate) fn pixel_registry(
    image: &str,
    physical: &str,
    transform: &str,
    matrix: [f64; 6],
) -> PixelRegistry {
    let image = CoordinateFrameId::new(image).expect("image frame ID");
    let physical = CoordinateFrameId::new(physical).expect("physical frame ID");
    let transform = TransformId::new(transform).expect("transform ID");
    let registry = CoordinateRegistry::new(
        vec![
            CoordinateFrame::new(
                image.clone(),
                vec![SpatialAxis::X, SpatialAxis::Y],
                CoordinateUnit::Pixel,
                CoordinateSpace::Image(ImageCoordinateConvention::PixelCenterAtInteger),
            )
            .expect("image frame"),
            CoordinateFrame::new(
                physical.clone(),
                vec![SpatialAxis::X, SpatialAxis::Y],
                CoordinateUnit::Micrometer,
                CoordinateSpace::Physical,
            )
            .expect("physical frame"),
        ],
        Vec::new(),
        vec![FrameTransform::new(
            transform.clone(),
            image.clone(),
            physical.clone(),
            TransformMatrix::affine_2d(matrix).expect("affine matrix"),
            None,
        )],
        Vec::new(),
    )
    .expect("coordinate registry");
    PixelRegistry {
        registry,
        image,
        physical,
        transform,
    }
}

pub(crate) fn half_micron_registry(image: &str, physical: &str, transform: &str) -> PixelRegistry {
    pixel_registry(image, physical, transform, [0.5, 0.0, 0.0, 0.0, 0.5, 0.0])
}

pub(crate) fn patch_context(
    hierarchy: &CohortHierarchy,
    slide: SlideId,
    frames: PixelRegistry,
    source_image_px: [u64; 2],
    boundary_policy: PatchBoundaryPolicy,
    maximum_retained_bytes: usize,
) -> PatchEmbeddingContext {
    PatchEmbeddingContext::new(
        hierarchy,
        &frames.registry,
        slide,
        frames.image,
        frames.physical,
        frames.transform,
        PositiveRational::new(1, 2).expect("x scale"),
        PositiveRational::new(1, 2).expect("y scale"),
        source_image_px,
        [224, 224],
        [192, 192],
        [32, 32],
        EffectiveReceptiveField::FullInput,
        boundary_policy,
        maximum_retained_bytes,
    )
    .expect("patch context")
}
