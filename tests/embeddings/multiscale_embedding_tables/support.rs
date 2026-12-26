pub(super) use std::{mem::size_of, str::FromStr};

pub(super) use marklab::{
    embeddings::{
        EffectiveReceptiveField, EmbeddingEntityKind, EmbeddingStatus, ExpectedPatchSet,
        ExpectedRegionSet, ExpectedSlideSet, MultiscaleEmbeddingError, PatchBoundaryPolicy,
        PatchEmbeddingContext, PatchEmbeddingRow, PatchEmbeddingTable, PatchFootprint,
        PatchFootprintSet, PatchOverlapGraph, PositiveRational, RegionEmbeddingRow,
        RegionEmbeddingTable, SlideEmbeddingRow, SlideEmbeddingTable,
    },
    workflow::{ArtifactId, ContentDigest},
    CohortHierarchy, CoordinateFrameId, CoordinateRegistry, HierarchyId, HierarchyNode, PatchId,
    PatientId, RegionId, ReplicationRole, SlideId, TransformId,
};

use crate::slide_domain::{pixel_registry, slide_hierarchy};

pub(super) const RETAINED_BUDGET: usize = 64 * 1024;

pub(super) fn artifact_id(label: &[u8]) -> ArtifactId {
    ArtifactId::from_str(&ContentDigest::from_bytes(label).to_string()).expect("artifact ID")
}

pub(super) fn patch(value: &str) -> PatchId {
    PatchId::new(value).expect("patch ID")
}

pub(super) fn region(value: &str) -> RegionId {
    RegionId::new(value).expect("region ID")
}

pub(super) fn hierarchy() -> (CohortHierarchy, SlideId) {
    let slide_id = SlideId::new("slide").expect("slide ID");
    let patches = ["patch-a", "patch-b", "patch-c", "patch-d"].map(|id| patch(id).into());
    let hierarchy = slide_hierarchy(
        "patient",
        &slide_id,
        [HierarchyId::from(region("region-a"))]
            .into_iter()
            .chain(patches),
    );
    (hierarchy, slide_id)
}

pub(super) fn coordinate_registry() -> (
    CoordinateRegistry,
    CoordinateFrameId,
    CoordinateFrameId,
    TransformId,
) {
    coordinate_registry_with_matrix([0.5, 0.0, 1.25, 0.0, 0.25, -2.0])
}

pub(super) fn coordinate_registry_with_matrix(
    matrix: [f64; 6],
) -> (
    CoordinateRegistry,
    CoordinateFrameId,
    CoordinateFrameId,
    TransformId,
) {
    let frames = pixel_registry(
        "image-pixels",
        "slide-micrometers",
        "pixel-to-micrometer",
        matrix,
    );
    (
        frames.registry,
        frames.image,
        frames.physical,
        frames.transform,
    )
}

pub(super) fn expected_patches(hierarchy: &CohortHierarchy, slide: &SlideId) -> ExpectedPatchSet {
    ExpectedPatchSet::new(
        hierarchy,
        slide.clone(),
        "all_patches.v1",
        vec![patch("patch-a"), patch("patch-b")],
        RETAINED_BUDGET,
    )
    .expect("expected patches")
}

pub(super) fn patch_context_with_budget(
    hierarchy: &CohortHierarchy,
    slide: &SlideId,
    registry: &CoordinateRegistry,
    image: CoordinateFrameId,
    physical: CoordinateFrameId,
    transform: TransformId,
    maximum_retained_bytes: usize,
) -> Result<PatchEmbeddingContext, MultiscaleEmbeddingError> {
    PatchEmbeddingContext::new(
        hierarchy,
        registry,
        slide.clone(),
        image,
        physical,
        transform,
        PositiveRational::new(1, 2).expect("x scale"),
        PositiveRational::new(1, 4).expect("y scale"),
        [1_024, 768],
        [224, 224],
        [192, 192],
        [32, 32],
        EffectiveReceptiveField::FullInput,
        PatchBoundaryPolicy::FullyContainedOnly,
        maximum_retained_bytes,
    )
}
