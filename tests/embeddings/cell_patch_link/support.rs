pub(super) use std::{mem::size_of, str::FromStr};

pub(super) use marklab::{
    embeddings::{
        CellPatchAnchor, CellPatchAssignment, CellPatchAssignmentMode, CellPatchAssignmentStatus,
        CellPatchContributor, CellPatchEdge, CellPatchLink, CellPatchLinkBindings,
        DeclaredCellPatchAssignment, ExpectedCellSet, ExpectedPatchSet, MultiscaleEmbeddingError,
        PatchBoundaryPolicy, PatchEmbeddingContext, PatchFootprint, PatchFootprintSet,
    },
    workflow::{ArtifactId, ContentDigest},
    CellId, CohortHierarchy, CoordinateFrameId, PatchId, SlideId,
};

use marklab::HierarchyId;

use crate::slide_domain::{half_micron_registry, patch_context, slide_hierarchy};

pub(super) const BUDGET: usize = 1 << 20;

pub(super) fn artifact(label: &[u8]) -> ArtifactId {
    ArtifactId::from_str(&ContentDigest::from_bytes(label).to_string()).expect("artifact ID")
}

pub(super) fn cell(value: &str) -> CellId {
    CellId::new(value).expect("cell ID")
}

pub(super) fn patch(value: &str) -> PatchId {
    PatchId::new(value).expect("patch ID")
}

pub(super) struct LinkFixture {
    pub(super) hierarchy: CohortHierarchy,
    pub(super) expected_cells: ExpectedCellSet,
    pub(super) expected_patches: ExpectedPatchSet,
    pub(super) context: PatchEmbeddingContext,
    pub(super) footprints: PatchFootprintSet,
    pub(super) bindings: CellPatchLinkBindings,
}

pub(super) fn fixture() -> LinkFixture {
    fixture_with_footprints(
        PatchBoundaryPolicy::FullyContainedOnly,
        [[0, 0], [50, 0], [300, 0]],
    )
}

pub(super) fn fixture_with_footprints(
    boundary_policy: PatchBoundaryPolicy,
    origins: [[i64; 2]; 3],
) -> LinkFixture {
    let slide = SlideId::new("link-slide").expect("slide");
    let cell_ids = ["cell-a", "cell-b", "cell-c", "cell-d"].map(cell);
    let patch_ids = ["patch-a", "patch-b", "patch-c"].map(patch);
    let leaves = cell_ids.iter().cloned().map(HierarchyId::from);
    let hierarchy = slide_hierarchy(
        "link-patient",
        &slide,
        leaves.chain(patch_ids.iter().cloned().map(HierarchyId::from)),
    );
    let expected_cells =
        ExpectedCellSet::new("all_cells.v1", cell_ids.into()).expect("expected cells");
    let expected_patches = ExpectedPatchSet::new(
        &hierarchy,
        slide.clone(),
        "all_patches.v1",
        patch_ids.into(),
        BUDGET,
    )
    .expect("expected patches");
    let context = patch_context(
        &hierarchy,
        slide,
        half_micron_registry(
            "link-image-pixels",
            "link-slide-micrometers",
            "link-pixel-to-micrometer",
        ),
        [1_024, 768],
        boundary_policy,
        BUDGET,
    );
    let footprints = PatchFootprintSet::new(
        &hierarchy,
        &expected_patches,
        artifact(b"expected-patches"),
        &context,
        artifact(b"patch-context"),
        vec![
            PatchFootprint::new(patch("patch-a"), origins[0]),
            PatchFootprint::new(patch("patch-b"), origins[1]),
            PatchFootprint::new(patch("patch-c"), origins[2]),
        ],
        BUDGET,
    )
    .expect("footprints");
    let bindings = CellPatchLinkBindings::new(
        artifact(b"expected-cells"),
        artifact(b"patch-footprints"),
        artifact(b"cell-patch-producer"),
        ContentDigest::from_bytes(b"cell-patch-producer-content"),
        context.image_frame_id().clone(),
    );
    LinkFixture {
        hierarchy,
        expected_cells,
        expected_patches,
        context,
        footprints,
        bindings,
    }
}

pub(super) fn anchor(cell_id: &str, xy: [f64; 2]) -> CellPatchAnchor {
    CellPatchAnchor::new(cell(cell_id), xy).expect("finite anchor")
}
