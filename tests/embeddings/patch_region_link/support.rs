pub(super) use std::{mem::size_of, str::FromStr};

pub(super) use marklab::{
    embeddings::{
        ExpectedPatchSet, ExpectedRegionSet, MultiscaleEmbeddingError, PatchBoundaryPolicy,
        PatchEmbeddingContext, PatchFootprint, PatchFootprintSet, PatchRegionAssessment,
        PatchRegionAssessmentBindings, PatchRegionDeclaration, PatchRegionLink,
        PatchRegionRelation,
    },
    workflow::{ArtifactId, ContentDigest},
    CohortHierarchy, PatchId, RegionId, SlideId,
};

use marklab::HierarchyId;

use crate::slide_domain::{half_micron_registry, patch_context, slide_hierarchy};

pub(super) const BUDGET: usize = 1 << 20;

pub(super) fn artifact(label: &[u8]) -> ArtifactId {
    ArtifactId::from_str(&ContentDigest::from_bytes(label).to_string()).expect("artifact ID")
}

pub(super) fn patch(value: &str) -> PatchId {
    PatchId::new(value).expect("patch ID")
}

pub(super) fn region(value: &str) -> RegionId {
    RegionId::new(value).expect("region ID")
}

pub(super) struct Fixture {
    pub(super) hierarchy: CohortHierarchy,
    pub(super) expected_patches: ExpectedPatchSet,
    pub(super) expected_regions: ExpectedRegionSet,
    pub(super) context: PatchEmbeddingContext,
    pub(super) footprints: PatchFootprintSet,
    pub(super) bindings: PatchRegionAssessmentBindings,
}

pub(super) fn fixture() -> Fixture {
    fixture_with_prefix("region-link")
}

pub(super) fn fixture_with_prefix(prefix: &str) -> Fixture {
    let slide = SlideId::new(format!("{prefix}-slide")).expect("slide");
    let patch_ids = ["patch-a", "patch-b"].map(patch);
    let region_ids = ["region-a", "region-b"].map(region);
    let leaves = patch_ids.iter().cloned().map(HierarchyId::from);
    let hierarchy = slide_hierarchy(
        &format!("{prefix}-patient"),
        &slide,
        leaves.chain(region_ids.iter().cloned().map(HierarchyId::from)),
    );
    let expected_patches = ExpectedPatchSet::new(
        &hierarchy,
        slide.clone(),
        "all_patches.v1",
        patch_ids.into(),
        BUDGET,
    )
    .expect("expected patches");
    let expected_regions = ExpectedRegionSet::new(
        &hierarchy,
        slide.clone(),
        "all_regions.v1",
        region_ids.into(),
        BUDGET,
    )
    .expect("expected regions");
    let context = patch_context(
        &hierarchy,
        slide,
        half_micron_registry(
            &format!("{prefix}-image"),
            &format!("{prefix}-physical"),
            &format!("{prefix}-transform"),
        ),
        [1_024, 768],
        PatchBoundaryPolicy::FullyContainedOnly,
        BUDGET,
    );
    let footprints = PatchFootprintSet::new(
        &hierarchy,
        &expected_patches,
        artifact(b"expected-patches"),
        &context,
        artifact(b"patch-context"),
        vec![
            PatchFootprint::new(patch("patch-a"), [0, 0]),
            PatchFootprint::new(patch("patch-b"), [200, 0]),
        ],
        BUDGET,
    )
    .expect("footprints");
    let bindings = PatchRegionAssessmentBindings::new(
        artifact(b"expected-regions"),
        artifact(b"patch-footprints"),
        artifact(b"patch-region-converter"),
        ContentDigest::from_bytes(b"patch-region-converter-content"),
    );
    Fixture {
        hierarchy,
        expected_patches,
        expected_regions,
        context,
        footprints,
        bindings,
    }
}

pub(super) fn declarations() -> Vec<PatchRegionDeclaration> {
    vec![
        PatchRegionDeclaration::fully_contained(patch("patch-a"), region("region-a")),
        PatchRegionDeclaration::partial_overlap(patch("patch-a"), region("region-b"), 1, 4)
            .expect("quarter overlap"),
        PatchRegionDeclaration::partial_overlap(patch("patch-b"), region("region-a"), 1, 2)
            .expect("half overlap"),
    ]
}

#[cfg(feature = "parquet")]
pub(super) fn exhaustive_link(
    declarations: Vec<PatchRegionDeclaration>,
    assessment_label: &[u8],
) -> PatchRegionLink {
    let fixture = fixture();
    let assessment = PatchRegionAssessment::new(
        &fixture.expected_patches,
        &fixture.expected_regions,
        &fixture.context,
        &fixture.footprints,
        &fixture.bindings,
        declarations,
        BUDGET,
        BUDGET,
    )
    .expect("assessment");
    let assessment_bytes = assessment.to_canonical_json().expect("assessment bytes");
    PatchRegionLink::from_exhaustive_assessment(
        &assessment,
        artifact(assessment_label),
        ContentDigest::from_bytes(&assessment_bytes),
        BUDGET,
        BUDGET,
    )
    .expect("patch-region link")
}
