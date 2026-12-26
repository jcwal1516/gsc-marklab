use std::str::FromStr;

use marklab::{
    embeddings::{
        ExpectedPatchSet, ExpectedRegionSet, PatchBoundaryPolicy, PatchFootprint,
        PatchFootprintSet, PatchRegionAssessment, PatchRegionAssessmentBindings,
        PatchRegionDeclaration, PatchRegionLink,
    },
    workflow::{ArtifactId, ContentDigest},
    HierarchyId, PatchId, RegionId, SlideId,
};

use crate::slide_domain::{half_micron_registry, patch_context, slide_hierarchy};

const DOMAIN_BUDGET: usize = 512 * 1024 * 1024;

fn artifact(label: &[u8]) -> ArtifactId {
    ArtifactId::from_str(&ContentDigest::from_bytes(label).to_string()).expect("artifact ID")
}

pub(crate) fn patch_region_scale_link(row_count: usize) -> PatchRegionLink {
    let slide_id = SlideId::new("scale-slide").expect("slide ID");
    let patches = (0..row_count)
        .map(|index| PatchId::new(format!("patch-{index:08}")).expect("patch ID"))
        .collect::<Vec<_>>();
    let region = RegionId::new("region-00000000").expect("region ID");
    let leaves = patches.iter().cloned().map(HierarchyId::from);
    let hierarchy = slide_hierarchy(
        "scale-patient",
        &slide_id,
        leaves.chain([HierarchyId::from(region.clone())]),
    );
    let expected_patches = ExpectedPatchSet::new(
        &hierarchy,
        slide_id.clone(),
        "all_scale_patches.v1",
        patches.clone(),
        DOMAIN_BUDGET,
    )
    .expect("expected patches");
    let expected_regions = ExpectedRegionSet::new(
        &hierarchy,
        slide_id.clone(),
        "all_scale_regions.v1",
        vec![region.clone()],
        DOMAIN_BUDGET,
    )
    .expect("expected regions");
    let source_width = row_count
        .checked_mul(224)
        .and_then(|value| u64::try_from(value).ok())
        .expect("source width");
    let context = patch_context(
        &hierarchy,
        slide_id,
        half_micron_registry(
            "scale-image-pixels",
            "scale-slide-micrometers",
            "scale-pixel-to-micrometer",
        ),
        [source_width.max(224), 224],
        PatchBoundaryPolicy::FullyContainedOnly,
        DOMAIN_BUDGET,
    );
    let footprints = PatchFootprintSet::new(
        &hierarchy,
        &expected_patches,
        artifact(b"scale-expected-patches"),
        &context,
        artifact(b"scale-patch-context"),
        patches
            .iter()
            .enumerate()
            .map(|(index, patch)| {
                PatchFootprint::new(
                    patch.clone(),
                    [
                        i64::try_from(index.checked_mul(224).expect("origin")).expect("origin"),
                        0,
                    ],
                )
            })
            .collect(),
        DOMAIN_BUDGET,
    )
    .expect("footprints");
    let bindings = PatchRegionAssessmentBindings::new(
        artifact(b"scale-expected-regions"),
        artifact(b"scale-patch-footprints"),
        artifact(b"scale-patch-region-converter"),
        ContentDigest::from_bytes(b"scale-patch-region-converter-content"),
    );
    let assessment = PatchRegionAssessment::new(
        &expected_patches,
        &expected_regions,
        &context,
        &footprints,
        &bindings,
        patches
            .iter()
            .cloned()
            .map(|patch| PatchRegionDeclaration::fully_contained(patch, region.clone()))
            .collect(),
        DOMAIN_BUDGET,
        DOMAIN_BUDGET,
    )
    .expect("assessment");
    let assessment_bytes = assessment.to_canonical_json().expect("assessment bytes");
    PatchRegionLink::from_exhaustive_assessment(
        &assessment,
        artifact(b"scale-patch-region-assessment"),
        ContentDigest::from_bytes(&assessment_bytes),
        DOMAIN_BUDGET,
        DOMAIN_BUDGET,
    )
    .expect("patch-region link")
}
