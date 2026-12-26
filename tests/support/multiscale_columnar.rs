use std::str::FromStr;

use marklab::{
    embeddings::{
        ExpectedPatchSet, PatchBoundaryPolicy, PatchEmbeddingContext, PatchFootprint,
        PatchFootprintSet, PatchOverlapGraph,
    },
    workflow::{ArtifactId, ContentDigest},
    PatchId, SlideId,
};

#[path = "columnar_writers.rs"]
pub(crate) mod columnar_writers;
#[path = "slide_domain.rs"]
pub(crate) mod slide_domain;

use slide_domain::{half_micron_registry, patch_context, slide_hierarchy};

const DOMAIN_BUDGET: usize = 256 * 1024 * 1024;

pub(crate) struct SpatialFixture {
    pub(crate) expected: ExpectedPatchSet,
    pub(crate) expected_artifact_id: ArtifactId,
    pub(crate) context: PatchEmbeddingContext,
    pub(crate) context_artifact_id: ArtifactId,
    pub(crate) footprints: PatchFootprintSet,
    pub(crate) overlap: PatchOverlapGraph,
}

pub(crate) fn artifact(label: &[u8]) -> ArtifactId {
    ArtifactId::from_str(&ContentDigest::from_bytes(label).to_string()).expect("artifact ID")
}

pub(crate) fn fixture(row_count: usize) -> SpatialFixture {
    let origins = (0..row_count)
        .map(|index| i64::try_from(index).expect("index") * 192)
        .collect();
    fixture_with_origins(origins, PatchBoundaryPolicy::FullyContainedOnly)
}

pub(crate) fn reflecting_fixture() -> SpatialFixture {
    fixture_with_origins(vec![-32, 160], PatchBoundaryPolicy::Reflect)
}

fn fixture_with_origins(origins: Vec<i64>, boundary_policy: PatchBoundaryPolicy) -> SpatialFixture {
    let row_count = origins.len();
    let slide_id = SlideId::new("physical-slide").expect("slide ID");
    let patch_ids = (0..row_count)
        .map(|index| PatchId::new(format!("patch-{index:08}")).expect("patch ID"))
        .collect::<Vec<_>>();
    let hierarchy = slide_hierarchy("physical-patient", &slide_id, patch_ids.iter().cloned());

    let expected_artifact_id = artifact(b"physical-expected-patches");
    let expected = ExpectedPatchSet::new(
        &hierarchy,
        slide_id.clone(),
        "all_patches.v1",
        patch_ids.clone(),
        DOMAIN_BUDGET,
    )
    .expect("expected patches");
    let context_artifact_id = artifact(b"physical-patch-context");
    let source_width = origins
        .iter()
        .try_fold(224_i64, |maximum, origin| {
            origin
                .checked_add(224)
                .map(|end| maximum.max(end))
                .ok_or("source width overflow")
        })
        .and_then(|width| u64::try_from(width).map_err(|_| "negative source width"))
        .expect("source image width");
    let context = patch_context(
        &hierarchy,
        slide_id,
        half_micron_registry(
            "physical-image-pixels",
            "physical-slide-micrometers",
            "physical-pixel-to-micrometer",
        ),
        [source_width, 224],
        boundary_policy,
        DOMAIN_BUDGET,
    );
    let footprint_rows = patch_ids
        .into_iter()
        .zip(origins)
        .map(|(patch_id, origin_x)| PatchFootprint::new(patch_id, [origin_x, 0]))
        .collect();
    let footprints = PatchFootprintSet::new(
        &hierarchy,
        &expected,
        expected_artifact_id,
        &context,
        context_artifact_id,
        footprint_rows,
        DOMAIN_BUDGET,
    )
    .expect("footprints");
    let footprint_artifact_id = artifact(b"physical-patch-footprints");
    let overlap = PatchOverlapGraph::derive(
        &expected,
        &context,
        &footprints,
        footprint_artifact_id,
        DOMAIN_BUDGET,
        DOMAIN_BUDGET,
    )
    .expect("overlap graph");
    SpatialFixture {
        expected,
        expected_artifact_id,
        context,
        context_artifact_id,
        footprints,
        overlap,
    }
}
