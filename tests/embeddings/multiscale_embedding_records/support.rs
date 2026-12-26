pub(super) use std::{mem::size_of, mem::size_of_val, str::FromStr};

pub(super) use marklab::{
    embeddings::{
        CellPatchAssignmentMode, CellPatchLinkProducer, EmbeddingEntityKind, EmbeddingStatus,
        ExpectedPatchSet, MultiscaleArtifactBinding, MultiscaleDirectPatchInputArtifacts,
        MultiscaleDirectPatchModelProvenance, MultiscaleEmbeddingDerivationContract,
        MultiscaleEmbeddingError, MultiscaleEmbeddingExecutionProvenance,
        MultiscaleEmbeddingProvenance, MultiscaleEmbeddingProvenanceVariant,
        MultiscaleEmbeddingSupport, MultiscaleEmbeddingSupportVariant,
        PatchEmbeddingInputNormalization, PatchEmbeddingSourceRowLink,
        PatchEmbeddingSourceRowLinkEntry, PatchIdentityMap, PatchIdentityMapEntry,
        PatchNormalizationDecimal, PatchRegionAssessment, PatchSourceEntityEntry,
        PatchSourceEntitySet,
    },
    workflow::{ArtifactId, ContentDigest},
    HierarchyId, PatchId, SlideId,
};

pub(super) use crate::patch_region_link_support::declarations as region_declarations;
use crate::{patch_region_link_support, slide_domain::slide_hierarchy};

pub(super) const BUDGET: usize = 1 << 20;

pub(super) fn artifact(label: &[u8]) -> ArtifactId {
    ArtifactId::from_str(&ContentDigest::from_bytes(label).to_string()).expect("artifact ID")
}

pub(super) fn binding(label: &[u8]) -> MultiscaleArtifactBinding {
    MultiscaleArtifactBinding::new(artifact(label), ContentDigest::from_bytes(label))
}

pub(super) fn sorted_artifacts(values: impl IntoIterator<Item = ArtifactId>) -> Vec<ArtifactId> {
    let mut values: Vec<_> = values.into_iter().collect();
    values.sort_unstable();
    values
}

pub(super) fn patch(value: &str) -> PatchId {
    PatchId::new(value).expect("patch ID")
}

pub(super) struct Fixture {
    pub(super) expected: ExpectedPatchSet,
    pub(super) source_entities: PatchSourceEntitySet,
    pub(super) identity_map: PatchIdentityMap,
}

pub(super) fn fixture() -> Fixture {
    let slide = SlideId::new("records-slide").expect("slide");
    let patch_ids = ["patch-a", "patch-b", "patch-c", "patch-d"].map(patch);
    let hierarchy = slide_hierarchy("records-patient", &slide, patch_ids.iter().cloned());
    let expected = ExpectedPatchSet::new(
        &hierarchy,
        slide,
        "all_source_patches.v1",
        patch_ids.into(),
        BUDGET,
    )
    .expect("expected patches");
    let source_entities = PatchSourceEntitySet::new(
        "synthetic_patch_profile.v1",
        vec![
            PatchSourceEntityEntry::new("source-a", 2).expect("source a"),
            PatchSourceEntityEntry::new("source-b", 0).expect("source b"),
            PatchSourceEntityEntry::new("source-c", 3).expect("source c"),
            PatchSourceEntityEntry::new("source-d", 1).expect("source d"),
        ],
        BUDGET,
    )
    .expect("source entities");
    let identity_map = PatchIdentityMap::new(
        &source_entities,
        artifact(b"source-entities"),
        &expected,
        artifact(b"expected-patches"),
        vec![
            PatchIdentityMapEntry::new("source-a", patch("patch-c")).expect("map a"),
            PatchIdentityMapEntry::new("source-b", patch("patch-a")).expect("map b"),
            PatchIdentityMapEntry::new("source-c", patch("patch-d")).expect("map c"),
            PatchIdentityMapEntry::new("source-d", patch("patch-b")).expect("map d"),
        ],
        BUDGET,
    )
    .expect("identity map");
    Fixture {
        expected,
        source_entities,
        identity_map,
    }
}

pub(super) fn row_link(fixture: &Fixture) -> PatchEmbeddingSourceRowLink {
    PatchEmbeddingSourceRowLink::new(
        &fixture.source_entities,
        artifact(b"source-entities"),
        artifact(b"source-vectors"),
        &fixture.expected,
        artifact(b"expected-patches"),
        &fixture.identity_map,
        artifact(b"identity-map"),
        artifact(b"converter"),
        vec![
            PatchEmbeddingSourceRowLinkEntry::present(patch("patch-a"), 0, 1),
            PatchEmbeddingSourceRowLinkEntry::missing_vector(patch("patch-b"), 1),
            PatchEmbeddingSourceRowLinkEntry::qc_rejected(patch("patch-c"), 2, 0),
            PatchEmbeddingSourceRowLinkEntry::extraction_failed(patch("patch-d"), 3),
        ],
        BUDGET,
    )
    .expect("source row link")
}

pub(super) fn normalization() -> PatchEmbeddingInputNormalization {
    let decimal = |value| PatchNormalizationDecimal::new(value).expect("decimal");
    PatchEmbeddingInputNormalization::he_srgb(
        [decimal("0.485"), decimal("0.456"), decimal("0.406")],
        [decimal("0.229"), decimal("0.224"), decimal("0.225")],
        BUDGET,
    )
    .expect("normalization")
}

pub(super) fn region_record_fixture() -> patch_region_link_support::Fixture {
    patch_region_link_support::fixture_with_prefix("region-record")
}
