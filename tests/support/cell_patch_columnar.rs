use std::str::FromStr;

use marklab::{
    embeddings::{
        CellPatchAnchor, CellPatchContributor, CellPatchLink, CellPatchLinkBindings,
        DeclaredCellPatchAssignment, ExpectedCellSet, ExpectedPatchSet, PatchBoundaryPolicy,
        PatchEmbeddingContext, PatchFootprint, PatchFootprintSet,
    },
    workflow::{ArtifactId, ContentDigest},
    CellId, CohortHierarchy, CoordinateFrameId, HierarchyId, PatchId, SlideId,
};

use crate::slide_domain::{half_micron_registry, patch_context, slide_hierarchy};

const DOMAIN_BUDGET: usize = 256 * 1024 * 1024;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum CellPatchFixtureMode {
    Contained,
    Interpolation,
}

#[allow(dead_code)]
pub(crate) struct CellPatchFixture {
    pub(crate) link: CellPatchLink,
    pub(crate) hierarchy: CohortHierarchy,
    pub(crate) expected_cells: ExpectedCellSet,
    pub(crate) expected_patches: ExpectedPatchSet,
    pub(crate) context: PatchEmbeddingContext,
    pub(crate) footprints: PatchFootprintSet,
    pub(crate) bindings: CellPatchLinkBindings,
}

fn artifact(label: &[u8]) -> ArtifactId {
    ArtifactId::from_str(&ContentDigest::from_bytes(label).to_string()).expect("artifact ID")
}

pub(crate) fn cell_patch_fixture(mode: CellPatchFixtureMode) -> CellPatchFixture {
    let slide_id = SlideId::new("physical-slide").expect("slide ID");
    let cells = (0..3)
        .map(|index| CellId::new(format!("cell-{index:08}")).expect("cell ID"))
        .collect::<Vec<_>>();
    let patches = (0..3)
        .map(|index| PatchId::new(format!("patch-{index:08}")).expect("patch ID"))
        .collect::<Vec<_>>();
    let hierarchy = slide_hierarchy("physical-patient", &slide_id, leaves(&cells, &patches));
    let expected_cells =
        ExpectedCellSet::new("all_cells.v1", cells.clone()).expect("expected cells");
    let expected_patches = ExpectedPatchSet::new(
        &hierarchy,
        slide_id.clone(),
        "all_patches.v1",
        patches.clone(),
        DOMAIN_BUDGET,
    )
    .expect("expected patches");
    let context = context(&hierarchy, slide_id);
    let footprints = PatchFootprintSet::new(
        &hierarchy,
        &expected_patches,
        artifact(b"cell-patch-physical-expected-patches"),
        &context,
        artifact(b"cell-patch-physical-context"),
        patches
            .iter()
            .cloned()
            .zip([0, 192, 384])
            .map(|(patch, origin_x)| PatchFootprint::new(patch, [origin_x, 0]))
            .collect(),
        DOMAIN_BUDGET,
    )
    .expect("footprints");
    let bindings = CellPatchLinkBindings::new(
        artifact(b"cell-patch-physical-expected-cells"),
        artifact(b"cell-patch-physical-footprints"),
        artifact(b"cell-patch-physical-producer"),
        ContentDigest::from_bytes(b"cell-patch-physical-producer-content"),
        CoordinateFrameId::new("physical-image-pixels").expect("image frame ID"),
    );
    let link = match mode {
        CellPatchFixtureMode::Contained => CellPatchLink::derive_contained_shared(
            &hierarchy,
            &expected_cells,
            &expected_patches,
            &context,
            &footprints,
            &bindings,
            vec![
                CellPatchAnchor::new(cells[0].clone(), [200.0, 10.0]).expect("anchor"),
                CellPatchAnchor::new(cells[1].clone(), [10.0, 10.0]).expect("anchor"),
                CellPatchAnchor::new(cells[2].clone(), [1_000.0, 10.0]).expect("anchor"),
            ],
            DOMAIN_BUDGET,
            DOMAIN_BUDGET,
            DOMAIN_BUDGET,
        ),
        CellPatchFixtureMode::Interpolation => CellPatchLink::from_declared_weighted_interpolation(
            &hierarchy,
            &expected_cells,
            &expected_patches,
            &context,
            &footprints,
            &bindings,
            vec![
                DeclaredCellPatchAssignment::new(
                    CellPatchAnchor::new(cells[0].clone(), [200.0, 10.0]).expect("anchor"),
                    vec![
                        CellPatchContributor::new(patches[0].clone(), 1, 2).expect("contributor"),
                        CellPatchContributor::new(patches[1].clone(), 1, 2).expect("contributor"),
                    ],
                ),
                DeclaredCellPatchAssignment::new(
                    CellPatchAnchor::new(cells[1].clone(), [10.0, 10.0]).expect("anchor"),
                    vec![CellPatchContributor::new(patches[2].clone(), 1, 1).expect("contributor")],
                ),
                DeclaredCellPatchAssignment::new(
                    CellPatchAnchor::new(cells[2].clone(), [1_000.0, 10.0]).expect("anchor"),
                    Vec::new(),
                ),
            ],
            DOMAIN_BUDGET,
            DOMAIN_BUDGET,
        ),
    }
    .expect("cell-patch link");
    CellPatchFixture {
        link,
        hierarchy,
        expected_cells,
        expected_patches,
        context,
        footprints,
        bindings,
    }
}

#[allow(dead_code)]
pub(crate) fn interpolation_scale_fixture(row_count: usize) -> CellPatchFixture {
    assert!(row_count > 0);
    let slide_id = SlideId::new("scale-slide").expect("slide ID");
    let cells = (0..row_count)
        .map(|index| CellId::new(format!("cell-{index:08}")).expect("cell ID"))
        .collect::<Vec<_>>();
    let patches = (0..row_count)
        .map(|index| PatchId::new(format!("patch-{index:08}")).expect("patch ID"))
        .collect::<Vec<_>>();
    let hierarchy = slide_hierarchy("scale-patient", &slide_id, leaves(&cells, &patches));
    let expected_cells =
        ExpectedCellSet::new("all_scale_cells.v1", cells.clone()).expect("expected cells");
    let expected_patches = ExpectedPatchSet::new(
        &hierarchy,
        slide_id.clone(),
        "all_scale_patches.v1",
        patches.clone(),
        DOMAIN_BUDGET,
    )
    .expect("expected patches");
    let source_width = row_count
        .checked_mul(224)
        .and_then(|value| u64::try_from(value).ok())
        .expect("source width");
    let context = context_with_source_width(&hierarchy, slide_id, source_width);
    let footprints = PatchFootprintSet::new(
        &hierarchy,
        &expected_patches,
        artifact(b"cell-patch-scale-expected-patches"),
        &context,
        artifact(b"cell-patch-scale-context"),
        patches
            .iter()
            .enumerate()
            .map(|(index, patch)| {
                PatchFootprint::new(
                    patch.clone(),
                    [i64::try_from(index * 224).expect("patch origin"), 0],
                )
            })
            .collect(),
        DOMAIN_BUDGET,
    )
    .expect("footprints");
    let bindings = CellPatchLinkBindings::new(
        artifact(b"cell-patch-scale-expected-cells"),
        artifact(b"cell-patch-scale-footprints"),
        artifact(b"cell-patch-scale-producer"),
        ContentDigest::from_bytes(b"cell-patch-scale-producer-content"),
        CoordinateFrameId::new("physical-image-pixels").expect("image frame ID"),
    );
    let declarations = cells
        .iter()
        .zip(&patches)
        .enumerate()
        .map(|(index, (cell, patch))| {
            DeclaredCellPatchAssignment::new(
                CellPatchAnchor::new(cell.clone(), [index as f64 * 224.0 + 10.0, 10.0])
                    .expect("anchor"),
                vec![CellPatchContributor::new(patch.clone(), 1, 1).expect("contributor")],
            )
        })
        .collect();
    let link = CellPatchLink::from_declared_weighted_interpolation(
        &hierarchy,
        &expected_cells,
        &expected_patches,
        &context,
        &footprints,
        &bindings,
        declarations,
        DOMAIN_BUDGET,
        DOMAIN_BUDGET,
    )
    .expect("cell-patch scale link");
    CellPatchFixture {
        link,
        hierarchy,
        expected_cells,
        expected_patches,
        context,
        footprints,
        bindings,
    }
}

fn leaves<'a>(
    cells: &'a [CellId],
    patches: &'a [PatchId],
) -> impl Iterator<Item = HierarchyId> + 'a {
    let cells = cells.iter().cloned().map(HierarchyId::from);
    cells.chain(patches.iter().cloned().map(HierarchyId::from))
}

fn context(hierarchy: &CohortHierarchy, slide_id: SlideId) -> PatchEmbeddingContext {
    context_with_source_width(hierarchy, slide_id, 608)
}

fn context_with_source_width(
    hierarchy: &CohortHierarchy,
    slide_id: SlideId,
    source_width: u64,
) -> PatchEmbeddingContext {
    patch_context(
        hierarchy,
        slide_id,
        half_micron_registry(
            "physical-image-pixels",
            "physical-slide-micrometers",
            "physical-pixel-to-micrometer",
        ),
        [source_width, 224],
        PatchBoundaryPolicy::FullyContainedOnly,
        DOMAIN_BUDGET,
    )
}
