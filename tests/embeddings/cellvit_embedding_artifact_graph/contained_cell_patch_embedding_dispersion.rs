use std::mem::size_of;

use super::declared_embedding_support as embedding_support;
use super::*;
use crate::source_records::publish_source_record;
use marklab::{
    embeddings::{
        contained_cell_patch_embedding_dispersion, contained_patch_binary_nucleus_area_contrast,
        declared_binary_group_nucleus_area_contrast, publish_cell_patch_assignment_table_arrow,
        publish_cell_patch_edge_table_arrow, publish_patch_footprint_set_arrow,
        verify_cell_patch_assignment_table_arrow_from_store,
        verify_cell_patch_edge_table_arrow_from_store, CellPatchAnchor, CellPatchContributor,
        CellPatchLink, CellPatchLinkBindings, CellPatchLinkProducer,
        ContainedCellPatchEmbeddingDispersionError, ContainedCellPatchEmbeddingDispersionStatus,
        ContainedPatchBinaryNucleusAreaContrastError,
        ContainedPatchBinaryNucleusAreaContrastStatus, DeclaredBinaryGroupNucleusAreaContrastError,
        DeclaredCellPatchAssignment, ExpectedPatchSet, PatchEmbeddingContext, PatchFootprint,
        PatchFootprintSet, VerifiedCellPatchInputArtifactGraph, VerifiedCellPatchLinkArtifact,
    },
    marks::{
        BinaryMarkDeclaration, DeclaredScalarInputError, DeclaredScalarPatternInput,
        NucleusAreaUm2MarkDeclaration, ScalarMarkId,
    },
    workflow::{ArtifactDraft, MarklabProject},
    MeasurementStatus, PatchId, Pattern,
};

const DIMENSION: u32 = 1_280;
const ASSIGNMENT_COUNT: usize = 3;
const EDGE_COUNT: usize = 4;
const COMPONENT_OPERATIONS: u64 = 3 * EDGE_COUNT as u64 * DIMENSION as u64;
const WORKING_BYTES: usize =
    EDGE_COUNT * size_of::<usize>() + DIMENSION as usize * size_of::<f64>();
const DOMAIN_BUDGET: usize = 8 * 1024 * 1024;

fn embedding_budgets() -> EmbeddingColumnarBudgets {
    EmbeddingColumnarBudgets::new(
        32 * 1024 * 1024,
        32 * 1024 * 1024,
        32 * 1024 * 1024,
        32 * 1024 * 1024,
    )
}

fn verified_embedding(
    rows: Vec<(CellId, EmbeddingStatus, Option<Vec<f32>>)>,
) -> (Fixture, CellEmbeddingTable, CellEmbeddingArtifact) {
    let (cell_ids, rows) = rows
        .into_iter()
        .map(|(cell_id, status, vector)| (cell_id, (status, vector)))
        .unzip::<_, _, Vec<_>, Vec<_>>();
    embedding_support::verified_embedding(&cell_ids, DIMENSION, rows)
}

fn canonical_cells() -> Vec<CellId> {
    vec![cell("cell-a"), cell("cell-b"), cell("cell-c")]
}

fn available_rows() -> Vec<(CellId, EmbeddingStatus, Option<Vec<f32>>)> {
    canonical_cells()
        .into_iter()
        .zip([0.0, 2.0, 4.0])
        .map(|(cell_id, level)| (cell_id, EmbeddingStatus::Present, Some(level_vector(level))))
        .collect()
}

fn level_vector(level: f32) -> Vec<f32> {
    (0..DIMENSION)
        .map(|component| {
            if component.is_multiple_of(2) {
                level
            } else {
                0.0
            }
        })
        .collect()
}

struct LinkFixture {
    hierarchy: CohortHierarchy,
    expected_patches: ExpectedPatchSet,
    context: PatchEmbeddingContext,
    footprints: PatchFootprintSet,
    producer: CellPatchLinkProducer,
    producer_record: ArtifactRecord,
    catalog: ArtifactCatalog,
    bindings: CellPatchLinkBindings,
    link: CellPatchLink,
    graph: Option<VerifiedCellPatchInputArtifactGraph>,
    receipt: Option<VerifiedCellPatchLinkArtifact>,
}

impl LinkFixture {
    fn graph(&self) -> VerifiedCellPatchInputArtifactGraph {
        self.graph.expect("initialized graph")
    }

    fn receipt(&self) -> VerifiedCellPatchLinkArtifact {
        self.receipt.expect("initialized receipt")
    }
}

fn link_hierarchy(cells: &[CellId], patches: &[PatchId], slide_id: &SlideId) -> CohortHierarchy {
    let leaves = cells.iter().cloned().map(HierarchyId::from);
    slide_hierarchy(
        "contained-dispersion-patient",
        slide_id,
        leaves.chain(patches.iter().cloned().map(HierarchyId::from)),
    )
}

fn derive_contained_link(
    fixture: &LinkFixture,
    expected_cells: &ExpectedCellSet,
    bindings: &CellPatchLinkBindings,
    anchors: Vec<CellPatchAnchor>,
) -> CellPatchLink {
    CellPatchLink::derive_contained_shared(
        &fixture.hierarchy,
        expected_cells,
        &fixture.expected_patches,
        &fixture.context,
        &fixture.footprints,
        bindings,
        anchors,
        DOMAIN_BUDGET,
        DOMAIN_BUDGET,
        DOMAIN_BUDGET,
    )
    .expect("contained cell-patch link")
}

fn verify_link_graph(
    embedding: &Fixture,
    fixture: &LinkFixture,
    expected_cells: &ExpectedCellSet,
    link: &CellPatchLink,
) -> VerifiedCellPatchInputArtifactGraph {
    fixture
        .producer
        .validate_cell_patch_input_artifact_graph(
            fixture.producer_record.id(),
            expected_cells,
            &fixture.expected_patches,
            &fixture.context,
            &fixture.footprints,
            link,
            &fixture.catalog,
            &embedding.store,
            embedding_budgets(),
        )
        .expect("verified cell-patch graph")
}

fn verify_link_receipt(
    embedding: &Fixture,
    link: &CellPatchLink,
    graph: VerifiedCellPatchInputArtifactGraph,
) -> VerifiedCellPatchLinkArtifact {
    let assignment_record =
        publish_cell_patch_assignment_table_arrow(&embedding.store, link, embedding_budgets())
            .expect("publish assignment table")
            .into_record();
    let edge_record =
        publish_cell_patch_edge_table_arrow(&embedding.store, link, embedding_budgets())
            .expect("publish edge table")
            .into_record();
    let assignment = verify_cell_patch_assignment_table_arrow_from_store(
        &embedding.store,
        &assignment_record,
        link,
        graph,
        embedding_budgets(),
    )
    .expect("verified assignment table");
    let edge = verify_cell_patch_edge_table_arrow_from_store(
        &embedding.store,
        &edge_record,
        link,
        graph,
        embedding_budgets(),
    )
    .expect("verified edge table");
    VerifiedCellPatchLinkArtifact::from_verified_halves(assignment, edge)
        .expect("paired cell-patch receipt")
}

fn link_fixture(embedding: &Fixture) -> LinkFixture {
    let cells = embedding.expected.cells();
    let patches = [
        PatchId::new("patch-a").expect("patch ID"),
        PatchId::new("patch-b").expect("patch ID"),
    ];
    let slide_id = SlideId::new("contained-dispersion-slide").expect("slide ID");
    let hierarchy = link_hierarchy(cells, &patches, &slide_id);
    let expected_patches = ExpectedPatchSet::new(
        &hierarchy,
        slide_id.clone(),
        "all_patches.v1",
        patches.to_vec(),
        DOMAIN_BUDGET,
    )
    .expect("expected patches");
    let expected_patch_record = publish_source_record(
        &embedding.store,
        "marklab.expected_patch_set",
        "application/vnd.marklab.expected-patch-set.v1+json",
        &expected_patches
            .to_canonical_json()
            .expect("expected-patch JSON"),
        Vec::new(),
    );
    let context = patch_context(
        &hierarchy,
        slide_id,
        half_micron_registry(
            "contained-dispersion-image-pixels",
            "contained-dispersion-slide-micrometers",
            "contained-dispersion-pixel-to-micrometer",
        ),
        [640, 256],
        PatchBoundaryPolicy::FullyContainedOnly,
        DOMAIN_BUDGET,
    );
    let context_record = publish_source_record(
        &embedding.store,
        "marklab.patch_embedding_context",
        "application/vnd.marklab.patch-embedding-context.v1+json",
        &context.to_canonical_json().expect("context JSON"),
        Vec::new(),
    );
    let footprints = PatchFootprintSet::new(
        &hierarchy,
        &expected_patches,
        expected_patch_record.id(),
        &context,
        context_record.id(),
        vec![
            PatchFootprint::new(patches[0].clone(), [0, 0]),
            PatchFootprint::new(patches[1].clone(), [192, 0]),
        ],
        DOMAIN_BUDGET,
    )
    .expect("patch footprints");
    let footprint_record = publish_patch_footprint_set_arrow(
        &embedding.store,
        &expected_patches,
        &context,
        &footprints,
        embedding_budgets(),
    )
    .expect("publish footprints")
    .into_record();
    let source_coordinates = publish_source_record(
        &embedding.store,
        "marklab.cell_anchor_source_coordinates",
        "application/vnd.marklab.cell-anchor-source-coordinates.v1+binary",
        b"opaque-contained-dispersion-cell-anchors",
        Vec::new(),
    );
    let run_config = publish_source_record(
        &embedding.store,
        "marklab.embedding_run_config",
        "application/json",
        b"contained-dispersion-run-config",
        Vec::new(),
    );
    let environment = publish_source_record(
        &embedding.store,
        "marklab.execution_environment",
        "application/json",
        b"contained-dispersion-environment",
        Vec::new(),
    );
    let converter = publish_source_record(
        &embedding.store,
        "marklab.converter_manifest",
        "application/json",
        b"contained-dispersion-converter",
        Vec::new(),
    );
    let producer = CellPatchLinkProducer::contained_shared(
        "1.0.0",
        source_coordinates.id(),
        run_config.id(),
        environment.id(),
        converter.id(),
        DOMAIN_BUDGET,
    )
    .expect("cell-patch producer");
    let producer_record = publish_source_record(
        &embedding.store,
        "marklab.cell_patch_link_producer",
        "application/vnd.marklab.cell-patch-link-producer.v1+json",
        &producer.to_canonical_json().expect("producer JSON"),
        producer.direct_dependencies().collect(),
    );
    let expected_record = record_with_schema(embedding, "marklab.cell_embedding_expected_cells");
    let bindings = CellPatchLinkBindings::new(
        expected_record.id(),
        footprint_record.id(),
        producer_record.id(),
        producer_record.content().digest(),
        context.image_frame_id().clone(),
    );
    let link = CellPatchLink::derive_contained_shared(
        &hierarchy,
        &embedding.expected,
        &expected_patches,
        &context,
        &footprints,
        &bindings,
        vec![
            CellPatchAnchor::new(cells[0].clone(), [10.0, 10.0]).expect("anchor"),
            CellPatchAnchor::new(cells[1].clone(), [200.0, 10.0]).expect("anchor"),
            CellPatchAnchor::new(cells[2].clone(), [400.0, 10.0]).expect("anchor"),
        ],
        DOMAIN_BUDGET,
        DOMAIN_BUDGET,
        DOMAIN_BUDGET,
    )
    .expect("contained link");
    assert_eq!(link.assignment_count(), ASSIGNMENT_COUNT);
    assert_eq!(link.edge_count(), EDGE_COUNT);
    let catalog = ArtifactCatalog::from_records(
        embedding
            .catalog
            .iter()
            .map(|(_id, record)| record.clone())
            .chain([
                expected_patch_record,
                context_record,
                footprint_record,
                source_coordinates,
                run_config,
                environment,
                converter,
                producer_record.clone(),
            ]),
    )
    .expect("combined catalog");
    let mut shell = LinkFixture {
        hierarchy,
        expected_patches,
        context,
        footprints,
        producer,
        producer_record,
        catalog,
        bindings,
        link,
        graph: None,
        receipt: None,
    };
    let graph = verify_link_graph(embedding, &shell, &embedding.expected, &shell.link);
    let receipt = verify_link_receipt(embedding, &shell.link, graph);
    shell.graph = Some(graph);
    shell.receipt = Some(receipt);
    shell
}

#[path = "contained_cell_patch_embedding_dispersion/embedding_dispersion.rs"]
mod embedding_dispersion;
#[path = "contained_cell_patch_embedding_dispersion/nucleus_area.rs"]
mod nucleus_area;
