#![cfg(feature = "parquet")]

#[path = "support/arrow_ipc.rs"]
mod arrow_ipc;
#[path = "support/columnar_budgets.rs"]
mod columnar_budgets;
#[path = "support/parquet_file.rs"]
mod parquet_file;
#[path = "support/multiscale_columnar.rs"]
mod support;

use std::fs;

use marklab::{
    embeddings::{
        preflight_patch_footprint_set_arrow_bytes, preflight_patch_overlap_graph_arrow_bytes,
        publish_patch_footprint_set_arrow, publish_patch_overlap_graph_arrow,
        validate_patch_footprint_set_arrow_bytes, validate_patch_footprint_set_arrow_from_store,
        validate_patch_overlap_graph_arrow_bytes, validate_patch_overlap_graph_arrow_from_store,
        write_patch_footprint_set_arrow, write_patch_overlap_graph_arrow, ArrowIpcFailure,
        ColumnarError, EmbeddingColumnarBudgets, PatchOverlapGraph,
    },
    workflow::{ContentDigest, LocalArtifactStore, PublicationDisposition, StoreId, TableFormat},
};
use tempfile::TempDir;

use arrow_ipc::{
    footer_block_location, footer_bounds, message_buffer_location, message_node_location,
    record_block,
};
use columnar_budgets::{
    arrow_reader_requirements, assert_budget_edges, discovered_requirements, Requirements,
};
use support::{
    columnar_writers::{fresh_process_output, FragmentingWriter},
    fixture, reflecting_fixture,
};

fn budgets(file_bytes: u64) -> EmbeddingColumnarBudgets {
    EmbeddingColumnarBudgets::new(
        file_bytes,
        64 * 1024 * 1024,
        32 * 1024 * 1024,
        32 * 1024 * 1024,
    )
}

#[test]
fn canonical_spatial_arrow_writers_are_deterministic_and_preflight_exact_rows() {
    let fixture = fixture(3);
    let limits = budgets(8 * 1024 * 1024);
    let mut footprint_first = Vec::new();
    let footprint_summary = write_patch_footprint_set_arrow(
        &mut footprint_first,
        &fixture.expected,
        &fixture.context,
        &fixture.footprints,
        limits,
    )
    .expect("write footprint Arrow");
    let mut footprint_second = Vec::new();
    write_patch_footprint_set_arrow(
        &mut footprint_second,
        &fixture.expected,
        &fixture.context,
        &fixture.footprints,
        limits,
    )
    .expect("repeat footprint Arrow");
    assert_eq!(footprint_second, footprint_first);
    let mut fragmented = FragmentingWriter::default();
    write_patch_footprint_set_arrow(
        &mut fragmented,
        &fixture.expected,
        &fixture.context,
        &fixture.footprints,
        limits,
    )
    .expect("fragmented footprint Arrow");
    assert_eq!(fragmented.bytes, footprint_first);
    assert_eq!(footprint_summary.row_count(), 3);
    assert_eq!(
        footprint_summary.encoded_byte_len(),
        footprint_first.len() as u64
    );
    assert_eq!(
        footprint_summary.content_digest(),
        ContentDigest::from_bytes(&footprint_first)
    );
    assert_eq!(
        footprint_summary.content_digest().to_string(),
        "383c4c836d0e0d251b2870a584ee420c26fe43e8491923be4976ddf6d75efce4"
    );
    let footprint_preflight = preflight_patch_footprint_set_arrow_bytes(
        &footprint_first,
        &fixture.expected,
        &fixture.context,
        &fixture.footprints,
        limits,
    )
    .expect("preflight footprint Arrow");
    assert_eq!(footprint_preflight.row_count(), 3);
    assert_eq!(footprint_preflight.record_batch_count(), 1);

    let mut overlap_first = Vec::new();
    let overlap_summary = write_patch_overlap_graph_arrow(
        &mut overlap_first,
        &fixture.expected,
        &fixture.context,
        &fixture.footprints,
        &fixture.overlap,
        limits,
    )
    .expect("write overlap Arrow");
    let mut overlap_second = Vec::new();
    write_patch_overlap_graph_arrow(
        &mut overlap_second,
        &fixture.expected,
        &fixture.context,
        &fixture.footprints,
        &fixture.overlap,
        limits,
    )
    .expect("repeat overlap Arrow");
    assert_eq!(overlap_second, overlap_first);
    assert_eq!(overlap_summary.row_count(), 2);
    assert_eq!(
        overlap_summary.content_digest(),
        ContentDigest::from_bytes(&overlap_first)
    );
    assert_eq!(
        overlap_summary.content_digest().to_string(),
        "f2e0e250ceac30b3d29b79a30aed3bfe1f98e0ba8503b6e0b5e2ff00c214baed"
    );
    let overlap_preflight = preflight_patch_overlap_graph_arrow_bytes(
        &overlap_first,
        &fixture.expected,
        &fixture.context,
        &fixture.footprints,
        &fixture.overlap,
        limits,
    )
    .expect("preflight overlap Arrow");
    assert_eq!(overlap_preflight.row_count(), 2);
    assert_eq!(overlap_preflight.record_batch_count(), 1);
}

#[test]
fn spatial_arrow_uses_exact_empty_and_public_batch_boundaries() {
    for (rows, batches) in [(0, 0), (1, 1), (8_192, 1), (8_193, 2)] {
        let fixture = fixture(rows);
        let limits = budgets(32 * 1024 * 1024);
        let mut encoded = Vec::new();
        write_patch_footprint_set_arrow(
            &mut encoded,
            &fixture.expected,
            &fixture.context,
            &fixture.footprints,
            limits,
        )
        .expect("write boundary Arrow");
        let preflight = preflight_patch_footprint_set_arrow_bytes(
            &encoded,
            &fixture.expected,
            &fixture.context,
            &fixture.footprints,
            limits,
        )
        .expect("preflight boundary Arrow");
        assert_eq!(preflight.row_count(), rows as u64);
        assert_eq!(preflight.record_batch_count(), batches);
    }
}

#[test]
fn spatial_arrow_preserves_negative_reflect_origins_and_empty_overlap_graphs() {
    let reflecting = reflecting_fixture();
    let limits = budgets(8 * 1024 * 1024);
    let mut footprints = Vec::new();
    write_patch_footprint_set_arrow(
        &mut footprints,
        &reflecting.expected,
        &reflecting.context,
        &reflecting.footprints,
        limits,
    )
    .expect("write reflecting footprints");
    preflight_patch_footprint_set_arrow_bytes(
        &footprints,
        &reflecting.expected,
        &reflecting.context,
        &reflecting.footprints,
        limits,
    )
    .expect("preflight negative origin");

    let isolated = fixture(1);
    let mut overlap = Vec::new();
    write_patch_overlap_graph_arrow(
        &mut overlap,
        &isolated.expected,
        &isolated.context,
        &isolated.footprints,
        &isolated.overlap,
        limits,
    )
    .expect("write empty overlap graph");
    let preflight = preflight_patch_overlap_graph_arrow_bytes(
        &overlap,
        &isolated.expected,
        &isolated.context,
        &isolated.footprints,
        &isolated.overlap,
        limits,
    )
    .expect("preflight empty overlap graph");
    assert_eq!(preflight.row_count(), 0);
    assert_eq!(preflight.record_batch_count(), 0);
}

#[test]
fn spatial_arrow_publication_has_exact_profiles_and_dependencies() {
    let root = TempDir::new().expect("store root");
    let store = LocalArtifactStore::open(
        root.path(),
        StoreId::new("spatial-arrow").expect("store ID"),
    )
    .expect("store");
    let fixture = fixture(3);
    let limits = budgets(8 * 1024 * 1024);

    let footprints = publish_patch_footprint_set_arrow(
        &store,
        &fixture.expected,
        &fixture.context,
        &fixture.footprints,
        limits,
    )
    .expect("publish footprints");
    assert_eq!(footprints.disposition(), PublicationDisposition::Created);
    assert_eq!(
        footprints.record().schema().id(),
        "marklab.patch_footprint_table"
    );
    assert_eq!(
        footprints.record().content().kind(),
        "application/vnd.marklab.patch-footprint-table.v1+arrow"
    );
    assert_eq!(
        footprints.record().table().expect("manifest").format(),
        TableFormat::ArrowIpcFile
    );
    let mut expected_dependencies = vec![fixture.expected_artifact_id, fixture.context_artifact_id];
    expected_dependencies.sort_unstable();
    assert_eq!(footprints.record().dependencies(), expected_dependencies);
    let mut footprint_bytes = Vec::new();
    write_patch_footprint_set_arrow(
        &mut footprint_bytes,
        &fixture.expected,
        &fixture.context,
        &fixture.footprints,
        limits,
    )
    .expect("write footprint bytes");
    validate_patch_footprint_set_arrow_bytes(
        &footprint_bytes,
        footprints.record(),
        &fixture.expected,
        &fixture.context,
        &fixture.footprints,
        limits,
    )
    .expect("validate borrowed footprints");
    validate_patch_footprint_set_arrow_from_store(
        &store,
        footprints.record(),
        &fixture.expected,
        &fixture.context,
        &fixture.footprints,
        limits,
    )
    .expect("validate managed footprints");

    let physical_overlap = PatchOverlapGraph::derive(
        &fixture.expected,
        &fixture.context,
        &fixture.footprints,
        footprints.record().id(),
        8 * 1024 * 1024,
        8 * 1024 * 1024,
    )
    .expect("physical overlap graph");

    let overlap = publish_patch_overlap_graph_arrow(
        &store,
        &fixture.expected,
        &fixture.context,
        &fixture.footprints,
        &physical_overlap,
        limits,
    )
    .expect("publish overlap");
    assert_eq!(overlap.disposition(), PublicationDisposition::Created);
    assert_eq!(
        overlap.record().schema().id(),
        "marklab.patch_overlap_edge_table"
    );
    assert_eq!(
        overlap.record().content().kind(),
        "application/vnd.marklab.patch-overlap-edge-table.v1+arrow"
    );
    let mut overlap_dependencies = vec![
        fixture.expected_artifact_id,
        fixture.context_artifact_id,
        footprints.record().id(),
    ];
    overlap_dependencies.sort_unstable();
    assert_eq!(overlap.record().dependencies(), overlap_dependencies);
    let mut overlap_bytes = Vec::new();
    write_patch_overlap_graph_arrow(
        &mut overlap_bytes,
        &fixture.expected,
        &fixture.context,
        &fixture.footprints,
        &physical_overlap,
        limits,
    )
    .expect("write overlap bytes");
    validate_patch_overlap_graph_arrow_bytes(
        &overlap_bytes,
        overlap.record(),
        &fixture.expected,
        &fixture.context,
        &fixture.footprints,
        &physical_overlap,
        limits,
    )
    .expect("validate borrowed overlap");
    validate_patch_overlap_graph_arrow_from_store(
        &store,
        overlap.record(),
        &fixture.expected,
        &fixture.context,
        &fixture.footprints,
        &physical_overlap,
        limits,
    )
    .expect("validate managed overlap");
}

#[test]
fn spatial_arrow_fully_decodes_three_batches_for_both_profiles() {
    let root = TempDir::new().expect("store root");
    let store = LocalArtifactStore::open(
        root.path(),
        StoreId::new("three-batch-arrow").expect("store ID"),
    )
    .expect("store");
    let fixture = fixture(16_386);
    let limits = budgets(64 * 1024 * 1024);
    let footprint = publish_patch_footprint_set_arrow(
        &store,
        &fixture.expected,
        &fixture.context,
        &fixture.footprints,
        limits,
    )
    .expect("publish three-batch footprints");
    let footprint_summary = validate_patch_footprint_set_arrow_from_store(
        &store,
        footprint.record(),
        &fixture.expected,
        &fixture.context,
        &fixture.footprints,
        limits,
    )
    .expect("decode three-batch footprints");
    assert_eq!(footprint_summary.record_batch_count(), 3);

    let overlap = PatchOverlapGraph::derive(
        &fixture.expected,
        &fixture.context,
        &fixture.footprints,
        footprint.record().id(),
        64 * 1024 * 1024,
        64 * 1024 * 1024,
    )
    .expect("derive three-batch overlap");
    let publication = publish_patch_overlap_graph_arrow(
        &store,
        &fixture.expected,
        &fixture.context,
        &fixture.footprints,
        &overlap,
        limits,
    )
    .expect("publish three-batch overlap");
    let overlap_summary = validate_patch_overlap_graph_arrow_from_store(
        &store,
        publication.record(),
        &fixture.expected,
        &fixture.context,
        &fixture.footprints,
        &overlap,
        limits,
    )
    .expect("decode three-batch overlap");
    assert_eq!(overlap_summary.record_batch_count(), 3);
}

#[test]
fn spatial_arrow_file_budget_is_enforced_before_encoding_or_preflight() {
    let fixture = fixture(3);
    let generous = budgets(8 * 1024 * 1024);
    let mut bytes = Vec::new();
    write_patch_footprint_set_arrow(
        &mut bytes,
        &fixture.expected,
        &fixture.context,
        &fixture.footprints,
        generous,
    )
    .expect("write Arrow");
    let short = budgets(bytes.len() as u64 - 1);
    assert!(write_patch_footprint_set_arrow(
        &mut Vec::new(),
        &fixture.expected,
        &fixture.context,
        &fixture.footprints,
        short,
    )
    .is_err());
    assert!(preflight_patch_footprint_set_arrow_bytes(
        &bytes,
        &fixture.expected,
        &fixture.context,
        &fixture.footprints,
        short,
    )
    .is_err());
}

#[test]
fn spatial_arrow_raw_preflight_rejects_header_and_canonical_row_drift() {
    let fixture = fixture(3);
    let limits = budgets(8 * 1024 * 1024);
    let mut canonical = Vec::new();
    write_patch_footprint_set_arrow(
        &mut canonical,
        &fixture.expected,
        &fixture.context,
        &fixture.footprints,
        limits,
    )
    .expect("write Arrow");

    let mut bad_padding = canonical.clone();
    bad_padding[6] = 1;
    assert!(matches!(
        preflight_patch_footprint_set_arrow_bytes(
            &bad_padding,
            &fixture.expected,
            &fixture.context,
            &fixture.footprints,
            limits,
        ),
        Err(ColumnarError::Arrow {
            reason: ArrowIpcFailure::InvalidMagic,
        })
    ));

    let mut bad_footer_length = canonical.clone();
    let footer_length_offset = bad_footer_length.len() - 10;
    bad_footer_length[footer_length_offset..footer_length_offset + 4]
        .copy_from_slice(&(-1_i32).to_le_bytes());
    assert!(matches!(
        preflight_patch_footprint_set_arrow_bytes(
            &bad_footer_length,
            &fixture.expected,
            &fixture.context,
            &fixture.footprints,
            limits,
        ),
        Err(ColumnarError::Arrow {
            reason: ArrowIpcFailure::InvalidFooterLength,
        })
    ));

    let mut wrong_metadata = canonical.clone();
    let from = b"marklab.arrow-ipc.patch-footprint-table.v1";
    let to = b"marklab.arrow-ipc.patch-footprint-table.x1";
    assert_eq!(from.len(), to.len());
    let metadata_offsets = wrong_metadata
        .windows(from.len())
        .enumerate()
        .filter_map(|(index, window)| (window == from).then_some(index))
        .collect::<Vec<_>>();
    assert_eq!(metadata_offsets.len(), 2, "schema and footer metadata");
    for offset in metadata_offsets {
        wrong_metadata[offset..offset + to.len()].copy_from_slice(to);
    }
    assert!(matches!(
        preflight_patch_footprint_set_arrow_bytes(
            &wrong_metadata,
            &fixture.expected,
            &fixture.context,
            &fixture.footprints,
            limits,
        ),
        Err(ColumnarError::Arrow {
            reason: ArrowIpcFailure::InvalidApplicationMetadata,
        })
    ));

    // Arrow 60 leaves the validity buffer of a column without nulls empty; declare one byte.
    let mut wrong_validity = canonical.clone();
    let (buffer_at, buffer_raw) = message_buffer_location(&canonical, 0, 0);
    assert_eq!(buffer_raw[8..], 0_i64.to_le_bytes());
    wrong_validity[buffer_at + 8..buffer_at + 16].copy_from_slice(&1_i64.to_le_bytes());
    assert!(matches!(
        preflight_patch_footprint_set_arrow_bytes(
            &wrong_validity,
            &fixture.expected,
            &fixture.context,
            &fixture.footprints,
            limits,
        ),
        Err(ColumnarError::Arrow {
            reason: ArrowIpcFailure::InvalidBuffers,
        })
    ));

    let (block_at, block_raw) = footer_block_location(&canonical, 0);
    let mut negative_block = canonical.clone();
    negative_block[block_at..block_at + 8].copy_from_slice(&(-1_i64).to_le_bytes());
    assert!(matches!(
        preflight_patch_footprint_set_arrow_bytes(
            &negative_block,
            &fixture.expected,
            &fixture.context,
            &fixture.footprints,
            limits,
        ),
        Err(ColumnarError::Arrow {
            reason: ArrowIpcFailure::InvalidBlock,
        })
    ));
    let mut misaligned_block = canonical.clone();
    let original_offset = i64::from_le_bytes(block_raw[..8].try_into().expect("block offset"));
    misaligned_block[block_at..block_at + 8].copy_from_slice(&(original_offset + 1).to_le_bytes());
    assert!(matches!(
        preflight_patch_footprint_set_arrow_bytes(
            &misaligned_block,
            &fixture.expected,
            &fixture.context,
            &fixture.footprints,
            limits,
        ),
        Err(ColumnarError::Arrow {
            reason: ArrowIpcFailure::InvalidBlock,
        })
    ));

    let (node_at, node_raw) = message_node_location(&canonical, 0, 0);
    let (buffer_at, _) = message_buffer_location(&canonical, 0, 0);
    let mut wrong_node = canonical.clone();
    wrong_node[node_at + 8..node_at + 16].copy_from_slice(&1_i64.to_le_bytes());
    assert_ne!(&wrong_node[node_at..node_at + 16], &node_raw);
    assert!(matches!(
        preflight_patch_footprint_set_arrow_bytes(
            &wrong_node,
            &fixture.expected,
            &fixture.context,
            &fixture.footprints,
            limits,
        ),
        Err(ColumnarError::Arrow {
            reason: ArrowIpcFailure::InvalidFieldNodes,
        })
    ));
    let mut negative_buffer = canonical.clone();
    negative_buffer[buffer_at + 8..buffer_at + 16].copy_from_slice(&(-1_i64).to_le_bytes());
    assert!(matches!(
        preflight_patch_footprint_set_arrow_bytes(
            &negative_buffer,
            &fixture.expected,
            &fixture.context,
            &fixture.footprints,
            limits,
        ),
        Err(ColumnarError::Arrow {
            reason: ArrowIpcFailure::InvalidBuffers,
        })
    ));

    let needle = b"patch-00000000";
    let offsets = canonical
        .windows(needle.len())
        .enumerate()
        .filter_map(|(index, window)| (window == needle).then_some(index))
        .collect::<Vec<_>>();
    assert_eq!(offsets.len(), 1, "one physical patch row");
    let mut wrong_id = canonical;
    wrong_id[offsets[0]] = b'P';
    assert!(matches!(
        preflight_patch_footprint_set_arrow_bytes(
            &wrong_id,
            &fixture.expected,
            &fixture.context,
            &fixture.footprints,
            limits,
        ),
        Err(ColumnarError::Arrow {
            reason: ArrowIpcFailure::InvalidCanonicalRows,
        })
    ));

    let mut overlap_bytes = Vec::new();
    write_patch_overlap_graph_arrow(
        &mut overlap_bytes,
        &fixture.expected,
        &fixture.context,
        &fixture.footprints,
        &fixture.overlap,
        limits,
    )
    .expect("write overlap Arrow");
    let endpoint = b"patch-00000001";
    let endpoint_at = overlap_bytes
        .windows(endpoint.len())
        .position(|window| window == endpoint)
        .expect("overlap endpoint");
    overlap_bytes[endpoint_at] = b'P';
    assert!(matches!(
        preflight_patch_overlap_graph_arrow_bytes(
            &overlap_bytes,
            &fixture.expected,
            &fixture.context,
            &fixture.footprints,
            &fixture.overlap,
            limits,
        ),
        Err(ColumnarError::Arrow {
            reason: ArrowIpcFailure::InvalidCanonicalRows,
        })
    ));
}

#[test]
fn spatial_arrow_decoded_row_group_and_retained_budgets_have_exact_edges() {
    const FILE_BYTES: usize = 8 * 1024 * 1024;
    let fixture = fixture(3);
    let generous = budgets(FILE_BYTES as u64);
    let ample = Requirements {
        decoded: generous.maximum_decoded_bytes(),
        group: generous.maximum_row_group_bytes(),
        retained: generous.maximum_retained_bytes(),
    };
    let write_footprints = |bytes: &mut Vec<u8>, limits| {
        write_patch_footprint_set_arrow(
            bytes,
            &fixture.expected,
            &fixture.context,
            &fixture.footprints,
            limits,
        )
    };
    let write_overlap = |bytes: &mut Vec<u8>, limits| {
        write_patch_overlap_graph_arrow(
            bytes,
            &fixture.expected,
            &fixture.context,
            &fixture.footprints,
            &fixture.overlap,
            limits,
        )
    };

    let footprints = discovered_requirements(FILE_BYTES, |limits| {
        write_footprints(&mut Vec::new(), limits)
    });
    assert_eq!(
        footprints.decoded, 109,
        "independent footprint buffer oracle"
    );
    assert_budget_edges(
        FILE_BYTES,
        footprints,
        &["decoded", "group", "retained"],
        |limits| write_footprints(&mut Vec::new(), limits),
    );

    // Six body buffers (two Utf8 columns), each padded by at most 63 bytes.
    let overlap_group = 82 + 6 * 63 + 64 * 1024;
    assert_budget_edges(
        FILE_BYTES,
        Requirements {
            group: overlap_group,
            ..ample
        },
        &["group"],
        |limits| write_overlap(&mut Vec::new(), limits),
    );

    let mut overlap_bytes = Vec::new();
    write_overlap(&mut overlap_bytes, generous).expect("write overlap budget fixture");
    assert_budget_edges(
        FILE_BYTES,
        Requirements {
            decoded: 82,
            ..ample
        },
        &["decoded"],
        |limits| {
            preflight_patch_overlap_graph_arrow_bytes(
                &overlap_bytes,
                &fixture.expected,
                &fixture.context,
                &fixture.footprints,
                &fixture.overlap,
                limits,
            )
        },
    );

    let mut footprint_bytes = Vec::new();
    write_footprints(&mut footprint_bytes, generous).expect("write reader budget fixture");
    let (_, message_bytes, body_bytes) = record_block(&footprint_bytes, 0);
    let (_, footer_bytes) = footer_bounds(&footprint_bytes);
    let group = message_bytes + body_bytes;
    assert_budget_edges(
        FILE_BYTES,
        Requirements {
            decoded: footprints.decoded,
            group,
            retained: footer_bytes * 2 + group + 64 * 1024,
        },
        &["group", "retained"],
        |limits| {
            preflight_patch_footprint_set_arrow_bytes(
                &footprint_bytes,
                &fixture.expected,
                &fixture.context,
                &fixture.footprints,
                limits,
            )
        },
    );
}

#[test]
fn spatial_arrow_full_readers_have_exact_group_and_retained_edges() {
    let root = TempDir::new().expect("store root");
    let store = LocalArtifactStore::open(
        root.path(),
        StoreId::new("spatial-arrow-reader-budgets").expect("store ID"),
    )
    .expect("store");
    let fixture = fixture(3);
    let generous = budgets(8 * 1024 * 1024);

    let footprint_publication = publish_patch_footprint_set_arrow(
        &store,
        &fixture.expected,
        &fixture.context,
        &fixture.footprints,
        generous,
    )
    .expect("publish footprint budget fixture");
    let mut footprint_bytes = Vec::new();
    write_patch_footprint_set_arrow(
        &mut footprint_bytes,
        &fixture.expected,
        &fixture.context,
        &fixture.footprints,
        generous,
    )
    .expect("write footprint budget fixture");
    assert_budget_edges(
        footprint_bytes.len(),
        arrow_reader_requirements(&footprint_bytes),
        &["group", "retained"],
        |limits| {
            validate_patch_footprint_set_arrow_bytes(
                &footprint_bytes,
                footprint_publication.record(),
                &fixture.expected,
                &fixture.context,
                &fixture.footprints,
                limits,
            )
        },
    );

    let overlap = PatchOverlapGraph::derive(
        &fixture.expected,
        &fixture.context,
        &fixture.footprints,
        footprint_publication.record().id(),
        8 * 1024 * 1024,
        8 * 1024 * 1024,
    )
    .expect("physical overlap graph");
    let overlap_publication = publish_patch_overlap_graph_arrow(
        &store,
        &fixture.expected,
        &fixture.context,
        &fixture.footprints,
        &overlap,
        generous,
    )
    .expect("publish overlap budget fixture");
    let mut overlap_bytes = Vec::new();
    write_patch_overlap_graph_arrow(
        &mut overlap_bytes,
        &fixture.expected,
        &fixture.context,
        &fixture.footprints,
        &overlap,
        generous,
    )
    .expect("write overlap budget fixture");
    assert_budget_edges(
        overlap_bytes.len(),
        arrow_reader_requirements(&overlap_bytes),
        &["group", "retained"],
        |limits| {
            validate_patch_overlap_graph_arrow_bytes(
                &overlap_bytes,
                overlap_publication.record(),
                &fixture.expected,
                &fixture.context,
                &fixture.footprints,
                &overlap,
                limits,
            )
        },
    );
}

#[test]
fn spatial_arrow_is_deterministic_across_fresh_processes() {
    fresh_process_output("spatial_arrow_child", "MARKLAB_SPATIAL_ARROW_CHILD");
    fresh_process_output("spatial_arrow_child", "MARKLAB_SPATIAL_ARROW_OVERLAP_CHILD");
}

#[test]
fn spatial_arrow_child() {
    let footprint_path = std::env::var_os("MARKLAB_SPATIAL_ARROW_CHILD");
    let overlap_path = std::env::var_os("MARKLAB_SPATIAL_ARROW_OVERLAP_CHILD");
    let Some(path) = footprint_path.or_else(|| overlap_path.clone()) else {
        return;
    };
    let fixture = fixture(3);
    let mut bytes = Vec::new();
    if overlap_path.is_some() {
        write_patch_overlap_graph_arrow(
            &mut bytes,
            &fixture.expected,
            &fixture.context,
            &fixture.footprints,
            &fixture.overlap,
            budgets(8 * 1024 * 1024),
        )
        .expect("child overlap write");
    } else {
        write_patch_footprint_set_arrow(
            &mut bytes,
            &fixture.expected,
            &fixture.context,
            &fixture.footprints,
            budgets(8 * 1024 * 1024),
        )
        .expect("child footprint write");
    }
    fs::write(path, bytes).expect("child output");
}
