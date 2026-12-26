use std::io::{self, Read, Seek, SeekFrom, Write};

use marklab_project::{
    ArtifactDraft, ArtifactPublication, ArtifactReadSeek, ArtifactRecord, ContentDigestWriter,
    LocalArtifactStore, VerifiedReaderError,
};

use super::{
    logical::{manifest_columns, ColumnRole, LogicalColumn, LogicalRow},
    ColumnarError, ColumnarPublicationError, EmbeddingColumnarBudgets,
};
use crate::multiscale::physical::{SpatialArtifactRole, SpatialPhysicalEncoding};
use crate::*;

pub struct ArrowIpc;
pub struct Parquet;

pub trait ColumnarEntity: sealed::Entity {
    /// Reconstructed domain value, without a verification receipt.
    type Value;
    type ReadContext<'a>;
    type WriteContext<'a>: Sync;
    type VerifyContext<'a>;
    type Verified;
}

pub trait ColumnarFormat<E: ColumnarEntity>: sealed::Format<E> {}

pub struct CellEmbeddingTableReadContext<'a> {
    pub expected: &'a ExpectedCellSet,
    pub row_link: &'a CellEmbeddingRowLink,
    pub graph: VerifiedCellEmbeddingArtifactGraph,
}

pub struct CellEmbeddingTableWriteContext<'a> {
    pub table: &'a CellEmbeddingTable,
    pub bindings: CellEmbeddingTablePhysicalBindings,
}

pub struct CellEmbeddingRowLinkVerifyContext<'a> {
    pub expected: &'a ExpectedCellSet,
    pub row_link: &'a CellEmbeddingRowLink,
}

pub struct PatchEmbeddingTableVerifyContext<'a> {
    pub table: &'a PatchEmbeddingTable,
    pub source_row_link: &'a PatchEmbeddingSourceRowLink,
    pub support: VerifiedPatchEmbeddingSupportArtifact,
    pub graph: VerifiedDirectPatchEmbeddingArtifactGraph,
}

pub struct PatchFootprintWriteContext<'a> {
    pub expected: &'a ExpectedPatchSet,
    pub context: &'a PatchEmbeddingContext,
    pub footprints: &'a PatchFootprintSet,
}

pub struct PatchOverlapWriteContext<'a> {
    pub expected: &'a ExpectedPatchSet,
    pub context: &'a PatchEmbeddingContext,
    pub footprints: &'a PatchFootprintSet,
    pub overlap: &'a PatchOverlapGraph,
}

pub struct PatchFootprintVerifyContext<'a> {
    pub values: PatchFootprintWriteContext<'a>,
    pub graph: VerifiedDirectPatchEmbeddingArtifactGraph,
}

pub struct PatchOverlapVerifyContext<'a> {
    pub values: PatchOverlapWriteContext<'a>,
    pub verified_footprints: VerifiedPatchFootprintArtifact,
    pub graph: VerifiedDirectPatchEmbeddingArtifactGraph,
}

pub struct CellPatchVerifyContext<'a> {
    pub link: &'a CellPatchLink,
    pub graph: VerifiedCellPatchInputArtifactGraph,
}

pub struct PatchRegionVerifyContext<'a> {
    pub link: &'a PatchRegionLink,
    pub graph: VerifiedPatchRegionInputArtifactGraph,
}

macro_rules! entity {
    ($marker:ident, $value:ty, $read:ty, $write:ty, $verify:ty, $receipt:ty) => {
        #[doc = concat!("Typed columnar dispatch for `", stringify!($value), "`.")]
        pub struct $marker;
        impl sealed::Entity for $marker {}
        impl ColumnarEntity for $marker {
            type Value = $value;
            type ReadContext<'a> = $read;
            type WriteContext<'a> = $write;
            type VerifyContext<'a> = $verify;
            type Verified = $receipt;
        }
    };
}
entity!(
    CellEmbeddingTableEntity,
    CellEmbeddingTable,
    CellEmbeddingTableReadContext<'a>,
    CellEmbeddingTableWriteContext<'a>,
    CellEmbeddingTableReadContext<'a>,
    VerifiedCellEmbeddingTableArtifact
);
entity!(
    CellEmbeddingRowLinkEntity,
    CellEmbeddingRowLink,
    CellEmbeddingRowLinkReadContext<'a>,
    &'a CellEmbeddingRowLink,
    CellEmbeddingRowLinkVerifyContext<'a>,
    VerifiedCellEmbeddingRowLinkArtifact
);
entity!(
    PatchEmbeddingTableEntity,
    PatchEmbeddingTable,
    PatchEmbeddingTableReadContext<'a>,
    &'a PatchEmbeddingTable,
    PatchEmbeddingTableVerifyContext<'a>,
    VerifiedPatchEmbeddingTableArtifact
);
entity!(
    RegionEmbeddingTableEntity,
    RegionEmbeddingTable,
    RegionEmbeddingTableReadContext<'a>,
    &'a RegionEmbeddingTable,
    &'a DerivedRegionEmbeddingTableCandidate,
    VerifiedRegionEmbeddingTableArtifact
);
entity!(
    SlideEmbeddingTableEntity,
    SlideEmbeddingTable,
    SlideEmbeddingTableReadContext<'a>,
    &'a SlideEmbeddingTable,
    &'a DerivedSlideEmbeddingTableCandidate,
    VerifiedSlideEmbeddingTableArtifact
);
entity!(
    PatchFootprintEntity,
    PatchFootprintSet,
    PatchFootprintReadContext<'a>,
    PatchFootprintWriteContext<'a>,
    PatchFootprintVerifyContext<'a>,
    VerifiedPatchFootprintArtifact
);
entity!(
    PatchOverlapEntity,
    PatchOverlapGraph,
    PatchOverlapReadContext<'a>,
    PatchOverlapWriteContext<'a>,
    PatchOverlapVerifyContext<'a>,
    VerifiedPatchOverlapArtifact
);
entity!(
    CellPatchAssignmentEntity,
    CellPatchLink,
    CellPatchAssignmentReadContext<'a>,
    &'a CellPatchLink,
    CellPatchVerifyContext<'a>,
    VerifiedCellPatchAssignmentArtifact
);
entity!(
    CellPatchEdgeEntity,
    CellPatchLink,
    CellPatchEdgeReadContext<'a>,
    &'a CellPatchLink,
    CellPatchVerifyContext<'a>,
    VerifiedCellPatchEdgeArtifact
);
entity!(
    PatchRegionEntity,
    PatchRegionLink,
    PatchRegionReadContext<'a>,
    &'a PatchRegionLink,
    PatchRegionVerifyContext<'a>,
    VerifiedPatchRegionLinkArtifact
);

/// Count/hash, declare, replay, and durably publish a typed canonical artifact.
pub fn publish<F: ColumnarFormat<E>, E: ColumnarEntity>(
    store: &LocalArtifactStore,
    context: &E::WriteContext<'_>,
    budgets: EmbeddingColumnarBudgets,
) -> Result<ArtifactPublication, ColumnarPublicationError> {
    let draft = F::publication_draft(context, budgets)?;
    store
        .publish_new_send(&draft, |output| {
            F::write(output, context, budgets).map_err(io::Error::other)
        })
        .map_err(ColumnarPublicationError::Store)
}

/// Read a typed artifact from a seekable source with bounded content verification.
///
/// The source must remain stable for this call; use the managed-store adapter for
/// its existing coordination and pre/post verification guarantees.
pub fn read<F: ColumnarFormat<E>, E: ColumnarEntity>(
    mut source: impl Read + Seek,
    record: &ArtifactRecord,
    context: &E::ReadContext<'_>,
    budgets: EmbeddingColumnarBudgets,
) -> Result<E::Value, ColumnarError> {
    // Defer a content mismatch so raw-profile errors take precedence. File-limit and I/O
    // errors remain immediate.
    let integrity = match verify_content::<F, E>(&mut source, record, budgets) {
        Ok(()) => Ok(()),
        Err(error @ ColumnarError::ArtifactBindingMismatch) => Err(error),
        Err(error) => return Err(error),
    };
    source
        .seek(SeekFrom::Start(0))
        .map_err(|_| F::read_error())?;
    let value = F::read(&mut source, record, context, budgets)?;
    integrity?;
    Ok(value)
}

/// Verify physical rows and existing domain proofs without materializing another domain value.
///
/// The source must remain stable for this call. Profile errors take precedence over
/// content mismatches, and content must match before a receipt is returned.
pub fn verify<F: ColumnarFormat<E>, E: ColumnarEntity>(
    mut source: impl Read + Seek,
    record: &ArtifactRecord,
    context: &E::VerifyContext<'_>,
    budgets: EmbeddingColumnarBudgets,
) -> Result<E::Verified, ColumnarError> {
    let integrity = match verify_content::<F, E>(&mut source, record, budgets) {
        Ok(()) => Ok(()),
        Err(error @ ColumnarError::ArtifactBindingMismatch) => Err(error),
        Err(error) => return Err(error),
    };
    source
        .seek(SeekFrom::Start(0))
        .map_err(|_| F::read_error())?;
    let value = F::verify(&mut source, record, context, budgets)?;
    integrity?;
    Ok(value)
}

/// A borrowed managed reader inside the store's existing pre/post integrity envelope.
///
/// Instances can only be obtained through [`with_verified_columnar_reader`].
pub struct VerifiedColumnarReader<'a> {
    reader: &'a mut dyn ArtifactReadSeek,
    record: &'a ArtifactRecord,
    budgets: EmbeddingColumnarBudgets,
}

impl VerifiedColumnarReader<'_> {
    /// Reconstruct a typed value using the descriptor already verified by the store.
    pub fn read<F: ColumnarFormat<E>, E: ColumnarEntity>(
        &mut self,
        context: &E::ReadContext<'_>,
    ) -> Result<E::Value, ColumnarError> {
        self.reader
            .seek(SeekFrom::Start(0))
            .map_err(|_| F::read_error())?;
        F::read(self.reader, self.record, context, self.budgets)
    }

    /// Verify a typed artifact without repeating the store's content-hash pass.
    pub fn verify<F: ColumnarFormat<E>, E: ColumnarEntity>(
        &mut self,
        context: &E::VerifyContext<'_>,
    ) -> Result<E::Verified, ColumnarError> {
        self.reader
            .seek(SeekFrom::Start(0))
            .map_err(|_| F::read_error())?;
        F::verify(self.reader, self.record, context, self.budgets)
    }
}

/// Run a typed read or verification with the store's original locking and error precedence.
pub fn with_verified_columnar_reader<T>(
    store: &LocalArtifactStore,
    record: &ArtifactRecord,
    budgets: EmbeddingColumnarBudgets,
    operation: impl FnOnce(&mut VerifiedColumnarReader<'_>) -> Result<T, ColumnarError>,
) -> Result<T, VerifiedReaderError<ColumnarError>> {
    super::enforce_file_budget(record.content().byte_len(), budgets)
        .map_err(VerifiedReaderError::Callback)?;
    store.with_verified_reader(record, |reader| {
        operation(&mut VerifiedColumnarReader {
            reader,
            record,
            budgets,
        })
    })
}

fn verify_content<F: ColumnarFormat<E>, E: ColumnarEntity>(
    source: &mut (impl Read + Seek),
    record: &ArtifactRecord,
    budgets: EmbeddingColumnarBudgets,
) -> Result<(), ColumnarError> {
    let length = source.seek(SeekFrom::End(0)).map_err(|_| F::read_error())?;
    super::enforce_file_budget(length, budgets)?;
    if length != record.content().byte_len() {
        return Err(ColumnarError::ArtifactBindingMismatch);
    }
    source
        .seek(SeekFrom::Start(0))
        .map_err(|_| F::read_error())?;
    let mut digest = ContentDigestWriter::default();
    // Bound the pass even if an external source grows after the length check.
    io::copy(&mut (&mut *source).take(length), &mut digest).map_err(|_| F::read_error())?;
    let (actual_digest, actual_length) = digest.finish();
    if actual_length != length || actual_digest != record.content().digest() {
        return Err(ColumnarError::ArtifactBindingMismatch);
    }
    source
        .seek(SeekFrom::Start(0))
        .map_err(|_| F::read_error())?;
    Ok(())
}

pub(super) mod sealed {
    use super::*;
    pub trait Entity {}
    pub trait Format<E: ColumnarEntity> {
        fn read_error() -> ColumnarError;
        fn publication_draft(
            context: &E::WriteContext<'_>,
            budgets: EmbeddingColumnarBudgets,
        ) -> Result<ArtifactDraft, ColumnarPublicationError>;
        fn write(
            output: &mut (dyn Write + Send),
            context: &E::WriteContext<'_>,
            budgets: EmbeddingColumnarBudgets,
        ) -> Result<(), ColumnarError>;
        fn read<R: Read + Seek + ?Sized>(
            source: &mut R,
            record: &ArtifactRecord,
            context: &E::ReadContext<'_>,
            budgets: EmbeddingColumnarBudgets,
        ) -> Result<E::Value, ColumnarError>;
        fn verify<R: Read + Seek + ?Sized>(
            source: &mut R,
            record: &ArtifactRecord,
            context: &E::VerifyContext<'_>,
            budgets: EmbeddingColumnarBudgets,
        ) -> Result<E::Verified, ColumnarError>;
    }
}

fn matrix_draft(
    encoding: SpatialPhysicalEncoding,
    table: &dyn super::multiscale::MultiscaleMatrixTable,
    summary: ColumnarWriteSummary,
) -> Result<ArtifactDraft, ColumnarPublicationError> {
    let profile = table.profile();
    artifact_draft(
        profile.content_kind(encoding),
        profile.schema_id(),
        summary.content_digest(),
        summary.encoded_byte_len(),
        profile
            .table_manifest(encoding, summary.row_count(), summary.dimension())
            .map_err(ColumnarPublicationError::declaration)?,
        super::multiscale::matrix_dependencies(table)?.into(),
    )
}

fn spatial_draft(
    encoding: SpatialPhysicalEncoding,
    role: SpatialArtifactRole,
    summary: SpatialColumnarWriteSummary,
    dependencies: Vec<marklab_project::ArtifactId>,
) -> Result<ArtifactDraft, ColumnarPublicationError> {
    use crate::multiscale::physical::{content_kind, schema_id, table_manifest};
    artifact_draft(
        content_kind(role, encoding),
        schema_id(role),
        summary.content_digest(),
        summary.encoded_byte_len(),
        table_manifest(role, encoding, summary.row_count())
            .map_err(ColumnarPublicationError::declaration)?,
        dependencies,
    )
}

fn artifact_draft(
    kind: &str,
    schema: &str,
    digest: marklab_project::ContentDigest,
    length: u64,
    manifest: marklab_project::TableManifest,
    dependencies: Vec<marklab_project::ArtifactId>,
) -> Result<ArtifactDraft, ColumnarPublicationError> {
    use marklab_project::{ArtifactRef, ArtifactSchema};
    ArtifactDraft::new(
        ArtifactRef::new(kind, digest, length).map_err(ColumnarPublicationError::declaration)?,
        ArtifactSchema::new(schema, 1).map_err(ColumnarPublicationError::declaration)?,
        Some(manifest),
        dependencies,
        std::collections::BTreeMap::new(),
    )
    .map_err(ColumnarPublicationError::declaration)
}

fn cell_draft(
    encoding: SpatialPhysicalEncoding,
    context: &CellEmbeddingTableWriteContext<'_>,
    summary: ColumnarWriteSummary,
) -> Result<ArtifactDraft, ColumnarPublicationError> {
    use marklab_project::{
        TableColumn, TableColumnType, TableFormat, TableManifest, TableScalarType,
    };
    let (kind, version, format) = match encoding {
        SpatialPhysicalEncoding::Arrow => (
            "application/vnd.marklab.cell-embedding-table.v1+arrow",
            "marklab.arrow-ipc.embedding-table.v1",
            TableFormat::ArrowIpcFile,
        ),
        SpatialPhysicalEncoding::Parquet => (
            "application/vnd.marklab.cell-embedding-table.v1+parquet",
            "marklab.parquet.embedding-table.v1",
            TableFormat::ParquetFile,
        ),
    };
    let columns = vec![
        TableColumn::new(
            "cell_id",
            TableColumnType::Scalar(TableScalarType::Utf8),
            false,
        ),
        TableColumn::new(
            "embedding",
            TableColumnType::FixedSizeList {
                element: TableScalarType::F32,
                length: summary.dimension(),
            },
            false,
        ),
        TableColumn::new(
            "embedding_status",
            TableColumnType::Scalar(TableScalarType::Utf8),
            false,
        ),
    ]
    .into_iter()
    .collect::<Result<Vec<_>, _>>()
    .map_err(ColumnarPublicationError::declaration)?;
    let manifest = TableManifest::new(
        format,
        version,
        summary.row_count(),
        columns,
        vec!["cell_id".to_owned()],
    )
    .map_err(ColumnarPublicationError::declaration)?;
    artifact_draft(
        kind,
        CELL_TABLE_SCHEMA_ID,
        summary.content_digest(),
        summary.encoded_byte_len(),
        manifest,
        vec![
            context.bindings.expected_cells_artifact_id(),
            context.bindings.provenance_artifact_id(),
            context.bindings.row_link_artifact_id(),
        ],
    )
}

pub(crate) const CELL_TABLE_SCHEMA_ID: &str = "marklab.cell_embedding_table";

pub(crate) const CELL_TABLE_METADATA_KEYS: [&str; 7] = [
    "marklab.encoding_version",
    "marklab.expected_cells_artifact_id",
    "marklab.logical_digest",
    "marklab.provenance_artifact_id",
    "marklab.row_link_artifact_id",
    "marklab.schema_id",
    "marklab.schema_version",
];

pub(crate) fn cell_table_metadata(
    encoding_version: &str,
    bindings: CellEmbeddingTablePhysicalBindings,
) -> Vec<(String, String)> {
    let values = [
        encoding_version.to_owned(),
        bindings.expected_cells_artifact_id().to_string(),
        bindings.table_logical_digest().to_string(),
        bindings.provenance_artifact_id().to_string(),
        bindings.row_link_artifact_id().to_string(),
        CELL_TABLE_SCHEMA_ID.to_owned(),
        "1".to_owned(),
    ];
    CELL_TABLE_METADATA_KEYS
        .iter()
        .zip(values)
        .map(|(key, value)| ((*key).to_owned(), value))
        .collect()
}

pub(crate) const ROW_LINK_SCHEMA_ID: &str = "marklab.cell_embedding_row_link";

pub(crate) const ROW_LINK_METADATA_KEYS: [&str; 9] = [
    "marklab.converter_artifact_id",
    "marklab.encoding_version",
    "marklab.expected_cells_artifact_id",
    "marklab.identity_map_artifact_id",
    "marklab.row_link_digest",
    "marklab.schema_id",
    "marklab.schema_version",
    "marklab.source_cells_artifact_id",
    "marklab.source_vectors_artifact_id",
];

pub(crate) fn row_link_profile(
    encoding: SpatialPhysicalEncoding,
) -> (&'static str, &'static str, marklab_project::TableFormat) {
    match encoding {
        SpatialPhysicalEncoding::Arrow => (
            "application/vnd.marklab.embedding-row-link.v1+arrow",
            "marklab.arrow-ipc.embedding-row-link.v1",
            marklab_project::TableFormat::ArrowIpcFile,
        ),
        SpatialPhysicalEncoding::Parquet => (
            "application/vnd.marklab.embedding-row-link.v1+parquet",
            "marklab.parquet.embedding-row-link.v1",
            marklab_project::TableFormat::ParquetFile,
        ),
    }
}

pub(crate) fn row_link_metadata(
    link: &CellEmbeddingRowLink,
    encoding: SpatialPhysicalEncoding,
) -> Vec<(String, String)> {
    let values = [
        link.converter_artifact_id().to_string(),
        row_link_profile(encoding).1.to_owned(),
        link.expected_cells_artifact_id().to_string(),
        link.identity_map_artifact_id().to_string(),
        link.logical_digest().to_string(),
        ROW_LINK_SCHEMA_ID.to_owned(),
        "1".to_owned(),
        link.source_cells_artifact_id().to_string(),
        link.source_vectors_artifact_id().to_string(),
    ];
    ROW_LINK_METADATA_KEYS
        .iter()
        .zip(values)
        .map(|(key, value)| ((*key).to_owned(), value))
        .collect()
}

impl LogicalRow for CellEmbeddingRowLinkEntry {
    const COLUMNS: &'static [LogicalColumn<Self>] = &[
        LogicalColumn::utf8("cell_id", ColumnRole::Key, |row| row.cell_id().as_str()),
        LogicalColumn::uint64("source_cell_row", ColumnRole::Value, |row| {
            row.source_cell_row()
        }),
        LogicalColumn::optional_uint64("source_embedding_row", ColumnRole::Value, |row| {
            row.source_embedding_row()
        }),
    ];
}

pub(crate) fn validate_row_link_record(
    record: &ArtifactRecord,
    observed_byte_len: u64,
    link: &CellEmbeddingRowLink,
    encoding: SpatialPhysicalEncoding,
) -> Result<(), ColumnarError> {
    let (kind, version, format) = row_link_profile(encoding);
    if record.content().kind() != kind
        || record.content().byte_len() != observed_byte_len
        || record.schema().id() != ROW_LINK_SCHEMA_ID
        || record.schema().version() != 1
        || !record.semantic_metadata().is_empty()
        || record.dependencies() != link.direct_dependencies()
    {
        return Err(ColumnarError::ArtifactBindingMismatch);
    }
    let manifest = record
        .table()
        .ok_or(ColumnarError::ArtifactBindingMismatch)?;
    let (columns, key) = manifest_columns::<CellEmbeddingRowLinkEntry>()
        .map_err(|_| ColumnarError::ArtifactBindingMismatch)?;
    if manifest.format() != format
        || manifest.encoding_version() != version
        || manifest.row_count() != link.row_count()
        || manifest.columns() != columns.as_slice()
        || manifest.primary_key() != key.as_slice()
    {
        return Err(ColumnarError::ArtifactBindingMismatch);
    }
    Ok(())
}

fn row_link_draft(
    encoding: SpatialPhysicalEncoding,
    link: &CellEmbeddingRowLink,
    summary: RowLinkColumnarWriteSummary,
) -> Result<ArtifactDraft, ColumnarPublicationError> {
    let (kind, version, format) = row_link_profile(encoding);
    let (columns, key) = manifest_columns::<CellEmbeddingRowLinkEntry>()
        .map_err(ColumnarPublicationError::declaration)?;
    let manifest =
        marklab_project::TableManifest::new(format, version, summary.row_count(), columns, key)
            .map_err(ColumnarPublicationError::declaration)?;
    artifact_draft(
        kind,
        ROW_LINK_SCHEMA_ID,
        summary.content_digest(),
        summary.encoded_byte_len(),
        manifest,
        link.direct_dependencies().to_vec(),
    )
}

macro_rules! format_entity {
    ($format:ty, $module:ident, $encoding:ident, $failure:ident, $entity:ty,
     $write:ident, $read:ident, $verify:ident,
     |$context:ident| ($($argument:expr),*),
     |$draft_context:ident, $summary:ident, $draft_encoding:ident| $draft:expr) => {
        impl ColumnarFormat<$entity> for $format {}
        impl sealed::Format<$entity> for $format {
            fn read_error() -> ColumnarError {
                ColumnarError::$encoding { reason: $failure::ArtifactRead }
            }
            fn publication_draft($context: &<$entity as ColumnarEntity>::WriteContext<'_>, budgets: EmbeddingColumnarBudgets)
                -> Result<ArtifactDraft, ColumnarPublicationError> {
                let $summary = super::$module::$write(&mut io::sink(), $($argument,)* budgets)?;
                let $draft_encoding = SpatialPhysicalEncoding::$encoding;
                let $draft_context = $context;
                $draft
            }
            fn write(output: &mut (dyn Write + Send), $context: &<$entity as ColumnarEntity>::WriteContext<'_>, budgets: EmbeddingColumnarBudgets)
                -> Result<(), ColumnarError> {
                super::$module::$write(output, $($argument,)* budgets).map(|_| ())
            }
            fn read<R: Read + Seek + ?Sized>(source: &mut R, record: &ArtifactRecord,
                context: &<$entity as ColumnarEntity>::ReadContext<'_>, budgets: EmbeddingColumnarBudgets)
                -> Result<<$entity as ColumnarEntity>::Value, ColumnarError> {
                super::$module::$read(source, record, context, budgets)
            }
            fn verify<R: Read + Seek + ?Sized>(source: &mut R, record: &ArtifactRecord,
                context: &<$entity as ColumnarEntity>::VerifyContext<'_>, budgets: EmbeddingColumnarBudgets)
                -> Result<<$entity as ColumnarEntity>::Verified, ColumnarError> {
                super::$module::$verify(source, record, context, budgets)
            }
        }
    };
}

format_entity!(
    ArrowIpc,
    arrow,
    Arrow,
    ArrowIpcFailure,
    CellEmbeddingTableEntity,
    write_cell_embedding_table_arrow,
    read_cell_embedding_table_arrow_reader,
    verify_cell_embedding_table_arrow_reader,
    |context| (context.table, context.bindings),
    |context, summary, encoding| cell_draft(encoding, context, summary)
);

format_entity!(
    ArrowIpc,
    arrow,
    Arrow,
    ArrowIpcFailure,
    CellEmbeddingRowLinkEntity,
    write_cell_embedding_row_link_arrow,
    read_cell_embedding_row_link_arrow_reader,
    verify_cell_embedding_row_link_arrow_reader,
    |context| (context),
    |context, summary, encoding| row_link_draft(encoding, context, summary)
);

format_entity!(
    ArrowIpc,
    arrow,
    Arrow,
    ArrowIpcFailure,
    PatchEmbeddingTableEntity,
    write_patch_embedding_table_arrow,
    read_patch_embedding_table_arrow_reader,
    verify_patch_embedding_table_arrow_reader,
    |context| (context),
    |context, summary, encoding| matrix_draft(encoding, *context, summary)
);

format_entity!(
    ArrowIpc,
    arrow,
    Arrow,
    ArrowIpcFailure,
    RegionEmbeddingTableEntity,
    write_region_embedding_table_arrow,
    read_region_embedding_table_arrow_reader,
    verify_region_embedding_table_arrow_reader,
    |context| (context),
    |context, summary, encoding| matrix_draft(encoding, *context, summary)
);

format_entity!(
    ArrowIpc,
    arrow,
    Arrow,
    ArrowIpcFailure,
    SlideEmbeddingTableEntity,
    write_slide_embedding_table_arrow,
    read_slide_embedding_table_arrow_reader,
    verify_slide_embedding_table_arrow_reader,
    |context| (context),
    |context, summary, encoding| matrix_draft(encoding, *context, summary)
);

format_entity!(
    ArrowIpc,
    arrow,
    Arrow,
    ArrowIpcFailure,
    PatchFootprintEntity,
    write_patch_footprint_set_arrow,
    read_patch_footprint_set_arrow_reader,
    verify_patch_footprint_set_arrow_reader,
    |context| (context.expected, context.context, context.footprints),
    |context, summary, encoding| spatial_draft(
        encoding,
        SpatialArtifactRole::Footprint,
        summary,
        {
            let mut ids = vec![
                context.footprints.expected_patches_artifact_id(),
                context.footprints.patch_context_artifact_id(),
            ];
            ids.sort_unstable();
            ids
        }
    )
);

format_entity!(
    ArrowIpc,
    arrow,
    Arrow,
    ArrowIpcFailure,
    PatchOverlapEntity,
    write_patch_overlap_graph_arrow,
    read_patch_overlap_graph_arrow_reader,
    verify_patch_overlap_graph_arrow_reader,
    |context| (
        context.expected,
        context.context,
        context.footprints,
        context.overlap
    ),
    |context, summary, encoding| spatial_draft(encoding, SpatialArtifactRole::Overlap, summary, {
        let mut ids = vec![
            context.overlap.expected_patches_artifact_id(),
            context.footprints.patch_context_artifact_id(),
            context.overlap.patch_footprints_artifact_id(),
        ];
        ids.sort_unstable();
        ids
    })
);

format_entity!(
    ArrowIpc,
    arrow,
    Arrow,
    ArrowIpcFailure,
    CellPatchAssignmentEntity,
    write_cell_patch_assignment_table_arrow,
    read_cell_patch_assignment_table_arrow_reader,
    verify_cell_patch_assignment_table_arrow_reader,
    |context| (context),
    |context, summary, encoding| spatial_draft(
        encoding,
        SpatialArtifactRole::CellPatchAssignment,
        summary,
        super::multiscale::cell_patch_dependencies(context).into()
    )
);

format_entity!(
    ArrowIpc,
    arrow,
    Arrow,
    ArrowIpcFailure,
    CellPatchEdgeEntity,
    write_cell_patch_edge_table_arrow,
    read_cell_patch_edge_table_arrow_reader,
    verify_cell_patch_edge_table_arrow_reader,
    |context| (context),
    |context, summary, encoding| spatial_draft(
        encoding,
        SpatialArtifactRole::CellPatchEdge,
        summary,
        super::multiscale::cell_patch_dependencies(context).into()
    )
);

format_entity!(
    ArrowIpc,
    arrow,
    Arrow,
    ArrowIpcFailure,
    PatchRegionEntity,
    write_patch_region_link_arrow,
    read_patch_region_link_arrow_reader,
    verify_patch_region_link_arrow_reader,
    |context| (context),
    |context, summary, encoding| spatial_draft(
        encoding,
        SpatialArtifactRole::PatchRegion,
        summary,
        super::multiscale::patch_region_dependencies(context).into()
    )
);

format_entity!(
    Parquet,
    parquet,
    Parquet,
    ParquetFailure,
    CellEmbeddingTableEntity,
    write_cell_embedding_table_parquet,
    read_cell_embedding_table_parquet_reader,
    verify_cell_embedding_table_parquet_reader,
    |context| (context.table, context.bindings),
    |context, summary, encoding| cell_draft(encoding, context, summary)
);

format_entity!(
    Parquet,
    parquet,
    Parquet,
    ParquetFailure,
    CellEmbeddingRowLinkEntity,
    write_cell_embedding_row_link_parquet,
    read_cell_embedding_row_link_parquet_reader,
    verify_cell_embedding_row_link_parquet_reader,
    |context| (context),
    |context, summary, encoding| row_link_draft(encoding, context, summary)
);

format_entity!(
    Parquet,
    parquet,
    Parquet,
    ParquetFailure,
    PatchEmbeddingTableEntity,
    write_patch_embedding_table_parquet,
    read_patch_embedding_table_parquet_reader,
    verify_patch_embedding_table_parquet_reader,
    |context| (context),
    |context, summary, encoding| matrix_draft(encoding, *context, summary)
);

format_entity!(
    Parquet,
    parquet,
    Parquet,
    ParquetFailure,
    RegionEmbeddingTableEntity,
    write_region_embedding_table_parquet,
    read_region_embedding_table_parquet_reader,
    verify_region_embedding_table_parquet_reader,
    |context| (context),
    |context, summary, encoding| matrix_draft(encoding, *context, summary)
);

format_entity!(
    Parquet,
    parquet,
    Parquet,
    ParquetFailure,
    SlideEmbeddingTableEntity,
    write_slide_embedding_table_parquet,
    read_slide_embedding_table_parquet_reader,
    verify_slide_embedding_table_parquet_reader,
    |context| (context),
    |context, summary, encoding| matrix_draft(encoding, *context, summary)
);

format_entity!(
    Parquet,
    parquet,
    Parquet,
    ParquetFailure,
    PatchFootprintEntity,
    write_patch_footprint_set_parquet,
    read_patch_footprint_set_parquet_reader,
    verify_patch_footprint_set_parquet_reader,
    |context| (context.expected, context.context, context.footprints),
    |context, summary, encoding| spatial_draft(
        encoding,
        SpatialArtifactRole::Footprint,
        summary,
        {
            let mut ids = vec![
                context.footprints.expected_patches_artifact_id(),
                context.footprints.patch_context_artifact_id(),
            ];
            ids.sort_unstable();
            ids
        }
    )
);

format_entity!(
    Parquet,
    parquet,
    Parquet,
    ParquetFailure,
    PatchOverlapEntity,
    write_patch_overlap_graph_parquet,
    read_patch_overlap_graph_parquet_reader,
    verify_patch_overlap_graph_parquet_reader,
    |context| (
        context.expected,
        context.context,
        context.footprints,
        context.overlap
    ),
    |context, summary, encoding| spatial_draft(encoding, SpatialArtifactRole::Overlap, summary, {
        let mut ids = vec![
            context.overlap.expected_patches_artifact_id(),
            context.footprints.patch_context_artifact_id(),
            context.overlap.patch_footprints_artifact_id(),
        ];
        ids.sort_unstable();
        ids
    })
);

format_entity!(
    Parquet,
    parquet,
    Parquet,
    ParquetFailure,
    CellPatchAssignmentEntity,
    write_cell_patch_assignment_table_parquet,
    read_cell_patch_assignment_table_parquet_reader,
    verify_cell_patch_assignment_table_parquet_reader,
    |context| (context),
    |context, summary, encoding| spatial_draft(
        encoding,
        SpatialArtifactRole::CellPatchAssignment,
        summary,
        super::multiscale::cell_patch_dependencies(context).into()
    )
);

format_entity!(
    Parquet,
    parquet,
    Parquet,
    ParquetFailure,
    CellPatchEdgeEntity,
    write_cell_patch_edge_table_parquet,
    read_cell_patch_edge_table_parquet_reader,
    verify_cell_patch_edge_table_parquet_reader,
    |context| (context),
    |context, summary, encoding| spatial_draft(
        encoding,
        SpatialArtifactRole::CellPatchEdge,
        summary,
        super::multiscale::cell_patch_dependencies(context).into()
    )
);

format_entity!(
    Parquet,
    parquet,
    Parquet,
    ParquetFailure,
    PatchRegionEntity,
    write_patch_region_link_parquet,
    read_patch_region_link_parquet_reader,
    verify_patch_region_link_parquet_reader,
    |context| (context),
    |context, summary, encoding| spatial_draft(
        encoding,
        SpatialArtifactRole::PatchRegion,
        summary,
        super::multiscale::patch_region_dependencies(context).into()
    )
);
