use std::collections::BTreeMap;

use thiserror::Error;

use crate::{ArtifactRef, ContentDigest};

mod identity;
mod locator;
mod record;
mod table;

pub use identity::is_identifier;

const MAX_IDENTIFIER_BYTES: usize = 128;
const MAX_ARTIFACT_KEY_BYTES: usize = 4_096;
const MAX_KEY_COMPONENT_BYTES: usize = 255;
const MAX_OBJECT_VERSION_BYTES: usize = 255;
const MAX_METADATA_ENTRIES: usize = 256;
const MAX_METADATA_VALUE_BYTES: usize = 4_096;
const MAX_TABLE_COLUMNS: usize = 4_096;

#[derive(Clone, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct ArtifactSchema {
    id: String,
    version: u32,
}

/// Schema- and semantics-bound identity of an immutable artifact.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct ArtifactId(ContentDigest);

#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum TableFormat {
    /// Random-access Arrow IPC file, not an Arrow IPC stream.
    ArrowIpcFile,
    ParquetFile,
}

#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum TableScalarType {
    Boolean,
    I64,
    U64,
    F32,
    F64,
    Utf8,
    Binary,
}

#[derive(Clone, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum TableColumnType {
    Scalar(TableScalarType),
    FixedSizeList {
        element: TableScalarType,
        length: u32,
    },
}

#[derive(Clone, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct TableColumn {
    name: String,
    column_type: TableColumnType,
    nullable: bool,
}

#[derive(Clone, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct TableManifest {
    format: TableFormat,
    encoding_version: String,
    row_count: u64,
    columns: Vec<TableColumn>,
    primary_key: Vec<String>,
}

#[derive(Debug, Error, Eq, PartialEq)]
pub enum TableManifestError {
    #[error("unsupported table format {value:?}")]
    InvalidFormat { value: String },
    #[error("table encoding version must be 1-128 visible ASCII bytes")]
    InvalidEncodingVersion { value: String },
    #[error("table has {observed} columns; expected 1..={maximum}")]
    InvalidColumnCount { observed: usize, maximum: usize },
    #[error("invalid table column name {value:?}")]
    InvalidColumnName { value: String },
    #[error("fixed-size list column {column:?} must have positive length")]
    InvalidFixedListLength { column: String },
    #[error("unsupported table scalar type {value:?}")]
    InvalidColumnType { value: String },
    #[error("duplicate table column {column:?}")]
    DuplicateColumn { column: String },
    #[error("table primary key must not be empty")]
    EmptyPrimaryKey,
    #[error("duplicate primary-key column {column:?}")]
    DuplicatePrimaryKey { column: String },
    #[error("primary-key column {column:?} is missing")]
    MissingPrimaryKeyColumn { column: String },
    #[error("primary-key column {column:?} must be non-nullable")]
    NullablePrimaryKey { column: String },
    /// Primary-key type has unstable durable equality semantics.
    #[error("primary-key column {column:?} uses an unstable key type")]
    UnstablePrimaryKeyType { column: String },
    #[error("table manifest mismatch in {field}")]
    Mismatch {
        /// First field that differs in deterministic comparison order.
        field: &'static str,
    },
}

/// Logical runtime binding name for an artifact store.
#[derive(Clone, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct StoreId(String);

/// Normalized store-relative UTF-8 artifact key.
#[derive(Clone, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct ArtifactKey(String);

#[derive(Clone, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct ArtifactLocator {
    store_id: StoreId,
    key: ArtifactKey,
    object_version: Option<String>,
}

/// Location-free declaration for a new immutable artifact owned by a publishing store.
///
/// A draft has stable content and semantic identity but is not an `ArtifactRecord`, has no
/// replica declaration, and cannot enter a catalog. Successful store publication converts it
/// into a normal record containing only the truthful managed locator.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ArtifactDraft {
    id: ArtifactId,
    semantic_digest: ContentDigest,
    content: ArtifactRef,
    schema: ArtifactSchema,
    table: Option<TableManifest>,
    dependencies: Vec<ArtifactId>,
    semantic_metadata: BTreeMap<String, String>,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ArtifactRecord {
    id: ArtifactId,
    semantic_digest: ContentDigest,
    content: ArtifactRef,
    schema: ArtifactSchema,
    table: Option<TableManifest>,
    dependencies: Vec<ArtifactId>,
    semantic_metadata: BTreeMap<String, String>,
    locations: Vec<ArtifactLocator>,
}

#[derive(Debug, Error, Eq, PartialEq)]
pub enum ArtifactRecordError {
    #[error("invalid artifact schema ID {value:?}")]
    InvalidSchemaId { value: String },
    #[error("artifact schema version must be positive")]
    InvalidSchemaVersion,
    #[error("invalid artifact store ID {value:?}")]
    InvalidStoreId { value: String },
    #[error("invalid artifact key {value:?}")]
    InvalidArtifactKey { value: String },
    #[error("artifact key {key:?} uses a reserved store namespace")]
    ReservedArtifactKey { key: String },
    /// Object version is not a bounded non-secret token.
    #[error("invalid artifact object version {value:?}")]
    InvalidObjectVersion { value: String },
    #[error("artifact has {observed} locations; expected 1..=16")]
    InvalidLocationCount { observed: usize },
    #[error("artifact declares multiple locators for store {store_id:?}")]
    DuplicateStoreLocator { store_id: String },
    #[error("artifact replica conflicts with existing store {store_id:?}")]
    ConflictingStoreLocator { store_id: String },
    #[error("artifact declares a dependency more than once")]
    DuplicateDependency,
    #[error("artifact has {observed} metadata entries; maximum is {maximum}")]
    TooManyMetadataEntries { observed: usize, maximum: usize },
    #[error("invalid semantic metadata key {key:?}")]
    InvalidMetadataKey { key: String },
    /// Semantic metadata value is oversized, control-bearing, or path/URI/query-like.
    #[error("invalid semantic metadata value for key {key:?}")]
    InvalidMetadataValue { key: String },
}
