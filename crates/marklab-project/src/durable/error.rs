use std::io;

use thiserror::Error;

use crate::{ArtifactRecordError, ArtifactStoreError, ContentDigest, ProjectError};

#[derive(Debug, Error)]
pub enum DurableProjectError {
    #[error(
        "durable project limits must be positive and record bytes may not exceed ledger bytes"
    )]
    InvalidLimits,
    #[error("invalid native runtime provenance: {reason}")]
    InvalidRuntime { reason: String },
    #[error("invalid durable execution request: {reason}")]
    InvalidRequest { reason: String },
    #[error("failed to {operation} durable project root: {source}")]
    Root {
        operation: &'static str,
        #[source]
        source: io::Error,
    },
    #[error("durable project path crosses a symlink boundary at {path:?}")]
    SymlinkBoundary {
        /// Root-relative path or root marker.
        path: String,
    },
    #[error("durable project path has an unsupported file type at {path:?}")]
    UnsupportedPathType { path: String },
    #[error("failed to {operation} at durable project path {path:?}: {source}")]
    Io {
        operation: &'static str,
        path: String,
        #[source]
        source: io::Error,
    },
    #[error("durable state {path:?} has {observed} bytes, exceeding {maximum}")]
    StateTooLarge {
        path: String,
        observed: usize,
        maximum: usize,
    },
    #[error("execution ledger has {observed} records, exceeding {maximum}")]
    TooManyLedgerRecords { observed: usize, maximum: usize },
    #[error("durable output has {observed} bytes, exceeding {maximum}")]
    ObjectTooLarge { observed: usize, maximum: usize },
    #[error("invalid JSON for durable state {path:?}: {reason}")]
    Json { path: String, reason: String },
    #[error("durable state {path:?} is not canonically encoded")]
    NonCanonicalState { path: String },
    #[error("unsupported durable format {observed:?} in {path:?}")]
    UnsupportedFormat { path: String, observed: String },
    #[error("unsupported durable version {observed} in {path:?}")]
    UnsupportedVersion { path: String, observed: u32 },
    #[error("durable project head contains an invalid identity or fixed policy")]
    InvalidHead,
    /// Only one of the required initial head/ledger pair exists.
    #[error("durable project has an incomplete project-head/execution-ledger pair")]
    IncompleteProjectState,
    #[error("execution ledger is truncated before a final newline")]
    TruncatedLedger,
    #[error("malformed execution ledger: {reason}")]
    MalformedLedger { reason: String },
    /// Sequence, prior digest, or monotonic time does not form one append-only chain.
    #[error("invalid execution-ledger chain at sequence {sequence}")]
    InvalidLedgerChain { sequence: u64 },
    #[error("execution-ledger sequence or byte length overflowed")]
    LedgerSequenceOverflow,
    #[error("execution ledger repeats cache key {cache_key}")]
    DuplicateLedgerCacheKey { cache_key: ContentDigest },
    /// Head summary does not exactly describe the validated ledger.
    #[error("durable project head does not match its execution ledger")]
    HeadLedgerMismatch,
    /// Pending intent cannot extend or equal the validated ledger.
    #[error("pending durable execution conflicts with the execution ledger")]
    ConflictingPendingExecution,
    /// A matching cache key names different execution identity fields.
    #[error("durable cache key {cache_key} conflicts with recorded execution identity")]
    ConflictingCacheIdentity { cache_key: ContentDigest },
    /// Reconstructed schema-bound artifact identity differs from the ledger claim.
    #[error("durable execution contains an invalid output artifact identity")]
    InvalidArtifactIdentity,
    /// Restored bytes do not produce the exact recorded output reference.
    #[error("restored durable output differs for cache key {cache_key}")]
    RestoredOutputMismatch { cache_key: ContentDigest },
    #[error("system clock is before the Unix epoch")]
    ClockBeforeEpoch,
    #[error("system clock milliseconds exceed u64")]
    ClockOverflow,
    /// Simulate a crash with completed writes left in place for recovery.
    #[cfg(test)]
    #[error("injected durable project failure {stage}")]
    InjectedFailure {
        /// Last completed step before interruption.
        stage: &'static str,
    },
    #[error(transparent)]
    ArtifactRecord(#[from] ArtifactRecordError),
    #[error(transparent)]
    ArtifactStore(#[from] ArtifactStoreError),
    #[error(transparent)]
    Project(#[from] ProjectError),
    #[error("invalid SHA-256 digest {value:?}")]
    InvalidDigest { value: String },
}
