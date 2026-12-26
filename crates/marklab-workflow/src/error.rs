use thiserror::Error;

use crate::{NodeError, NodeId};
use marklab_project::{ArtifactId, ArtifactRef, ArtifactStoreError, ProjectError};

#[derive(Debug, Error)]
pub enum WorkflowError {
    #[error("invalid workflow node ID {value:?}")]
    InvalidNodeId { value: String },
    #[error("invalid specification for node {node_id}: {reason}")]
    InvalidNodeSpec { node_id: String, reason: String },
    #[error("node {node_id} declares the same dependency more than once")]
    DuplicateDependency { node_id: String },
    #[error("workflow contains duplicate node {node_id:?}")]
    DuplicateNode { node_id: NodeId },
    #[error("node {node_id:?} depends on missing node {dependency:?}")]
    MissingDependency { node_id: NodeId, dependency: NodeId },
    #[error("node {node_id:?} depends on itself")]
    SelfDependency { node_id: NodeId },
    #[error("workflow contains a cycle involving {nodes:?}")]
    Cycle { nodes: Vec<NodeId> },
    #[error("node {node_id:?} is not registered in the workflow graph")]
    NodeNotInGraph { node_id: NodeId },
    #[error("node {node_id:?} does not match its registered specification")]
    NodeSpecMismatch { node_id: NodeId },
    /// Reserved compatibility error from the former dependency-free scheduler.
    #[error("local scheduler cannot execute dependent node {node_id:?}")]
    DependenciesUnsupported { node_id: NodeId },
    #[error("node {node_id:?} is missing the successful output of dependency {dependency:?}")]
    MissingDependencyOutput { node_id: NodeId, dependency: NodeId },
    #[error(
        "node {node_id:?} ambiguously consumes {matches} outputs from dependency {dependency:?}"
    )]
    AmbiguousDependencyOutput {
        node_id: NodeId,
        dependency: NodeId,
        matches: usize,
    },
    #[error("node {node_id:?} input is not cataloged: {artifact:?}")]
    InputNotCataloged {
        node_id: NodeId,
        artifact: ArtifactRef,
    },
    #[error("node {node_id:?} declares semantic inputs but no artifact store was bound")]
    SemanticStoreRequired { node_id: NodeId },
    #[error("node {node_id:?} semantic input {artifact} is not cataloged")]
    SemanticInputNotCataloged {
        node_id: NodeId,
        artifact: ArtifactId,
    },
    #[error("node {node_id:?} semantic input {artifact} failed verification: {source}")]
    SemanticInputIntegrity {
        node_id: NodeId,
        artifact: ArtifactId,
        #[source]
        source: ArtifactStoreError,
    },
    #[error("node {node_id:?} failed: {source}")]
    NodeFailed {
        node_id: NodeId,
        #[source]
        source: NodeError,
    },
    #[error(
        "node {node_id:?} encoded {encoded_bytes} inline bytes, exceeding limit {limit_bytes}"
    )]
    InlineOutputTooLarge {
        node_id: NodeId,
        encoded_bytes: usize,
        limit_bytes: usize,
    },
    #[error("node {node_id:?} codec is not canonical after decode/re-encode normalization")]
    NonCanonicalCodec { node_id: NodeId },
    #[error("cached output kind mismatch for node {node_id:?}: expected {expected}, observed {observed}")]
    CachedOutputKind {
        node_id: NodeId,
        expected: &'static str,
        observed: String,
    },
    #[error("invalid cache material for node {node_id:?}")]
    InvalidCacheMaterial { node_id: NodeId },
    #[error("scheduler inline-output limit must be positive")]
    InvalidSchedulerLimit,
    #[error(transparent)]
    Project(#[from] ProjectError),
}
