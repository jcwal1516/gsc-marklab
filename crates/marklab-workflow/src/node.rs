use std::error::Error;

use thiserror::Error;

use crate::NodeSpec;
use marklab_project::{ArtifactId, ArtifactRef, ContentDigest};

type BoxError = Box<dyn Error + Send + Sync + 'static>;

pub struct CacheKeyMaterial<'a> {
    /// Digest of the complete node configuration.
    pub configuration_digest: ContentDigest,
    /// Explicit resource, seed, and determinism policy bytes.
    pub execution_policy: &'a [u8],
    /// Versioned code/codec identity that must change with semantics.
    pub implementation_identity: &'a str,
}

pub trait WorkflowNode {
    type Output;

    fn spec(&self) -> &NodeSpec;
    /// Ordered immutable input references included in the cache key.
    fn input_artifacts(&self) -> &[ArtifactRef];
    /// Ordered schema-bound artifact inputs that require store verification.
    fn semantic_input_artifacts(&self) -> &[ArtifactId] {
        &[]
    }
    /// Recompute and verify source content before cache lookup or execution.
    fn verify_input_content(&self) -> Result<(), NodeError>;
    fn cache_key_material(&self) -> CacheKeyMaterial<'_>;
    /// Execute the node without committing project success state.
    fn execute(&self) -> Result<Self::Output, NodeError>;
    /// Encode an output using a deterministic codec that reaches a stable
    /// representation after one decode/re-encode normalization.
    fn encode_output(&self, output: &Self::Output) -> Result<Box<[u8]>, NodeError>;
    /// Decode and validate canonical output bytes.
    fn decode_output(&self, bytes: &[u8]) -> Result<Self::Output, NodeError>;
    fn output_kind(&self) -> &'static str;
}

#[derive(Debug, Error)]
pub enum NodeError {
    #[error("input verification failed: {source}")]
    Input {
        #[source]
        source: BoxError,
    },
    #[error("execution failed: {source}")]
    Execution {
        #[source]
        source: BoxError,
    },
    #[error("output encoding failed: {source}")]
    Encoding {
        #[source]
        source: BoxError,
    },
    #[error("output decoding failed: {source}")]
    Decoding {
        #[source]
        source: BoxError,
    },
}

impl NodeError {
    pub fn input(error: impl Error + Send + Sync + 'static) -> Self {
        Self::Input {
            source: Box::new(error),
        }
    }

    pub fn execution(error: impl Error + Send + Sync + 'static) -> Self {
        Self::Execution {
            source: Box::new(error),
        }
    }

    pub fn encoding(error: impl Error + Send + Sync + 'static) -> Self {
        Self::Encoding {
            source: Box::new(error),
        }
    }

    pub fn decode(error: impl Error + Send + Sync + 'static) -> Self {
        Self::Decoding {
            source: Box::new(error),
        }
    }
}
