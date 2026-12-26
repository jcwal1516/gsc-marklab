use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use thiserror::Error;

mod backend_capability;
mod claim_status;
mod model_maturity;
pub use backend_capability::BackendCapability;
pub use claim_status::ClaimStatus;
pub use model_maturity::ModelMaturity;
pub mod versions;

#[derive(Clone, Debug, Serialize)]
pub struct BackendContract {
    pub name: &'static str,
    pub version: &'static str,
    pub python_version: &'static str,
    pub environment_lock_sha256: String,
    pub worker_sha256: String,
}

impl BackendContract {
    pub fn new(
        name: &'static str,
        version: &'static str,
        environment_lock_sha256: String,
        worker_sha256: String,
    ) -> Self {
        Self {
            name,
            version,
            python_version: versions::PYTHON_VERSION,
            environment_lock_sha256,
            worker_sha256,
        }
    }
}

#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum FitState {
    Complete,
    Nonconverged,
    ApproximateOnly,
}

#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct WorkerBackend {
    pub name: String,
    pub version: String,
    pub python_version: String,
    pub environment_lock_sha256: String,
    pub worker_sha256: String,
}

impl WorkerBackend {
    pub fn matches(&self, contract: &BackendContract) -> bool {
        self.name == contract.name
            && self.version == contract.version
            && self.python_version == contract.python_version
            && self.environment_lock_sha256 == contract.environment_lock_sha256
            && self.worker_sha256 == contract.worker_sha256
    }
}

#[derive(Debug, Error)]
/// Diagnostic prefixes retain their historical spelling for CLI compatibility.
pub enum WorkerError {
    #[error("invalid Bayesian specification: {0}")]
    InvalidSpec(String),
    #[error("Bayesian numerical calculation failed: {0}")]
    Numerical(String),
    #[error("Bayesian worker contract violation: {0}")]
    WorkerContract(String),
    #[error("Bayesian JSON boundary failed: {0}")]
    Json(#[from] serde_json::Error),
}

pub const MAXIMUM_WORKER_TIMEOUT_SECONDS: u64 = 3_600;

pub fn is_worker_timeout(seconds: u64) -> bool {
    (1..=MAXIMUM_WORKER_TIMEOUT_SECONDS).contains(&seconds)
}

pub fn sha256_hex(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

/// SHA-256 of a value's JSON encoding, which is what a worker request binds its input data to.
pub fn json_sha256<T: Serialize + ?Sized>(value: &T) -> Result<String, WorkerError> {
    Ok(sha256_hex(&serde_json::to_vec(value)?))
}

pub fn is_sha256(value: &str) -> bool {
    value.len() == 64
        && value
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
}

#[cfg(test)]
mod tests {
    use super::{is_sha256, sha256_hex};

    #[test]
    fn sha256_text_is_exactly_64_lowercase_hexadecimal_characters() {
        let digest = sha256_hex(b"marklab");
        let cases = [
            (digest.clone(), true),
            ("0123456789abcdef".repeat(4), true),
            (digest.to_uppercase(), false),
            (digest[..63].to_owned(), false),
            (format!("{digest}0"), false),
            (format!("{}g", &digest[..63]), false),
            (format!("{}\u{e9}", &digest[..62]), false),
            (format!(" {}", &digest[..63]), false),
            (format!("sha256:{}", &digest[..57]), false),
            (String::new(), false),
        ];
        for (value, expected) in cases {
            assert_eq!(is_sha256(&value), expected, "{value:?}");
        }
    }
}
