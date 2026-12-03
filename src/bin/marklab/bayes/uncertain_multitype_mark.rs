use std::{fs, path::PathBuf};

use marklab_bayes::{backend_versions, is_worker_timeout, sha256_hex};

use super::{publish_json, run_worker, worker_identity, CliError};

#[derive(Debug, clap::Args)]
pub(crate) struct Args {
    /// One spatial pattern and coherent, identity-aligned class probability fields (JSON).
    #[arg(long)]
    input: PathBuf,
    /// New result file, including spatial and classification uncertainty components.
    #[arg(long)]
    out: PathBuf,
    /// Maximum pinned-worker execution time in seconds (1 to 3600).
    #[arg(long, default_value_t = 300)]
    timeout_seconds: u64,
}

pub(super) fn run(args: Args) -> Result<(), CliError> {
    if !is_worker_timeout(args.timeout_seconds) {
        return Err(CliError::Input(
            "timeout must be between 1 and 3600 seconds".into(),
        ));
    }
    match fs::symlink_metadata(&args.out) {
        Ok(_) => {
            return Err(CliError::Input(format!(
                "output already exists: {}",
                args.out.display()
            )))
        }
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
        Err(source) => {
            return Err(CliError::Io {
                path: args.out,
                source,
            })
        }
    }
    let input = crate::input_file::read_regular_file(
        &args.input,
        16 * 1024 * 1024,
        "uncertain mark input must be a regular file within 16 MiB",
    )?;
    let input: serde_json::Value = serde_json::from_slice(&input)?;
    let repository = marklab::backend::python_backend_assets_root()?;
    let worker = "marklab_scipy_uncertain_multitype_mark_worker.py";
    let identity = worker_identity(&repository, worker)?;
    let support = repository.join("workers/python/marklab_worker_support");
    let mut source_digests = identity.worker_sha256;
    for module in ["uncertain_marks.py", "conditional_mark.py"] {
        let source = crate::input_file::read_file(&support.join(module))?;
        source_digests.push_str(&sha256_hex(&source));
    }
    let request = serde_json::json!({
        "format": "marklab.uncertain_mark_interactions_request", "version": 1,
        "backend": {
            "name": "scipy", "version": backend_versions::SCIPY_VERSION,
            "python_version": backend_versions::PYTHON_VERSION,
            "environment_lock_sha256": identity.environment_lock_sha256,
            "worker_sha256": sha256_hex(source_digests.as_bytes())
        },
        "input": input
    });
    let bytes = serde_json::to_vec(&request)?;
    if bytes.len() > 17 * 1024 * 1024 {
        return Err(CliError::Input(
            "uncertain mark request exceeds 17 MiB".into(),
        ));
    }
    let response = run_worker(&repository, worker, &bytes, args.timeout_seconds)?;
    let result: serde_json::Value = serde_json::from_slice(&response)?;
    if result["format"] != "marklab.uncertain_mark_interactions"
        || result["version"] != 1
        || result["backend"] != request["backend"]
        || result["request_sha256"] != sha256_hex(&bytes)
        || result["fit_state"] != "approximate_only"
        || result["claim_status"] != "research_only_uncertain_mark_pseudolikelihood"
    {
        return Err(CliError::Backend(
            "uncertain mark result identity mismatch".into(),
        ));
    }
    publish_json(&args.out, &result)
}
