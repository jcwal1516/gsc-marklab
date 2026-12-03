use std::{fs, path::PathBuf};

use clap::{Args, Subcommand};
use marklab_bayes::{backend_versions, is_worker_timeout};
use marklab_topology::sha256_hex;

use super::super::topology::{publish_json, read_input};
use super::worker_assets;
use crate::cli_error::CliError;
use crate::worker_process::{run_python_worker, WorkerBackend};

#[derive(Debug, Args)]
pub(crate) struct JointEmbeddingArgs {
    /// Paired numeric views, observation IDs and independent group IDs (JSON, at most 16 MiB).
    #[arg(long)]
    input: PathBuf,
    /// New result file; existing files are preserved.
    #[arg(long)]
    out: PathBuf,
    /// Maximum execution time for the pinned CPU worker, in seconds (1 to 3600).
    #[arg(long, default_value_t = 300)]
    timeout_seconds: u64,
}

#[derive(Debug, Subcommand)]
pub(crate) enum JointEmbeddingCommand {
    /// Fit reusable, group-balanced linear projections of two paired feature views.
    Fit(JointEmbeddingArgs),
    /// Apply a fitted model to schema-compatible paired observations without refitting.
    Transform {
        #[command(flatten)]
        args: JointEmbeddingArgs,
        /// Fit result produced by joint-embedding fit (JSON, at most 16 MiB).
        #[arg(long)]
        model: PathBuf,
    },
    /// Compare representations and original features using nested independent-group folds.
    Evaluate(JointEmbeddingArgs),
}

pub(super) fn run(command: JointEmbeddingCommand) -> Result<(), CliError> {
    let (action, args, model) = match command {
        JointEmbeddingCommand::Fit(args) => ("fit", args, None),
        JointEmbeddingCommand::Transform { args, model } => ("transform", args, Some(model)),
        JointEmbeddingCommand::Evaluate(args) => ("evaluate", args, None),
    };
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
    let input: serde_json::Value = serde_json::from_slice(&read_input(&args.input)?)?;
    let model: Option<serde_json::Value> = model
        .map(|path| -> Result<_, CliError> { Ok(serde_json::from_slice(&read_input(&path)?)?) })
        .transpose()?;
    let assets = worker_assets::load("marklab_jax_joint_embedding_worker.py")?;
    let request = serde_json::json!({
        "format": "marklab.joint_embedding_request", "version": 1,
        "backend": {
            "name": "jax", "version": backend_versions::JAX_VERSION,
            "python_version": backend_versions::PYTHON_VERSION,
            "environment_lock_sha256": assets.environment_lock_sha256,
            "worker_sha256": assets.worker_sha256
        },
        "action": action, "input": input, "model": model
    });
    let bytes = serde_json::to_vec(&request)?;
    if bytes.len() > 34 * 1024 * 1024 {
        return Err(CliError::Input(
            "joint-embedding request exceeds 34 MiB".into(),
        ));
    }
    let response = run_python_worker(
        &assets.repository,
        &assets.worker_path,
        &bytes,
        args.timeout_seconds,
        WorkerBackend::jax_cpu("JAX worker"),
    )?;
    let result: serde_json::Value = serde_json::from_slice(&response)?;
    if result["format"] != format!("marklab.joint_embedding_{action}")
        || result["version"] != 1
        || result["backend"] != request["backend"]
        || result["request_sha256"] != sha256_hex(&bytes)
        || result["claim_status"] != "research_only"
    {
        return Err(CliError::Backend(
            "joint-embedding result identity mismatch".into(),
        ));
    }
    publish_json(&args.out, &result)
}
