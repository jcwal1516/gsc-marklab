use std::{fmt::Display, path::PathBuf};

use serde::{de::DeserializeOwned, Serialize};

use crate::{cli_error::CliError, exclusive_json_output, input_file::read_specification};

#[derive(Debug, clap::Args)]
pub(crate) struct SpecFiles {
    /// JSON specification containing observations and settings for this analysis.
    #[arg(long)]
    pub(crate) input: PathBuf,
    /// Destination for the analysis output.
    #[arg(long)]
    pub(crate) out: PathBuf,
}

impl SpecFiles {
    pub(crate) fn run<S: DeserializeOwned, R: Serialize, E: Display>(
        self,
        namespace: &str,
        analyze: impl FnOnce(S) -> Result<R, E>,
    ) -> Result<(), CliError> {
        self.run_bytes(namespace, |bytes| {
            let spec = serde_json::from_slice(bytes)?;
            analyze(spec).map_err(|error| CliError::Input(error.to_string()))
        })
    }

    pub(crate) fn run_bytes<R: Serialize>(
        self,
        namespace: &str,
        analyze: impl FnOnce(&[u8]) -> Result<R, CliError>,
    ) -> Result<(), CliError> {
        let bytes = read_specification(&self.input)?;
        let result = analyze(&bytes)?;
        exclusive_json_output::publish_json(&self.out, &result, namespace)
    }
}

/// Use with `mut_args`. `mut_arg` would move `--input` to the end of the usage line.
pub(crate) fn input_help(help: &'static str) -> impl FnMut(clap::Arg) -> clap::Arg {
    move |arg| {
        if arg.get_id() == "input" {
            arg.help(help)
        } else {
            arg
        }
    }
}
