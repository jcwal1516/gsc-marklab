use std::{
    io::{BufReader, Read},
    path::{Path, PathBuf},
};

use serde::de::DeserializeOwned;

#[cfg(feature = "parquet")]
use super::project_output::publish_new_file;
use super::project_output::write_new_file;
use crate::{
    bounded_file::{self, BoundedFileError, BoundedReader},
    permutation::labels::permute_fixed_count,
    MarklabError, Result,
};
#[cfg(feature = "parquet")]
use crate::{io::parquet::write_filtered_pattern_export_parquet_to, Pattern, PatternMeta};

pub(super) mod agent_competition;
pub(super) mod growth_front;
pub(super) mod level_set;
pub(super) mod mechanistic_tissue;
pub(super) mod phase_field;
pub(super) mod reaction_diffusion;
pub(super) mod spatial_competition;
pub(super) mod summary_matching;
pub(super) mod vascular_transport;

pub(super) fn read_input(path: &Path, label: &str) -> Result<Vec<u8>> {
    const MAXIMUM_INPUT_BYTES: u64 = 16 * 1024 * 1024;
    bounded_file::read(path, MAXIMUM_INPUT_BYTES).map_err(|error| match error {
        BoundedFileError::NotRegular => {
            MarklabError::Validation(format!("{label} input must be a regular file"))
        }
        BoundedFileError::TooLarge { .. } => {
            MarklabError::Validation(format!("{label} input exceeds 16 MiB"))
        }
        BoundedFileError::Io(source) => MarklabError::io(path, source),
    })
}

/// Reads large JSON without holding its text. `subject` names it in "SUBJECT must be ...".
pub(super) fn read_large_json<T: DeserializeOwned>(
    path: &Path,
    subject: &str,
    maximum_mib: u64,
) -> Result<T> {
    let unusable = || {
        MarklabError::Validation(format!(
            "{}: {subject} must be a regular file of at most {maximum_mib} MiB",
            path.display()
        ))
    };
    let reader =
        bounded_file::open_stream(path, maximum_mib * 1024 * 1024).map_err(
            |error| match error {
                BoundedFileError::NotRegular | BoundedFileError::TooLarge { .. } => unusable(),
                BoundedFileError::Io(source) => MarklabError::io(path, source),
            },
        )?;
    parse_large_json(path, reader, unusable)
}

fn parse_large_json<T: DeserializeOwned>(
    path: &Path,
    mut reader: BoundedReader<impl Read>,
    too_large: impl FnOnce() -> MarklabError,
) -> Result<T> {
    let parsed = serde_json::from_reader(BufReader::new(&mut reader));
    // WHY: a file that grew past the limit looks like truncated JSON.
    if reader.exceeded() {
        return Err(too_large());
    }
    parsed.map_err(|error| MarklabError::Validation(format!("{}: {error}", path.display())))
}

fn write_result<T: serde::Serialize>(
    result: std::result::Result<T, marklab_simulation::SimulationError>,
    out: &Path,
) -> Result<()> {
    let result = result.map_err(|error| MarklabError::Validation(error.to_string()))?;
    write_new_file(out, &serde_json::to_vec_pretty(&result)?)
}

pub(super) fn run(n: usize, p: f64, seed: u64, out: PathBuf) -> Result<()> {
    if !(0.0..=1.0).contains(&p) || !p.is_finite() {
        bail!("--p must be a finite probability in [0, 1]");
    }

    let n_marked = (n as f64 * p).round() as usize;
    let labels = permute_fixed_count(n, n_marked, seed)?;

    match out
        .extension()
        .and_then(|value| value.to_str())
        .map(str::to_ascii_lowercase)
        .as_deref()
    {
        Some("csv") => {
            let mut text =
                String::from("x_um,y_um,mark,case_id,timepoint,protein,valid_tumor,valid_ihc\n");
            for (index, label) in labels.iter().copied().enumerate() {
                let x = index as f64;
                text.push_str(&format!("{x},0.0,{label},simulated,post,MSH6,true,true\n"));
            }
            write_new_file(&out, text.as_bytes())?;
        }
        Some("parquet") => {
            #[cfg(feature = "parquet")]
            {
                let pattern = Pattern::from_arrays(
                    (0..n).map(|index| index as f64).collect(),
                    vec![0.0; n],
                    labels,
                    PatternMeta {
                        case_id: "simulated".into(),
                        timepoint: "post".into(),
                        protein: "MSH6".into(),
                        slide_id: None,
                        section_id: None,
                        stain_batch: None,
                        block_id: None,
                        region_id: None,
                    },
                )?;
                publish_new_file(&out, |file| {
                    write_filtered_pattern_export_parquet_to(&pattern, file)
                })?;
            }
            #[cfg(not(feature = "parquet"))]
            bail!("Parquet simulation output requires the parquet feature");
        }
        _ => bail!("simulation output extension must be .parquet or .csv"),
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use std::{io::Cursor, path::Path};

    use super::parse_large_json;
    use crate::{bounded_file::BoundedReader, MarklabError};

    #[test]
    fn json_that_grows_past_the_limit_is_too_large_not_malformed() {
        let source = br#"{"format":"marklab.classifier","version":1}"#.to_vec();
        let reader = BoundedReader::new(Cursor::new(source), 12);

        let error = parse_large_json::<serde_json::Value>(Path::new("model.json"), reader, || {
            MarklabError::Validation("too large".into())
        })
        .expect_err("a source over the limit must be rejected");

        assert_eq!(error.to_string(), "validation failed: too large");
    }
}
