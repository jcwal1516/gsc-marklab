use std::path::{Path, PathBuf};

#[cfg(feature = "parquet")]
use super::project_output::publish_new_file;
use super::project_output::write_new_file;
use crate::{
    bounded_file::{self, BoundedFileError},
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
