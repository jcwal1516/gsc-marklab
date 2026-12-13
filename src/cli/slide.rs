use std::{
    ffi::OsString,
    fs::{self, File},
    io::{BufWriter, Write},
    path::{Path, PathBuf},
};

use super::project_output::{publish_new_file, write_new_file};
use crate::{MarklabError, RegionRequest, Result, SlideOpenOptions, SlideReader};

const MAX_CLI_REGION_PIXELS: u64 = 16_777_216;

#[derive(clap::Args, Debug)]
pub struct ExtractRequest {
    /// Whole-slide image to inspect or extract from.
    pub slide: PathBuf,
    /// Image scene index to inspect or extract.
    #[arg(long, default_value_t = 0)]
    pub scene: usize,
    /// Image series index to extract.
    #[arg(long, default_value_t = 0)]
    pub series: usize,
    /// Image pyramid level to extract.
    #[arg(long, default_value_t = 0)]
    pub level: u32,
    /// Image depth index to extract.
    #[arg(long, default_value_t = 0)]
    pub z: u32,
    /// Image channel index to extract.
    #[arg(long, default_value_t = 0)]
    pub c: u32,
    /// Image time index to extract.
    #[arg(long, default_value_t = 0)]
    pub t: u32,
    /// Horizontal origin of the extracted image region.
    #[arg(long)]
    pub x: u64,
    /// Vertical origin of the extracted image region.
    #[arg(long)]
    pub y: u64,
    /// Width of the extracted region in pixels.
    #[arg(long)]
    pub width: u32,
    /// Height of the extracted region in pixels.
    #[arg(long)]
    pub height: u32,
    /// Destination for the generated output.
    #[arg(long)]
    pub output: PathBuf,
    /// Allow replacement of an existing extraction output.
    #[arg(long)]
    pub force: bool,
}

pub fn inspect(slide_path: PathBuf, output: Option<PathBuf>) -> Result<()> {
    let slide = SlideReader::open(&slide_path)?;
    let json = serde_json::to_string_pretty(slide.metadata())?;
    if let Some(output) = output {
        write_new_file(&output, json.as_bytes())?;
    } else {
        println!("{json}");
    }
    Ok(())
}

pub fn extract(request: ExtractRequest) -> Result<()> {
    if request.output.exists() && !request.force {
        return Err(MarklabError::Validation(format!(
            "refusing to overwrite existing output {}; pass --force to replace it",
            request.output.display()
        )));
    }
    let slide = SlideReader::open_with_options(
        &request.slide,
        SlideOpenOptions {
            max_region_pixels: MAX_CLI_REGION_PIXELS,
        },
    )?;
    let region_request = RegionRequest {
        scene: request.scene,
        series: request.series,
        level: request.level,
        plane: crate::PlaneSelection {
            z: request.z,
            c: request.c,
            t: request.t,
        },
        x: request.x,
        y: request.y,
        width: request.width,
        height: request.height,
    };
    let region = slide.read_region_rgba(&region_request)?;
    let output = request.output.as_path();
    let write_png = |file: &mut File| {
        let mut writer = BufWriter::new(file);
        image::write_buffer_with_format(
            &mut writer,
            &region.pixels,
            region.width,
            region.height,
            image::ColorType::Rgba8,
            image::ImageFormat::Png,
        )?;
        writer
            .flush()
            .map_err(|source| MarklabError::io(output, source))
    };
    if request.force {
        replace_file(output, write_png)
    } else {
        publish_new_file(output, write_png)
    }
}

/// Replace `path` with what `write` produces: published exclusively as a staging file beside
/// `path` and then renamed over it, so `path` holds the previous file or the complete new one.
fn replace_file(path: &Path, write: impl FnOnce(&mut File) -> Result<()>) -> Result<()> {
    let file_name = path.file_name().ok_or_else(|| {
        MarklabError::Validation(format!("output path must name a file: {}", path.display()))
    })?;
    let mut staging_name = OsString::from(".");
    staging_name.push(file_name);
    staging_name.push(format!(".marklab-replace-{}.tmp", std::process::id()));
    let staging = path.with_file_name(staging_name);
    publish_new_file(&staging, write)?;
    fs::rename(&staging, path).map_err(|source| {
        let _ = fs::remove_file(&staging);
        MarklabError::io(path, source)
    })
}
