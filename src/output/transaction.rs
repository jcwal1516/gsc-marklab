use std::{
    ffi::OsString,
    fs,
    io::{BufWriter, Write},
    path::{Path, PathBuf},
    sync::atomic::{AtomicU64, Ordering},
};

use serde::Serialize;

use crate::errors::{MarklabError, Result};

static TEMPORARY_DIRECTORY_SEQUENCE: AtomicU64 = AtomicU64::new(0);

pub(crate) struct OutputTransaction {
    final_path: PathBuf,
    staging_path: PathBuf,
    replace_empty_target: bool,
    committed: bool,
}

impl OutputTransaction {
    pub(crate) fn new(final_path: &Path) -> Result<Self> {
        let file_name = final_path.file_name().ok_or_else(|| {
            MarklabError::Validation(format!(
                "output path must name a run directory: {}",
                final_path.display()
            ))
        })?;
        let replace_empty_target = require_new_or_empty_directory(final_path)?;
        let parent = final_path.parent().unwrap_or_else(|| Path::new("."));
        fs::create_dir_all(parent).map_err(|source| MarklabError::io(parent, source))?;

        let staging_path = create_staging_directory(parent, file_name)?;
        Ok(Self {
            final_path: final_path.to_path_buf(),
            staging_path,
            replace_empty_target,
            committed: false,
        })
    }

    pub(crate) fn staging_path(&self) -> &Path {
        &self.staging_path
    }

    pub(crate) fn write(&self, name: &str, contents: impl AsRef<[u8]>) -> Result<()> {
        let path = self.staging_path.join(name);
        fs::write(&path, contents).map_err(|source| MarklabError::io(&path, source))
    }

    pub(crate) fn write_pretty_json(&self, name: &str, value: &impl Serialize) -> Result<()> {
        let path = self.staging_path.join(name);
        let file = fs::File::create(&path).map_err(|source| MarklabError::io(&path, source))?;
        let mut writer = BufWriter::new(file);
        serde_json::to_writer_pretty(&mut writer, value)?;
        writer
            .flush()
            .map_err(|source| MarklabError::io(&path, source))
    }

    pub(crate) fn commit(mut self) -> Result<()> {
        if self.replace_empty_target {
            fs::remove_dir(&self.final_path)
                .map_err(|source| MarklabError::io(&self.final_path, source))?;
        }
        fs::rename(&self.staging_path, &self.final_path)
            .map_err(|source| MarklabError::io(&self.final_path, source))?;
        self.committed = true;
        Ok(())
    }
}

/// Returns whether an empty directory already occupies the path.
pub(crate) fn require_new_or_empty_directory(final_path: &Path) -> Result<bool> {
    match fs::symlink_metadata(final_path) {
        Ok(metadata) => {
            if metadata.file_type().is_symlink() || !metadata.is_dir() {
                return Err(MarklabError::Validation(format!(
                    "output path must be a directory and may not be a symbolic link: {}",
                    final_path.display()
                )));
            }
            if fs::read_dir(final_path)
                .map_err(|source| MarklabError::io(final_path, source))?
                .next()
                .is_some()
            {
                return Err(MarklabError::Validation(format!(
                    "refusing to overwrite non-empty output directory: {}",
                    final_path.display()
                )));
            }
            Ok(true)
        }
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(false),
        Err(source) => Err(MarklabError::io(final_path, source)),
    }
}

impl Drop for OutputTransaction {
    fn drop(&mut self) {
        if !self.committed {
            let _ = fs::remove_dir_all(&self.staging_path);
        }
    }
}

#[cfg(feature = "cli")]
pub(super) fn write_run_files(
    out: &Path,
    result_json: &str,
    manifest_json: &str,
    report: &str,
) -> Result<()> {
    let transaction = OutputTransaction::new(out)?;
    for (name, text) in [
        ("result.json", result_json),
        ("run_manifest.json", manifest_json),
        ("report.md", report),
    ] {
        transaction.write(name, text)?;
    }
    transaction.commit()
}

fn create_staging_directory(parent: &Path, file_name: &std::ffi::OsStr) -> Result<PathBuf> {
    for _ in 0..32 {
        let sequence = TEMPORARY_DIRECTORY_SEQUENCE.fetch_add(1, Ordering::Relaxed);
        let mut temporary_name = OsString::from(".");
        temporary_name.push(file_name);
        temporary_name.push(format!(".marklab-tmp-{}-{sequence}", std::process::id()));
        let path = parent.join(temporary_name);
        match fs::create_dir(&path) {
            Ok(()) => return Ok(path),
            Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(source) => return Err(MarklabError::io(&path, source)),
        }
    }
    Err(MarklabError::Io {
        path: parent.to_path_buf(),
        source: std::io::Error::new(
            std::io::ErrorKind::AlreadyExists,
            "could not reserve a unique temporary output directory",
        ),
    })
}
