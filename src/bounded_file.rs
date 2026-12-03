//! Bounded reads of untrusted input files.
//!
//! The library and the `marklab` binary share this file, so it depends on no crate error type:
//! each caller maps [`BoundedFileError`] to its own error variant and message.
//!
//! Every form follows one algorithm: stat the path and reject anything but a regular file within
//! the limit (opening a FIFO would block), open it, check the open handle again (the path may
//! have been swapped), and read at most one byte past the limit, failing if that byte arrives,
//! so a file that grows after the checks is rejected rather than silently truncated.

use std::{
    fs::{self, File, Metadata},
    io::{self, Read},
    path::Path,
};

/// Why a bounded open or read failed.
#[derive(Debug)]
pub(crate) enum BoundedFileError {
    /// The path, or the handle opened from it, is not a regular file.
    NotRegular,
    /// More than `limit` bytes are present, or arrived while reading.
    TooLarge { limit: u64 },
    /// The file could not be inspected, opened or read.
    Io(io::Error),
}

/// Open `path` as a regular file of at most `max_bytes`, checking the path and then the open
/// handle. For consumers that need `Seek`; sequential consumers use [`open_stream`], which also
/// catches growth after the check.
pub(crate) fn open(path: &Path, max_bytes: u64) -> Result<File, BoundedFileError> {
    Ok(open_checked(path, max_bytes)?.0)
}

/// Open `path` for a sequential read that fails once more than `max_bytes` arrive.
pub(crate) fn open_stream(
    path: &Path,
    max_bytes: u64,
) -> Result<BoundedReader<File>, BoundedFileError> {
    Ok(BoundedReader::new(open(path, max_bytes)?, max_bytes))
}

/// Read a regular file of at most `max_bytes`.
pub(crate) fn read(path: &Path, max_bytes: u64) -> Result<Vec<u8>, BoundedFileError> {
    let (file, length) = open_checked(path, max_bytes)?;
    let mut reader = BoundedReader::new(file, max_bytes);
    // `length` is within `max_bytes`, so the reservation is bounded by the caller's limit.
    let mut bytes = Vec::with_capacity(usize::try_from(length).unwrap_or(0));
    match reader.read_to_end(&mut bytes) {
        Ok(_) => Ok(bytes),
        Err(_) if reader.exceeded() => Err(BoundedFileError::TooLarge { limit: max_bytes }),
        Err(source) => Err(BoundedFileError::Io(source)),
    }
}

fn open_checked(path: &Path, max_bytes: u64) -> Result<(File, u64), BoundedFileError> {
    check(
        &fs::metadata(path).map_err(BoundedFileError::Io)?,
        max_bytes,
    )?;
    let file = File::open(path).map_err(BoundedFileError::Io)?;
    let length = check(&file.metadata().map_err(BoundedFileError::Io)?, max_bytes)?;
    Ok((file, length))
}

fn check(metadata: &Metadata, max_bytes: u64) -> Result<u64, BoundedFileError> {
    if !metadata.is_file() {
        return Err(BoundedFileError::NotRegular);
    }
    if metadata.len() > max_bytes {
        return Err(BoundedFileError::TooLarge { limit: max_bytes });
    }
    Ok(metadata.len())
}

/// A reader that yields at most `limit` bytes and fails, rather than truncating, when more
/// arrive. A consumer that sees a read error checks [`BoundedReader::exceeded`] to tell the
/// limit apart from other failures, since parsers wrap the underlying I/O error.
pub(crate) struct BoundedReader<R> {
    inner: R,
    limit: u64,
    consumed: u64,
}

impl<R> BoundedReader<R> {
    pub(crate) fn new(inner: R, limit: u64) -> Self {
        Self {
            inner,
            limit,
            consumed: 0,
        }
    }

    /// Whether more than the limit arrived.
    pub(crate) fn exceeded(&self) -> bool {
        self.consumed > self.limit
    }

    fn limit_error(&self) -> io::Error {
        io::Error::new(
            io::ErrorKind::InvalidData,
            format!("input exceeds the {}-byte limit", self.limit),
        )
    }
}

impl<R: Read> Read for BoundedReader<R> {
    fn read(&mut self, buffer: &mut [u8]) -> io::Result<usize> {
        if self.exceeded() {
            return Err(self.limit_error());
        }
        // One byte past the limit is enough to detect growth.
        let allowed = (self.limit - self.consumed).saturating_add(1);
        let length = buffer
            .len()
            .min(usize::try_from(allowed).unwrap_or(usize::MAX));
        let read = self.inner.read(&mut buffer[..length])?;
        self.consumed = self.consumed.saturating_add(read as u64);
        if self.exceeded() {
            return Err(self.limit_error());
        }
        Ok(read)
    }
}

#[cfg(test)]
mod tests {
    use std::io::{Cursor, Read};

    use super::{open, open_stream, read, BoundedFileError, BoundedReader};

    #[test]
    fn accepts_a_file_exactly_at_the_limit_and_rejects_one_byte_more() {
        let directory = tempfile::tempdir().expect("temporary directory");
        let file = directory.path().join("input.bin");
        std::fs::write(&file, b"abc").expect("fixture");

        assert_eq!(read(&file, 3).expect("file at the limit"), b"abc");
        let mut streamed = Vec::new();
        open_stream(&file, 3)
            .expect("stream at the limit")
            .read_to_end(&mut streamed)
            .expect("streamed read");
        assert_eq!(streamed, b"abc");

        assert!(matches!(
            read(&file, 2),
            Err(BoundedFileError::TooLarge { limit: 2 })
        ));
        assert!(matches!(
            open(&file, 2),
            Err(BoundedFileError::TooLarge { limit: 2 })
        ));
        assert!(matches!(
            open_stream(&file, 2),
            Err(BoundedFileError::TooLarge { limit: 2 })
        ));
    }

    #[test]
    fn rejects_a_directory_and_a_missing_path() {
        let directory = tempfile::tempdir().expect("temporary directory");

        assert!(matches!(
            read(directory.path(), 1024),
            Err(BoundedFileError::NotRegular)
        ));
        assert!(matches!(
            open(directory.path(), 1024),
            Err(BoundedFileError::NotRegular)
        ));
        assert!(matches!(
            read(&directory.path().join("missing"), 1024),
            Err(BoundedFileError::Io(error)) if error.kind() == std::io::ErrorKind::NotFound
        ));
    }

    #[cfg(unix)]
    #[test]
    fn rejects_a_fifo_without_opening_it() {
        let directory = tempfile::tempdir().expect("temporary directory");
        let fifo = directory.path().join("input.fifo");
        let created = std::process::Command::new("mkfifo")
            .arg(&fifo)
            .status()
            .is_ok_and(|status| status.success());
        if !created {
            eprintln!("skipping: mkfifo is unavailable");
            return;
        }

        // Opening a FIFO with no writer blocks, so returning at all shows it was not opened.
        assert!(matches!(
            read(&fifo, 1024),
            Err(BoundedFileError::NotRegular)
        ));
        assert!(matches!(
            open_stream(&fifo, 1024),
            Err(BoundedFileError::NotRegular)
        ));
    }

    #[test]
    fn reports_growth_past_the_limit_instead_of_truncating() {
        // A source that holds more than the limit models a file that grew after the size check.
        let mut grown = BoundedReader::new(Cursor::new(b"abcd".to_vec()), 3);
        let mut bytes = Vec::new();
        let error = grown
            .read_to_end(&mut bytes)
            .expect_err("growth is an error");
        assert!(grown.exceeded());
        assert!(error.to_string().contains("exceeds the 3-byte limit"));
        assert!(grown.read(&mut [0; 8]).is_err(), "the reader stays failed");

        let mut exact = BoundedReader::new(Cursor::new(b"abc".to_vec()), 3);
        let mut bytes = Vec::new();
        exact.read_to_end(&mut bytes).expect("source at the limit");
        assert_eq!(bytes, b"abc");
        assert!(!exact.exceeded());
    }
}
