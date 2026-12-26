//! Decompression of page bodies.
//!
//! Every codec appends to an [`Output`] that refuses to grow past the size declared in the page
//! header, and returns `None` for input that breaks the codec's format.

mod brotli;
mod checksum;
mod gzip;
mod lz4;
mod prefix;
mod snappy;
mod zstd;

use crate::{
    error::{invalid, unsupported, Result},
    format::CompressionCodec,
};

pub(crate) fn decompress(codec: CompressionCodec, input: &[u8], size: usize) -> Result<Vec<u8>> {
    if size == 0 {
        return Ok(Vec::new());
    }
    let (name, output) = match codec {
        CompressionCodec::SNAPPY => ("Snappy", exactly(size, input, snappy::decompress)),
        CompressionCodec::GZIP => ("gzip", exactly(size, input, gzip::decompress)),
        CompressionCodec::BROTLI => ("Brotli", exactly(size, input, brotli::decompress)),
        CompressionCodec::ZSTD => ("Zstandard", exactly(size, input, zstd::decompress)),
        CompressionCodec::LZ4_RAW => ("LZ4", exactly(size, input, lz4::block)),
        // The format never defined this codec's framing, so writers disagree about it.
        CompressionCodec::LZ4 => (
            "LZ4",
            exactly(size, input, lz4::hadoop)
                .or_else(|| exactly(size, input, lz4::frames))
                .or_else(|| exactly(size, input, lz4::block)),
        ),
        other => return Err(unsupported(format!("compression codec {}", other.0))),
    };
    output.ok_or_else(|| invalid(format!("a page holds corrupt {name} data")))
}

type Codec = fn(&[u8], &mut Output) -> Option<()>;

fn exactly(size: usize, input: &[u8], codec: Codec) -> Option<Vec<u8>> {
    let mut output = Output {
        bytes: Vec::with_capacity(size.min(input.len().saturating_mul(4))),
        limit: size,
    };
    codec(input, &mut output)?;
    (output.bytes.len() == size).then_some(output.bytes)
}

/// Decompressed bytes, which are also the history that matches copy from.
struct Output {
    bytes: Vec<u8>,
    limit: usize,
}

impl Output {
    fn reserve(&self, length: usize) -> Option<()> {
        (length <= self.limit - self.bytes.len()).then_some(())
    }

    fn literals(&mut self, bytes: &[u8]) -> Option<()> {
        self.reserve(bytes.len())?;
        self.bytes.extend_from_slice(bytes);
        Some(())
    }

    fn push(&mut self, byte: u8) -> Option<()> {
        self.reserve(1)?;
        self.bytes.push(byte);
        Some(())
    }

    fn repeat(&mut self, byte: u8, count: usize) -> Option<()> {
        self.reserve(count)?;
        self.bytes.resize(self.bytes.len() + count, byte);
        Some(())
    }

    /// The source may overlap the bytes that this copy produces.
    fn copy(&mut self, distance: usize, length: usize) -> Option<()> {
        self.reserve(length)?;
        if distance == 0 {
            return None;
        }
        let start = self.bytes.len().checked_sub(distance)?;
        let mut left = length;
        while left > 0 {
            let taken = left.min(self.bytes.len() - start);
            self.bytes.extend_from_within(start..start + taken);
            left -= taken;
        }
        Some(())
    }
}

/// Unread part of a compressed input.
struct Input<'a>(&'a [u8]);

impl<'a> Input<'a> {
    fn take(&mut self, length: usize) -> Option<&'a [u8]> {
        let (taken, rest) = self.0.split_at_checked(length)?;
        self.0 = rest;
        Some(taken)
    }

    fn byte(&mut self) -> Option<u8> {
        self.take(1).map(|bytes| bytes[0])
    }

    /// Little-endian, at most eight bytes.
    fn number(&mut self, width: usize) -> Option<usize> {
        let mut number = [0_u8; 8];
        number[..width].copy_from_slice(self.take(width)?);
        usize::try_from(u64::from_le_bytes(number)).ok()
    }
}

#[cfg(test)]
mod tests;
