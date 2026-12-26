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
    copy::{copy_start, CHUNK},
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
        bytes: vec![0; size.min(input.len().saturating_mul(4)) + CHUNK],
        length: 0,
        limit: size,
    };
    codec(input, &mut output)?;
    output.bytes.truncate(output.length);
    (output.length == size).then_some(output.bytes)
}

/// Decompressed bytes, which are also the history that matches copy from.
struct Output {
    /// At least [`CHUNK`] bytes longer than the decompressed ones, so short copies need no checks.
    bytes: Vec<u8>,
    length: usize,
    limit: usize,
}

impl Output {
    #[inline]
    fn written(&self) -> &[u8] {
        &self.bytes[..self.length]
    }

    fn reserve(&mut self, length: usize) -> Option<()> {
        if length > self.limit - self.length {
            return None;
        }
        let needed = self.length + length + CHUNK;
        if needed > self.bytes.len() {
            let doubled = (self.bytes.len() * 2).min(self.limit + CHUNK);
            self.bytes.resize(needed.max(doubled), 0);
        }
        Some(())
    }

    fn literals(&mut self, bytes: &[u8]) -> Option<()> {
        self.take_literals(&mut Input(bytes), bytes.len())
    }

    fn take_literals(&mut self, input: &mut Input, length: usize) -> Option<()> {
        let rest = input.0.get(length..)?;
        self.reserve(length)?;
        copy_start(input.0, &mut self.bytes[self.length..], length);
        self.length += length;
        input.0 = rest;
        Some(())
    }

    #[inline(always)]
    fn push(&mut self, byte: u8) -> Option<()> {
        if self.length + CHUNK >= self.bytes.len() {
            self.reserve(1)?;
        }
        self.bytes[self.length] = byte;
        self.length += 1;
        Some(())
    }

    fn repeat(&mut self, byte: u8, count: usize) -> Option<()> {
        self.reserve(count)?;
        self.bytes[self.length..self.length + count].fill(byte);
        self.length += count;
        Some(())
    }

    /// The source may overlap the bytes that this copy produces.
    fn copy(&mut self, distance: usize, length: usize) -> Option<()> {
        if distance == 0 {
            return None;
        }
        self.reserve(length)?;
        let start = self.length.checked_sub(distance)?;
        let end = self.length + length;
        if distance >= CHUNK && length <= 4 * CHUNK {
            for done in (0..length).step_by(CHUNK) {
                let chunk: [u8; CHUNK] = *self.bytes[start + done..].first_chunk()?;
                *self.bytes[self.length + done..].first_chunk_mut()? = chunk;
            }
            self.length = end;
        }
        while self.length < end {
            let taken = (end - self.length).min(self.length - start);
            self.bytes.copy_within(start..start + taken, self.length);
            self.length += taken;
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
