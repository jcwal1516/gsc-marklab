//! Little-endian bit packing, variable-length integers and Parquet's hybrid of run-length and
//! bit-packed values, which encodes levels, booleans and dictionary indices.

use arrow::buffer::Buffer;

use crate::error::{invalid, truncated, Result};

const GROUP: usize = 8;
/// A bit-packed run is closed at this many groups, so its header always fits one byte.
const MAXIMUM_PACKED_GROUPS: usize = 63;

pub(crate) fn mask(width: u32) -> u64 {
    match width {
        0 => 0,
        width => u64::MAX >> (64 - width.min(64)),
    }
}

pub(crate) fn bits_for(value: u32) -> u32 {
    u32::BITS - value.leading_zeros()
}

/// Reads `width` (at most 64) bits that start at bit `start`. Bits past the end read as zero.
#[inline]
pub(crate) fn read_bits(data: &[u8], start: usize, width: u32) -> u64 {
    // Eight bytes hold any value of this width, wherever it starts in the first byte.
    if width <= 57 {
        if let Some(bytes) = data.get(start / 8..).and_then(|data| data.first_chunk()) {
            return u64::from_le_bytes(*bytes) >> (start % 8) & mask(width);
        }
    }
    let first = (start / 8).min(data.len());
    let last = (first + 9).min(data.len());
    let mut window = [0_u8; 16];
    window[..last - first].copy_from_slice(&data[first..last]);
    (u128::from_le_bytes(window) >> (start % 8)) as u64 & mask(width)
}

pub(crate) fn read_varint(data: &[u8], position: &mut usize) -> Result<u64> {
    let mut value = 0_u64;
    for shift in (0..64).step_by(7) {
        let byte = *data
            .get(*position)
            .ok_or_else(|| truncated("a variable-length integer"))?;
        *position += 1;
        let payload = u64::from(byte & 0x7f);
        if shift == 63 && payload > 1 {
            break;
        }
        value |= payload << shift;
        if byte & 0x80 == 0 {
            return Ok(value);
        }
    }
    Err(invalid("a variable-length integer exceeds 64 bits"))
}

pub(crate) fn read_zigzag(data: &[u8], position: &mut usize) -> Result<i64> {
    read_varint(data, position).map(from_zigzag)
}

pub(crate) fn from_zigzag(encoded: u64) -> i64 {
    (encoded >> 1) as i64 ^ -((encoded & 1) as i64)
}

pub(crate) fn write_varint(mut value: u64, output: &mut Vec<u8>) {
    while value >= 0x80 {
        output.push(value as u8 | 0x80);
        value >>= 7;
    }
    output.push(value as u8);
}

/// Decodes hybrid values on demand. A run of a few bytes can declare billions of values, so
/// callers ask for no more than they are about to use.
pub(crate) struct HybridDecoder {
    data: Buffer,
    position: usize,
    width: u32,
    left: usize,
    /// The repeated value, or `None` while a bit-packed run is being read.
    repeated: Option<u32>,
    bit: usize,
}

impl HybridDecoder {
    pub(crate) fn new(data: Buffer, width: u32) -> Result<Self> {
        if width > u32::BITS {
            return Err(invalid(format!("run-length bit width {width} exceeds 32")));
        }
        Ok(Self {
            data,
            position: 0,
            width,
            left: 0,
            repeated: None,
            bit: 0,
        })
    }

    pub(crate) fn read_values(&mut self, count: usize, output: &mut Vec<u32>) -> Result<()> {
        let mut needed = count;
        while needed > 0 {
            if self.left == 0 {
                self.next_run()?;
                continue;
            }
            let taken = needed.min(self.left);
            if let Some(value) = self.repeated {
                output.resize(output.len() + taken, value);
            } else {
                let (data, first, width) = (self.data.as_slice(), self.bit, self.width);
                let bit = |index| first + index * width as usize;
                output.extend((0..taken).map(|index| read_bits(data, bit(index), width) as u32));
                self.bit = bit(taken);
            }
            self.left -= taken;
            needed -= taken;
        }
        Ok(())
    }

    fn next_run(&mut self) -> Result<()> {
        let header = read_varint(&self.data, &mut self.position)?;
        let count = usize::try_from(header >> 1).map_err(|_| invalid("a run is too long"))?;
        let remaining = self.data.len() - self.position;
        if header & 1 == 0 {
            let bytes = self.width.div_ceil(8) as usize;
            if bytes > remaining {
                return Err(truncated("a run-length value"));
            }
            let value = read_bits(&self.data, self.position * 8, bytes as u32 * 8);
            if value > mask(self.width) {
                return Err(invalid("a run-length value exceeds its bit width"));
            }
            self.position += bytes;
            self.repeated = Some(value as u32);
            self.left = count;
        } else {
            let declared = count
                .checked_mul(GROUP)
                .ok_or_else(|| invalid("a run is too long"))?;
            // Some writers drop the unused bytes of the last group.
            self.left = match self.width as usize {
                0 => declared,
                width => declared.min(remaining * 8 / width),
            };
            self.repeated = None;
            self.bit = self.position * 8;
            self.position += count
                .checked_mul(self.width as usize)
                .map_or(remaining, |bytes| bytes.min(remaining));
        }
        Ok(())
    }
}

/// Encodes hybrid values. Eight equal values in an aligned group start a run-length run; other
/// groups are bit-packed. Marklab's embedding artifacts are identified by their bytes, so these
/// choices are part of their format.
#[derive(Debug)]
pub(crate) struct HybridEncoder {
    width: u32,
    output: Vec<u8>,
    /// Values of the open bit-packed run, including a partial last group.
    pending: Vec<u32>,
    current: u32,
    repeats: usize,
}

impl HybridEncoder {
    pub(crate) fn new(width: u32) -> Self {
        Self {
            width,
            output: Vec::new(),
            pending: Vec::new(),
            current: 0,
            repeats: 0,
        }
    }

    pub(crate) fn put(&mut self, value: u32) {
        if self.current == value {
            self.repeats += 1;
            if self.repeats > GROUP {
                return;
            }
        } else {
            if self.repeats >= GROUP {
                self.close_repeated();
            }
            self.repeats = 1;
            self.current = value;
        }
        self.pending.push(value);
        if self.pending.len().is_multiple_of(GROUP) {
            if self.repeats >= GROUP {
                self.pending.truncate(self.pending.len() - GROUP);
                self.close_packed();
            } else {
                if self.pending.len() / GROUP >= MAXIMUM_PACKED_GROUPS {
                    self.close_packed();
                }
                self.repeats = 0;
            }
        }
    }

    pub(crate) fn put_repeated(&mut self, value: u32, count: usize) {
        let mut left = count;
        while left > 0 && !(self.repeats >= GROUP && self.current == value) {
            self.put(value);
            left -= 1;
        }
        self.repeats += left;
    }

    /// Leaves the encoder ready for another stream.
    pub(crate) fn finish(&mut self) -> Vec<u8> {
        let tail = self.pending.len() % GROUP;
        let one_run = self.pending.len() == tail && (self.repeats == tail || tail == 0);
        if self.repeats > 0 && one_run {
            self.close_repeated();
        } else {
            if tail > 0 {
                self.pending.resize(self.pending.len() + GROUP - tail, 0);
            }
            self.close_packed();
        }
        self.repeats = 0;
        self.current = 0;
        std::mem::take(&mut self.output)
    }

    fn close_repeated(&mut self) {
        write_varint((self.repeats as u64) << 1, &mut self.output);
        let bytes = self.width.div_ceil(8) as usize;
        self.output
            .extend_from_slice(&self.current.to_le_bytes()[..bytes]);
        self.pending.clear();
        self.repeats = 0;
    }

    fn close_packed(&mut self) {
        if self.pending.is_empty() {
            return;
        }
        let groups = self.pending.len() / GROUP;
        self.output.push((groups << 1) as u8 | 1);
        let mut buffer = 0_u64;
        let mut filled = 0;
        for value in self.pending.drain(..) {
            buffer |= u64::from(value) << filled;
            filled += self.width;
            while filled >= 8 {
                self.output.push(buffer as u8);
                buffer >>= 8;
                filled -= 8;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn encoded(width: u32, values: &[u32]) -> Vec<u8> {
        let mut encoder = HybridEncoder::new(width);
        for &value in values {
            encoder.put(value);
        }
        encoder.finish()
    }

    fn decoded(width: u32, bytes: Vec<u8>, count: usize) -> Result<Vec<u32>> {
        let mut decoder = HybridDecoder::new(Buffer::from_vec(bytes), width)?;
        let mut output = Vec::new();
        // Uneven requests cross run boundaries.
        while output.len() < count {
            decoder.read_values((count - output.len()).min(5), &mut output)?;
        }
        Ok(output)
    }

    #[test]
    fn hybrid_encoding_matches_the_specification_examples() {
        // Bit-packing 0..=7 at width three is the example in the format's Encodings.md.
        assert_eq!(
            encoded(3, &[0, 1, 2, 3, 4, 5, 6, 7]),
            [3, 0b1000_1000, 0b1100_0110, 0b1111_1010]
        );
        assert_eq!(encoded(1, &[1; 3]), [6, 1]);
        assert_eq!(encoded(1, &[1; 1024]), [0x80, 0x10, 1]);
        // A partial group that does not repeat is padded with zeros.
        assert_eq!(encoded(1, &[0, 1, 1, 0, 1, 1]), [3, 0b0011_0110]);
        assert_eq!(encoded(0, &[0; 20]), [40]);
        assert!(encoded(1, &[]).is_empty());
    }

    #[test]
    fn hybrid_values_round_trip_across_run_shapes() {
        let mut values = Vec::new();
        for index in 0..5_000_u32 {
            values.push(match index / 700 {
                block if block % 3 == 0 => block,
                block if block % 3 == 1 => index % 511,
                _ => index / 5 % 511,
            });
        }
        for width in [9, 17, 32] {
            let bytes = encoded(width, &values);
            assert_eq!(decoded(width, bytes, values.len()).expect("decode"), values);
        }
        let mut repeated = HybridEncoder::new(9);
        repeated.put(3);
        repeated.put_repeated(4, 300);
        repeated.put_repeated(5, 2);
        let mut expected = vec![3];
        expected.extend([4; 300]);
        expected.extend([5; 2]);
        assert_eq!(repeated.finish(), encoded(9, &expected));
    }

    #[test]
    fn hybrid_decoding_rejects_truncated_and_oversized_runs() {
        assert!(decoded(1, vec![], 1).is_err());
        assert!(decoded(1, vec![6], 1).is_err());
        assert!(decoded(1, vec![6, 1], 4).is_err());
        assert!(decoded(1, vec![6, 2], 1).is_err());
        assert!(decoded(8, vec![3, 1, 2], 3).is_err());
        assert_eq!(decoded(8, vec![3, 1, 2], 2).expect("short group"), [1, 2]);
        assert!(HybridDecoder::new(Buffer::from_vec(vec![0_u8]), 33).is_err());
        // Two billion declared values cost nothing until they are asked for.
        let mut long = HybridDecoder::new(
            Buffer::from_vec(vec![0xfe_u8, 0xff, 0xff, 0xff, 0x0f, 1]),
            1,
        )
        .expect("decoder");
        let mut output = Vec::new();
        long.read_values(3, &mut output).expect("prefix");
        assert_eq!(output, [1, 1, 1]);
    }

    #[test]
    fn variable_length_integers_round_trip_and_reject_overflow() {
        for value in [0, 1, 127, 128, 300, u64::from(u32::MAX), u64::MAX] {
            let mut bytes = Vec::new();
            write_varint(value, &mut bytes);
            let mut position = 0;
            assert_eq!(read_varint(&bytes, &mut position).expect("varint"), value);
            assert_eq!(position, bytes.len());
        }
        assert!(read_varint(&[0x80], &mut 0).is_err());
        assert!(read_varint(&[0xff; 10], &mut 0).is_err());
        assert_eq!(read_zigzag(&[3], &mut 0).expect("zigzag"), -2);
    }
}
