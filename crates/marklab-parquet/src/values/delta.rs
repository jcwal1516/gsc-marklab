//! `DELTA_BINARY_PACKED` integers.

use std::ops::Range;

use arrow::buffer::Buffer;

use crate::{
    bits::{read_bits, read_varint, read_zigzag},
    error::{invalid, truncated, Result},
};

/// Decodes on demand, because a miniblock of zero-width deltas takes no space.
#[derive(Clone, Debug)]
pub(super) struct DeltaDecoder {
    data: Buffer,
    /// First byte after the headers and miniblocks entered so far.
    position: usize,
    miniblocks_per_block: usize,
    miniblock_values: usize,
    left: usize,
    /// Whether the value stored in the header is still to be returned.
    header_value: bool,
    last: i64,
    minimum_delta: i64,
    /// Bit widths of the block's miniblocks that have not been entered.
    widths: Range<usize>,
    width: u32,
    miniblock_left: usize,
    bit: usize,
}

impl DeltaDecoder {
    pub(super) fn new(data: Buffer, start: usize) -> Result<Self> {
        let mut position = start;
        let mut size = |what: &str| {
            read_varint(&data, &mut position).and_then(|value| {
                usize::try_from(value).map_err(|_| invalid(format!("delta {what} is too large")))
            })
        };
        let block_values = size("block size")?;
        let miniblocks_per_block = size("miniblock count")?;
        let left = size("value count")?;
        let last = read_zigzag(&data, &mut position)?;
        if block_values == 0
            || !block_values.is_multiple_of(128)
            || miniblocks_per_block == 0
            || !block_values.is_multiple_of(miniblocks_per_block)
            || !(block_values / miniblocks_per_block).is_multiple_of(32)
        {
            return Err(invalid(format!(
                "delta blocks of {block_values} values in {miniblocks_per_block} miniblocks"
            )));
        }
        Ok(Self {
            data,
            position,
            miniblocks_per_block,
            miniblock_values: block_values / miniblocks_per_block,
            left,
            header_value: left > 0,
            last,
            minimum_delta: 0,
            widths: 0..0,
            width: 0,
            miniblock_left: 0,
            bit: 0,
        })
    }

    /// A 32-bit column uses the low half of each value: the format defines its arithmetic modulo
    /// the column's width.
    pub(super) fn read_values(&mut self, count: usize, output: &mut Vec<i64>) -> Result<()> {
        if count > self.left {
            return Err(truncated("a delta-encoded page"));
        }
        let mut needed = count;
        self.left -= count;
        if needed > 0 && self.header_value {
            self.header_value = false;
            output.push(self.last);
            needed -= 1;
        }
        while needed > 0 {
            if self.miniblock_left == 0 {
                self.next_miniblock()?;
            }
            let taken = needed.min(self.miniblock_left);
            let width = self.width as usize;
            if (self.data.len() * 8 - self.bit) / width.max(1) < taken && width > 0 {
                return Err(truncated("a delta miniblock"));
            }
            for _ in 0..taken {
                let delta = read_bits(&self.data, self.bit, self.width) as i64;
                self.bit += width;
                self.last = self
                    .last
                    .wrapping_add(self.minimum_delta)
                    .wrapping_add(delta);
                output.push(self.last);
            }
            self.miniblock_left -= taken;
            needed -= taken;
        }
        Ok(())
    }

    /// First byte after the encoded values. Walks miniblock headers, not values.
    pub(super) fn end(&self) -> Result<usize> {
        let mut walk = self.clone();
        let mut left = walk.left - usize::from(walk.header_value);
        while left > 0 {
            if walk.miniblock_left == 0 {
                walk.next_miniblock()?;
            }
            left -= left.min(walk.miniblock_left);
            walk.miniblock_left = 0;
        }
        if walk.position > walk.data.len() {
            return Err(truncated("a delta miniblock"));
        }
        Ok(walk.position)
    }

    fn next_miniblock(&mut self) -> Result<()> {
        if self.position > self.data.len() {
            return Err(truncated("a delta miniblock"));
        }
        if self.widths.is_empty() {
            self.minimum_delta = read_zigzag(&self.data, &mut self.position)?;
            if self.miniblocks_per_block > self.data.len() - self.position {
                return Err(truncated("a delta block header"));
            }
            self.widths = self.position..self.position + self.miniblocks_per_block;
            self.position = self.widths.end;
        }
        self.width = u32::from(self.data[self.widths.start]);
        self.widths.start += 1;
        if self.width > u64::BITS {
            return Err(invalid(format!("delta bit width {}", self.width)));
        }
        self.miniblock_left = self.miniblock_values;
        self.bit = self.position * 8;
        self.position = (self.miniblock_values / 8)
            .checked_mul(self.width as usize)
            .and_then(|bytes| bytes.checked_add(self.position))
            .ok_or_else(|| invalid("a delta miniblock is too large"))?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decodes_the_specification_examples_and_finds_their_end() {
        // Encodings.md: 1, 2, 3, 4, 5 has a constant delta of one, so every width is zero.
        let constant = [0x80_u8, 0x01, 4, 5, 2, 2, 0, 0, 0, 0, 0xaa];
        // Encodings.md: 7, 5, 3, 1, 2, 3, 4, 5 has minimum delta -2 and two-bit remainders
        // 0, 0, 0, 3, 3, 3, 3 in a miniblock of 32 values.
        let mut varying = vec![
            0x80_u8,
            0x01,
            4,
            8,
            14,
            3,
            2,
            0,
            0,
            0,
            0b1100_0000,
            0b0011_1111,
        ];
        varying.extend([0; 6]);
        varying.push(0xaa);
        for (bytes, expected) in [
            (constant.to_vec(), vec![1, 2, 3, 4, 5]),
            (varying, vec![7, 5, 3, 1, 2, 3, 4, 5]),
        ] {
            let end = bytes.len() - 1;
            let mut decoder = DeltaDecoder::new(Buffer::from_vec(bytes), 0).expect("header");
            assert_eq!(decoder.end().expect("end"), end);
            let mut output = Vec::new();
            decoder.read_values(2, &mut output).expect("first values");
            decoder
                .read_values(expected.len() - 2, &mut output)
                .expect("other values");
            assert_eq!(output, expected);
            assert!(decoder.read_values(1, &mut output).is_err());
        }
    }

    #[test]
    fn rejects_invalid_shapes_and_missing_bytes() {
        for bytes in [
            vec![0_u8, 4, 5, 2],
            vec![0x80, 0x01, 0, 5, 2],
            vec![0x80, 0x01, 3, 5, 2],
            vec![0x40, 1, 5, 2],
        ] {
            assert!(DeltaDecoder::new(Buffer::from_vec(bytes), 0).is_err());
        }
        // The first miniblock declares eight-bit deltas but holds one byte.
        let short = vec![0x80_u8, 0x01, 4, 5, 2, 2, 8, 0, 0, 0, 1];
        let mut decoder = DeltaDecoder::new(Buffer::from_vec(short), 0).expect("header");
        assert!(decoder.end().is_err());
        assert!(decoder.read_values(5, &mut Vec::new()).is_err());
    }
}
