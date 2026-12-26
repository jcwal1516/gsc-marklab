//! Bit input and canonical prefix codes shared by gzip and Brotli.

use crate::bits::mask;

const MAXIMUM_LENGTH: usize = 15;
const UNUSED: u16 = u16::MAX;

/// Reads bits from the lowest bit of the first byte upwards.
pub(super) struct BitReader<'a> {
    data: &'a [u8],
    position: usize,
    buffer: u64,
    filled: u32,
}

impl<'a> BitReader<'a> {
    pub(super) fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            position: 0,
            buffer: 0,
            filled: 0,
        }
    }

    /// The next `count` (at most 32) bits. Bits past the end of the input are zero.
    #[inline]
    pub(super) fn peek(&mut self, count: u32) -> usize {
        if self.filled < count {
            self.refill();
        }
        (self.buffer & mask(count)) as usize
    }

    fn refill(&mut self) {
        let rest = &self.data[self.position..];
        let mut word = [0_u8; 8];
        let available = match rest.first_chunk() {
            Some(bytes) => {
                word = *bytes;
                word.len()
            }
            None => {
                word[..rest.len()].copy_from_slice(rest);
                rest.len()
            }
        };
        // Bits above `filled` may already hold the start of the next byte, which the next refill
        // sets to the same values.
        self.buffer |= u64::from_le_bytes(word) << self.filled;
        let taken = available.min((63 - self.filled as usize) / 8);
        self.position += taken;
        self.filled += taken as u32 * 8;
    }

    /// Fails if the input did not hold the bits.
    #[inline]
    pub(super) fn consume(&mut self, count: u32) -> Option<()> {
        self.filled = self.filled.checked_sub(count)?;
        self.buffer >>= count;
        Some(())
    }

    #[inline]
    pub(super) fn take(&mut self, count: u32) -> Option<usize> {
        let bits = self.peek(count);
        self.consume(count)?;
        Some(bits)
    }

    pub(super) fn flag(&mut self) -> Option<bool> {
        Some(self.take(1)? == 1)
    }

    /// Skips to a byte boundary and returns the unread bytes.
    pub(super) fn rest(&mut self) -> &'a [u8] {
        self.position -= (self.filled / 8) as usize;
        self.buffer = 0;
        self.filled = 0;
        &self.data[self.position..]
    }

    /// Skips to a byte boundary and takes whole bytes.
    pub(super) fn bytes(&mut self, count: usize) -> Option<&'a [u8]> {
        let bytes = self.rest().get(..count)?;
        self.position += count;
        Some(bytes)
    }
}

/// Decoding table indexed by as many bits as the longest code has. An entry holds a symbol and,
/// in its low four bits, the length of the symbol's code.
pub(super) struct PrefixCode {
    entries: Vec<u16>,
    bits: u32,
}

impl PrefixCode {
    /// Length zero marks an unused symbol. The code must be complete, except that deflate allows
    /// a lone one-bit code.
    pub(super) fn new(lengths: &[u8]) -> Option<Self> {
        let mut counts = [0_usize; MAXIMUM_LENGTH + 1];
        for &length in lengths {
            *counts.get_mut(usize::from(length))? += 1;
        }
        counts[0] = 0;
        let mut next = [0_usize; MAXIMUM_LENGTH + 1];
        let mut used = 0;
        for length in 1..=MAXIMUM_LENGTH {
            next[length] = (next[length - 1] + counts[length - 1]) << 1;
            used += counts[length] << (MAXIMUM_LENGTH - length);
        }
        let bits = counts.iter().rposition(|&count| count > 0).unwrap_or(0);
        if used > 1 << MAXIMUM_LENGTH || (used < 1 << MAXIMUM_LENGTH && bits > 1) {
            return None;
        }
        let mut entries = vec![UNUSED; 1 << bits];
        for (symbol, &length) in lengths.iter().enumerate() {
            if length == 0 {
                continue;
            }
            let length = usize::from(length);
            let code = (next[length] as u16).reverse_bits() >> (16 - length);
            next[length] += 1;
            for entry in entries[usize::from(code)..].iter_mut().step_by(1 << length) {
                *entry = (symbol << 4 | length) as u16;
            }
        }
        Some(Self {
            entries,
            bits: bits as u32,
        })
    }

    /// The code of an alphabet with one used symbol, which takes no bits.
    pub(super) fn single(symbol: usize) -> Self {
        Self {
            entries: vec![(symbol << 4) as u16],
            bits: 0,
        }
    }

    #[inline(always)]
    pub(super) fn read(&self, bits: &mut BitReader) -> Option<usize> {
        let entry = self.entries[bits.peek(self.bits)];
        if entry == UNUSED {
            return None;
        }
        bits.consume(u32::from(entry & 15))?;
        Some(usize::from(entry >> 4))
    }
}
