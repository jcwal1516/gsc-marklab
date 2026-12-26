//! Zstandard, RFC 8878.

use super::{checksum::xxh64, Input, Output};
use crate::bits::{bits_for, mask, read_bits};

const MAGIC: usize = 0xfd2f_b528;
const SKIPPABLE_MAGIC: usize = 0x184d_2a50;
const MAXIMUM_BLOCK_BYTES: usize = 128 * 1024;
const MAXIMUM_CODE_BITS: u32 = 11;
/// Literal codes that always fit into the 57 bits of a window.
const WINDOW_CODES: usize = 5;
const MAXIMUM_WEIGHT_ACCURACY: u32 = 6;

struct Field {
    maximum_accuracy: u32,
    symbols: usize,
    default_accuracy: u32,
    default_distribution: &'static [i16],
}

const LITERAL_LENGTHS: Field = Field {
    maximum_accuracy: 9,
    symbols: 36,
    default_accuracy: 6,
    default_distribution: &[
        4, 3, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 2, 3, 2, 1, 1, 1,
        1, 1, -1, -1, -1, -1,
    ],
};

const OFFSETS: Field = Field {
    maximum_accuracy: 8,
    symbols: 32,
    default_accuracy: 5,
    default_distribution: &[
        1, 1, 1, 1, 1, 1, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, -1, -1, -1, -1, -1,
    ],
};

const MATCH_LENGTHS: Field = Field {
    maximum_accuracy: 9,
    symbols: 53,
    default_accuracy: 6,
    default_distribution: &[
        1, 4, 3, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
        1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, -1, -1, -1, -1, -1, -1, -1,
    ],
};

/// Smallest value and number of extra bits of the literal-length codes from 16.
const LITERAL_LENGTH_CODES: [(usize, u32); 20] = [
    (16, 1),
    (18, 1),
    (20, 1),
    (22, 1),
    (24, 2),
    (28, 2),
    (32, 3),
    (40, 3),
    (48, 4),
    (64, 6),
    (128, 7),
    (256, 8),
    (512, 9),
    (1024, 10),
    (2048, 11),
    (4096, 12),
    (8192, 13),
    (16384, 14),
    (32768, 15),
    (65536, 16),
];

/// Smallest value and number of extra bits of the match-length codes from 32.
const MATCH_LENGTH_CODES: [(usize, u32); 21] = [
    (35, 1),
    (37, 1),
    (39, 1),
    (41, 1),
    (43, 2),
    (47, 2),
    (51, 3),
    (59, 3),
    (67, 4),
    (83, 4),
    (99, 5),
    (131, 7),
    (259, 8),
    (515, 9),
    (1027, 10),
    (2051, 11),
    (4099, 12),
    (8195, 13),
    (16387, 14),
    (32771, 15),
    (65539, 16),
];

pub(super) fn decompress(input: &[u8], output: &mut Output) -> Option<()> {
    let mut input = Input(input);
    while !input.0.is_empty() {
        let magic = input.number(4)?;
        if magic == MAGIC {
            frame(&mut input, output)?;
        } else if magic & !0xf == SKIPPABLE_MAGIC {
            let length = input.number(4)?;
            input.take(length)?;
        } else {
            return None;
        }
    }
    Some(())
}

fn frame(input: &mut Input, output: &mut Output) -> Option<()> {
    let descriptor = input.byte()?;
    let single_segment = descriptor & 1 << 5 != 0;
    let checksum = descriptor & 1 << 2 != 0;
    if descriptor & 1 << 3 != 0 {
        return None;
    }
    if !single_segment {
        input.byte()?;
    }
    let dictionary = input.number([0, 1, 2, 4][usize::from(descriptor & 3)])?;
    if dictionary != 0 {
        return None;
    }
    input.take(match descriptor >> 6 {
        0 => usize::from(single_segment),
        1 => 2,
        2 => 4,
        _ => 8,
    })?;

    let start = output.length;
    let mut state = FrameState::default();
    loop {
        let header = input.number(3)?;
        let size = header >> 3;
        if size > MAXIMUM_BLOCK_BYTES {
            return None;
        }
        match header >> 1 & 3 {
            0 => output.literals(input.take(size)?)?,
            1 => output.repeat(input.byte()?, size)?,
            2 => state.block(input.take(size)?, output)?,
            _ => return None,
        }
        if header & 1 == 1 {
            break;
        }
    }
    let content = &output.written()[start..];
    if checksum && input.number(4)? != xxh64(content) as u32 as usize {
        return None;
    }
    Some(())
}

/// Tables and offsets that later blocks of a frame may use again.
struct FrameState {
    literals: Option<LiteralCode>,
    literal_lengths: Option<StateTable>,
    offsets: Option<StateTable>,
    match_lengths: Option<StateTable>,
    recent_offsets: [usize; 3],
}

impl Default for FrameState {
    fn default() -> Self {
        Self {
            literals: None,
            literal_lengths: None,
            offsets: None,
            match_lengths: None,
            recent_offsets: [1, 4, 8],
        }
    }
}

impl FrameState {
    fn block(&mut self, block: &[u8], output: &mut Output) -> Option<()> {
        let mut input = Input(block);
        let literals = self.literals(&mut input)?;
        let mut literals = Input(&literals);
        let count = match usize::from(input.byte()?) {
            count @ 0..=127 => count,
            high @ 128..=254 => (high - 128) << 8 | usize::from(input.byte()?),
            _ => input.number(2)? + 0x7f00,
        };
        if count > 0 {
            self.sequences(count, &mut input, &mut literals, output)?;
        } else if !input.0.is_empty() {
            return None;
        }
        output.literals(literals.0)
    }

    fn literals(&mut self, input: &mut Input) -> Option<Vec<u8>> {
        let first = usize::from(*input.0.first()?);
        let (kind, format) = (first & 3, first >> 2 & 3);
        if kind < 2 {
            let header = input.number([1, 2, 1, 3][format])?;
            let size = header >> [3, 4, 3, 4][format];
            if size > MAXIMUM_BLOCK_BYTES {
                return None;
            }
            return Some(if kind == 0 {
                input.take(size)?.to_vec()
            } else {
                vec![input.byte()?; size]
            });
        }
        let header = input.number([3, 3, 4, 5][format])? >> 4;
        let size_bits = [10, 10, 14, 18][format];
        let size = header & ((1 << size_bits) - 1);
        let compressed = header >> size_bits;
        if size > MAXIMUM_BLOCK_BYTES {
            return None;
        }
        let mut input = Input(input.take(compressed)?);
        if kind == 2 {
            self.literals = Some(LiteralCode::read(&mut input)?);
        }
        let code = self.literals.as_ref()?;
        let mut literals = vec![0; size];
        if format == 0 {
            code.decode([input.0], [&mut literals])?;
            return Some(literals);
        }
        let lengths = [input.number(2)?, input.number(2)?, input.number(2)?];
        let [first, second, third] = lengths.map(|length| input.take(length));
        let size = size.div_ceil(4);
        let (a, rest) = literals.split_at_mut(size);
        let (b, rest) = rest.split_at_mut_checked(size)?;
        let (c, d) = rest.split_at_mut_checked(size)?;
        code.decode([first?, second?, third?, input.0], [a, b, c, d])?;
        Some(literals)
    }

    fn sequences(
        &mut self,
        count: usize,
        input: &mut Input,
        literals: &mut Input,
        output: &mut Output,
    ) -> Option<()> {
        let modes = input.byte()?;
        if modes & 3 != 0 {
            return None;
        }
        let literal_lengths = select_table(
            modes >> 6,
            &LITERAL_LENGTHS,
            input,
            &mut self.literal_lengths,
        )?;
        let offsets = select_table(modes >> 4 & 3, &OFFSETS, input, &mut self.offsets)?;
        let match_lengths = select_table(
            modes >> 2 & 3,
            &MATCH_LENGTHS,
            input,
            &mut self.match_lengths,
        )?;

        let mut bits = ReverseBits::new(input.0)?;
        let mut literal_length = literal_lengths.start(&mut bits)?;
        let mut offset = offsets.start(&mut bits)?;
        let mut match_length = match_lengths.start(&mut bits)?;
        for index in 0..count {
            let offset_bits = u32::from(offset.symbol);
            let offset_value = (1 << offset_bits) + bits.take(offset_bits)?;
            let length = match usize::from(match_length.symbol) {
                code @ 0..=31 => code + 3,
                code => {
                    let (base, extra) = MATCH_LENGTH_CODES[code - 32];
                    base + bits.take(extra)?
                }
            };
            let literal_count = match usize::from(literal_length.symbol) {
                code @ 0..=15 => code,
                code => {
                    let (base, extra) = LITERAL_LENGTH_CODES[code - 16];
                    base + bits.take(extra)?
                }
            };
            output.take_literals(literals, literal_count)?;
            let distance =
                resolve_offset(&mut self.recent_offsets, offset_value, literal_count == 0)?;
            output.copy(distance, length)?;
            if index + 1 < count {
                literal_length = literal_lengths.next(literal_length, &mut bits)?;
                match_length = match_lengths.next(match_length, &mut bits)?;
                offset = offsets.next(offset, &mut bits)?;
            }
        }
        (bits.left == 0).then_some(())
    }
}

/// Resolves an offset value, whose three smallest values name recent offsets.
fn resolve_offset(recent: &mut [usize; 3], value: usize, no_literals: bool) -> Option<usize> {
    let index = value - 1 + usize::from(no_literals);
    let (offset, replaced) = match index {
        _ if value > 3 => (value - 3, 2),
        3 => (recent[0].checked_sub(1).filter(|&offset| offset > 0)?, 2),
        index => (recent[index], index),
    };
    if replaced == 2 {
        recent[2] = recent[1];
    }
    if replaced > 0 {
        recent[1] = recent[0];
    }
    recent[0] = offset;
    Some(offset)
}

fn select_table<'a>(
    mode: u8,
    field: &Field,
    input: &mut Input,
    table: &'a mut Option<StateTable>,
) -> Option<&'a StateTable> {
    match mode {
        0 => {
            *table = Some(StateTable::new(
                field.default_accuracy,
                field.default_distribution,
            )?);
        }
        1 => {
            let symbol = input.byte()?;
            if usize::from(symbol) >= field.symbols {
                return None;
            }
            *table = Some(StateTable::constant(symbol));
        }
        2 => {
            *table = Some(StateTable::read(
                input,
                field.maximum_accuracy,
                field.symbols,
            )?)
        }
        _ => {}
    }
    table.as_ref()
}

/// Reads bits from the end of a stream, whose highest set bit marks where the data begins.
struct ReverseBits<'a> {
    data: &'a [u8],
    left: usize,
    /// The next `cached` bits, from the highest bit down.
    cache: u64,
    cached: u32,
}

impl<'a> ReverseBits<'a> {
    fn new(data: &'a [u8]) -> Option<Self> {
        let last = *data.last()?;
        if last == 0 {
            return None;
        }
        Some(Self {
            data,
            left: data.len() * 8 - 1 - last.leading_zeros() as usize,
            cache: 0,
            cached: 0,
        })
    }

    /// The next bits from the highest bit down. At least 57 of them are data if 64 are left.
    fn window(&self) -> Option<u64> {
        let end = self.left.div_ceil(8);
        let bytes = self.data[..end].last_chunk()?;
        Some(u64::from_le_bytes(*bytes) << (end * 8 - self.left))
    }

    /// The next `count` (at most 32) bits. Bits before the start of the data are zero.
    #[inline]
    fn peek(&self, count: u32) -> usize {
        let wanted = count as usize;
        let bits = match self.left.checked_sub(wanted) {
            Some(start) => read_bits(self.data, start, count),
            None => read_bits(self.data, 0, self.left as u32) << (wanted - self.left),
        };
        bits as usize
    }

    /// Takes at most 32 bits.
    #[inline]
    fn take(&mut self, count: u32) -> Option<usize> {
        if count > self.cached {
            (self.cache, self.cached) = match self.window() {
                Some(window) => (window, 57),
                None => ((self.peek(32) as u64) << 32, 32),
            };
        }
        self.left = self.left.checked_sub(count as usize)?;
        let bits = self.cache >> 1 >> (63 - count);
        self.cache <<= count;
        self.cached -= count;
        Some(bits as usize)
    }
}

/// One state of a finite-state-entropy decoder: its symbol and how to find the next state.
#[derive(Clone, Copy, Default)]
struct State {
    symbol: u8,
    bits: u8,
    base: u16,
}

struct StateTable {
    states: Vec<State>,
    accuracy: u32,
}

impl StateTable {
    fn constant(symbol: u8) -> Self {
        Self {
            states: vec![State {
                symbol,
                bits: 0,
                base: 0,
            }],
            accuracy: 0,
        }
    }

    /// Spreads symbols over `2^accuracy` states. A probability of -1 means less than one, and
    /// gives its symbol a single state at the end of the table.
    fn new(accuracy: u32, distribution: &[i16]) -> Option<Self> {
        let size = 1_usize << accuracy;
        let mut states = vec![State::default(); size];
        let mut next = vec![0_usize; distribution.len()];
        let mut end = size;
        for (symbol, &probability) in distribution.iter().enumerate() {
            if probability == -1 {
                end = end.checked_sub(1)?;
                states[end].symbol = symbol as u8;
                next[symbol] = 1;
            }
        }
        let step = (size >> 1) + (size >> 3) + 3;
        let mut position = 0;
        for (symbol, &probability) in distribution.iter().enumerate() {
            let Ok(count @ 1..) = usize::try_from(probability) else {
                continue;
            };
            next[symbol] = count;
            for _ in 0..count {
                if position >= end {
                    return None;
                }
                states[position].symbol = symbol as u8;
                loop {
                    position = (position + step) & (size - 1);
                    if position < end || position == 0 {
                        break;
                    }
                }
            }
        }
        if position != 0 {
            return None;
        }
        for state in &mut states {
            let index = &mut next[usize::from(state.symbol)];
            let bits = (accuracy + 1).checked_sub(bits_for(*index as u32))?;
            state.bits = bits as u8;
            state.base = ((*index << bits) - size) as u16;
            *index += 1;
        }
        Some(Self { states, accuracy })
    }

    fn read(input: &mut Input, maximum_accuracy: u32, symbols: usize) -> Option<Self> {
        let data = input.0;
        let mut position = 0;
        let mut accuracy = read_bits(data, position, 4) as u32;
        accuracy += 5;
        position += 4;
        if accuracy > maximum_accuracy {
            return None;
        }
        let mut distribution = Vec::with_capacity(symbols);
        let mut left = 1_u32 << accuracy;
        while left > 0 {
            // Values from zero to `left + 1`, where the smaller ones take one bit less.
            let bits = bits_for(left + 1);
            let value = read_bits(data, position, bits) as u32;
            let short = value & mask(bits - 1) as u32;
            let threshold = (1 << bits) - 1 - (left + 1);
            let value = if short < threshold {
                position += bits as usize - 1;
                short
            } else {
                position += bits as usize;
                if value > mask(bits - 1) as u32 {
                    value - threshold
                } else {
                    value
                }
            };
            let probability = value as i32 - 1;
            left = left.checked_sub(probability.unsigned_abs())?;
            distribution.push(probability as i16);
            if probability == 0 {
                loop {
                    let zeros = read_bits(data, position, 2) as usize;
                    position += 2;
                    distribution.resize(distribution.len() + zeros, 0);
                    if zeros != 3 {
                        break;
                    }
                }
            }
            if distribution.len() > symbols {
                return None;
            }
        }
        input.take(position.div_ceil(8))?;
        Self::new(accuracy, &distribution)
    }

    fn start(&self, bits: &mut ReverseBits) -> Option<State> {
        self.states.get(bits.take(self.accuracy)?).copied()
    }

    fn next(&self, state: State, bits: &mut ReverseBits) -> Option<State> {
        let offset = bits.take(u32::from(state.bits))?;
        self.states.get(usize::from(state.base) + offset).copied()
    }
}

/// Prefix code of the literals, indexed by the next `MAXIMUM_CODE_BITS` bits.
struct LiteralCode {
    /// Symbol and code length.
    entries: Box<[(u8, u8); 1 << MAXIMUM_CODE_BITS]>,
}

impl LiteralCode {
    fn read(input: &mut Input) -> Option<Self> {
        let header = usize::from(input.byte()?);
        let mut weights = if header < 128 {
            compressed_weights(input.take(header)?)?
        } else {
            let count = header - 127;
            let packed = input.take(count.div_ceil(2))?;
            (0..count)
                .map(|index| packed[index / 2] >> (4 * (1 - index % 2)) & 15)
                .collect()
        };
        // The last weight is left out: it fills the total up to a power of two.
        let mut total = 0_u32;
        for &weight in &weights {
            if u32::from(weight) > MAXIMUM_CODE_BITS {
                return None;
            }
            total += 1 << weight >> 1;
        }
        let bits = bits_for(total);
        if total == 0 || bits > MAXIMUM_CODE_BITS {
            return None;
        }
        let missing = (1 << bits) - total;
        if !missing.is_power_of_two() {
            return None;
        }
        weights.push(bits_for(missing) as u8);

        let mut entries = Box::new([(0, 0); 1 << MAXIMUM_CODE_BITS]);
        let mut start = 0;
        for weight in 1..=bits as u8 {
            for (symbol, _) in weights.iter().enumerate().filter(|(_, &w)| w == weight) {
                let entry = (symbol as u8, bits as u8 + 1 - weight);
                let end = start + (1 << (MAXIMUM_CODE_BITS - bits + u32::from(weight) - 1));
                entries[start..end].fill(entry);
                start = end;
            }
        }
        Some(Self { entries })
    }

    /// Fills each output from its stream, which must be used up exactly. The streams do not depend
    /// on each other, so the processor can work on all of them at once.
    fn decode<const N: usize>(&self, streams: [&[u8]; N], outputs: [&mut [u8]; N]) -> Option<()> {
        let mut parts = Vec::with_capacity(N);
        for (stream, output) in streams.into_iter().zip(outputs) {
            parts.push((ReverseBits::new(stream)?, output));
        }
        let shortest = parts.iter().map(|(_, output)| output.len()).min()?;
        let mut decoded = 0;
        while decoded + WINDOW_CODES <= shortest && parts.iter().all(|(bits, _)| bits.left >= 64) {
            for (bits, output) in &mut parts {
                let mut window = bits.window()?;
                let mut used = 0;
                for symbol in &mut output[decoded..decoded + WINDOW_CODES] {
                    let entry = self.entries[(window >> (u64::BITS - MAXIMUM_CODE_BITS)) as usize];
                    *symbol = entry.0;
                    window <<= entry.1;
                    used += usize::from(entry.1);
                }
                bits.left -= used;
            }
            decoded += WINDOW_CODES;
        }
        for (mut bits, output) in parts {
            for symbol in &mut output[decoded..] {
                let (value, length) = self.entries[bits.peek(MAXIMUM_CODE_BITS)];
                *symbol = value;
                bits.left = bits.left.checked_sub(usize::from(length))?;
            }
            if bits.left != 0 {
                return None;
            }
        }
        Some(())
    }
}

/// Decodes weights that two interleaved states encode. The stream ends when a state has too few
/// bits left to advance, and the other state then holds the last weight.
fn compressed_weights(data: &[u8]) -> Option<Vec<u8>> {
    let mut input = Input(data);
    let table = StateTable::read(&mut input, MAXIMUM_WEIGHT_ACCURACY, 256)?;
    let mut bits = ReverseBits::new(input.0)?;
    let mut state = table.start(&mut bits)?;
    let mut other = table.start(&mut bits)?;
    let mut weights = Vec::new();
    // At most 255 weights are stored, because the last of 256 symbols is left out.
    while weights.len() < 254 {
        weights.push(state.symbol);
        let Some(next) = table.next(state, &mut bits) else {
            weights.push(other.symbol);
            return Some(weights);
        };
        state = std::mem::replace(&mut other, next);
    }
    None
}
