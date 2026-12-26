//! Brotli, RFC 7932.

mod tables;

use self::tables::{Word, DICTIONARY, TRANSFORMS, WORD_COUNT_BITS};
use super::{
    prefix::{BitReader, PrefixCode},
    Output,
};
use crate::bits::bits_for;

const LITERALS: usize = 256;
const COMMANDS: usize = 704;
const BLOCK_LENGTHS: usize = 26;
/// Commands below this one use the last distance again without storing a distance symbol.
const FIRST_EXPLICIT_DISTANCE: usize = 128;
const RECENT_DISTANCES: usize = 16;

const CODE_LENGTH_ORDER: [usize; 18] =
    [1, 2, 3, 4, 0, 5, 17, 6, 16, 7, 8, 9, 10, 11, 12, 13, 14, 15];

/// Code length and stored bits for the next four bits of a code-length code.
const CODE_LENGTH_CODE: [(u8, u32); 16] = [
    (0, 2),
    (4, 2),
    (3, 2),
    (2, 3),
    (0, 2),
    (4, 2),
    (3, 2),
    (1, 4),
    (0, 2),
    (4, 2),
    (3, 2),
    (2, 3),
    (0, 2),
    (4, 2),
    (3, 2),
    (5, 4),
];

/// First insert-length code and first copy-length code for every 64 commands.
const COMMAND_CELLS: [(usize, usize); 11] = [
    (0, 0),
    (0, 8),
    (0, 0),
    (0, 8),
    (8, 0),
    (8, 8),
    (0, 16),
    (16, 0),
    (8, 16),
    (16, 8),
    (16, 16),
];

/// Smallest value and number of extra bits of every insert-length code.
const INSERT_LENGTHS: [(usize, u32); 24] = [
    (0, 0),
    (1, 0),
    (2, 0),
    (3, 0),
    (4, 0),
    (5, 0),
    (6, 1),
    (8, 1),
    (10, 2),
    (14, 2),
    (18, 3),
    (26, 3),
    (34, 4),
    (50, 4),
    (66, 5),
    (98, 5),
    (130, 6),
    (194, 7),
    (322, 8),
    (578, 9),
    (1090, 10),
    (2114, 12),
    (6210, 14),
    (22594, 24),
];

/// Smallest value and number of extra bits of every copy-length code.
const COPY_LENGTHS: [(usize, u32); 24] = [
    (2, 0),
    (3, 0),
    (4, 0),
    (5, 0),
    (6, 0),
    (7, 0),
    (8, 0),
    (9, 0),
    (10, 1),
    (12, 1),
    (14, 2),
    (18, 2),
    (22, 3),
    (30, 3),
    (38, 4),
    (54, 4),
    (70, 5),
    (102, 5),
    (134, 6),
    (198, 7),
    (326, 8),
    (582, 9),
    (1094, 10),
    (2118, 24),
];

/// Smallest value and number of extra bits of every block-length code.
const BLOCK_LENGTH_CODES: [(usize, u32); BLOCK_LENGTHS] = [
    (1, 2),
    (5, 2),
    (9, 2),
    (13, 2),
    (17, 3),
    (25, 3),
    (33, 3),
    (41, 3),
    (49, 4),
    (65, 4),
    (81, 4),
    (97, 4),
    (113, 5),
    (145, 5),
    (177, 5),
    (209, 5),
    (241, 6),
    (305, 6),
    (369, 7),
    (497, 8),
    (753, 9),
    (1265, 10),
    (2289, 11),
    (4337, 12),
    (8433, 13),
    (16625, 24),
];

/// Which recent distance the first symbols refer to, and the change to it.
const RECENT: [(usize, isize); RECENT_DISTANCES] = [
    (0, 0),
    (1, 0),
    (2, 0),
    (3, 0),
    (0, -1),
    (0, 1),
    (0, -2),
    (0, 2),
    (0, -3),
    (0, 3),
    (1, -1),
    (1, 1),
    (1, -2),
    (1, 2),
    (1, -3),
    (1, 3),
];

/// Context of the last byte in UTF-8 text, for ASCII.
#[rustfmt::skip]
const UTF8_CONTEXT: [u8; 128] = [
     0,  0,  0,  0,  0,  0,  0,  0,  0,  4,  4,  0,  0,  4,  0,  0,
     0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,
     8, 12, 16, 12, 12, 20, 12, 16, 24, 28, 12, 12, 32, 12, 36, 12,
    44, 44, 44, 44, 44, 44, 44, 44, 44, 44, 32, 32, 24, 40, 28, 12,
    12, 48, 52, 52, 52, 48, 52, 52, 52, 48, 52, 52, 52, 52, 52, 48,
    52, 52, 52, 52, 52, 48, 52, 52, 52, 52, 52, 24, 12, 28, 12, 12,
    12, 56, 60, 60, 60, 56, 60, 60, 60, 56, 60, 60, 60, 60, 60, 56,
    60, 60, 60, 60, 60, 56, 60, 60, 60, 60, 60, 24, 12, 28, 12,  0,
];

pub(super) fn decompress(input: &[u8], output: &mut Output) -> Option<()> {
    let mut bits = BitReader::new(input);
    let window = (1 << window_bits(&mut bits)?) - 16;
    let mut recent = [4, 11, 15, 16];
    loop {
        let last = bits.flag()?;
        if last && bits.flag()? {
            break;
        }
        match bits.take(2)? {
            3 => {
                // Metadata, which decoders skip.
                if bits.flag()? {
                    return None;
                }
                let length = match bits.take(2)? {
                    0 => 0,
                    bytes => bits.take(8 * bytes as u32)? + 1,
                };
                bits.bytes(length)?;
            }
            nibbles => {
                let length = bits.take(4 * (4 + nibbles as u32))? + 1;
                if !last && bits.flag()? {
                    output.literals(bits.bytes(length)?)?;
                } else {
                    let end = output.bytes.len() + length;
                    meta_block(&mut bits, output, end, window, &mut recent)?;
                }
            }
        }
        if last {
            break;
        }
    }
    bits.rest().is_empty().then_some(())
}

fn window_bits(bits: &mut BitReader) -> Option<usize> {
    if !bits.flag()? {
        return Some(16);
    }
    match bits.take(3)? {
        0 => match bits.take(3)? {
            0 => Some(17),
            1 => None,
            size => Some(8 + size),
        },
        size => Some(17 + size),
    }
}

fn meta_block(
    bits: &mut BitReader,
    output: &mut Output,
    end: usize,
    window: usize,
    recent: &mut [usize; 4],
) -> Option<()> {
    let mut literal_blocks = Blocks::read(bits)?;
    let mut command_blocks = Blocks::read(bits)?;
    let mut distance_blocks = Blocks::read(bits)?;
    let postfix_bits = bits.take(2)? as u32;
    let direct = bits.take(4)? << postfix_bits;
    let modes = (0..literal_blocks.types)
        .map(|_| bits.take(2))
        .collect::<Option<Vec<_>>>()?;
    let (literal_map, literal_codes) = context_map(bits, literal_blocks.types * 64)?;
    let (distance_map, distance_codes) = context_map(bits, distance_blocks.types * 4)?;
    let literal_codes = codes(bits, literal_codes, LITERALS)?;
    let command_codes = codes(bits, command_blocks.types, COMMANDS)?;
    let distances = RECENT_DISTANCES + direct + (48 << postfix_bits);
    let distance_codes = codes(bits, distance_codes, distances)?;

    while output.bytes.len() < end {
        let command = command_codes[command_blocks.next(bits)?].read(bits)?;
        let (insert, copy) = COMMAND_CELLS[command >> 6];
        let insert = extended(INSERT_LENGTHS[insert + (command >> 3 & 7)], bits)?;
        let copy = extended(COPY_LENGTHS[copy + (command & 7)], bits)?;
        if insert > end - output.bytes.len() {
            return None;
        }
        for _ in 0..insert {
            let block = literal_blocks.next(bits)?;
            let context = block * 64 + literal_context(modes[block], &output.bytes);
            let code = &literal_codes[usize::from(literal_map[context])];
            output.push(code.read(bits)? as u8)?;
        }
        // The copy length of the last command has no meaning if literals complete the block.
        if output.bytes.len() == end {
            break;
        }

        let symbol = if command < FIRST_EXPLICIT_DISTANCE {
            0
        } else {
            let context = distance_blocks.next(bits)? * 4 + copy.min(5) - 2;
            distance_codes[usize::from(distance_map[context])].read(bits)?
        };
        let distance = match symbol.checked_sub(RECENT_DISTANCES) {
            None => {
                let (index, change) = RECENT[symbol];
                recent[index]
                    .checked_add_signed(change)
                    .filter(|&distance| distance > 0)?
            }
            Some(code) if code < direct => code + 1,
            Some(code) => {
                let code = code - direct;
                let extra = 1 + (code >> (postfix_bits + 1)) as u32;
                let high = 2 + (code >> postfix_bits & 1);
                let offset = (high << extra) - 4 + bits.take(extra)?;
                let postfix = code & ((1 << postfix_bits) - 1);
                (offset << postfix_bits) + postfix + direct + 1
            }
        };
        // Distances beyond the available history select words of the static dictionary.
        let history = window.min(output.bytes.len());
        if distance > history {
            dictionary_word(distance - history - 1, copy, output)?;
        } else {
            output.copy(distance, copy)?;
            if symbol != 0 {
                recent.copy_within(0..3, 1);
                recent[0] = distance;
            }
        }
        if output.bytes.len() > end {
            return None;
        }
    }
    Some(())
}

fn extended((base, extra): (usize, u32), bits: &mut BitReader) -> Option<usize> {
    Some(base + bits.take(extra)?)
}

/// Block types of one kind of symbol. The type selects among the kind's prefix codes.
struct Blocks {
    types: usize,
    /// Codes for the type and length of the next block, unless there is only one type.
    codes: Option<(PrefixCode, PrefixCode)>,
    current: usize,
    previous: usize,
    left: usize,
}

impl Blocks {
    fn read(bits: &mut BitReader) -> Option<Self> {
        let types = small_count(bits)?;
        let mut blocks = Self {
            types,
            codes: None,
            current: 0,
            previous: 1,
            // No meta-block holds more symbols than this.
            left: 1 << 24,
        };
        if types > 1 {
            let type_code = prefix_code(bits, types + 2)?;
            let length_code = prefix_code(bits, BLOCK_LENGTHS)?;
            blocks.left = extended(BLOCK_LENGTH_CODES[length_code.read(bits)?], bits)?;
            blocks.codes = Some((type_code, length_code));
        }
        Some(blocks)
    }

    /// Counts one symbol and returns the type of its block.
    fn next(&mut self, bits: &mut BitReader) -> Option<usize> {
        if self.left == 0 {
            let (type_code, length_code) = self.codes.as_ref()?;
            let next = match type_code.read(bits)? {
                0 => self.previous,
                1 => (self.current + 1) % self.types,
                symbol => symbol - 2,
            };
            self.previous = std::mem::replace(&mut self.current, next);
            self.left = extended(BLOCK_LENGTH_CODES[length_code.read(bits)?], bits)?;
        }
        self.left -= 1;
        Some(self.current)
    }
}

/// Reads a count from 1 to 256.
fn small_count(bits: &mut BitReader) -> Option<usize> {
    if !bits.flag()? {
        return Some(1);
    }
    let width = bits.take(3)? as u32;
    Some((1 << width) + bits.take(width)? + 1)
}

fn codes(bits: &mut BitReader, count: usize, alphabet: usize) -> Option<Vec<PrefixCode>> {
    (0..count).map(|_| prefix_code(bits, alphabet)).collect()
}

fn prefix_code(bits: &mut BitReader, alphabet: usize) -> Option<PrefixCode> {
    let skipped = bits.take(2)?;
    if skipped == 1 {
        return simple_code(bits, alphabet);
    }
    let mut code_lengths = [0_u8; 18];
    let mut space = 32_usize;
    for &symbol in &CODE_LENGTH_ORDER[skipped..] {
        let (length, stored) = CODE_LENGTH_CODE[bits.peek(4)];
        bits.consume(stored)?;
        code_lengths[symbol] = length;
        if length > 0 {
            space = space.checked_sub(32 >> length)?;
            if space == 0 {
                break;
            }
        }
    }
    let mut used = (0..18).filter(|&symbol| code_lengths[symbol] > 0);
    let code = match (used.next(), used.next()) {
        (Some(symbol), None) => PrefixCode::single(symbol),
        _ if space == 0 => PrefixCode::new(&code_lengths)?,
        _ => return None,
    };

    const COMPLETE: usize = 1 << 15;
    let mut lengths = Vec::with_capacity(alphabet);
    let mut space = COMPLETE;
    let mut previous = 8_u8;
    // Consecutive repeat symbols for the same length extend one run.
    let (mut repeated, mut run) = (0_u8, 0_usize);
    while space > 0 && lengths.len() < alphabet {
        let symbol = code.read(bits)?;
        if symbol < 16 {
            run = 0;
            lengths.push(symbol as u8);
            if symbol > 0 {
                previous = symbol as u8;
                space = space.checked_sub(COMPLETE >> symbol)?;
            }
            continue;
        }
        let (length, extra) = if symbol == 16 { (previous, 2) } else { (0, 3) };
        if length != repeated {
            (repeated, run) = (length, 0);
        }
        let before = run;
        if run > 0 {
            run = (run - 2) << extra;
        }
        run += bits.take(extra)? + 3;
        let count = run - before;
        if count > alphabet - lengths.len() {
            return None;
        }
        lengths.resize(lengths.len() + count, length);
        if length > 0 {
            space = space.checked_sub(count * (COMPLETE >> length))?;
        }
    }
    if space > 0 {
        return None;
    }
    PrefixCode::new(&lengths)
}

fn simple_code(bits: &mut BitReader, alphabet: usize) -> Option<PrefixCode> {
    let count = bits.take(2)? + 1;
    let width = bits_for(alphabet as u32 - 1);
    let mut symbols = [0; 4];
    for symbol in &mut symbols[..count] {
        *symbol = bits.take(width)?;
    }
    let code_lengths: &[u8] = match count {
        1 => &[0],
        2 => &[1, 1],
        3 => &[1, 2, 2],
        _ => {
            if bits.flag()? {
                &[1, 2, 3, 3]
            } else {
                &[2, 2, 2, 2]
            }
        }
    };
    let mut lengths = vec![0; alphabet];
    for (&symbol, &length) in symbols.iter().zip(code_lengths) {
        let slot = lengths.get_mut(symbol)?;
        if *slot != 0 {
            return None;
        }
        *slot = length;
    }
    if count == 1 {
        return Some(PrefixCode::single(symbols[0]));
    }
    PrefixCode::new(&lengths)
}

fn context_map(bits: &mut BitReader, contexts: usize) -> Option<(Vec<u8>, usize)> {
    let codes = small_count(bits)?;
    if codes == 1 {
        return Some((vec![0; contexts], codes));
    }
    let longest_run = if bits.flag()? { bits.take(4)? + 1 } else { 0 };
    let code = prefix_code(bits, codes + longest_run)?;
    let mut map = Vec::with_capacity(contexts);
    while map.len() < contexts {
        let symbol = code.read(bits)?;
        if symbol > longest_run {
            map.push((symbol - longest_run) as u8);
            continue;
        }
        let zeros = (1 << symbol) + bits.take(symbol as u32)?;
        if zeros > contexts - map.len() {
            return None;
        }
        map.resize(map.len() + zeros, 0);
    }
    if bits.flag()? {
        // The entries are positions in a list whose items move to the front when used.
        let mut order: [u8; 256] = std::array::from_fn(|index| index as u8);
        for entry in &mut map {
            let index = usize::from(*entry);
            *entry = order[index];
            order.copy_within(0..index, 1);
            order[0] = *entry;
        }
    }
    Some((map, codes))
}

fn literal_context(mode: usize, history: &[u8]) -> usize {
    let mut recent = history.iter().rev().copied();
    let last = recent.next().unwrap_or(0);
    let before = recent.next().unwrap_or(0);
    usize::from(match mode {
        0 => last & 0x3f,
        1 => last >> 2,
        2 => {
            let first = match last {
                0..=127 => UTF8_CONTEXT[usize::from(last)],
                128..=191 => last & 1,
                192.. => 2 | last & 1,
            };
            let second = match before {
                0..=b' ' | 127..=223 => 0,
                b'a'..=b'z' => 3,
                b'0'..=b'9' | b'A'..=b'Z' | 224.. => 2,
                _ => 1,
            };
            first | second
        }
        _ => signed_context(last) << 3 | signed_context(before),
    })
}

fn signed_context(byte: u8) -> u8 {
    match byte {
        0 => 0,
        1..=15 => 1,
        16..=63 => 2,
        64..=127 => 3,
        128..=191 => 4,
        192..=239 => 5,
        240..=254 => 6,
        255 => 7,
    }
}

fn dictionary_word(id: usize, length: usize, output: &mut Output) -> Option<()> {
    let count_bits = *WORD_COUNT_BITS.get(length)?;
    if count_bits == 0 {
        return None;
    }
    let first = WORD_COUNT_BITS[..length]
        .iter()
        .enumerate()
        .filter(|(_, &bits)| bits > 0)
        .map(|(length, &bits)| length << bits)
        .sum::<usize>();
    let start = first + (id & ((1 << count_bits) - 1)) * length;
    let mut word = [0_u8; 24];
    let word = &mut word[..length];
    word.copy_from_slice(DICTIONARY.get(start..start + length)?);
    let &(prefix, change, suffix) = TRANSFORMS.get(id >> count_bits)?;
    let word = match change {
        Word::Keep => &*word,
        Word::OmitFirst(count) => word.get(count..).unwrap_or(&[]),
        Word::OmitLast(count) => &word[..length.saturating_sub(count)],
        Word::UppercaseFirst => {
            uppercase(word);
            &*word
        }
        Word::UppercaseAll => {
            let mut start = 0;
            while start < length {
                start += uppercase(&mut word[start..]);
            }
            &*word
        }
    };
    output.literals(prefix)?;
    output.literals(word)?;
    output.literals(suffix)
}

/// Applies the format's approximate uppercase rule to the first UTF-8 character of `text`, and
/// returns the character's length.
fn uppercase(text: &mut [u8]) -> usize {
    let (index, change) = match text[0] {
        b'a'..=b'z' => (0, 32),
        0..=0xbf => return 1,
        0xc0..=0xdf => (1, 32),
        0xe0.. => (2, 5),
    };
    if let Some(byte) = text.get_mut(index) {
        *byte ^= change;
    }
    index + 1
}
