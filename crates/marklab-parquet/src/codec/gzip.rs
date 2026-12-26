use super::{
    checksum::crc32,
    prefix::{BitReader, PrefixCode},
    Input, Output,
};

const HEADER_CHECKSUM: u8 = 1 << 1;
const EXTRA_FIELD: u8 = 1 << 2;
const NAME: u8 = 1 << 3;
const COMMENT: u8 = 1 << 4;

const CODE_LENGTH_ORDER: [usize; 19] = [
    16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
];

/// Smallest value and number of extra bits of every match-length symbol from 257.
const LENGTHS: [(usize, u32); 29] = [
    (3, 0),
    (4, 0),
    (5, 0),
    (6, 0),
    (7, 0),
    (8, 0),
    (9, 0),
    (10, 0),
    (11, 1),
    (13, 1),
    (15, 1),
    (17, 1),
    (19, 2),
    (23, 2),
    (27, 2),
    (31, 2),
    (35, 3),
    (43, 3),
    (51, 3),
    (59, 3),
    (67, 4),
    (83, 4),
    (99, 4),
    (115, 4),
    (131, 5),
    (163, 5),
    (195, 5),
    (227, 5),
    (258, 0),
];

/// Smallest value and number of extra bits of every distance symbol.
const DISTANCES: [(usize, u32); 30] = [
    (1, 0),
    (2, 0),
    (3, 0),
    (4, 0),
    (5, 1),
    (7, 1),
    (9, 2),
    (13, 2),
    (17, 3),
    (25, 3),
    (33, 4),
    (49, 4),
    (65, 5),
    (97, 5),
    (129, 6),
    (193, 6),
    (257, 7),
    (385, 7),
    (513, 8),
    (769, 8),
    (1025, 9),
    (1537, 9),
    (2049, 10),
    (3073, 10),
    (4097, 11),
    (6145, 11),
    (8193, 12),
    (12289, 12),
    (16385, 13),
    (24577, 13),
];

/// Decompresses consecutive gzip members.
pub(super) fn decompress(input: &[u8], output: &mut Output) -> Option<()> {
    let mut input = Input(input);
    while !input.0.is_empty() {
        let header = input.take(10)?;
        if header[..3] != [0x1f, 0x8b, 8] {
            return None;
        }
        let flags = header[3];
        if flags & EXTRA_FIELD != 0 {
            let length = input.number(2)?;
            input.take(length)?;
        }
        for field in [NAME, COMMENT] {
            if flags & field != 0 {
                while input.byte()? != 0 {}
            }
        }
        if flags & HEADER_CHECKSUM != 0 {
            input.take(2)?;
        }
        let start = output.bytes.len();
        let mut bits = BitReader::new(input.0);
        inflate(&mut bits, output)?;
        input = Input(bits.rest());
        let member = &output.bytes[start..];
        if input.number(4)? != crc32(member) as usize
            || input.number(4)? != member.len() as u32 as usize
        {
            return None;
        }
    }
    Some(())
}

fn inflate(bits: &mut BitReader, output: &mut Output) -> Option<()> {
    loop {
        let last = bits.flag()?;
        match bits.take(2)? {
            0 => {
                let mut sizes = Input(bits.bytes(4)?);
                let length = sizes.number(2)?;
                if sizes.number(2)? != length ^ 0xffff {
                    return None;
                }
                output.literals(bits.bytes(length)?)?;
            }
            1 => {
                let mut lengths = [8_u8; 288];
                lengths[144..256].fill(9);
                lengths[256..280].fill(7);
                let literals = PrefixCode::new(&lengths)?;
                block(bits, output, &literals, &PrefixCode::new(&[5; 32])?)?;
            }
            2 => {
                let (literals, distances) = codes(bits)?;
                block(bits, output, &literals, &distances)?;
            }
            _ => return None,
        }
        if last {
            return Some(());
        }
    }
}

fn block(
    bits: &mut BitReader,
    output: &mut Output,
    literals: &PrefixCode,
    distances: &PrefixCode,
) -> Option<()> {
    loop {
        match literals.read(bits)? {
            literal @ 0..=255 => output.push(literal as u8)?,
            256 => return Some(()),
            symbol => {
                let &(length, extra) = LENGTHS.get(symbol - 257)?;
                let length = length + bits.take(extra)?;
                let &(distance, extra) = DISTANCES.get(distances.read(bits)?)?;
                output.copy(distance + bits.take(extra)?, length)?;
            }
        }
    }
}

fn codes(bits: &mut BitReader) -> Option<(PrefixCode, PrefixCode)> {
    let literals = bits.take(5)? + 257;
    let distances = bits.take(5)? + 1;
    let stored = bits.take(4)? + 4;
    if literals > 286 || distances > 30 {
        return None;
    }
    let mut code_lengths = [0_u8; 19];
    for &symbol in &CODE_LENGTH_ORDER[..stored] {
        code_lengths[symbol] = bits.take(3)? as u8;
    }
    let code = PrefixCode::new(&code_lengths)?;
    let mut lengths = Vec::with_capacity(literals + distances);
    while lengths.len() < literals + distances {
        let (length, count) = match code.read(bits)? {
            16 => (*lengths.last()?, 3 + bits.take(2)?),
            17 => (0, 3 + bits.take(3)?),
            18 => (0, 11 + bits.take(7)?),
            length => (length as u8, 1),
        };
        lengths.resize(lengths.len() + count, length);
    }
    if lengths.len() > literals + distances {
        return None;
    }
    let (literals, distances) = lengths.split_at(literals);
    Some((PrefixCode::new(literals)?, PrefixCode::new(distances)?))
}
