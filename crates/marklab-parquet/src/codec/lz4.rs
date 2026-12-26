use super::{checksum::xxh32, Input, Output};

const FRAME_MAGIC: usize = 0x184d_2204;
const UNCOMPRESSED_BLOCK: usize = 1 << 31;

pub(super) fn block(input: &[u8], output: &mut Output) -> Option<()> {
    let mut input = Input(input);
    loop {
        let token = usize::from(input.byte()?);
        let literals = length(token >> 4, &mut input)?;
        output.literals(input.take(literals)?)?;
        // Only the last sequence has no match.
        if input.0.is_empty() {
            return Some(());
        }
        let distance = input.number(2)?;
        output.copy(distance, length(token & 15, &mut input)?.checked_add(4)?)?;
    }
}

fn length(token: usize, input: &mut Input) -> Option<usize> {
    let mut length = token;
    if token == 15 {
        loop {
            let byte = input.byte()?;
            length = length.checked_add(usize::from(byte))?;
            if byte != u8::MAX {
                break;
            }
        }
    }
    Some(length)
}

/// Hadoop's framing: big-endian decompressed and compressed sizes before every block.
pub(super) fn hadoop(input: &[u8], output: &mut Output) -> Option<()> {
    let mut input = Input(input);
    while !input.0.is_empty() {
        let mut size = || -> Option<usize> {
            let bytes = input.take(4)?.try_into().ok()?;
            usize::try_from(u32::from_be_bytes(bytes)).ok()
        };
        let decompressed = size()?;
        let compressed = size()?;
        let end = output.bytes.len().checked_add(decompressed)?;
        block(input.take(compressed)?, output)?;
        if output.bytes.len() != end {
            return None;
        }
    }
    Some(())
}

pub(super) fn frames(input: &[u8], output: &mut Output) -> Option<()> {
    let mut input = Input(input);
    while !input.0.is_empty() {
        if input.number(4)? != FRAME_MAGIC {
            return None;
        }
        let descriptor = input.0;
        let flags = input.byte()?;
        input.byte()?;
        let [content_size, block_checksum, content_checksum, dictionary] =
            [3, 4, 2, 0].map(|bit| flags >> bit & 1 == 1);
        // Version one, without the reserved bit or an external dictionary.
        if flags >> 6 != 1 || flags & 2 != 0 || dictionary {
            return None;
        }
        if content_size {
            input.take(8)?;
        }
        let descriptor = &descriptor[..descriptor.len() - input.0.len()];
        if input.byte()? != (xxh32(descriptor) >> 8) as u8 {
            return None;
        }
        let start = output.bytes.len();
        loop {
            let size = input.number(4)?;
            if size == 0 {
                break;
            }
            let data = input.take(size & (UNCOMPRESSED_BLOCK - 1))?;
            if block_checksum && input.number(4)? != xxh32(data) as usize {
                return None;
            }
            if size & UNCOMPRESSED_BLOCK != 0 {
                output.literals(data)?;
            } else {
                block(data, output)?;
            }
        }
        if content_checksum && input.number(4)? != xxh32(&output.bytes[start..]) as usize {
            return None;
        }
    }
    Some(())
}
