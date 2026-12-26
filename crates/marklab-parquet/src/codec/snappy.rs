use super::{Input, Output};
use crate::bits::read_varint;

pub(super) fn decompress(input: &[u8], output: &mut Output) -> Option<()> {
    let mut start = 0;
    let declared = read_varint(input, &mut start).ok()?;
    let mut input = Input(&input[start..]);
    while !input.0.is_empty() {
        let tag = usize::from(input.byte()?);
        let high = tag >> 2;
        match tag & 3 {
            0 => {
                let length = match high {
                    0..=59 => high,
                    _ => input.number(high - 59)?,
                };
                output.literals(input.take(length.checked_add(1)?)?)?;
            }
            1 => {
                let distance = high >> 3 << 8 | usize::from(input.byte()?);
                output.copy(distance, (high & 7) + 4)?;
            }
            2 => output.copy(input.number(2)?, high + 1)?,
            _ => output.copy(input.number(4)?, high + 1)?,
        }
    }
    (declared == output.bytes.len() as u64).then_some(())
}
