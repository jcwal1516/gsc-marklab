//! `ALP` floating-point values: decimals stored as bit-packed integers, with exact copies of the
//! values that do not survive the conversion.

use arrow::buffer::Buffer;

use super::Fixed;
use crate::{
    bits::read_bits,
    error::{invalid, truncated, unsupported, Result},
};

const HEADER_BYTES: usize = 7;
const OFFSET_BYTES: usize = 4;

pub(super) trait AlpFloat: Fixed {
    const MAXIMUM_EXPONENT: u8;
    /// `(integer * 10^factor) * 10^-exponent`, rounded after each multiplication.
    fn scaled(integer: u64, factor: u8, exponent: u8) -> Self;
}

impl AlpFloat for f32 {
    const MAXIMUM_EXPONENT: u8 = 10;
    fn scaled(integer: u64, factor: u8, exponent: u8) -> Self {
        const POSITIVE: [f32; 11] = [1e0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9, 1e10];
        const NEGATIVE: [f32; 11] = [
            1e0, 1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8, 1e-9, 1e-10,
        ];
        integer as i32 as f32 * POSITIVE[usize::from(factor)] * NEGATIVE[usize::from(exponent)]
    }
}

impl AlpFloat for f64 {
    const MAXIMUM_EXPONENT: u8 = 18;
    fn scaled(integer: u64, factor: u8, exponent: u8) -> Self {
        const POSITIVE: [f64; 19] = [
            1e0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9, 1e10, 1e11, 1e12, 1e13, 1e14, 1e15,
            1e16, 1e17, 1e18,
        ];
        const NEGATIVE: [f64; 19] = [
            1e0, 1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8, 1e-9, 1e-10, 1e-11, 1e-12, 1e-13,
            1e-14, 1e-15, 1e-16, 1e-17, 1e-18,
        ];
        integer as i64 as f64 * POSITIVE[usize::from(factor)] * NEGATIVE[usize::from(exponent)]
    }
}

/// Decodes one vector (at most 32,768 values) at a time.
#[derive(Debug)]
pub(super) struct AlpDecoder<T> {
    /// Page data after the header, starting with one offset per vector.
    body: Buffer,
    vector_values: usize,
    values: usize,
    next_vector: usize,
    decoded: Vec<T>,
    position: usize,
}

impl<T: AlpFloat> AlpDecoder<T> {
    pub(super) fn new(data: Buffer) -> Result<Self> {
        let header: &[u8; HEADER_BYTES] = data
            .first_chunk()
            .ok_or_else(|| truncated("an ALP header"))?;
        let [mode, integers, log_vector_values, count @ ..] = *header;
        if mode != 0 || integers != 0 {
            return Err(unsupported(format!(
                "ALP mode {mode} with integer encoding {integers}"
            )));
        }
        if !(3..=15).contains(&log_vector_values) {
            return Err(invalid(format!(
                "ALP vectors of 2^{log_vector_values} values"
            )));
        }
        let values = usize::try_from(i32::from_le_bytes(count))
            .map_err(|_| invalid("a negative ALP value count"))?;
        let body = data.slice(HEADER_BYTES);
        let vector_values = 1 << log_vector_values;
        if values.div_ceil(vector_values) > body.len() / OFFSET_BYTES {
            return Err(truncated("an ALP offset table"));
        }
        Ok(Self {
            body,
            vector_values,
            values,
            next_vector: 0,
            decoded: Vec::new(),
            position: 0,
        })
    }

    pub(super) fn read_values(&mut self, count: usize, output: &mut Vec<T>) -> Result<()> {
        let mut needed = count;
        while needed > 0 {
            if self.position == self.decoded.len() {
                self.next_vector()?;
            }
            let taken = needed.min(self.decoded.len() - self.position);
            output.extend_from_slice(&self.decoded[self.position..self.position + taken]);
            self.position += taken;
            needed -= taken;
        }
        Ok(())
    }

    fn offset(&self, vector: usize) -> usize {
        read_bits(&self.body, vector * OFFSET_BYTES * 8, 32) as usize
    }

    fn next_vector(&mut self) -> Result<()> {
        let vectors = self.values.div_ceil(self.vector_values);
        let vector = self.next_vector;
        if vector >= vectors {
            return Err(truncated("an ALP page"));
        }
        let start = self.offset(vector);
        let end = if vector + 1 < vectors {
            self.offset(vector + 1)
        } else {
            self.body.len()
        };
        if vector == 0 && start != vectors * OFFSET_BYTES {
            return Err(invalid("ALP vectors do not follow their offset table"));
        }
        let bytes = self
            .body
            .get(start..end)
            .ok_or_else(|| invalid("an ALP vector is outside its page"))?;
        let count = (self.values - vector * self.vector_values).min(self.vector_values);
        self.decoded = decode_vector(bytes, count)?;
        self.position = 0;
        self.next_vector += 1;
        Ok(())
    }
}

fn decode_vector<T: AlpFloat>(bytes: &[u8], count: usize) -> Result<Vec<T>> {
    let packed_start = 4 + T::WIDTH + 1;
    if bytes.len() < packed_start {
        return Err(truncated("an ALP vector header"));
    }
    let (exponent, factor) = (bytes[0], bytes[1]);
    let exceptions = usize::from(u16::from_le_bytes([bytes[2], bytes[3]]));
    let base = read_bits(bytes, 4 * 8, T::WIDTH as u32 * 8);
    let width = u32::from(bytes[packed_start - 1]);
    if exponent > T::MAXIMUM_EXPONENT
        || factor > exponent
        || exceptions > count
        || width as usize > T::WIDTH * 8
    {
        return Err(invalid("an ALP vector header is out of range"));
    }
    let positions_start = packed_start + (count * width as usize).div_ceil(8);
    let values_start = positions_start + exceptions * 2;
    if bytes.len() != values_start + exceptions * T::WIDTH {
        return Err(invalid("an ALP vector has the wrong length"));
    }
    let mut values = (0..count)
        .map(|index| {
            let delta = read_bits(bytes, packed_start * 8 + index * width as usize, width);
            T::scaled(delta.wrapping_add(base), factor, exponent)
        })
        .collect::<Vec<_>>();
    let (positions, _) = bytes[positions_start..values_start].as_chunks::<2>();
    let mut exact = Vec::with_capacity(exceptions);
    T::read_all(&bytes[values_start..], &mut exact);
    for (position, value) in positions.iter().zip(exact) {
        let position = usize::from(u16::from_le_bytes(*position));
        *values
            .get_mut(position)
            .ok_or_else(|| invalid("an ALP exception is outside its vector"))? = value;
    }
    Ok(values)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Eight values 1.5, 1.6, ..., 2.2 stored as 15 + index with exponent 1, except that the
    /// value at index two is NaN.
    fn page() -> Vec<u8> {
        let mut page = vec![0, 0, 3];
        page.extend(8_i32.to_le_bytes());
        page.extend(4_u32.to_le_bytes());
        page.extend([1, 0, 1, 0]);
        page.extend(15_u32.to_le_bytes());
        page.push(3);
        page.extend([0b1000_1000, 0b1100_0110, 0b1111_1010]);
        page.extend(2_u16.to_le_bytes());
        page.extend(f32::NAN.to_le_bytes());
        page
    }

    #[test]
    fn decodes_scaled_integers_and_exceptions() {
        let mut decoder = AlpDecoder::<f32>::new(Buffer::from_vec(page())).expect("header");
        let mut output = Vec::new();
        decoder.read_values(3, &mut output).expect("first values");
        decoder.read_values(5, &mut output).expect("other values");
        assert!(output[2].is_nan());
        output[2] = 1.7;
        for (value, expected) in output.iter().zip([1.5, 1.6, 1.7, 1.8, 1.9, 2.0, 2.1, 2.2]) {
            assert!((value - expected).abs() < 1e-6, "{value} {expected}");
        }
        assert!(decoder.read_values(1, &mut output).is_err());
    }

    #[test]
    fn rejects_malformed_pages() {
        // Mode, vector size, value count, first offset, exponent, factor, exception count,
        // bit width and exception position, each out of range.
        for (index, value) in [
            (0, 1),
            (2, 16),
            (6, 0xff),
            (7, 5),
            (11, 11),
            (12, 2),
            (13, 9),
            (19, 33),
            (23, 8),
        ] {
            let mut bytes = page();
            bytes[index] = value;
            let result = AlpDecoder::<f32>::new(Buffer::from_vec(bytes))
                .and_then(|mut decoder| decoder.read_values(8, &mut Vec::new()));
            assert!(result.is_err(), "accepted byte {index}");
        }
        let mut long = page();
        long.push(0);
        let mut decoder = AlpDecoder::<f32>::new(Buffer::from_vec(long)).expect("header");
        assert!(decoder.read_values(1, &mut Vec::new()).is_err());
    }
}
