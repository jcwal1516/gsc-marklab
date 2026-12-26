//! Decoders for the values of a data page.
//!
//! Decoders are lazy: a page of a few bytes can declare two billion values, so memory follows
//! what the reader asks for rather than what the page claims.

mod alp;
mod delta;

use std::sync::Arc;

use arrow::{array::BooleanBufferBuilder, buffer::Buffer};

use self::{alp::AlpDecoder, delta::DeltaDecoder};
use crate::{
    bits::{HybridDecoder, Run},
    copy::{copy_start, CHUNK},
    error::{invalid, truncated, unsupported, Result},
    format::Encoding,
};

pub(crate) trait Decoder<V>: Send {
    fn read(&mut self, count: usize, output: &mut V) -> Result<()>;
}

/// Growable column of one physical type, without nulls.
pub(crate) trait Values: Default + Send + Sync + 'static {
    fn plain(data: Buffer) -> Box<dyn Decoder<Self>>;
    fn dictionary(data: Buffer, count: usize) -> Result<Self> {
        let mut values = Self::default();
        Self::plain(data).read(count, &mut values)?;
        Ok(values)
    }
    /// Decoder for an encoding that depends on the physical type.
    fn specialized(encoding: Encoding, data: Buffer) -> Result<Box<dyn Decoder<Self>>>;
    /// Makes room for `count` values that come from `bytes` bytes of pages. The count is only a
    /// claim, so the allocation must not exceed what so many bytes of plain values need.
    fn reserve(&mut self, count: usize, bytes: usize);
    fn gather(&self, indices: &[u32], output: &mut Self) -> Result<()>;
    fn repeat(&self, index: usize, count: usize, output: &mut Self) -> Result<()>;
}

pub(crate) trait Fixed: Copy + Default + Send + Sync + 'static {
    const WIDTH: usize;
    fn read_all(bytes: &[u8], output: &mut Vec<Self>);
    fn specialized(encoding: Encoding, data: Buffer) -> Result<Box<dyn Decoder<Vec<Self>>>>;
}

/// Variable-length values in one allocation, with Arrow's 32-bit offsets.
pub(crate) struct ByteValues {
    pub(crate) offsets: Vec<i32>,
    pub(crate) data: Vec<u8>,
}

pub(crate) fn decoder<V: Values>(
    encoding: Encoding,
    data: Buffer,
    dictionary: Option<&Arc<V>>,
) -> Result<Box<dyn Decoder<V>>> {
    match encoding {
        Encoding::PLAIN => Ok(V::plain(data)),
        Encoding::PLAIN_DICTIONARY | Encoding::RLE_DICTIONARY => {
            let dictionary = dictionary
                .ok_or_else(|| invalid("a dictionary-encoded page has no dictionary page"))?;
            // A page of nulls may leave out the bit width as well as the indices.
            let width = data.first().copied().unwrap_or(0);
            let indices = data.slice(1.min(data.len()));
            Ok(Box::new(DictionaryDecoder {
                dictionary: Arc::clone(dictionary),
                indices: HybridDecoder::new(indices, u32::from(width))?,
                scratch: Vec::new(),
            }))
        }
        encoding => V::specialized(encoding, data),
    }
}

fn unsupported_encoding(encoding: Encoding, values: &str) -> crate::ParquetError {
    unsupported(format!("encoding {} for {values}", encoding.0))
}

struct DictionaryDecoder<V> {
    dictionary: Arc<V>,
    indices: HybridDecoder,
    scratch: Vec<u32>,
}

impl<V: Values> Decoder<V> for DictionaryDecoder<V> {
    fn read(&mut self, count: usize, output: &mut V) -> Result<()> {
        let mut left = count;
        while left > 0 {
            match self.indices.next(left)? {
                Run::Repeated { value, count } => {
                    self.dictionary.repeat(value as usize, count, output)?;
                    left -= count;
                }
                Run::Packed(packed) => {
                    self.scratch.clear();
                    packed.unpack(&mut self.scratch);
                    self.dictionary.gather(&self.scratch, output)?;
                    left -= packed.count;
                }
            }
        }
        Ok(())
    }
}

struct Plain {
    data: Buffer,
    position: usize,
}

impl Plain {
    fn take(&mut self, length: usize) -> Result<&[u8]> {
        let start = self.position;
        let bytes = start
            .checked_add(length)
            .and_then(|end| self.data.get(start..end))
            .ok_or_else(|| truncated("a data page"))?;
        self.position += length;
        Ok(bytes)
    }
}

impl<T: Fixed> Values for Vec<T> {
    fn plain(data: Buffer) -> Box<dyn Decoder<Self>> {
        Box::new(Plain { data, position: 0 })
    }

    fn specialized(encoding: Encoding, data: Buffer) -> Result<Box<dyn Decoder<Self>>> {
        if encoding != Encoding::BYTE_STREAM_SPLIT {
            return T::specialized(encoding, data);
        }
        if !data.len().is_multiple_of(T::WIDTH) {
            return Err(truncated("a byte-stream-split page"));
        }
        Ok(Box::new(ByteStreamSplit {
            values: data.len() / T::WIDTH,
            data,
            position: 0,
        }))
    }

    fn reserve(&mut self, count: usize, bytes: usize) {
        self.reserve_exact(count.min(bytes / T::WIDTH));
    }

    fn gather(&self, indices: &[u32], output: &mut Self) -> Result<()> {
        check_indices(indices, self.len())?;
        output.extend(indices.iter().map(|&index| self[index as usize]));
        Ok(())
    }

    fn repeat(&self, index: usize, count: usize, output: &mut Self) -> Result<()> {
        let value = *self.get(index).ok_or_else(outside_dictionary)?;
        output.resize(output.len() + count, value);
        Ok(())
    }
}

fn outside_dictionary() -> crate::ParquetError {
    invalid("a dictionary index is outside the dictionary")
}

fn check_indices(indices: &[u32], entries: usize) -> Result<()> {
    match indices.iter().max() {
        Some(&last) if last as usize >= entries => Err(outside_dictionary()),
        _ => Ok(()),
    }
}

impl<T: Fixed> Decoder<Vec<T>> for Plain {
    fn read(&mut self, count: usize, output: &mut Vec<T>) -> Result<()> {
        let length = count
            .checked_mul(T::WIDTH)
            .ok_or_else(|| truncated("a data page"))?;
        T::read_all(self.take(length)?, output);
        Ok(())
    }
}

/// Stores the first byte of every value, then every second byte, and so on.
struct ByteStreamSplit {
    data: Buffer,
    values: usize,
    position: usize,
}

impl<T: Fixed> Decoder<Vec<T>> for ByteStreamSplit {
    fn read(&mut self, count: usize, output: &mut Vec<T>) -> Result<()> {
        if count > self.values - self.position {
            return Err(truncated("a byte-stream-split page"));
        }
        let mut values = vec![0_u8; count * T::WIDTH];
        for stream in 0..T::WIDTH {
            let bytes = &self.data[stream * self.values + self.position..][..count];
            for (value, &byte) in values.chunks_exact_mut(T::WIDTH).zip(bytes) {
                value[stream] = byte;
            }
        }
        T::read_all(&values, output);
        self.position += count;
        Ok(())
    }
}

macro_rules! fixed {
    ($type:ty, $name:literal, $encoding:pat, $decoder:expr) => {
        impl Fixed for $type {
            const WIDTH: usize = size_of::<$type>();

            fn read_all(bytes: &[u8], output: &mut Vec<Self>) {
                let (values, _) = bytes.as_chunks();
                output.extend(values.iter().copied().map(Self::from_le_bytes));
            }

            fn specialized(
                encoding: Encoding,
                data: Buffer,
            ) -> Result<Box<dyn Decoder<Vec<Self>>>> {
                match encoding {
                    $encoding => Ok(Box::new($decoder(data)?)),
                    other => Err(unsupported_encoding(other, $name)),
                }
            }
        }
    };
}

fn delta(data: Buffer) -> Result<DeltaDecoder> {
    DeltaDecoder::new(data, 0)
}

fixed!(i32, "INT32", Encoding::DELTA_BINARY_PACKED, delta);
fixed!(i64, "INT64", Encoding::DELTA_BINARY_PACKED, delta);
fixed!(f32, "FLOAT", Encoding::ALP, AlpDecoder::<f32>::new);
fixed!(f64, "DOUBLE", Encoding::ALP, AlpDecoder::<f64>::new);

impl Decoder<Vec<i64>> for DeltaDecoder {
    fn read(&mut self, count: usize, output: &mut Vec<i64>) -> Result<()> {
        self.read_values(count, output)
    }
}

impl Decoder<Vec<i32>> for DeltaDecoder {
    fn read(&mut self, count: usize, output: &mut Vec<i32>) -> Result<()> {
        let mut wide = Vec::new();
        self.read_values(count, &mut wide)?;
        output.extend(wide.into_iter().map(|value| value as i32));
        Ok(())
    }
}

impl<T: alp::AlpFloat> Decoder<Vec<T>> for AlpDecoder<T> {
    fn read(&mut self, count: usize, output: &mut Vec<T>) -> Result<()> {
        self.read_values(count, output)
    }
}

pub(crate) struct Flags(pub(crate) BooleanBufferBuilder);

impl Default for Flags {
    fn default() -> Self {
        Self(BooleanBufferBuilder::new(0))
    }
}

impl Values for Flags {
    fn plain(data: Buffer) -> Box<dyn Decoder<Self>> {
        Box::new(PlainFlags { data, bit: 0 })
    }

    fn specialized(encoding: Encoding, data: Buffer) -> Result<Box<dyn Decoder<Self>>> {
        if encoding != Encoding::RLE {
            return Err(unsupported_encoding(encoding, "BOOLEAN"));
        }
        let mut position = 0;
        Ok(Box::new(HybridDecoder::new(
            length_prefixed(&data, &mut position)?,
            1,
        )?))
    }

    fn reserve(&mut self, count: usize, bytes: usize) {
        self.0.reserve(count.min(bytes.saturating_mul(8)));
    }

    fn gather(&self, indices: &[u32], output: &mut Self) -> Result<()> {
        indices
            .iter()
            .try_for_each(|&index| self.repeat(index as usize, 1, output))
    }

    fn repeat(&self, index: usize, count: usize, output: &mut Self) -> Result<()> {
        if index >= self.0.len() {
            return Err(outside_dictionary());
        }
        output.0.append_n(count, self.0.get_bit(index));
        Ok(())
    }
}

pub(crate) fn length_prefixed(data: &Buffer, position: &mut usize) -> Result<Buffer> {
    let start = *position + 4;
    let length: [u8; 4] = data
        .get(*position..start)
        .and_then(|bytes| bytes.try_into().ok())
        .ok_or_else(|| truncated("a length prefix"))?;
    let length = u32::from_le_bytes(length) as usize;
    if length > data.len() - start {
        return Err(truncated("a length-prefixed section"));
    }
    *position = start + length;
    Ok(data.slice_with_length(start, length))
}

struct PlainFlags {
    data: Buffer,
    bit: usize,
}

impl Decoder<Flags> for PlainFlags {
    fn read(&mut self, count: usize, output: &mut Flags) -> Result<()> {
        if count > self.data.len() * 8 - self.bit {
            return Err(truncated("a boolean page"));
        }
        let end = self.bit + count;
        output.0.append_packed_range(self.bit..end, &self.data);
        self.bit = end;
        Ok(())
    }
}

impl Decoder<Flags> for HybridDecoder {
    fn read(&mut self, count: usize, output: &mut Flags) -> Result<()> {
        self.read_flags(count, &mut output.0).map(drop)
    }
}

impl Default for ByteValues {
    fn default() -> Self {
        Self {
            offsets: vec![0],
            data: Vec::new(),
        }
    }
}

fn end_offset(bytes: usize) -> Result<i32> {
    i32::try_from(bytes).map_err(|_| invalid("the strings of one batch exceed 2 GiB"))
}

impl ByteValues {
    fn push(&mut self, value: &[u8]) -> Result<()> {
        let end = end_offset(self.data.len() + value.len())?;
        self.data.extend_from_slice(value);
        self.offsets.push(end);
        Ok(())
    }

    fn len(&self) -> usize {
        self.offsets.len() - 1
    }

    fn get(&self, index: usize) -> &[u8] {
        &self.data[self.offsets[index] as usize..self.offsets[index + 1] as usize]
    }
}

impl Values for ByteValues {
    fn plain(data: Buffer) -> Box<dyn Decoder<Self>> {
        Box::new(Plain { data, position: 0 })
    }

    fn specialized(encoding: Encoding, data: Buffer) -> Result<Box<dyn Decoder<Self>>> {
        match encoding {
            Encoding::DELTA_LENGTH_BYTE_ARRAY => Ok(Box::new(DeltaLengths::new(data, 0)?)),
            Encoding::DELTA_BYTE_ARRAY => {
                let prefixes = DeltaDecoder::new(data.clone(), 0)?;
                let suffixes = DeltaLengths::new(data, prefixes.end()?)?;
                Ok(Box::new(DeltaStrings {
                    prefixes,
                    suffixes,
                    previous: Vec::new(),
                }))
            }
            other => Err(unsupported_encoding(other, "BYTE_ARRAY")),
        }
    }

    fn dictionary(data: Buffer, count: usize) -> Result<Self> {
        let mut values = Self::default();
        Self::plain(data).read(count, &mut values)?;
        // Lets `copy_start` read past the last values.
        values.data.extend([0; CHUNK]);
        Ok(values)
    }

    fn reserve(&mut self, count: usize, bytes: usize) {
        self.offsets.reserve_exact(count.min(bytes / 4));
    }

    fn gather(&self, indices: &[u32], output: &mut Self) -> Result<()> {
        check_indices(indices, self.len())?;
        let range = |index: u32| {
            let index = index as usize;
            self.offsets[index] as usize..self.offsets[index + 1] as usize
        };
        let mut end = output.data.len();
        let bytes = indices
            .iter()
            .map(|&index| range(index).len())
            .sum::<usize>();
        end_offset(end + bytes)?;
        output.data.resize(end + bytes + CHUNK, 0);
        output.offsets.reserve(indices.len());
        for &index in indices {
            let range = range(index);
            copy_start(
                &self.data[range.start..],
                &mut output.data[end..],
                range.len(),
            );
            end += range.len();
            output.offsets.push(end as i32);
        }
        output.data.truncate(end);
        Ok(())
    }

    fn repeat(&self, index: usize, count: usize, output: &mut Self) -> Result<()> {
        if index >= self.len() {
            return Err(outside_dictionary());
        }
        let value = self.get(index);
        let start = output.data.len();
        let end = value
            .len()
            .checked_mul(count)
            .and_then(|bytes| bytes.checked_add(start))
            .unwrap_or(usize::MAX);
        end_offset(end)?;
        let ends = (1..=count).map(|number| (start + number * value.len()) as i32);
        output.offsets.extend(ends);
        output.data.reserve(end - start);
        output.data.extend_from_slice(value);
        while output.data.len() < end {
            let copied = output.data.len();
            output
                .data
                .extend_from_within(start..copied.min(start + end - copied));
        }
        Ok(())
    }
}

impl Decoder<ByteValues> for Plain {
    fn read(&mut self, count: usize, output: &mut ByteValues) -> Result<()> {
        let first = output.offsets.len();
        let start = self.position;
        let mut end = output.data.len();
        output.offsets.reserve(count.min(self.data.len() / 4));
        for _ in 0..count {
            let length = self
                .take(4)?
                .first_chunk()
                .map_or(0, |length| i32::from_le_bytes(*length));
            let length = usize::try_from(length).map_err(|_| invalid("a negative length"))?;
            self.take(length)?;
            end += length;
            output.offsets.push(end as i32);
        }
        end_offset(end)?;
        let mut target = output.data.len();
        output.data.resize(end + CHUNK, 0);
        let mut source = &self.data[start..];
        for &end in &output.offsets[first..] {
            let length = end as usize - target;
            copy_start(&source[4..], &mut output.data[target..], length);
            source = &source[4 + length..];
            target += length;
        }
        output.data.truncate(end);
        Ok(())
    }
}

/// Delta-encoded lengths followed by the bytes of every value.
struct DeltaLengths {
    lengths: DeltaDecoder,
    values: Plain,
}

impl DeltaLengths {
    fn new(data: Buffer, start: usize) -> Result<Self> {
        let lengths = DeltaDecoder::new(data.clone(), start)?;
        let position = lengths.end()?;
        Ok(Self {
            lengths,
            values: Plain { data, position },
        })
    }
}

fn read_lengths(lengths: &mut DeltaDecoder, count: usize) -> Result<Vec<usize>> {
    let mut values = Vec::with_capacity(count);
    lengths.read_values(count, &mut values)?;
    values
        .into_iter()
        .map(|length| usize::try_from(length as i32).map_err(|_| invalid("a negative length")))
        .collect()
}

impl Decoder<ByteValues> for DeltaLengths {
    fn read(&mut self, count: usize, output: &mut ByteValues) -> Result<()> {
        for length in read_lengths(&mut self.lengths, count)? {
            output.push(self.values.take(length)?)?;
        }
        Ok(())
    }
}

/// Values that share a prefix with the value before them.
struct DeltaStrings {
    prefixes: DeltaDecoder,
    suffixes: DeltaLengths,
    previous: Vec<u8>,
}

impl Decoder<ByteValues> for DeltaStrings {
    fn read(&mut self, count: usize, output: &mut ByteValues) -> Result<()> {
        let prefixes = read_lengths(&mut self.prefixes, count)?;
        let suffixes = read_lengths(&mut self.suffixes.lengths, count)?;
        for (prefix, suffix) in prefixes.into_iter().zip(suffixes) {
            if prefix > self.previous.len() {
                return Err(invalid("a shared prefix is longer than the previous value"));
            }
            self.previous.truncate(prefix);
            let suffix = self.suffixes.values.take(suffix)?;
            self.previous.extend_from_slice(suffix);
            output.push(&self.previous)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn read<V: Values>(encoding: Encoding, bytes: &[u8], counts: &[usize]) -> Result<V> {
        let mut decoder = decoder::<V>(encoding, Buffer::from(bytes), None)?;
        let mut output = V::default();
        for &count in counts {
            decoder.read(count, &mut output)?;
        }
        Ok(output)
    }

    fn strings(values: &ByteValues) -> Vec<&[u8]> {
        (0..values.offsets.len() - 1)
            .map(|index| values.get(index))
            .collect()
    }

    /// Header, one block and zero-width miniblocks: `count` values from `first` in equal steps.
    fn steps(first: u8, step: u8, count: u8) -> Vec<u8> {
        vec![0x80, 0x01, 4, count, first * 2, step * 2, 0, 0, 0, 0]
    }

    #[test]
    fn fixed_width_encodings_decode_known_bytes() {
        let mut plain = Vec::new();
        for value in [1.5_f64, -2.0, f64::MAX] {
            plain.extend(value.to_le_bytes());
        }
        let values = read::<Vec<f64>>(Encoding::PLAIN, &plain, &[1, 2]).expect("plain");
        assert_eq!(values, [1.5, -2.0, f64::MAX]);
        assert!(read::<Vec<f64>>(Encoding::PLAIN, &plain, &[4]).is_err());

        // The example in the format's Encodings.md: AA BB CC DD, 00 11 22 33, A3 B4 C5 D6.
        let split = [
            0xaa, 0x00, 0xa3, 0xbb, 0x11, 0xb4, 0xcc, 0x22, 0xc5, 0xdd, 0x33, 0xd6,
        ];
        let values = read::<Vec<f32>>(Encoding::BYTE_STREAM_SPLIT, &split, &[2, 1]);
        assert_eq!(
            values
                .expect("split")
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            [0xddcc_bbaa, 0x3322_1100, 0xd6c5_b4a3]
        );
        assert!(read::<Vec<f32>>(Encoding::BYTE_STREAM_SPLIT, &split, &[4]).is_err());
        assert!(read::<Vec<f32>>(Encoding::BYTE_STREAM_SPLIT, &split[1..], &[1]).is_err());

        let values = read::<Vec<i32>>(Encoding::DELTA_BINARY_PACKED, &steps(1, 2, 4), &[4]);
        assert_eq!(values.expect("delta"), [1, 3, 5, 7]);
        assert!(read::<Vec<f32>>(Encoding::DELTA_BINARY_PACKED, &steps(1, 2, 4), &[4]).is_err());
    }

    #[test]
    fn booleans_decode_from_bits_and_runs() {
        let read = |encoding, bytes: &[u8], counts: &[usize]| -> Result<Vec<bool>> {
            let mut flags = read::<Flags>(encoding, bytes, counts)?;
            Ok(flags.0.finish().iter().collect())
        };
        let values = read(Encoding::PLAIN, &[0b0000_0101], &[1, 3]).expect("plain");
        assert_eq!(values, [true, false, true, false]);
        assert!(read(Encoding::PLAIN, &[0b0000_0101], &[9]).is_err());
        let values = read(Encoding::RLE, &[2, 0, 0, 0, 6, 1], &[3]).expect("runs");
        assert_eq!(values, [true; 3]);
        assert!(read(Encoding::RLE, &[3, 0, 0, 0, 6, 1], &[3]).is_err());
    }

    #[test]
    fn string_encodings_decode_and_reject_lengths_outside_the_page() {
        let plain = [2, 0, 0, 0, b'a', b'b', 0, 0, 0, 0, 1, 0, 0, 0, b'c'];
        let values = read::<ByteValues>(Encoding::PLAIN, &plain, &[3]).expect("plain");
        assert_eq!(strings(&values), [&b"ab"[..], b"", b"c"]);
        assert!(read::<ByteValues>(Encoding::PLAIN, &plain[..14], &[3]).is_err());
        assert!(read::<ByteValues>(Encoding::PLAIN, &[0xff; 8], &[1]).is_err());

        // Lengths one, two and three.
        let mut lengths = steps(1, 1, 3);
        lengths.extend(b"abbccc");
        let values = read::<ByteValues>(Encoding::DELTA_LENGTH_BYTE_ARRAY, &lengths, &[1, 2]);
        assert_eq!(
            strings(&values.expect("lengths")),
            [&b"a"[..], b"bb", b"ccc"]
        );
        lengths.pop();
        assert!(read::<ByteValues>(Encoding::DELTA_LENGTH_BYTE_ARRAY, &lengths, &[3]).is_err());

        // Prefixes zero, one and two, each followed by a one-byte suffix.
        let mut shared = steps(0, 1, 3);
        shared.extend(steps(1, 0, 3));
        shared.extend(b"xyz");
        let values = read::<ByteValues>(Encoding::DELTA_BYTE_ARRAY, &shared, &[3]);
        assert_eq!(
            strings(&values.expect("prefixes")),
            [&b"x"[..], b"xy", b"xyz"]
        );
        let mut unmatched = steps(1, 0, 2);
        unmatched.extend(steps(1, 0, 2));
        unmatched.extend(b"xy");
        assert!(read::<ByteValues>(Encoding::DELTA_BYTE_ARRAY, &unmatched, &[2]).is_err());
    }

    #[test]
    fn dictionary_indices_select_entries() {
        let dictionary = Arc::new(vec![10_i64, 20, 30]);
        let read = |bytes: &[u8], count| -> Result<Vec<i64>> {
            let page = Buffer::from(bytes);
            let mut decoder = decoder(Encoding::RLE_DICTIONARY, page, Some(&dictionary))?;
            let mut output = Vec::new();
            decoder.read(count, &mut output)?;
            Ok(output)
        };
        // Bit width two: a run of three twos, then a packed group starting 0, 1.
        assert_eq!(
            read(&[2, 6, 2, 3, 0b0000_0100, 0], 5).expect("indices"),
            [30, 30, 30, 10, 20]
        );
        assert!(read(&[2, 6, 3], 1).is_err());
        assert!(read(&[33, 6, 0], 1).is_err());
        assert!(read(&[], 0).expect("no values").is_empty());
        assert!(super::decoder::<Vec<i64>>(
            Encoding::RLE_DICTIONARY,
            Buffer::from(&[2_u8][..]),
            None
        )
        .is_err());
    }
}
