use std::io::{Read, Seek, SeekFrom};

use arrow::buffer::Buffer;

use crate::error::{truncated, Result};

pub(crate) trait Source {
    fn read_at(&mut self, offset: u64, length: usize) -> Result<Buffer>;
}

pub(crate) struct FileSource<R> {
    input: R,
    length: u64,
}

impl<R: Read + Seek> FileSource<R> {
    pub(crate) fn new(mut input: R) -> Result<Self> {
        let length = input.seek(SeekFrom::End(0))?;
        Ok(Self { input, length })
    }

    pub(crate) fn length(&self) -> u64 {
        self.length
    }
}

impl<R: Read + Seek> Source for FileSource<R> {
    fn read_at(&mut self, offset: u64, length: usize) -> Result<Buffer> {
        // Checked before allocating, because the length comes from the file.
        if offset
            .checked_add(length as u64)
            .is_none_or(|end| end > self.length)
        {
            return Err(truncated("the file"));
        }
        self.input.seek(SeekFrom::Start(offset))?;
        let mut bytes = vec![0_u8; length];
        self.input.read_exact(&mut bytes)?;
        Ok(Buffer::from_vec(bytes))
    }
}

/// Part of a file that has already been read.
pub(crate) struct Window {
    pub(crate) base: u64,
    pub(crate) bytes: Buffer,
}

impl Source for Window {
    fn read_at(&mut self, offset: u64, length: usize) -> Result<Buffer> {
        offset
            .checked_sub(self.base)
            .and_then(|start| usize::try_from(start).ok())
            .filter(|&start| {
                start
                    .checked_add(length)
                    .is_some_and(|end| end <= self.bytes.len())
            })
            .map(|start| self.bytes.slice_with_length(start, length))
            .ok_or_else(|| truncated("the row group"))
    }
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;

    use super::*;

    #[test]
    fn sources_reject_ranges_outside_their_bytes() {
        let mut window = Window {
            base: 10,
            bytes: Buffer::from_vec(vec![1_u8, 2, 3, 4]),
        };
        assert_eq!(window.read_at(11, 2).expect("range").as_slice(), [2, 3]);
        assert_eq!(window.read_at(14, 0).expect("end").len(), 0);
        for (offset, length) in [(9, 1), (13, 2), (15, 0), (10, usize::MAX), (u64::MAX, 1)] {
            assert!(window.read_at(offset, length).is_err());
        }

        let mut file = FileSource::new(Cursor::new([1_u8, 2, 3, 4])).expect("file");
        assert_eq!(file.read_at(1, 2).expect("range").as_slice(), [2, 3]);
        for (offset, length) in [(3, 2), (5, 0), (0, usize::MAX), (u64::MAX, 1)] {
            assert!(file.read_at(offset, length).is_err());
        }
    }
}
