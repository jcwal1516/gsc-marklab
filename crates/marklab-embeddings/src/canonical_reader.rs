use std::io::{self, Read};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum CanonicalReaderError {
    Mismatch,
    Read,
}

/// Compare generated chunks with a stored artifact without buffering the entire payload.
pub(crate) struct CanonicalComparator<'a, R: ?Sized> {
    reader: &'a mut R,
    emitted: usize,
    encoded_len: usize,
    scratch: [u8; 8_192],
}

impl<'a, R: Read + ?Sized> CanonicalComparator<'a, R> {
    pub(crate) fn new(reader: &'a mut R, encoded_len: usize) -> Self {
        Self {
            reader,
            emitted: 0,
            encoded_len,
            scratch: [0; 8_192],
        }
    }

    pub(crate) fn compare(&mut self, expected: &[u8]) -> Result<(), CanonicalReaderError> {
        let next = self
            .emitted
            .checked_add(expected.len())
            .ok_or(CanonicalReaderError::Mismatch)?;
        if next > self.encoded_len {
            return Err(CanonicalReaderError::Mismatch);
        }
        let mut remaining = expected;
        while !remaining.is_empty() {
            let length = remaining.len().min(self.scratch.len());
            match self.reader.read_exact(&mut self.scratch[..length]) {
                Ok(()) => {}
                Err(error) if error.kind() == io::ErrorKind::UnexpectedEof => {
                    return Err(CanonicalReaderError::Mismatch);
                }
                Err(_) => return Err(CanonicalReaderError::Read),
            }
            if self.scratch[..length] != remaining[..length] {
                return Err(CanonicalReaderError::Mismatch);
            }
            remaining = &remaining[length..];
        }
        self.emitted = next;
        Ok(())
    }

    /// Both the encoder and the stored stream must end at the declared length.
    pub(crate) fn finish(mut self) -> Result<(), CanonicalReaderError> {
        if self.emitted != self.encoded_len {
            return Err(CanonicalReaderError::Mismatch);
        }
        loop {
            match self.reader.read(&mut self.scratch[..1]) {
                Ok(0) => return Ok(()),
                Ok(_) => return Err(CanonicalReaderError::Mismatch),
                Err(error) if error.kind() == io::ErrorKind::Interrupted => {}
                Err(_) => return Err(CanonicalReaderError::Read),
            }
        }
    }
}
