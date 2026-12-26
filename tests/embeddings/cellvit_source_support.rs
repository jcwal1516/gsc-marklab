use std::io::{Cursor, Read, Seek, SeekFrom};

use marklab::embeddings::NpyVersion;

#[cfg(feature = "csv")]
const BUNDLE_CSV_HEADER: &str = concat!(
    "cell_id,case_id,specimen_id,timepoint,fragment_id,roi_id,native_row,",
    "embedding_row,x_px,y_px,x_um,y_um,cell_type_id,cell_type_label,",
    "type_probability,nucleus_area_um2,nucleus_perimeter_um,eccentricity,",
    "solidity,circularity,qc_pass,block_500_id,split\r\n"
);

#[cfg(feature = "csv")]
pub(crate) fn bundle_csv(source_ids: impl IntoIterator<Item = impl std::fmt::Display>) -> Vec<u8> {
    let mut text = BUNDLE_CSV_HEADER.to_owned();
    for (row, source) in source_ids.into_iter().enumerate() {
        text.push_str(&format!(
            "{source},case,synthetic,time,fragment,roi,{row},{row},1,2,3,4,1,label,0.5,10,5,0.2,0.8,0.7,True,block,train\r\n"
        ));
    }
    text.into_bytes()
}

#[cfg(feature = "csv")]
pub(crate) fn bundle_npy(rows: &[Vec<f32>]) -> Vec<u8> {
    let dictionary = format!(
        "{{'descr': '<f4', 'fortran_order': False, 'shape': ({}, 1280), }}",
        rows.len()
    );
    npy(NpyVersion::V1, &dictionary, &rows.concat())
}

pub(crate) fn npy(version: NpyVersion, dictionary: &str, values: &[f32]) -> Vec<u8> {
    let (version_bytes, length_bytes) = match version {
        NpyVersion::V1 => ([1, 0], 2),
        NpyVersion::V2 => ([2, 0], 4),
    };
    let prefix_length = 6 + version_bytes.len() + length_bytes;
    let padding = (16 - ((prefix_length + dictionary.len() + 1) % 16)) % 16;
    let mut header = dictionary.as_bytes().to_vec();
    header.resize(header.len() + padding, b' ');
    header.push(b'\n');
    let mut bytes = b"\x93NUMPY".to_vec();
    bytes.extend_from_slice(&version_bytes);
    match version {
        NpyVersion::V1 => bytes.extend_from_slice(
            &u16::try_from(header.len())
                .expect("v1 header")
                .to_le_bytes(),
        ),
        NpyVersion::V2 => bytes.extend_from_slice(
            &u32::try_from(header.len())
                .expect("v2 header")
                .to_le_bytes(),
        ),
    }
    bytes.extend_from_slice(&header);
    for value in values {
        bytes.extend_from_slice(&value.to_bits().to_le_bytes());
    }
    bytes
}

/// Short reads, each preceded by one `Interrupted`.
pub(crate) struct ChunkedCursor {
    inner: Cursor<Vec<u8>>,
    maximum_chunk: usize,
    interrupted: bool,
}

impl ChunkedCursor {
    pub(crate) fn new(bytes: Vec<u8>, maximum_chunk: usize) -> Self {
        Self {
            inner: Cursor::new(bytes),
            maximum_chunk,
            interrupted: false,
        }
    }
}

impl Read for ChunkedCursor {
    fn read(&mut self, buffer: &mut [u8]) -> std::io::Result<usize> {
        self.interrupted = !self.interrupted;
        if self.interrupted {
            return Err(std::io::ErrorKind::Interrupted.into());
        }
        let length = buffer.len().min(self.maximum_chunk);
        self.inner.read(&mut buffer[..length])
    }
}

impl Seek for ChunkedCursor {
    fn seek(&mut self, position: SeekFrom) -> std::io::Result<u64> {
        self.inner.seek(position)
    }
}
