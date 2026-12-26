#![allow(dead_code, reason = "each test binary uses a different part")]

use std::{fs::File, io::Write, ops::Range};

use marklab_parquet::{ParquetMetaData, ParquetRecordBatchReaderBuilder};

pub(crate) fn parquet_footer_start(bytes: &[u8]) -> usize {
    let length_offset = bytes.len() - 8;
    let length = u32::from_le_bytes(
        bytes[length_offset..length_offset + 4]
            .try_into()
            .expect("footer length"),
    ) as usize;
    length_offset - length
}

pub(crate) fn trusted_parquet_file(bytes: &[u8]) -> ParquetRecordBatchReaderBuilder<File> {
    let mut file = tempfile::tempfile().expect("temporary Parquet file");
    file.write_all(bytes).expect("trusted Parquet bytes");
    ParquetRecordBatchReaderBuilder::try_new(file).expect("trusted Parquet metadata")
}

pub(crate) fn trusted_parquet_metadata(bytes: &[u8]) -> ParquetMetaData {
    trusted_parquet_file(bytes).metadata().clone()
}

pub(crate) fn parquet_metadata_pairs(bytes: &[u8]) -> Vec<(String, String)> {
    trusted_parquet_metadata(bytes)
        .key_value_metadata()
        .expect("application metadata")
        .iter()
        .map(|entry| {
            (
                entry.key.clone(),
                entry.value.clone().expect("metadata value"),
            )
        })
        .collect()
}

pub(crate) fn parquet_column_start(bytes: &[u8], column: usize) -> usize {
    parquet_column_range(bytes, column).start
}

pub(crate) fn parquet_column_range(bytes: &[u8], column: usize) -> Range<usize> {
    let metadata = trusted_parquet_metadata(bytes);
    let column = metadata.row_groups()[0].column(column);
    let start = usize::try_from(column.data_page_offset()).expect("column start");
    let length = usize::try_from(column.compressed_size()).expect("column length");
    start..start.checked_add(length).expect("column end")
}

pub(crate) fn page_v2_layout(bytes: &[u8], start: usize) -> (usize, usize, usize, usize) {
    let mut cursor = start;
    for _ in 0..3 {
        expect_field(bytes, &mut cursor, 1, 5);
        read_compact_i32(bytes, &mut cursor);
    }
    expect_field(bytes, &mut cursor, 5, 12);
    expect_field(bytes, &mut cursor, 1, 5);
    read_compact_i32(bytes, &mut cursor);
    expect_field(bytes, &mut cursor, 1, 5);
    let null_count_at = cursor;
    read_compact_i32(bytes, &mut cursor);
    expect_field(bytes, &mut cursor, 1, 5);
    read_compact_i32(bytes, &mut cursor);
    expect_field(bytes, &mut cursor, 1, 5);
    read_compact_i32(bytes, &mut cursor);
    expect_field(bytes, &mut cursor, 1, 5);
    let definition_length =
        usize::try_from(read_compact_i32(bytes, &mut cursor)).expect("definition length");
    expect_field(bytes, &mut cursor, 1, 5);
    let repetition_length =
        usize::try_from(read_compact_i32(bytes, &mut cursor)).expect("repetition length");
    expect_field(bytes, &mut cursor, 1, 2);
    assert_eq!(bytes[cursor], 0, "nested stop");
    cursor += 1;
    assert_eq!(bytes[cursor], 0, "page-header stop");
    cursor += 1;
    (null_count_at, cursor, definition_length, repetition_length)
}

pub(crate) fn flat_page_v2_layout(bytes: &[u8], start: usize) -> (usize, usize, usize) {
    let (null_count_at, body, definition_length, repetition_length) = page_v2_layout(bytes, start);
    assert_eq!(repetition_length, 0);
    (null_count_at, body, definition_length)
}

fn expect_field(bytes: &[u8], cursor: &mut usize, delta: u8, compact_type: u8) {
    let header = bytes[*cursor];
    *cursor += 1;
    assert_eq!(header >> 4, delta);
    assert_eq!(header & 0x0f, compact_type);
}

fn read_compact_i32(bytes: &[u8], cursor: &mut usize) -> i32 {
    let encoded = read_varint(bytes, cursor);
    ((encoded >> 1) as i64 ^ -((encoded & 1) as i64)) as i32
}

fn read_varint(bytes: &[u8], cursor: &mut usize) -> u64 {
    let mut value = 0_u64;
    for shift in (0..35).step_by(7) {
        let byte = bytes[*cursor];
        *cursor += 1;
        value |= u64::from(byte & 0x7f) << shift;
        if byte & 0x80 == 0 {
            return value;
        }
    }
    panic!("oversized fixture varint")
}
