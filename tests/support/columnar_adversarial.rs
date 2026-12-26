use std::io::Cursor;

use arrow::{
    datatypes::Schema,
    ipc::{
        reader::FileReader,
        writer::{FileWriter, IpcWriteOptions},
        MetadataVersion,
    },
    record_batch::RecordBatch,
};
use thrift::protocol::{TCompactInputProtocol, TCompactOutputProtocol};

pub use marklab_parquet::format as parquet_format;

use parquet_format::{FileMetaData, TSerializable};

use super::{
    arrow_ipc::{
        body_buffer_range, footer_block_location, footer_bounds, message_buffer_location,
        message_node_location,
    },
    parquet_file::parquet_footer_start,
};

pub fn arrow_metadata_pairs(bytes: &[u8]) -> Vec<(String, String)> {
    let (footer_start, footer_length) = footer_bounds(bytes);
    arrow::ipc::root_as_footer(&bytes[footer_start..footer_start + footer_length])
        .expect("Arrow footer")
        .schema()
        .expect("Arrow schema")
        .custom_metadata()
        .expect("Arrow application metadata")
        .iter()
        .map(|entry| {
            (
                entry.key().expect("metadata key").to_owned(),
                entry.value().expect("metadata value").to_owned(),
            )
        })
        .collect()
}

pub fn arrow_node_location(bytes: &[u8], index: usize) -> usize {
    message_node_location(bytes, 0, index).0
}

pub fn arrow_buffer_location(bytes: &[u8], index: usize) -> (usize, std::ops::Range<usize>) {
    let (descriptor, _) = message_buffer_location(bytes, 0, index);
    (descriptor, body_buffer_range(bytes, 0, index))
}

pub fn first_arrow_block_descriptor(bytes: &[u8]) -> usize {
    footer_block_location(bytes, 0).0
}

pub fn one_byte_validity(bytes: &[u8], index: usize) -> Vec<u8> {
    let (descriptor, validity) = arrow_buffer_location(bytes, index);
    assert!(
        validity.is_empty(),
        "validity buffer {index} holds a bitmap"
    );
    let mut hostile = bytes.to_vec();
    hostile[descriptor + 8..descriptor + 16].copy_from_slice(&1_i64.to_le_bytes());
    hostile
}

pub fn swapped_arrow_columns(bytes: &[u8], left: usize, right: usize) -> Vec<u8> {
    let mut reader = FileReader::try_new(Cursor::new(bytes), None).expect("trusted Arrow reader");
    let original_schema = reader.schema();
    let original_batch = reader
        .next()
        .expect("record batch")
        .expect("trusted record batch");
    assert!(reader.next().is_none());
    let mut fields = original_schema
        .fields()
        .iter()
        .map(|field| field.as_ref().clone())
        .collect::<Vec<_>>();
    let mut columns = original_batch.columns().to_vec();
    fields.swap(left, right);
    columns.swap(left, right);
    let schema = Schema::new_with_metadata(fields, original_schema.metadata().clone());
    let batch =
        RecordBatch::try_new(std::sync::Arc::new(schema.clone()), columns).expect("swapped batch");
    let options = IpcWriteOptions::try_new(64, false, MetadataVersion::V5).expect("IPC options");
    let mut output = Vec::new();
    let mut writer =
        FileWriter::try_new_with_options(&mut output, &schema, options).expect("Arrow writer");
    writer.write(&batch).expect("swapped batch write");
    writer.finish().expect("finish swapped Arrow");
    output
}

pub fn rewrite_parquet_footer(bytes: &[u8], mutate: impl FnOnce(&mut FileMetaData)) -> Vec<u8> {
    let original_footer_start = parquet_footer_start(bytes);
    let mut raw = FileMetaData::read_from_in_protocol(&mut TCompactInputProtocol::new(
        &bytes[original_footer_start..bytes.len() - 8],
    ))
    .expect("trusted footer");
    mutate(&mut raw);
    let mut footer = Vec::new();
    {
        let mut protocol = TCompactOutputProtocol::new(&mut footer);
        raw.write_to_out_protocol(&mut protocol)
            .expect("rewrite footer");
    }
    let mut output = bytes[..original_footer_start].to_vec();
    output.extend_from_slice(&footer);
    output.extend_from_slice(
        &u32::try_from(footer.len())
            .expect("footer length")
            .to_le_bytes(),
    );
    output.extend_from_slice(b"PAR1");
    output
}
