#![allow(dead_code, reason = "each test binary uses a different part")]

use std::ops::Range;

pub(crate) fn footer_bounds(bytes: &[u8]) -> (usize, usize) {
    let length_offset = bytes.len() - 10;
    let length = i32::from_le_bytes(
        bytes[length_offset..length_offset + 4]
            .try_into()
            .expect("footer length"),
    );
    assert!(length > 0);
    let length = length as usize;
    (length_offset - length, length)
}

fn footer_bytes(bytes: &[u8]) -> (usize, &[u8]) {
    let (start, length) = footer_bounds(bytes);
    (start, &bytes[start..start + length])
}

pub(crate) fn record_block(bytes: &[u8], index: usize) -> (usize, usize, usize) {
    let (_, footer) = footer_bytes(bytes);
    let footer = arrow::ipc::root_as_footer(footer).expect("canonical footer");
    let block = footer.recordBatches().expect("record batches").get(index);
    (
        usize::try_from(block.offset()).expect("block offset"),
        usize::try_from(block.metaDataLength()).expect("metadata length"),
        usize::try_from(block.bodyLength()).expect("body length"),
    )
}

pub(crate) fn footer_block_location(bytes: &[u8], index: usize) -> (usize, [u8; 24]) {
    let (start, footer_bytes) = footer_bytes(bytes);
    let footer = arrow::ipc::root_as_footer(footer_bytes).expect("canonical footer");
    let block = footer.recordBatches().expect("record batches").get(index);
    assert_declared_once(footer_bytes, &block.0);
    (start + offset_within(footer_bytes, block), block.0)
}

fn record_message(bytes: &[u8], batch_index: usize) -> (usize, &[u8]) {
    let (offset, metadata_length, _) = record_block(bytes, batch_index);
    (offset + 8, &bytes[offset + 8..offset + metadata_length])
}

pub(crate) fn record_batch(bytes: &[u8], index: usize) -> arrow::ipc::RecordBatch<'_> {
    arrow::ipc::root_as_message(record_message(bytes, index).1)
        .expect("canonical message")
        .header_as_record_batch()
        .expect("record batch")
}

pub(crate) fn message_node_location(
    bytes: &[u8],
    batch_index: usize,
    node_index: usize,
) -> (usize, [u8; 16]) {
    let (start, message) = record_message(bytes, batch_index);
    let nodes = record_batch(bytes, batch_index).nodes().expect("nodes");
    let node = nodes.get(node_index);
    (start + offset_within(message, node), node.0)
}

pub(crate) fn message_buffer_location(
    bytes: &[u8],
    batch_index: usize,
    buffer_index: usize,
) -> (usize, [u8; 16]) {
    let (start, message) = record_message(bytes, batch_index);
    let buffers = record_batch(bytes, batch_index).buffers().expect("buffers");
    let buffer = buffers.get(buffer_index);
    (start + offset_within(message, buffer), buffer.0)
}

#[track_caller]
pub(crate) fn unique_message_node_location(
    bytes: &[u8],
    batch_index: usize,
    node_index: usize,
) -> (usize, [u8; 16]) {
    let location = message_node_location(bytes, batch_index, node_index);
    assert_declared_once(record_message(bytes, batch_index).1, &location.1);
    location
}

#[track_caller]
pub(crate) fn unique_message_buffer_location(
    bytes: &[u8],
    batch_index: usize,
    buffer_index: usize,
) -> (usize, [u8; 16]) {
    let location = message_buffer_location(bytes, batch_index, buffer_index);
    assert_declared_once(record_message(bytes, batch_index).1, &location.1);
    location
}

#[track_caller]
fn assert_declared_once(container: &[u8], raw: &[u8]) {
    let matches = container
        .windows(raw.len())
        .filter(|window| *window == raw)
        .count();
    assert_eq!(matches, 1, "expected one physical declaration");
}

pub(crate) fn body_buffer_range(
    bytes: &[u8],
    batch_index: usize,
    buffer_index: usize,
) -> Range<usize> {
    let (block_offset, metadata_length, _) = record_block(bytes, batch_index);
    let buffers = record_batch(bytes, batch_index).buffers().expect("buffers");
    let buffer = buffers.get(buffer_index);
    let start = block_offset + metadata_length + buffer.offset() as usize;
    start..start + buffer.length() as usize
}

/// Equal declarations can repeat in one message, so they are located by address, not by value.
fn offset_within<T>(container: &[u8], item: &T) -> usize {
    (item as *const T as usize)
        .checked_sub(container.as_ptr() as usize)
        .expect("declaration inside its FlatBuffer")
}

fn footer_slot(bytes: &[u8], field: usize) -> usize {
    let (start, footer) = footer_bytes(bytes);
    let root_offset = u32::from_le_bytes(footer[..4].try_into().expect("root offset")) as usize;
    let vtable_distance = i32::from_le_bytes(
        footer[root_offset..root_offset + 4]
            .try_into()
            .expect("vtable distance"),
    );
    assert!(vtable_distance > 0);
    let vtable = root_offset - vtable_distance as usize;
    start + vtable + 4 + field * size_of::<u16>()
}

const DICTIONARIES_FIELD: usize = 2;
const RECORD_BATCHES_FIELD: usize = 3;

pub(crate) fn clear_footer_record_batches(bytes: &mut [u8]) {
    let slot = footer_slot(bytes, RECORD_BATCHES_FIELD);
    bytes[slot..slot + 2].copy_from_slice(&0_u16.to_le_bytes());
}

pub(crate) fn alias_footer_dictionaries_to_record_batches(bytes: &mut [u8]) {
    let dictionaries = footer_slot(bytes, DICTIONARIES_FIELD);
    let record_batches = footer_slot(bytes, RECORD_BATCHES_FIELD);
    bytes.copy_within(record_batches..record_batches + 2, dictionaries);
}

pub(crate) fn initial_schema_message_range(bytes: &[u8]) -> Range<usize> {
    let start = 64;
    let declared = i32::from_le_bytes(
        bytes[start + 4..start + 8]
            .try_into()
            .expect("schema message length"),
    );
    assert!(declared > 0);
    start..start + 8 + declared as usize
}

pub(crate) fn replace_all_same_length(bytes: &mut [u8], from: &[u8], to: &[u8]) -> usize {
    assert_eq!(from.len(), to.len());
    let offsets = bytes
        .windows(from.len())
        .enumerate()
        .filter_map(|(index, window)| (window == from).then_some(index))
        .collect::<Vec<_>>();
    for offset in &offsets {
        bytes[*offset..*offset + to.len()].copy_from_slice(to);
    }
    offsets.len()
}
