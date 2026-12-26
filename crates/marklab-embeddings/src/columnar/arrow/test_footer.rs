use arrow_ipc::{Block, Footer, FooterArgs, KeyValue, KeyValueArgs, MetadataVersion};
use flatbuffers::FlatBufferBuilder;

pub(super) fn footer_bytes(dictionary: bool, metadata_tables: usize) -> Vec<u8> {
    let mut builder = FlatBufferBuilder::new();
    let dictionaries = dictionary.then(|| builder.create_vector(&[Block::new(64, 64, 0)]));
    let empty_blocks: [Block; 0] = [];
    let record_batches = builder.create_vector(&empty_blocks);
    let mut entries = Vec::with_capacity(metadata_tables);
    for index in 0..metadata_tables {
        let key = builder.create_string(&format!("key-{index}"));
        let value = builder.create_string("value");
        entries.push(KeyValue::create(
            &mut builder,
            &KeyValueArgs {
                key: Some(key),
                value: Some(value),
            },
        ));
    }
    let custom_metadata = (!entries.is_empty()).then(|| builder.create_vector(&entries));
    let footer = Footer::create(
        &mut builder,
        &FooterArgs {
            version: MetadataVersion::V5,
            schema: None,
            dictionaries,
            recordBatches: Some(record_batches),
            custom_metadata,
        },
    );
    builder.finish(footer, None);
    builder.finished_data().to_vec()
}
