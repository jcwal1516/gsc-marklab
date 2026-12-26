//! Conversion between Arrow schemas and the flat schema of a footer.

use std::sync::Arc;

use arrow::{
    datatypes::{DataType, Field, Metadata, Schema, SchemaRef},
    ipc::{
        convert::try_fb_to_schema,
        root_as_message_with_opts,
        writer::{DictionaryTracker, IpcDataGenerator, IpcWriteOptions},
    },
};

use flatbuffers::VerifierOptions;

use crate::{
    error::{invalid, unsupported, Result},
    format::{
        ColumnOrder, ConvertedType, FieldRepetitionType, FileMetaData, IEEE754TotalOrder, IntType,
        KeyValue, ListType, LogicalType, SchemaElement, StringType, Type, TypeDefinedOrder,
    },
};

/// Footer entry that holds the Arrow schema as a base64-encoded IPC message.
const ARROW_SCHEMA_KEY: &str = "ARROW:schema";
/// Marker that precedes the length of an IPC message.
const CONTINUATION: [u8; 4] = [0xff; 4];

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum Shape {
    Required,
    Optional,
    /// Every row holds this many values.
    List(usize),
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Leaf {
    /// Position among the leaf columns of a row group.
    pub(crate) index: usize,
    pub(crate) physical_type: Type,
    pub(crate) shape: Shape,
}

pub(crate) struct FileSchema {
    pub(crate) schema: SchemaRef,
    /// One per field; `None` for a field that this crate does not decode.
    pub(crate) leaves: Vec<Option<Leaf>>,
    pub(crate) leaf_count: usize,
}

impl FileSchema {
    pub(crate) fn new(metadata: &FileMetaData) -> Result<Self> {
        let malformed = || invalid("the schema tree is malformed");
        let (root, elements) = metadata.schema.split_first().ok_or_else(malformed)?;
        let children = root
            .num_children
            .and_then(|count| usize::try_from(count).ok())
            .ok_or_else(malformed)?;
        let mut elements = elements.iter();
        let mut leaf_count = 0;
        let mut fields = Vec::new();
        let mut leaves = Vec::new();
        for _ in 0..children {
            let element = elements.next().ok_or_else(malformed)?;
            let index = leaf_count;
            // Count the leaves below this element.
            let mut pending = 1_usize;
            let mut current = element;
            loop {
                pending -= 1;
                match current.num_children {
                    Some(count) if count != 0 => {
                        pending = usize::try_from(count)
                            .ok()
                            .and_then(|count| pending.checked_add(count))
                            .ok_or_else(malformed)?;
                    }
                    _ => leaf_count += usize::from(current.type_.is_some()),
                }
                if pending == 0 {
                    break;
                }
                current = elements.next().ok_or_else(malformed)?;
            }
            let shape = match element.repetition_type {
                Some(FieldRepetitionType::REQUIRED) => Some(Shape::Required),
                Some(FieldRepetitionType::OPTIONAL) => Some(Shape::Optional),
                _ => None,
            };
            let column = arrow_type(element).zip(element.type_).zip(shape);
            let (data_type, nullable, leaf) = match column {
                Some(((data_type, physical_type), shape)) => {
                    let leaf = Leaf {
                        index,
                        physical_type,
                        shape,
                    };
                    (data_type, shape == Shape::Optional, Some(leaf))
                }
                None => (DataType::Null, true, None),
            };
            fields.push(Field::new(&element.name, data_type, nullable));
            leaves.push(leaf);
        }
        if elements.next().is_some() {
            return Err(malformed());
        }
        let schema = apply_arrow_schema(metadata, fields, &mut leaves)?;
        Ok(Self {
            schema: Arc::new(schema),
            leaves,
            leaf_count,
        })
    }
}

/// `None` for a column that this crate does not decode.
fn arrow_type(element: &SchemaElement) -> Option<DataType> {
    if element.num_children.is_some_and(|count| count != 0) {
        return None;
    }
    let plain = element.logical_type.is_none() && element.converted_type.is_none();
    Some(match element.type_? {
        Type::BOOLEAN if plain => DataType::Boolean,
        Type::FLOAT if plain => DataType::Float32,
        Type::DOUBLE if plain => DataType::Float64,
        Type::INT32 if plain => DataType::Int32,
        Type::INT64 if plain => DataType::Int64,
        Type::BYTE_ARRAY if plain => DataType::Binary,
        Type::BYTE_ARRAY => match (&element.logical_type, element.converted_type) {
            (Some(LogicalType::STRING(_) | LogicalType::JSON(_)), _)
            | (None, Some(ConvertedType::UTF8 | ConvertedType::JSON)) => DataType::Utf8,
            _ => return None,
        },
        physical @ (Type::INT32 | Type::INT64) => {
            let (width, signed) = match (&element.logical_type, element.converted_type) {
                (Some(LogicalType::INTEGER(integer)), _) => (integer.bit_width, integer.is_signed),
                (None, Some(ConvertedType::UINT_8)) => (8, false),
                (None, Some(ConvertedType::UINT_16)) => (16, false),
                (None, Some(ConvertedType::UINT_32)) => (32, false),
                (None, Some(ConvertedType::UINT_64)) => (64, false),
                (None, Some(ConvertedType::INT_32)) => (32, true),
                (None, Some(ConvertedType::INT_64)) => (64, true),
                _ => return None,
            };
            match (physical, width, signed) {
                (Type::INT32, 8, false) => DataType::UInt8,
                (Type::INT32, 16, false) => DataType::UInt16,
                (Type::INT32, 32, false) => DataType::UInt32,
                (Type::INT32, 32, true) => DataType::Int32,
                (Type::INT64, 64, false) => DataType::UInt64,
                (Type::INT64, 64, true) => DataType::Int64,
                _ => return None,
            }
        }
        _ => return None,
    })
}

/// Adds what only the embedded Arrow schema records: metadata and the choice of text type.
fn apply_arrow_schema(
    metadata: &FileMetaData,
    mut fields: Vec<Field>,
    leaves: &mut [Option<Leaf>],
) -> Result<Schema> {
    let mut schema_metadata = Metadata::new();
    let mut hint = None;
    for entry in metadata.key_value_metadata.iter().flatten() {
        let Some(value) = &entry.value else {
            continue;
        };
        if entry.key == ARROW_SCHEMA_KEY {
            hint = Some(value);
        } else {
            schema_metadata.insert(entry.key.as_str(), value.as_str());
        }
    }
    if let Some(hint) = hint {
        let hint = decode_schema(hint)?;
        if hint.fields().len() != fields.len()
            || !hint
                .fields()
                .iter()
                .zip(&fields)
                .all(|(hint, field)| hint.name() == field.name())
        {
            return Err(invalid("the embedded Arrow schema has other columns"));
        }
        for (key, value) in hint.metadata() {
            if !schema_metadata.contains_key(key) {
                schema_metadata.insert(key.as_str(), value.as_str());
            }
        }
        for ((field, leaf), hint) in fields.iter_mut().zip(leaves.iter_mut()).zip(hint.fields()) {
            field.set_metadata(hint.metadata().clone());
            match (field.data_type(), hint.data_type()) {
                (
                    DataType::Utf8 | DataType::Binary,
                    text @ (DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View),
                ) => field.set_data_type(text.clone()),
                // Arrow expects this column as a dictionary array, which is not decoded.
                (data_type, dictionary @ DataType::Dictionary(..)) if !data_type.is_null() => {
                    field.set_data_type(dictionary.clone());
                    *leaf = None;
                }
                // Parquet has no annotation for some of Arrow's dates and times.
                (DataType::Int32 | DataType::Int64, stored) if stored.is_temporal() => {
                    hide(field, leaf);
                }
                _ => {}
            }
        }
    }
    for (field, leaf) in fields.iter_mut().zip(leaves) {
        if *field.data_type() == DataType::Binary {
            hide(field, leaf);
        }
    }
    Ok(Schema::new_with_metadata(fields, schema_metadata))
}

fn hide(field: &mut Field, leaf: &mut Option<Leaf>) {
    field.set_data_type(DataType::Null);
    field.set_nullable(true);
    *leaf = None;
}

fn decode_schema(value: &str) -> Result<Schema> {
    let malformed = || invalid("the embedded Arrow schema is malformed");
    let bytes = decode_base64(value).ok_or_else(malformed)?;
    let message = match bytes.strip_prefix(&CONTINUATION) {
        Some(rest) => rest.get(4..).ok_or_else(malformed)?,
        None => &bytes,
    };
    // Parts of a message can be shared, so a small one can expand into any number of fields. A
    // field takes well over eight bytes if it is not shared.
    let limits = VerifierOptions {
        max_tables: message.len() / 8,
        max_apparent_size: message.len().saturating_mul(16),
        ..VerifierOptions::default()
    };
    let message = root_as_message_with_opts(&limits, message).map_err(|_| malformed())?;
    let schema = message.header_as_schema().ok_or_else(malformed)?;
    Ok(try_fb_to_schema(schema)?)
}

pub(crate) fn arrow_schema_entry(schema: &Schema) -> KeyValue {
    let message = IpcDataGenerator::default()
        .schema_to_bytes_with_dictionary_tracker(
            schema,
            &mut DictionaryTracker::new(true),
            &IpcWriteOptions::default(),
        )
        .ipc_message;
    let mut bytes = CONTINUATION.to_vec();
    bytes.extend((message.len() as u32).to_le_bytes());
    bytes.extend(message);
    KeyValue::new(ARROW_SCHEMA_KEY.to_owned(), encode_base64(&bytes))
}

const BASE64: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

fn encode_base64(bytes: &[u8]) -> String {
    let mut text = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let group = (0..3).fold(0_u32, |group, index| {
            group << 8 | u32::from(chunk.get(index).copied().unwrap_or(0))
        });
        for index in 0..4 {
            text.push(if index <= chunk.len() {
                char::from(BASE64[(group >> (18 - 6 * index) & 0x3f) as usize])
            } else {
                '='
            });
        }
    }
    text
}

fn decode_base64(text: &str) -> Option<Vec<u8>> {
    let digits = text.trim_end_matches('=').as_bytes();
    if digits.len() % 4 == 1 {
        return None;
    }
    let mut bytes = Vec::with_capacity(digits.len() / 4 * 3 + 2);
    for chunk in digits.chunks(4) {
        let mut group = 0_u32;
        for index in 0..4 {
            let digit = match chunk.get(index) {
                Some(&digit) => BASE64.iter().position(|&known| known == digit)?,
                None => 0,
            };
            group = group << 6 | digit as u32;
        }
        bytes.extend_from_slice(&group.to_be_bytes()[1..chunk.len()]);
    }
    Some(bytes)
}

fn element(name: &str, repetition: Option<FieldRepetitionType>) -> SchemaElement {
    SchemaElement {
        type_: None,
        type_length: None,
        repetition_type: repetition,
        name: name.to_owned(),
        num_children: None,
        converted_type: None,
        scale: None,
        precision: None,
        field_id: None,
        logical_type: None,
    }
}

pub(crate) fn leaf(index: usize, field: &Field) -> Result<Leaf> {
    let flat = if field.is_nullable() {
        Shape::Optional
    } else {
        Shape::Required
    };
    let (physical_type, shape) = match field.data_type() {
        DataType::Boolean => (Type::BOOLEAN, flat),
        DataType::UInt8 | DataType::UInt16 | DataType::UInt32 | DataType::Int32 => {
            (Type::INT32, flat)
        }
        DataType::UInt64 | DataType::Int64 => (Type::INT64, flat),
        DataType::Float32 => (Type::FLOAT, flat),
        DataType::Float64 => (Type::DOUBLE, flat),
        DataType::Utf8 => (Type::BYTE_ARRAY, flat),
        DataType::FixedSizeList(item, length)
            if *item.data_type() == DataType::Float32
                && !item.is_nullable()
                && !field.is_nullable()
                && *length > 0 =>
        {
            (Type::FLOAT, Shape::List(*length as usize))
        }
        other => return Err(unsupported(format!("column type {other}"))),
    };
    Ok(Leaf {
        index,
        physical_type,
        shape,
    })
}

/// Names the types that Parquet stores as another one, in the current and in the older notation.
fn annotation(data_type: &DataType) -> (Option<LogicalType>, Option<ConvertedType>) {
    let (bit_width, converted) = match data_type {
        DataType::UInt8 => (8, ConvertedType::UINT_8),
        DataType::UInt16 => (16, ConvertedType::UINT_16),
        DataType::UInt32 => (32, ConvertedType::UINT_32),
        DataType::UInt64 => (64, ConvertedType::UINT_64),
        DataType::Utf8 => {
            let string = LogicalType::STRING(StringType {});
            return (Some(string), Some(ConvertedType::UTF8));
        }
        _ => return (None, None),
    };
    let integer = LogicalType::INTEGER(IntType {
        bit_width,
        is_signed: false,
    });
    (Some(integer), Some(converted))
}

pub(crate) fn to_parquet(schema: &Schema, root: &str) -> Result<(Vec<SchemaElement>, Vec<Leaf>)> {
    let children = i32::try_from(schema.fields().len()).map_err(|_| invalid("too many columns"))?;
    let mut elements = vec![SchemaElement {
        num_children: Some(children),
        ..element(root, None)
    }];
    let mut leaves = Vec::with_capacity(schema.fields().len());
    for (index, field) in schema.fields().iter().enumerate() {
        let leaf = leaf(index, field)?;
        leaves.push(leaf);
        let repetition = if leaf.shape == Shape::Optional {
            FieldRepetitionType::OPTIONAL
        } else {
            FieldRepetitionType::REQUIRED
        };
        let base = element(field.name(), Some(repetition));
        if let DataType::FixedSizeList(item, _) = field.data_type() {
            elements.push(SchemaElement {
                num_children: Some(1),
                converted_type: Some(ConvertedType::LIST),
                logical_type: Some(LogicalType::LIST(ListType {})),
                ..base
            });
            elements.push(SchemaElement {
                num_children: Some(1),
                ..element("list", Some(FieldRepetitionType::REPEATED))
            });
            elements.push(SchemaElement {
                type_: Some(leaf.physical_type),
                ..element(item.name(), Some(FieldRepetitionType::REQUIRED))
            });
        } else {
            let (logical_type, converted_type) = annotation(field.data_type());
            elements.push(SchemaElement {
                type_: Some(leaf.physical_type),
                logical_type,
                converted_type,
                ..base
            });
        }
    }
    Ok((elements, leaves))
}

/// The order that column statistics would use, which every writer declares.
pub(crate) fn column_order(physical_type: Type) -> ColumnOrder {
    match physical_type {
        Type::FLOAT | Type::DOUBLE => ColumnOrder::IEEE754TOTALORDER(IEEE754TotalOrder {}),
        _ => ColumnOrder::TYPEORDER(TypeDefinedOrder {}),
    }
}

#[cfg(test)]
mod tests {
    use arrow::{
        datatypes::TimeUnit,
        ipc::{
            FieldBuilder, MessageBuilder, MessageHeader, MetadataVersion, SchemaBuilder,
            Struct_Builder, Type as IpcType,
        },
    };
    use flatbuffers::FlatBufferBuilder;

    use super::*;

    #[test]
    fn base64_matches_the_rfc_4648_examples() {
        for (bytes, text) in [
            ("", ""),
            ("f", "Zg=="),
            ("fo", "Zm8="),
            ("foo", "Zm9v"),
            ("foob", "Zm9vYg=="),
            ("fooba", "Zm9vYmE="),
            ("foobar", "Zm9vYmFy"),
        ] {
            assert_eq!(encode_base64(bytes.as_bytes()), text);
            assert_eq!(decode_base64(text).as_deref(), Some(bytes.as_bytes()));
        }
        assert!(decode_base64("Zg=?").is_none());
        assert!(decode_base64("Z").is_none());
    }

    fn footer(schema: Vec<SchemaElement>, entries: Vec<KeyValue>) -> FileMetaData {
        FileMetaData {
            version: 1,
            schema,
            num_rows: 0,
            row_groups: Vec::new(),
            key_value_metadata: Some(entries),
            created_by: None,
            column_orders: None,
            encryption_algorithm: None,
            footer_signing_key_metadata: None,
        }
    }

    #[test]
    fn schemas_round_trip_with_metadata_and_text_types() {
        let schema = Schema::new_with_metadata(
            vec![
                Field::new("id", DataType::Utf8, false).with_metadata([("role", "key")]),
                Field::new("count", DataType::UInt16, true),
                Field::new("value", DataType::Float64, false),
            ],
            [("study", "one")],
        );
        let (elements, _) = to_parquet(&schema, "root").expect("elements");
        let read = FileSchema::new(&footer(elements.clone(), vec![arrow_schema_entry(&schema)]))
            .expect("schema");
        assert_eq!(*read.schema, schema);
        assert_eq!(read.leaf_count, 3);

        // The Parquet type is the same for every text type, so the embedded schema decides.
        let mut large = schema.fields().to_vec();
        large[0] = Arc::new(Field::new("id", DataType::LargeUtf8, false));
        let entry = arrow_schema_entry(&Schema::new(large));
        let read = FileSchema::new(&footer(elements.clone(), vec![entry])).expect("schema");
        assert_eq!(*read.schema.field(0).data_type(), DataType::LargeUtf8);

        let other = arrow_schema_entry(&Schema::new(vec![Field::new("a", DataType::Utf8, false)]));
        assert!(FileSchema::new(&footer(elements.clone(), vec![other])).is_err());
        let damaged = KeyValue::new(ARROW_SCHEMA_KEY.to_owned(), "////".to_owned());
        assert!(FileSchema::new(&footer(elements, vec![damaged])).is_err());
    }

    /// Every field has the next field as both of its children, so `depth` fields stand for
    /// `2^depth` ones.
    fn shared_fields(depth: usize) -> KeyValue {
        let mut builder = FlatBufferBuilder::new();
        let name = builder.create_string("a");
        let kind = Struct_Builder::new(&mut builder).finish().as_union_value();
        let mut children = Vec::new();
        for _ in 0..depth {
            let below = builder.create_vector(&children);
            let mut field = FieldBuilder::new(&mut builder);
            field.add_name(name);
            field.add_type_type(IpcType::Struct_);
            field.add_type_(kind);
            field.add_children(below);
            children = vec![field.finish(); 2];
        }
        let fields = builder.create_vector(&children[..1]);
        let mut schema = SchemaBuilder::new(&mut builder);
        schema.add_fields(fields);
        let schema = schema.finish().as_union_value();
        let mut message = MessageBuilder::new(&mut builder);
        message.add_version(MetadataVersion::V5);
        message.add_header_type(MessageHeader::Schema);
        message.add_header(schema);
        let message = message.finish();
        builder.finish(message, None);
        let text = encode_base64(builder.finished_data());
        KeyValue::new(ARROW_SCHEMA_KEY.to_owned(), text)
    }

    #[test]
    fn embedded_schemas_cannot_expand_far_beyond_their_size() {
        let expand = |depth| decode_schema(shared_fields(depth).value.as_deref().expect("text"));
        assert_eq!(expand(1).expect("one field").fields().len(), 1);
        assert!(expand(18).is_err());

        // Nested and annotated columns are far from the limits.
        let item = Arc::new(Field::new("item", DataType::Utf8, true));
        let list = DataType::List(Arc::new(Field::new("list", DataType::List(item), true)));
        let metadata = [("role", "the same text for every column")];
        let fields = (0..2_000).map(|index| {
            Field::new(format!("c{index}"), list.clone(), true).with_metadata(metadata)
        });
        let wide = Schema::new(fields.collect::<Vec<_>>());
        let entry = arrow_schema_entry(&wide);
        assert_eq!(
            decode_schema(entry.value.as_deref().expect("text")).expect("wide"),
            wide
        );
    }

    #[test]
    fn times_without_an_annotation_are_not_mistaken_for_integers() {
        let integers = ["date", "duration", "count"];
        let fields = integers.map(|name| Field::new(name, DataType::Int64, false));
        let (elements, _) = to_parquet(&Schema::new(fields.to_vec()), "root").expect("elements");
        let entry = arrow_schema_entry(&Schema::new(vec![
            Field::new("date", DataType::Date64, false),
            Field::new("duration", DataType::Duration(TimeUnit::Second), false),
            Field::new("count", DataType::Int64, false),
        ]));
        let read = FileSchema::new(&footer(elements, vec![entry])).expect("schema");
        let types = read.schema.fields().iter().map(|field| field.data_type());
        assert!(types.eq([&DataType::Null, &DataType::Null, &DataType::Int64]));
        assert_eq!(read.leaves.iter().filter(|leaf| leaf.is_none()).count(), 2);
    }

    #[test]
    fn columns_that_are_not_decoded_keep_their_place() {
        let list = Field::new_fixed_size_list(
            "vector",
            Field::new("element", DataType::Float32, false),
            4,
            false,
        );
        let schema = Schema::new(vec![list, Field::new("id", DataType::Utf8, false)]);
        let (mut elements, leaves) = to_parquet(&schema, "root").expect("elements");
        assert_eq!(leaves[0].shape, Shape::List(4));
        let date = SchemaElement {
            type_: Some(Type::INT32),
            converted_type: Some(ConvertedType::DATE),
            ..element("day", Some(FieldRepetitionType::OPTIONAL))
        };
        elements.insert(4, date);
        elements[0].num_children = Some(3);
        let read = FileSchema::new(&footer(elements.clone(), Vec::new())).expect("schema");
        let types = read.schema.fields().iter().map(|field| field.data_type());
        assert!(types.eq([&DataType::Null, &DataType::Null, &DataType::Utf8]));
        assert_eq!(read.leaves[2].map(|leaf| leaf.index), Some(2));
        assert_eq!(read.leaf_count, 3);

        for children in [2, 4, -1] {
            elements[0].num_children = Some(children);
            assert!(FileSchema::new(&footer(elements.clone(), Vec::new())).is_err());
        }
        elements[0].num_children = Some(3);
        elements[1].num_children = Some(i32::MAX);
        assert!(FileSchema::new(&footer(elements, Vec::new())).is_err());
    }
}
