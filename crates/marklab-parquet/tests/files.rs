use std::{io::Cursor, sync::Arc};

use arrow::{
    array::{
        Array, ArrayRef, AsArray, BooleanArray, FixedSizeListArray, Float32Array, Float64Array,
        Int32Array, Int64Array, RecordBatch, StringArray, UInt16Array, UInt32Array, UInt64Array,
        UInt8Array,
    },
    compute::{cast, concat_batches},
    datatypes::{DataType, Field, Float32Type, Schema, SchemaRef},
};
use marklab_parquet::{
    compact::{BoundedCompactProtocol, CompactLimits},
    decode_row_group,
    format::{self, TSerializable},
    ArrowWriter, ParquetError, ParquetMetaData, ParquetRecordBatchReaderBuilder, WriterProperties,
};
use thrift::protocol::TCompactOutputProtocol;

fn table(rows: usize) -> RecordBatch {
    let missing = |row: usize| row % 7 == 2 || (300..900).contains(&row);
    macro_rules! column {
        ($array:ty, $value:expr) => {{
            let value = $value;
            let present: $array = (0..rows).map(|row| Some(value(row))).collect();
            let optional: $array = (0..rows)
                .map(|row| (!missing(row)).then(|| value(row)))
                .collect();
            [
                Arc::new(present) as ArrayRef,
                Arc::new(optional) as ArrayRef,
            ]
        }};
    }
    let columns = [
        ("boolean", column!(BooleanArray, |row| row % 3 == 0)),
        ("uint8", column!(UInt8Array, |row| (row % 256) as u8)),
        ("uint16", column!(UInt16Array, |row| (row % 65_536) as u16)),
        ("uint32", column!(UInt32Array, |row| u32::MAX - row as u32)),
        ("uint64", column!(UInt64Array, |row| u64::MAX - row as u64)),
        ("int32", column!(Int32Array, |row| -(row as i32) / 5)),
        ("int64", column!(Int64Array, |row| i64::MIN + row as i64)),
        ("float32", column!(Float32Array, |row| -(row as f32) / 3.0)),
        (
            "float64",
            column!(Float64Array, |row| (row % 4) as f64 / 3.0),
        ),
        ("text", column!(StringArray, |row| "é".repeat(row % 5))),
    ];
    let mut fields = Vec::new();
    let mut arrays = Vec::new();
    for (name, [present, optional]) in columns {
        fields.push(Field::new(name, present.data_type().clone(), false));
        fields.push(Field::new(
            format!("{name}_optional"),
            optional.data_type().clone(),
            true,
        ));
        arrays.extend([present, optional]);
    }
    let schema = Schema::new_with_metadata(fields, [("study", "one")]);
    RecordBatch::try_new(Arc::new(schema), arrays).expect("table")
}

fn write(batch: &RecordBatch, properties: WriterProperties) -> Vec<u8> {
    let mut writer =
        ArrowWriter::try_new(Vec::new(), batch.schema(), Some(properties)).expect("writer");
    // Batches need not match pages or row groups.
    let mut start = 0;
    while start < batch.num_rows() {
        let rows = (batch.num_rows() - start).min(1_500);
        writer.write(&batch.slice(start, rows)).expect("write");
        start += rows;
    }
    writer.close().expect("close")
}

fn read(bytes: &[u8]) -> Result<RecordBatch, ParquetError> {
    let builder = ParquetRecordBatchReaderBuilder::try_new(Cursor::new(bytes))?;
    let schema = Arc::clone(builder.schema());
    let batches = builder
        .with_batch_size(777)
        .build()?
        .collect::<Result<Vec<_>, _>>()?;
    Ok(concat_batches(&schema, &batches)?)
}

fn small_pages(data_page_v2: bool, dictionary: bool) -> WriterProperties {
    WriterProperties {
        data_page_v2,
        dictionary,
        page_rows: 1_024,
        row_group_rows: 2_500,
        ..WriterProperties::default()
    }
}

#[test]
fn every_flat_type_round_trips_in_every_layout() {
    for rows in [0, 1, 8, 5_003] {
        let batch = table(rows);
        for (data_page_v2, dictionary) in
            [(false, false), (false, true), (true, false), (true, true)]
        {
            let bytes = write(&batch, small_pages(data_page_v2, dictionary));
            assert_eq!(read(&bytes).expect("read"), batch, "{rows} rows");
        }
        assert_eq!(
            read(&write(&batch, WriterProperties::default())).expect("read"),
            batch
        );
    }
}

#[test]
fn a_dictionary_that_grows_too_large_gives_way_to_plain_values() {
    let text = StringArray::from_iter_values((0..6_000).map(|row| format!("{row:0400}")));
    let batch = RecordBatch::try_from_iter([("text", Arc::new(text) as ArrayRef)]).expect("batch");
    let bytes = write(&batch, WriterProperties::default());
    let footer = raw_footer(&bytes);
    let column = footer.row_groups[0].columns[0].meta_data.as_ref();
    let pages = column.and_then(|column| column.encoding_stats.as_ref());
    assert_eq!(pages.expect("page counts").len(), 3);
    assert_eq!(read(&bytes).expect("read"), batch);
}

#[test]
fn projections_select_and_reorder_columns() {
    let batch = table(100);
    let bytes = write(&batch, WriterProperties::default());
    let reader = ParquetRecordBatchReaderBuilder::try_new(Cursor::new(&bytes))
        .expect("open")
        .with_projection(vec![19, 0])
        .build()
        .expect("reader");
    let read = reader.collect::<Result<Vec<_>, _>>().expect("read");
    assert_eq!(read, [batch.project(&[19, 0]).expect("projection")]);
}

fn vectors(rows: usize, dimension: i32) -> RecordBatch {
    let item = Arc::new(Field::new("element", DataType::Float32, false));
    let values = Float32Array::from_iter_values((0..rows * dimension as usize).map(|n| n as f32));
    let lists = FixedSizeListArray::try_new(Arc::clone(&item), dimension, Arc::new(values), None);
    let ids = StringArray::from_iter_values((0..rows).map(|row| format!("cell-{row:08}")));
    let weights = (0..rows).map(|row| (row % 3 != 0).then_some(row as u64));
    let schema = Schema::new(vec![
        Field::new("id", DataType::Utf8, false),
        Field::new("vector", DataType::FixedSizeList(item, dimension), false),
        Field::new("weight", DataType::UInt64, true),
    ]);
    let weights = weights.collect::<UInt64Array>();
    RecordBatch::try_new(
        Arc::new(schema),
        vec![
            Arc::new(ids),
            Arc::new(lists.expect("lists")),
            Arc::new(weights),
        ],
    )
    .expect("vectors")
}

/// Files from other writers. Their first five columns can be decoded.
const REFERENCE_FILES: [(&str, &[u8]); 4] = [
    ("Snappy", include_bytes!("fixtures/pyarrow-snappy.parquet")),
    (
        "deltas",
        include_bytes!("fixtures/pyarrow-delta-gzip.parquet"),
    ),
    ("polars", include_bytes!("fixtures/polars-zstd.parquet")),
    ("DuckDB", include_bytes!("fixtures/duckdb-brotli.parquet")),
];

#[test]
fn files_from_other_writers_are_read() {
    let rows = 0..300_i64;
    let present = |row: &i64| row % 10 != 3;
    let expected: [ArrayRef; 5] = [
        Arc::new(StringArray::from_iter_values(
            rows.clone().map(|row| format!("cell-{row:04}")),
        )),
        Arc::new(StringArray::from_iter_values(
            rows.clone().map(|row| ["I", "II", "III"][row as usize % 3]),
        )),
        Arc::new(Int64Array::from_iter(
            rows.clone()
                .map(|row| Some(row).filter(present).map(|row| row * 7 - 1_000)),
        )),
        Arc::new(Float64Array::from_iter_values(
            rows.clone().map(|row| row as f64 / 8.0),
        )),
        Arc::new(BooleanArray::from_iter(
            rows.map(|row| Some(row).filter(present).map(|row| row % 3 == 0)),
        )),
    ];
    for (name, bytes) in REFERENCE_FILES {
        let open = || ParquetRecordBatchReaderBuilder::try_new(Cursor::new(bytes)).expect(name);
        // Dates and lists stay in the schema, but selecting them is an error.
        for column in [5, 6] {
            assert_eq!(*open().schema().field(column).data_type(), DataType::Null);
            assert!(open().with_projection(vec![column]).build().is_err());
        }
        let reader = open().with_projection((0..5).collect()).build();
        let batches = reader.expect(name).collect::<Result<Vec<_>, _>>();
        let batches = batches.expect(name);
        let batch = concat_batches(&batches[0].schema(), &batches).expect(name);
        for (column, expected) in batch.columns().iter().zip(&expected) {
            // Writers differ in the type of text that they record.
            let column = cast(column, expected.data_type()).expect(name);
            assert_eq!(&column, expected, "{name}");
        }
    }
}

/// File positions of a row group, whose columns are contiguous.
fn group_range(bytes: &[u8], index: usize) -> std::ops::Range<usize> {
    let group = &raw_footer(bytes).row_groups[index];
    let start = group.file_offset.expect("offset") as usize;
    start..start + group.total_compressed_size.expect("size") as usize
}

fn decode(
    bytes: &[u8],
    index: usize,
    schema: &SchemaRef,
    range: std::ops::Range<usize>,
) -> Result<RecordBatch, ParquetError> {
    let metadata = ParquetMetaData::try_from(raw_footer(bytes))?;
    let group = &metadata.row_groups()[index];
    decode_row_group(group, schema, range.start as u64, bytes[range].to_vec())
}

#[test]
fn a_row_group_decodes_from_its_own_bytes() {
    let batch = vectors(6_000, 3);
    let schema = batch.schema();
    for data_page_v2 in [false, true] {
        let bytes = write(&batch, small_pages(data_page_v2, false));
        let range = group_range(&bytes, 1);
        let middle = decode(&bytes, 1, &schema, range.clone()).expect("middle group");
        assert_eq!(middle, batch.slice(2_500, 2_500));
        let first = middle.column(1).as_fixed_size_list().value(0);
        assert_eq!(first.as_primitive::<Float32Type>().value(0), 7_500.0);

        // The bytes of another group, or fewer bytes, cannot satisfy the request.
        assert!(decode(&bytes, 0, &schema, range.clone()).is_err());
        assert!(decode(&bytes, 1, &schema, range.start..range.end - 1).is_err());
        // Sizes that only the footer claims must not decide how much memory is taken.
        let oversized = with_footer(&bytes, |footer| {
            footer.num_rows += 1 << 45;
            footer.row_groups[1].num_rows += 1 << 45;
            let id = footer.row_groups[1].columns[0].meta_data.as_mut();
            id.expect("column metadata").total_compressed_size = 1 << 50;
        });
        assert!(decode(&oversized, 1, &schema, range.clone()).is_err());
        // The dimension is not in the file, so it must agree with the lengths of the lists.
        for dimension in [1, 2, 4] {
            let other = vectors(0, dimension).schema();
            assert!(decode(&bytes, 1, &other, range.clone()).is_err());
        }
    }
}

fn raw_footer(bytes: &[u8]) -> format::FileMetaData {
    let limits = CompactLimits {
        maximum_depth: 16,
        maximum_fields: 100_000,
        maximum_collection_elements: 10_000,
        maximum_total_elements: 100_000,
        maximum_string_bytes: 1 << 20,
        maximum_total_string_bytes: 1 << 20,
    };
    let footer = &bytes[footer_start(bytes)..bytes.len() - 8];
    format::FileMetaData::read_from_in_protocol(&mut BoundedCompactProtocol::new(footer, limits))
        .expect("footer")
}

fn footer_start(bytes: &[u8]) -> usize {
    let length = bytes[bytes.len() - 8..bytes.len() - 4].try_into();
    bytes.len() - 8 - u32::from_le_bytes(length.expect("length")) as usize
}

fn with_footer(bytes: &[u8], change: impl FnOnce(&mut format::FileMetaData)) -> Vec<u8> {
    let mut footer = raw_footer(bytes);
    change(&mut footer);
    let mut encoded = Vec::new();
    footer
        .write_to_out_protocol(&mut TCompactOutputProtocol::new(&mut encoded))
        .expect("encode footer");
    let mut output = bytes[..footer_start(bytes)].to_vec();
    output.extend_from_slice(&encoded);
    output.extend((encoded.len() as u32).to_le_bytes());
    output.extend(b"PAR1");
    output
}

#[test]
fn footers_that_contradict_the_pages_are_rejected() {
    let batch = table(50);
    let bytes = write(&batch, WriterProperties::default());
    assert_eq!(read(&with_footer(&bytes, |_| ())).expect("read"), batch);
    type Change = fn(&mut format::FileMetaData);
    let changes: [Change; 12] = [
        |footer| footer.num_rows = 49,
        |footer| footer.row_groups[0].num_rows = 51,
        |footer| footer.row_groups[0].num_rows = i64::MAX,
        |footer| footer.row_groups[0].num_rows = -1,
        |footer| footer.row_groups[0].columns.truncate(3),
        |footer| footer.row_groups[0].columns.swap(0, 2),
        |footer| column(footer).data_page_offset = i64::MAX,
        |footer| column(footer).data_page_offset = -4,
        |footer| column(footer).total_compressed_size = 3,
        |footer| column(footer).total_compressed_size = i64::MAX - 100,
        // Two row groups that share their pages.
        |footer| {
            footer.num_rows *= 2;
            footer.row_groups.push(footer.row_groups[0].clone());
        },
        |footer| column(footer).codec = format::CompressionCodec::SNAPPY,
    ];
    for (index, change) in changes.into_iter().enumerate() {
        let changed = with_footer(&bytes, change);
        assert!(read(&changed).is_err(), "change {index}");
    }
}

fn column(footer: &mut format::FileMetaData) -> &mut format::ColumnMetaData {
    let column = &mut footer.row_groups[0].columns[0];
    column.meta_data.as_mut().expect("column metadata")
}

#[test]
fn damaged_files_are_errors_or_other_values_but_never_panics() {
    let batch = table(10);
    let own = [false, true].map(|version| write(&batch, small_pages(version, true)));
    let own = own
        .iter()
        .map(|bytes| (bytes.as_slice(), batch.num_columns()));
    let drain = |bytes: &[u8], columns: usize| {
        ParquetRecordBatchReaderBuilder::try_new(Cursor::new(bytes))?
            .with_projection((0..columns).collect())
            .build()?
            .try_for_each(|batch| batch.map(drop))
    };
    for (bytes, columns) in own.chain(REFERENCE_FILES.map(|(_, bytes)| (bytes, 5))) {
        drain(bytes, columns).expect("undamaged file");
        for length in (0..bytes.len()).step_by(7) {
            assert!(drain(&bytes[..length], columns).is_err(), "{length} bytes");
        }
        for position in (0..bytes.len()).step_by(3) {
            let mut damaged = bytes.to_vec();
            damaged[position] ^= 1 << (position % 8);
            let _ = drain(&damaged, columns);
        }
    }
}

#[test]
fn batches_that_do_not_match_the_file_are_rejected() {
    let batch = table(3);
    let mut writer = ArrowWriter::try_new(Vec::new(), batch.schema(), None).expect("writer");
    assert!(writer.write(&vectors(3, 1)).is_err());
    assert!(writer.write(&batch.project(&[0]).expect("column")).is_err());

    let date = Schema::new(vec![Field::new("day", DataType::Date32, false)]);
    assert!(ArrowWriter::try_new(Vec::new(), Arc::new(date), None).is_err());
}
