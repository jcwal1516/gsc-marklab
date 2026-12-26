use std::{
    io::{Read, Seek},
    sync::Arc,
};

use arrow::{
    array::{
        ArrayRef, BooleanArray, BooleanBufferBuilder, FixedSizeListArray, LargeStringArray,
        PrimitiveArray, StringArray, StringViewArray,
    },
    buffer::{BooleanBuffer, Buffer, NullBuffer, OffsetBuffer, ScalarBuffer},
    datatypes::{
        ArrowPrimitiveType, DataType, Float32Type, Float64Type, Int32Type, Int64Type, SchemaRef,
        UInt16Type, UInt32Type, UInt64Type, UInt8Type,
    },
    record_batch::{RecordBatch, RecordBatchOptions},
};

use crate::{
    bits::HybridDecoder,
    codec::decompress,
    compact::BoundedCompactProtocol,
    error::{invalid, truncated, unsupported, ParquetError, Result},
    format::{CompressionCodec, Encoding, PageHeader, PageType, TSerializable, Type},
    metadata::{check_chunks, read_footer, ColumnChunkMetaData, ParquetMetaData, RowGroupMetaData},
    schema::{leaf, FileSchema, Leaf, Shape},
    source::{FileSource, Source, Window},
    values::{decoder, length_prefixed, ByteValues, Decoder, Flags, Values},
};

const DEFAULT_BATCH_ROWS: usize = 1_024;
/// Levels decoded at a time, which bounds the space they take beside the values.
const LEVEL_ROWS: usize = 4_096;
/// First read for a page, which holds its header and all of a small page. Headers with long
/// statistics take further, larger reads.
const PAGE_WINDOW: usize = 16 * 1_024;
const MAXIMUM_HEADER_BYTES: usize = 16 * 1_024 * 1_024;

/// Opens a Parquet file and chooses what to read from it.
///
/// Flat Boolean, integer, floating-point and text columns are decoded. Other columns appear in
/// the schema with the type `Null`, or with a dictionary type if the writer recorded one, and
/// selecting them is an error.
pub struct ParquetRecordBatchReaderBuilder<R> {
    source: FileSource<R>,
    metadata: ParquetMetaData,
    schema: SchemaRef,
    leaves: Vec<Option<Leaf>>,
    batch_rows: usize,
    projection: Option<Vec<usize>>,
}

impl<R: Read + Seek> ParquetRecordBatchReaderBuilder<R> {
    pub fn try_new(input: R) -> Result<Self> {
        let mut source = FileSource::new(input)?;
        let footer = read_footer(&mut source)?;
        let FileSchema {
            schema,
            leaves,
            leaf_count,
        } = FileSchema::new(&footer)?;
        let metadata = ParquetMetaData::try_from(footer)?;
        let groups = metadata.row_groups();
        if groups.iter().any(|group| group.num_columns() != leaf_count) {
            return Err(invalid("a row group does not match the schema"));
        }
        let rows = groups.iter().map(|group| i128::from(group.num_rows()));
        if rows.sum::<i128>() != i128::from(metadata.num_rows()) {
            return Err(invalid(
                "the row groups do not add up to the rows of the file",
            ));
        }
        check_chunks(groups, 0, source.length())?;
        Ok(Self {
            source,
            metadata,
            schema,
            leaves,
            batch_rows: DEFAULT_BATCH_ROWS,
            projection: None,
        })
    }

    pub fn schema(&self) -> &SchemaRef {
        &self.schema
    }

    pub fn metadata(&self) -> &ParquetMetaData {
        &self.metadata
    }

    /// Batches also end with their row group.
    pub fn with_batch_size(mut self, rows: usize) -> Self {
        self.batch_rows = rows;
        self
    }

    /// Reads only the columns at these schema positions, in this order.
    pub fn with_projection(mut self, columns: Vec<usize>) -> Self {
        self.projection = Some(columns);
        self
    }

    pub fn build(self) -> Result<ParquetRecordBatchReader<R>> {
        if self.batch_rows == 0 {
            return Err(invalid("batches need at least one row"));
        }
        let selected = self
            .projection
            .unwrap_or_else(|| (0..self.leaves.len()).collect());
        let schema = Arc::new(self.schema.project(&selected)?);
        let leaves = selected
            .iter()
            .zip(schema.fields())
            .map(|(&column, field)| {
                self.leaves[column]
                    .ok_or_else(|| unsupported(format!("the type of column {}", field.name())))
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(ParquetRecordBatchReader {
            source: self.source,
            row_groups: self.metadata.into_row_groups().into_iter(),
            schema,
            leaves,
            batch_rows: self.batch_rows,
            columns: Vec::new(),
            rows_left: 0,
        })
    }
}

/// Iterator over the record batches of a file. It ends after the first error.
pub struct ParquetRecordBatchReader<R> {
    source: FileSource<R>,
    row_groups: std::vec::IntoIter<RowGroupMetaData>,
    schema: SchemaRef,
    leaves: Vec<Leaf>,
    batch_rows: usize,
    columns: Vec<Column>,
    rows_left: usize,
}

impl<R: Read + Seek> ParquetRecordBatchReader<R> {
    /// Starts the next row group that has rows, and returns whether there was one.
    fn next_group(&mut self) -> Result<bool> {
        while self.rows_left == 0 {
            let Some(group) = self.row_groups.next() else {
                return Ok(false);
            };
            self.rows_left = row_count(&group)?;
            self.columns = self
                .leaves
                .iter()
                .map(|leaf| Column::new(leaf, group.column(leaf.index)))
                .collect::<Result<_>>()?;
        }
        Ok(true)
    }

    fn next_batch(&mut self) -> Result<Option<RecordBatch>> {
        if !self.next_group()? {
            return Ok(None);
        }
        let rows = self.rows_left.min(self.batch_rows);
        let batch = read_batch(&mut self.columns, &mut self.source, &self.schema, rows)?;
        self.rows_left -= rows;
        Ok(Some(batch))
    }
}

impl<R: Read + Seek> Iterator for ParquetRecordBatchReader<R> {
    type Item = Result<RecordBatch>;

    fn next(&mut self) -> Option<Self::Item> {
        let batch = self.next_batch().transpose();
        if matches!(batch, Some(Err(_))) {
            self.row_groups = Vec::new().into_iter();
            self.rows_left = 0;
        }
        batch
    }
}

/// Decodes a whole row group whose bytes start at file position `base`.
///
/// `schema` states the expected columns. Besides the flat types it can hold fixed-size lists of
/// required `Float32` items.
pub fn decode_row_group(
    group: &RowGroupMetaData,
    schema: &SchemaRef,
    base: u64,
    bytes: Vec<u8>,
) -> Result<RecordBatch> {
    if group.num_columns() != schema.fields().len() {
        return Err(invalid("a row group does not match the schema"));
    }
    check_chunks(std::slice::from_ref(group), base, bytes.len() as u64)?;
    let mut columns = schema
        .fields()
        .iter()
        .zip(group.columns())
        .enumerate()
        .map(|(index, (field, chunk))| Column::new(&leaf(index, field)?, chunk))
        .collect::<Result<Vec<_>>>()?;
    let mut source = Window {
        base,
        bytes: Buffer::from_vec(bytes),
    };
    read_batch(&mut columns, &mut source, schema, row_count(group)?)
}

fn row_count(group: &RowGroupMetaData) -> Result<usize> {
    usize::try_from(group.num_rows()).map_err(|_| invalid("a row group has a negative row count"))
}

fn read_batch(
    columns: &mut [Column],
    source: &mut impl Source,
    schema: &SchemaRef,
    rows: usize,
) -> Result<RecordBatch> {
    let arrays = columns
        .iter_mut()
        .zip(schema.fields())
        .map(|(column, field)| column.read(source, rows, field.data_type()))
        .collect::<Result<Vec<_>>>()?;
    let options = RecordBatchOptions::new().with_row_count(Some(rows));
    Ok(RecordBatch::try_new_with_options(
        Arc::clone(schema),
        arrays,
        &options,
    )?)
}

enum Column {
    Boolean(Chunk<Flags>),
    Int32(Chunk<Vec<i32>>),
    Int64(Chunk<Vec<i64>>),
    Float(Chunk<Vec<f32>>),
    Double(Chunk<Vec<f64>>),
    Bytes(Chunk<ByteValues>),
}

impl Column {
    fn new(leaf: &Leaf, metadata: &ColumnChunkMetaData) -> Result<Self> {
        if leaf.physical_type != metadata.physical_type {
            return Err(invalid("a column chunk does not match the schema"));
        }
        Ok(match leaf.physical_type {
            Type::BOOLEAN => Self::Boolean(Chunk::new(leaf.shape, metadata)?),
            Type::INT32 => Self::Int32(Chunk::new(leaf.shape, metadata)?),
            Type::INT64 => Self::Int64(Chunk::new(leaf.shape, metadata)?),
            Type::FLOAT => Self::Float(Chunk::new(leaf.shape, metadata)?),
            Type::DOUBLE => Self::Double(Chunk::new(leaf.shape, metadata)?),
            Type::BYTE_ARRAY => Self::Bytes(Chunk::new(leaf.shape, metadata)?),
            other => return Err(unsupported(format!("physical type {}", other.0))),
        })
    }

    fn read(
        &mut self,
        source: &mut impl Source,
        rows: usize,
        data_type: &DataType,
    ) -> Result<ArrayRef> {
        match self {
            Self::Boolean(chunk) => {
                let (values, validity) = chunk.read(source, rows)?;
                Ok(Arc::new(BooleanArray::new(
                    flags(values, validity.as_ref()),
                    validity,
                )))
            }
            Self::Int32(chunk) => {
                let (values, validity) = chunk.read(source, rows)?;
                match data_type {
                    DataType::Int32 => primitive::<Int32Type>(values, validity),
                    DataType::UInt8 => primitive::<UInt8Type>(narrow(values)?, validity),
                    DataType::UInt16 => primitive::<UInt16Type>(narrow(values)?, validity),
                    DataType::UInt32 => {
                        // Stored as the signed integer with the same bits.
                        let values = values.into_iter().map(|value| value as u32).collect();
                        primitive::<UInt32Type>(values, validity)
                    }
                    other => Err(unsupported(format!("reading INT32 as {other}"))),
                }
            }
            Self::Int64(chunk) => {
                let (values, validity) = chunk.read(source, rows)?;
                match data_type {
                    DataType::Int64 => primitive::<Int64Type>(values, validity),
                    DataType::UInt64 => {
                        let values = values.into_iter().map(|value| value as u64).collect();
                        primitive::<UInt64Type>(values, validity)
                    }
                    other => Err(unsupported(format!("reading INT64 as {other}"))),
                }
            }
            Self::Float(chunk) => {
                let (values, validity) = chunk.read(source, rows)?;
                let DataType::FixedSizeList(item, length) = data_type else {
                    return primitive::<Float32Type>(values, validity);
                };
                let items = primitive::<Float32Type>(values, None)?;
                let lists = FixedSizeListArray::try_new(Arc::clone(item), *length, items, None)?;
                Ok(Arc::new(lists))
            }
            Self::Double(chunk) => {
                let (values, validity) = chunk.read(source, rows)?;
                primitive::<Float64Type>(values, validity)
            }
            Self::Bytes(chunk) => {
                let (values, validity) = chunk.read(source, rows)?;
                text(values, validity, data_type)
            }
        }
    }
}

fn primitive<T: ArrowPrimitiveType>(
    values: Vec<T::Native>,
    validity: Option<NullBuffer>,
) -> Result<ArrayRef> {
    let values = match &validity {
        None => values,
        Some(validity) => {
            let mut spread = vec![T::Native::default(); validity.len()];
            let mut values = values.as_slice();
            for (start, end) in validity.valid_slices() {
                let (run, rest) = values.split_at(end - start);
                spread[start..end].copy_from_slice(run);
                values = rest;
            }
            spread
        }
    };
    let array = PrimitiveArray::<T>::try_new(ScalarBuffer::from(values), validity)?;
    Ok(Arc::new(array))
}

fn flags(mut values: Flags, validity: Option<&NullBuffer>) -> BooleanBuffer {
    let values = values.0.finish();
    let Some(validity) = validity else {
        return values;
    };
    let mut spread = BooleanBufferBuilder::new(validity.len());
    let mut read = 0;
    for (start, end) in validity.valid_slices() {
        spread.append_n(start - spread.len(), false);
        spread.append_buffer(&values.slice(read, end - start));
        read += end - start;
    }
    spread.append_n(validity.len() - spread.len(), false);
    spread.finish()
}

fn narrow<T: TryFrom<i32> + Default>(values: Vec<i32>) -> Result<Vec<T>> {
    let narrow = |&value: &i32| T::try_from(value);
    // Checked in a pass of its own, because a loop that can stop early does not vectorize.
    if !values
        .iter()
        .fold(true, |fits, value| fits & narrow(value).is_ok())
    {
        let value = values.iter().find(|value| narrow(value).is_err());
        let value = value.copied().unwrap_or_default();
        return Err(invalid(format!(
            "value {value} is outside its declared type"
        )));
    }
    Ok(values
        .iter()
        .map(|value| narrow(value).unwrap_or_default())
        .collect())
}

fn text(values: ByteValues, nulls: Option<NullBuffer>, data_type: &DataType) -> Result<ArrayRef> {
    let ByteValues { mut offsets, data } = values;
    if let Some(nulls) = &nulls {
        // A null repeats the offset before it.
        let mut spread = Vec::with_capacity(nulls.len() + 1);
        let mut read = 0;
        for (start, end) in nulls.valid_slices() {
            spread.resize(start + 1, offsets[read]);
            let next = read + end - start;
            spread.extend_from_slice(&offsets[read + 1..=next]);
            read = next;
        }
        spread.resize(nulls.len() + 1, offsets[read]);
        offsets = spread;
    }
    let data = Buffer::from_vec(data);
    if *data_type == DataType::LargeUtf8 {
        let offsets = offsets.into_iter().map(i64::from).collect::<Vec<_>>();
        let offsets = OffsetBuffer::new(ScalarBuffer::from(offsets));
        return Ok(Arc::new(LargeStringArray::try_new(offsets, data, nulls)?));
    }
    let offsets = OffsetBuffer::new(ScalarBuffer::from(offsets));
    let strings = StringArray::try_new(offsets, data, nulls)?;
    match data_type {
        DataType::Utf8 => Ok(Arc::new(strings)),
        DataType::Utf8View => Ok(Arc::new(StringViewArray::from(&strings))),
        other => Err(unsupported(format!("reading BYTE_ARRAY as {other}"))),
    }
}

struct Chunk<V> {
    shape: Shape,
    codec: CompressionCodec,
    position: u64,
    end: u64,
    dictionary: Option<Arc<V>>,
    page: Option<Page<V>>,
}

struct Page<V> {
    /// Level positions, or values if the column has no levels, that have not been read.
    left: usize,
    repetition: Option<HybridDecoder>,
    definition: Option<HybridDecoder>,
    values: Box<dyn Decoder<V>>,
}

impl<V: Values> Chunk<V> {
    fn new(shape: Shape, metadata: &ColumnChunkMetaData) -> Result<Self> {
        let (position, end) = metadata.range()?;
        Ok(Self {
            shape,
            codec: metadata.codec,
            position,
            end,
            dictionary: None,
            page: None,
        })
    }

    /// For an optional column, also returns which rows have a value.
    fn read(&mut self, source: &mut impl Source, rows: usize) -> Result<(V, Option<NullBuffer>)> {
        let count = match self.shape {
            Shape::List(length) => rows
                .checked_mul(length)
                .ok_or_else(|| invalid("a list column is too long"))?,
            _ => rows,
        };
        let mut values = V::default();
        let mut validity = (self.shape == Shape::Optional).then(|| BooleanBufferBuilder::new(0));
        let bytes = usize::try_from(self.end - self.position).unwrap_or(usize::MAX);
        values.reserve(count, bytes);
        let mut levels = Vec::new();
        let mut read = 0;
        while read < count {
            let page = match &mut self.page {
                Some(page) if page.left > 0 => page,
                _ => {
                    self.next_page(source)?;
                    continue;
                }
            };
            let taken = page.left.min(count - read).min(LEVEL_ROWS);
            if let Some(repetition) = &mut page.repetition {
                levels.clear();
                repetition.read_values(taken, &mut levels)?;
                if let Shape::List(length) = self.shape {
                    // Level zero starts a list, and level one continues it.
                    let continued = |items: &[u32]| items.iter().all(|&level| level == 1);
                    let open = (read.next_multiple_of(length) - read).min(taken);
                    let (open, lists) = levels.split_at(open);
                    let mut lists = lists.chunks(length);
                    if !continued(open) || !lists.all(|list| list[0] == 0 && continued(&list[1..]))
                    {
                        return Err(invalid("a list has another length than its column"));
                    }
                }
            }
            let mut present = taken;
            if let Some(definition) = &mut page.definition {
                if let Some(validity) = &mut validity {
                    present = definition.read_flags(taken, validity)?;
                } else {
                    levels.clear();
                    definition.read_values(taken, &mut levels)?;
                    if levels.contains(&0) {
                        return Err(invalid("a list is empty"));
                    }
                }
            }
            page.values.read(present, &mut values)?;
            page.left -= taken;
            read += taken;
        }
        let validity = validity
            .map(|mut validity| NullBuffer::new(validity.finish()))
            .filter(|validity| validity.null_count() > 0);
        Ok((values, validity))
    }

    /// Replaces the current page with the next data page. Reads a dictionary page on the way.
    fn next_page(&mut self, source: &mut impl Source) -> Result<()> {
        let has_repetition = matches!(self.shape, Shape::List(_));
        let has_definition = self.shape != Shape::Required;
        loop {
            let (header, body) = self.read_page(source)?;
            let mismatch = || invalid("a page header does not match its type");
            let size = page_size(header.uncompressed_page_size)?;
            let (count, encoding, repetition, definition, values) = match header.type_ {
                PageType::DICTIONARY_PAGE => {
                    let page = header.dictionary_page_header.ok_or_else(mismatch)?;
                    if self.dictionary.is_some() || self.page.is_some() {
                        return Err(invalid("a dictionary page is out of place"));
                    }
                    if !matches!(page.encoding, Encoding::PLAIN | Encoding::PLAIN_DICTIONARY) {
                        let encoding = page.encoding.0;
                        return Err(unsupported(format!("dictionary encoding {encoding}")));
                    }
                    let body = self.decompress(body, size)?;
                    let dictionary = V::dictionary(body, page_size(page.num_values)?)?;
                    self.dictionary = Some(Arc::new(dictionary));
                    continue;
                }
                PageType::DATA_PAGE => {
                    let page = header.data_page_header.ok_or_else(mismatch)?;
                    let body = self.decompress(body, size)?;
                    let mut position = 0;
                    let mut levels = |encoding: Encoding| {
                        if encoding != Encoding::RLE {
                            return Err(unsupported(format!("level encoding {}", encoding.0)));
                        }
                        length_prefixed(&body, &mut position)
                    };
                    let repetition = has_repetition
                        .then(|| levels(page.repetition_level_encoding))
                        .transpose()?;
                    let definition = has_definition
                        .then(|| levels(page.definition_level_encoding))
                        .transpose()?;
                    let values = body.slice(position);
                    (
                        page.num_values,
                        page.encoding,
                        repetition,
                        definition,
                        values,
                    )
                }
                PageType::DATA_PAGE_V2 => {
                    let page = header.data_page_header_v2.ok_or_else(mismatch)?;
                    let repetition = page_size(page.repetition_levels_byte_length)?;
                    let definition = page_size(page.definition_levels_byte_length)?;
                    let levels = repetition
                        .checked_add(definition)
                        .filter(|&levels| levels <= body.len() && levels <= size)
                        .ok_or_else(|| truncated("a data page"))?;
                    let mut values = body.slice(levels);
                    if page.is_compressed.unwrap_or(true) {
                        values = self.decompress(values, size - levels)?;
                    }
                    let definition = body.slice_with_length(repetition, definition);
                    let repetition = body.slice_with_length(0, repetition);
                    (
                        page.num_values,
                        page.encoding,
                        has_repetition.then_some(repetition),
                        has_definition.then_some(definition),
                        values,
                    )
                }
                // Index pages and page types from later versions hold nothing needed here.
                _ => continue,
            };
            let levels = |data: Option<Buffer>| data.map(|data| HybridDecoder::new(data, 1));
            self.page = Some(Page {
                left: page_size(count)?,
                repetition: levels(repetition).transpose()?,
                definition: levels(definition).transpose()?,
                values: decoder(encoding, values, self.dictionary.as_ref())?,
            });
            return Ok(());
        }
    }

    fn read_page(&mut self, source: &mut impl Source) -> Result<(PageHeader, Buffer)> {
        let chunk_ends = || truncated("a column chunk");
        let left = usize::try_from(self.end - self.position).map_err(|_| chunk_ends())?;
        if left == 0 {
            return Err(chunk_ends());
        }
        let mut length = left.min(PAGE_WINDOW);
        let (header, header_bytes, window) = loop {
            let window = source.read_at(self.position, length)?;
            let mut protocol = BoundedCompactProtocol::permissive(&window);
            match PageHeader::read_from_in_protocol(&mut protocol) {
                Ok(header) => break (header, protocol.consumed_bytes()?, window),
                Err(_) if length < left.min(MAXIMUM_HEADER_BYTES) => {
                    length = (length * 8).min(left).min(MAXIMUM_HEADER_BYTES);
                }
                Err(error) => return Err(error.into()),
            }
        };
        let body_bytes = page_size(header.compressed_page_size)?;
        if body_bytes > left - header_bytes {
            return Err(chunk_ends());
        }
        let body = if header_bytes + body_bytes <= window.len() {
            window.slice_with_length(header_bytes, body_bytes)
        } else {
            source.read_at(self.position + header_bytes as u64, body_bytes)?
        };
        self.position += (header_bytes + body_bytes) as u64;
        Ok((header, body))
    }

    fn decompress(&self, body: Buffer, size: usize) -> Result<Buffer> {
        if self.codec == CompressionCodec::UNCOMPRESSED {
            return Ok(body);
        }
        Ok(Buffer::from_vec(decompress(self.codec, &body, size)?))
    }
}

fn page_size(value: i32) -> Result<usize> {
    usize::try_from(value).map_err(|_| ParquetError::Invalid("a page has a negative size".into()))
}
