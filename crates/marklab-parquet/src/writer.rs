use std::{collections::HashMap, io::Write, ops::Range};

use arrow::{
    array::{Array, ArrayRef, AsArray},
    buffer::BooleanBuffer,
    datatypes::{
        DataType, Float32Type, Float64Type, Int32Type, Int64Type, Schema, SchemaRef, UInt16Type,
        UInt32Type, UInt64Type, UInt8Type,
    },
    record_batch::RecordBatch,
};

use crate::{
    bits::{bits_for, HybridEncoder},
    compact::to_compact,
    error::{invalid, unsupported, Result},
    format::{
        ColumnChunk, ColumnMetaData, CompressionCodec, DataPageHeader, DataPageHeaderV2,
        DictionaryPageHeader, Encoding, FileMetaData, KeyValue, PageEncodingStats, PageHeader,
        PageType, RowGroup, Type,
    },
    metadata::MAGIC,
    schema::{arrow_schema_entry, column_order, to_parquet, Leaf, Shape},
};

/// Levels written before the page limits are checked.
const LEVEL_BATCH: usize = 1_024;
/// A dictionary that reaches this size is closed, and the rest of the column is stored plainly.
const MAXIMUM_DICTIONARY_BYTES: usize = 1_024 * 1_024;

/// Layout of a written file.
///
/// The default suits any reader: version-one pages, dictionaries for repeated values and the
/// Arrow schema in the footer. Pages are never compressed.
#[derive(Clone, Debug)]
pub struct WriterProperties {
    pub schema_root: String,
    pub created_by: String,
    pub key_value_metadata: Vec<KeyValue>,
    /// Embeds the Arrow schema, which keeps its metadata.
    pub arrow_schema: bool,
    pub data_page_v2: bool,
    /// Tries a dictionary for text and integer columns. Measurements rarely repeat, so it would
    /// make most floating-point columns larger.
    pub dictionary: bool,
    pub page_rows: usize,
    /// Value bytes after which a page ends.
    pub page_bytes: usize,
    pub row_group_rows: usize,
}

impl Default for WriterProperties {
    fn default() -> Self {
        Self {
            schema_root: "arrow_schema".to_owned(),
            created_by: concat!("marklab-parquet version ", env!("CARGO_PKG_VERSION")).to_owned(),
            key_value_metadata: Vec::new(),
            arrow_schema: true,
            data_page_v2: false,
            dictionary: true,
            page_rows: 20_000,
            page_bytes: 1_024 * 1_024,
            row_group_rows: 1_024 * 1_024,
        }
    }
}

/// Writes record batches to a Parquet file.
///
/// Flat Boolean, `Int32`, `Int64`, unsigned integer, floating-point and `Utf8` columns are
/// supported, and fixed-size lists of required `Float32` items.
pub struct ArrowWriter<W> {
    output: W,
    position: u64,
    schema: SchemaRef,
    properties: WriterProperties,
    columns: Vec<ColumnWriter>,
    /// Rows of the open row group.
    rows: usize,
    footer: FileMetaData,
}

impl<W: Write> ArrowWriter<W> {
    pub fn try_new(
        output: W,
        schema: SchemaRef,
        properties: Option<WriterProperties>,
    ) -> Result<Self> {
        let properties = properties.unwrap_or_default();
        if properties.page_rows == 0 || properties.row_group_rows == 0 {
            return Err(invalid("pages and row groups need at least one row"));
        }
        let (elements, leaves) = to_parquet(&schema, &properties.schema_root)?;
        let mut entries = properties.key_value_metadata.clone();
        if properties.arrow_schema {
            entries.push(arrow_schema_entry(&schema));
        }
        let footer = FileMetaData {
            version: if properties.data_page_v2 { 2 } else { 1 },
            schema: elements,
            num_rows: 0,
            row_groups: Vec::new(),
            key_value_metadata: (!entries.is_empty()).then_some(entries),
            created_by: Some(properties.created_by.clone()),
            column_orders: Some(
                leaves
                    .iter()
                    .map(|leaf| column_order(leaf.physical_type))
                    .collect(),
            ),
            encryption_algorithm: None,
            footer_signing_key_metadata: None,
        };
        let columns = leaves
            .into_iter()
            .map(|leaf| ColumnWriter::new(leaf, &properties))
            .collect();
        let mut writer = Self {
            output,
            position: 0,
            schema,
            properties,
            columns,
            rows: 0,
            footer,
        };
        writer.write_bytes(MAGIC)?;
        Ok(writer)
    }

    /// Writes complete row groups and keeps the remaining rows until [`Self::close`].
    pub fn write(&mut self, batch: &RecordBatch) -> Result<()> {
        if !same_columns(&self.schema, &batch.schema()) {
            return Err(invalid("a batch does not match the schema of the file"));
        }
        let mut start = 0;
        while start < batch.num_rows() {
            let room = self.properties.row_group_rows - self.rows;
            let end = batch.num_rows().min(start.saturating_add(room));
            for (column, array) in self.columns.iter_mut().zip(batch.columns()) {
                column.write(array, start..end, &self.properties)?;
            }
            self.rows += end - start;
            start = end;
            if self.rows == self.properties.row_group_rows {
                self.close_group()?;
            }
        }
        Ok(())
    }

    /// Without this call the file has no footer.
    pub fn close(mut self) -> Result<W> {
        if self.rows > 0 {
            self.close_group()?;
        }
        let footer = to_compact(&self.footer)?;
        let length = u32::try_from(footer.len()).map_err(|_| invalid("the footer is too large"))?;
        self.write_bytes(&footer)?;
        self.write_bytes(&length.to_le_bytes())?;
        self.write_bytes(MAGIC)?;
        self.output.flush()?;
        Ok(self.output)
    }

    fn write_bytes(&mut self, bytes: &[u8]) -> Result<()> {
        self.output.write_all(bytes)?;
        self.position += bytes.len() as u64;
        Ok(())
    }

    fn close_group(&mut self) -> Result<()> {
        let start = file_offset(self.position)?;
        let mut chunks = Vec::with_capacity(self.columns.len());
        let mut columns = std::mem::take(&mut self.columns);
        for (index, column) in columns.iter_mut().enumerate() {
            column.close_page(&self.properties)?;
            let dictionary_page = column.dictionary_page()?;
            let position = file_offset(self.position)?;
            self.write_bytes(&dictionary_page)?;
            let data_page_offset = file_offset(self.position)?;
            self.write_bytes(&column.pages)?;
            let bytes = file_offset(self.position)? - position;
            let (encodings, encoding_stats) = column.encodings(&self.properties);
            let metadata = ColumnMetaData {
                type_: column.leaf.physical_type,
                encodings,
                path_in_schema: column_path(&self.schema, index),
                codec: CompressionCodec::UNCOMPRESSED,
                num_values: column.values as i64,
                total_uncompressed_size: bytes,
                total_compressed_size: bytes,
                key_value_metadata: None,
                data_page_offset,
                index_page_offset: None,
                dictionary_page_offset: (data_page_offset > position).then_some(position),
                statistics: None,
                encoding_stats: Some(encoding_stats),
                bloom_filter_offset: None,
                bloom_filter_length: None,
                size_statistics: None,
                geospatial_statistics: None,
            };
            chunks.push(ColumnChunk {
                file_path: None,
                file_offset: 0,
                meta_data: Some(metadata),
                offset_index_offset: None,
                offset_index_length: None,
                column_index_offset: None,
                column_index_length: None,
                crypto_metadata: None,
                encrypted_column_metadata: None,
            });
            column.start_chunk(&self.properties);
        }
        self.columns = columns;
        let bytes = file_offset(self.position)? - start;
        self.footer.row_groups.push(RowGroup {
            columns: chunks,
            total_byte_size: bytes,
            num_rows: self.rows as i64,
            sorting_columns: None,
            file_offset: Some(start),
            total_compressed_size: Some(bytes),
            // The field is too narrow for files with more groups, and optional.
            ordinal: i16::try_from(self.footer.row_groups.len()).ok(),
        });
        self.footer.num_rows += self.rows as i64;
        self.rows = 0;
        Ok(())
    }
}

fn file_offset(position: u64) -> Result<i64> {
    i64::try_from(position).map_err(|_| invalid("the file is too large"))
}

fn page_size(length: usize) -> Result<i32> {
    i32::try_from(length).map_err(|_| invalid("a page exceeds 2 GiB"))
}

fn same_columns(schema: &Schema, batch: &Schema) -> bool {
    schema.fields().len() == batch.fields().len()
        && schema
            .fields()
            .iter()
            .zip(batch.fields())
            .all(|(field, column)| {
                field.name() == column.name() && field.data_type() == column.data_type()
            })
}

fn column_path(schema: &Schema, index: usize) -> Vec<String> {
    let field = schema.field(index);
    let mut path = vec![field.name().clone()];
    if let DataType::FixedSizeList(item, _) = field.data_type() {
        path.extend(["list".to_owned(), item.name().clone()]);
    }
    path
}

struct ColumnWriter {
    leaf: Leaf,
    dictionary: Option<Dictionary>,
    /// Dictionary of the finished pages, after it grew too large for more values.
    closed_dictionary: Option<Dictionary>,
    pages: Vec<u8>,
    page: Page,
    plain_pages: i32,
    dictionary_pages: i32,
    values: usize,
}

struct Page {
    rows: usize,
    /// Number of levels, including those of missing values.
    levels: usize,
    present: usize,
    repetition: HybridEncoder,
    definition: HybridEncoder,
    /// Plain values, unless the column has a dictionary.
    plain: Vec<u8>,
    indices: Vec<u32>,
}

impl Page {
    fn new() -> Self {
        Self {
            rows: 0,
            levels: 0,
            present: 0,
            repetition: HybridEncoder::new(1),
            definition: HybridEncoder::new(1),
            plain: Vec::new(),
            indices: Vec::new(),
        }
    }
}

/// Distinct values of a column chunk in order of appearance, identified by their stored bytes.
#[derive(Default)]
struct Dictionary {
    indices: HashMap<Box<[u8]>, u32>,
    plain: Vec<u8>,
    /// The value before, which many columns repeat for long stretches.
    last: Vec<u8>,
    last_index: Option<u32>,
}

impl Dictionary {
    fn index(&mut self, value: &[u8], physical_type: Type) -> Result<u32> {
        if let Some(index) = self.last_index.filter(|_| self.last == value) {
            return Ok(index);
        }
        let index = match self.indices.get(value) {
            Some(&index) => index,
            None => {
                let index = self.indices.len() as u32;
                self.indices.insert(value.into(), index);
                put_plain(value, physical_type, &mut self.plain)?;
                index
            }
        };
        self.last.clear();
        self.last.extend_from_slice(value);
        self.last_index = Some(index);
        Ok(index)
    }

    fn index_bits(&self) -> u32 {
        bits_for(self.indices.len().saturating_sub(1) as u32)
    }
}

/// Appends one value that is not Boolean.
fn put_plain(value: &[u8], physical_type: Type, output: &mut Vec<u8>) -> Result<()> {
    if physical_type == Type::BYTE_ARRAY {
        output.extend_from_slice(&page_size(value.len())?.to_le_bytes());
    }
    output.extend_from_slice(value);
    Ok(())
}

impl ColumnWriter {
    fn new(leaf: Leaf, properties: &WriterProperties) -> Self {
        let mut writer = Self {
            leaf,
            dictionary: None,
            closed_dictionary: None,
            pages: Vec::new(),
            page: Page::new(),
            plain_pages: 0,
            dictionary_pages: 0,
            values: 0,
        };
        writer.start_chunk(properties);
        writer
    }

    /// Clears what belongs to the chunk before, but keeps the space of its pages.
    fn start_chunk(&mut self, properties: &WriterProperties) {
        let repeats = matches!(
            self.leaf.physical_type,
            Type::INT32 | Type::INT64 | Type::BYTE_ARRAY
        );
        self.dictionary = (properties.dictionary && repeats).then(Dictionary::default);
        self.closed_dictionary = None;
        self.pages.clear();
        (self.plain_pages, self.dictionary_pages, self.values) = (0, 0, 0);
    }

    /// Embedding files are identified by their bytes, so the rows at which pages may end are part
    /// of their format.
    fn write(
        &mut self,
        array: &ArrayRef,
        rows: Range<usize>,
        properties: &WriterProperties,
    ) -> Result<()> {
        let step = match self.leaf.shape {
            Shape::List(length) => LEVEL_BATCH.div_ceil(length),
            _ => LEVEL_BATCH,
        };
        if self.dictionary.is_none() {
            self.reserve_pages(&array.slice(rows.start, rows.len()))?;
        }
        let mut start = rows.start;
        while start < rows.end {
            let count = step.min(rows.end - start);
            self.write_rows(&array.slice(start, count))?;
            start += count;
            let index_bits = self.dictionary.as_ref().map_or(0, Dictionary::index_bits);
            let value_bytes =
                self.page.plain.len() + (self.page.indices.len() * index_bits as usize).div_ceil(8);
            if self.page.rows >= properties.page_rows || value_bytes >= properties.page_bytes {
                self.close_page(properties)?;
            }
            if self
                .dictionary
                .as_ref()
                .is_some_and(|dictionary| dictionary.plain.len() >= MAXIMUM_DICTIONARY_BYTES)
            {
                self.close_page(properties)?;
                self.closed_dictionary = self.dictionary.take();
            }
        }
        Ok(())
    }

    /// Growing by doubling would briefly take three times the size of the pages. The extra eighth
    /// holds the levels and page headers of values that take at least four bytes.
    fn reserve_pages(&mut self, array: &ArrayRef) -> Result<()> {
        let bytes = array.to_data().get_slice_memory_size()?;
        let space = bytes + bytes / 8 + 1_024;
        if self.pages.is_empty() && self.pages.capacity() < space {
            // Drops the space of the last row group before taking more.
            self.pages = Vec::new();
        }
        self.pages.reserve(space);
        Ok(())
    }

    fn write_rows(&mut self, array: &ArrayRef) -> Result<()> {
        let rows = array.len();
        self.page.rows += rows;
        if let Shape::List(length) = self.leaf.shape {
            let lists = array.as_fixed_size_list();
            let items = lists.values();
            if lists.null_count() > 0 || items.null_count() > 0 {
                return Err(unsupported("writing lists with missing values"));
            }
            for _ in 0..rows {
                self.page.repetition.put(0);
                self.page.repetition.put_repeated(1, length - 1);
            }
            self.page.definition.put_repeated(1, items.len());
            self.page.levels += items.len();
            return self.write_present(items, 0..items.len());
        }
        self.page.levels += rows;
        let Some(nulls) = array.nulls().filter(|nulls| nulls.null_count() > 0) else {
            if self.leaf.shape == Shape::Optional {
                self.page.definition.put_repeated(1, rows);
            }
            return self.write_present(array, 0..rows);
        };
        if self.leaf.shape == Shape::Required {
            return Err(invalid("a required column has missing values"));
        }
        for present in nulls {
            self.page.definition.put(u32::from(present));
        }
        nulls
            .valid_slices()
            .try_for_each(|(start, end)| self.write_present(array, start..end))
    }

    /// None of `rows` may be missing.
    fn write_present(&mut self, array: &ArrayRef, rows: Range<usize>) -> Result<()> {
        macro_rules! fixed {
            ($type:ty, $bytes:expr) => {
                self.write_fixed(&array.as_primitive::<$type>().values()[rows], $bytes)
            };
        }
        match array.data_type() {
            DataType::Boolean => {
                self.write_booleans(array.as_boolean().values().slice(rows.start, rows.len()));
                Ok(())
            }
            DataType::Int32 => fixed!(Int32Type, i32::to_le_bytes),
            DataType::Int64 => fixed!(Int64Type, i64::to_le_bytes),
            DataType::UInt8 => fixed!(UInt8Type, |value| i32::from(value).to_le_bytes()),
            DataType::UInt16 => fixed!(UInt16Type, |value| i32::from(value).to_le_bytes()),
            DataType::UInt32 => fixed!(UInt32Type, u32::to_le_bytes),
            DataType::UInt64 => fixed!(UInt64Type, u64::to_le_bytes),
            DataType::Float32 => fixed!(Float32Type, f32::to_le_bytes),
            DataType::Float64 => fixed!(Float64Type, f64::to_le_bytes),
            DataType::Utf8 => {
                let array = array.as_string::<i32>();
                rows.into_iter()
                    .try_for_each(|row| self.write_value(array.value(row).as_bytes()))
            }
            other => Err(unsupported(format!("column type {other}"))),
        }
    }

    fn write_booleans(&mut self, values: BooleanBuffer) {
        for value in &values {
            let bit = self.page.present % 8;
            if bit == 0 {
                self.page.plain.push(0);
            }
            if let Some(byte) = self.page.plain.last_mut() {
                *byte |= u8::from(value) << bit;
            }
            self.page.present += 1;
        }
    }

    fn write_fixed<T: Copy, const WIDTH: usize>(
        &mut self,
        values: &[T],
        bytes: impl Fn(T) -> [u8; WIDTH],
    ) -> Result<()> {
        if self.dictionary.is_some() {
            return values
                .iter()
                .try_for_each(|&value| self.write_value(&bytes(value)));
        }
        let plain = &mut self.page.plain;
        let start = plain.len();
        plain.resize(start + values.len() * WIDTH, 0);
        let (slots, _) = plain[start..].as_chunks_mut();
        for (slot, &value) in slots.iter_mut().zip(values) {
            *slot = bytes(value);
        }
        self.page.present += values.len();
        Ok(())
    }

    fn write_value(&mut self, value: &[u8]) -> Result<()> {
        let physical_type = self.leaf.physical_type;
        self.page.present += 1;
        match &mut self.dictionary {
            Some(dictionary) => {
                let index = dictionary.index(value, physical_type)?;
                self.page.indices.push(index);
                Ok(())
            }
            None => put_plain(value, physical_type, &mut self.page.plain),
        }
    }

    fn close_page(&mut self, properties: &WriterProperties) -> Result<()> {
        let page = &mut self.page;
        if page.rows == 0 {
            return Ok(());
        }
        let repetition = page.repetition.finish();
        let definition = page.definition.finish();
        let (encoding, count) = if let Some(dictionary) = &self.dictionary {
            let width = dictionary.index_bits();
            let mut indices = HybridEncoder::new(width);
            for index in page.indices.drain(..) {
                indices.put(index);
            }
            page.plain.push(width as u8);
            page.plain.extend(indices.finish());
            (Encoding::RLE_DICTIONARY, &mut self.dictionary_pages)
        } else {
            (Encoding::PLAIN, &mut self.plain_pages)
        };
        *count += 1;

        let num_values = page_size(page.levels)?;
        let mut header = PageHeader {
            type_: PageType::DATA_PAGE,
            uncompressed_page_size: 0,
            compressed_page_size: 0,
            crc: None,
            data_page_header: None,
            index_page_header: None,
            dictionary_page_header: None,
            data_page_header_v2: None,
        };
        let level_bytes = if properties.data_page_v2 {
            header.type_ = PageType::DATA_PAGE_V2;
            header.data_page_header_v2 = Some(DataPageHeaderV2 {
                num_values,
                num_nulls: page_size(page.levels - page.present)?,
                num_rows: page_size(page.rows)?,
                encoding,
                definition_levels_byte_length: page_size(definition.len())?,
                repetition_levels_byte_length: page_size(repetition.len())?,
                is_compressed: Some(false),
                statistics: None,
            });
            [repetition, definition].concat()
        } else {
            header.data_page_header = Some(DataPageHeader {
                num_values,
                encoding,
                definition_level_encoding: Encoding::RLE,
                repetition_level_encoding: Encoding::RLE,
                statistics: None,
            });
            let mut levels = Vec::new();
            for level in [repetition, definition] {
                if !level.is_empty() {
                    levels.extend(page_size(level.len())?.to_le_bytes());
                    levels.extend(level);
                }
            }
            levels
        };
        let size = page_size(level_bytes.len() + page.plain.len())?;
        header.uncompressed_page_size = size;
        header.compressed_page_size = size;
        self.pages.extend(to_compact(&header)?);
        self.pages.extend(level_bytes);
        self.pages.append(&mut page.plain);
        self.values += page.levels;
        (page.rows, page.levels, page.present) = (0, 0, 0);
        Ok(())
    }

    /// The page that holds the dictionary, or no bytes if no data page uses one.
    fn dictionary_page(&self) -> Result<Vec<u8>> {
        let dictionary = self.closed_dictionary.as_ref().or(self.dictionary.as_ref());
        let Some(dictionary) = dictionary.filter(|_| self.dictionary_pages > 0) else {
            return Ok(Vec::new());
        };
        let size = page_size(dictionary.plain.len())?;
        let mut page = to_compact(&PageHeader {
            type_: PageType::DICTIONARY_PAGE,
            uncompressed_page_size: size,
            compressed_page_size: size,
            crc: None,
            data_page_header: None,
            index_page_header: None,
            dictionary_page_header: Some(DictionaryPageHeader {
                num_values: page_size(dictionary.indices.len())?,
                encoding: Encoding::PLAIN,
                is_sorted: Some(false),
            }),
            data_page_header_v2: None,
        })?;
        page.extend_from_slice(&dictionary.plain);
        Ok(page)
    }

    fn encodings(&self, properties: &WriterProperties) -> (Vec<Encoding>, Vec<PageEncodingStats>) {
        // The embedding profile fixes this order, and lists RLE for columns without levels too.
        let mut encodings = vec![Encoding::PLAIN, Encoding::RLE];
        let mut pages = Vec::new();
        let mut add = |page_type, encoding, count| {
            pages.push(PageEncodingStats {
                page_type,
                encoding,
                count,
            });
        };
        let data_page = if properties.data_page_v2 {
            PageType::DATA_PAGE_V2
        } else {
            PageType::DATA_PAGE
        };
        if self.dictionary_pages > 0 {
            encodings.push(Encoding::RLE_DICTIONARY);
            add(PageType::DICTIONARY_PAGE, Encoding::PLAIN, 1);
            add(data_page, Encoding::RLE_DICTIONARY, self.dictionary_pages);
        }
        if self.plain_pages > 0 {
            add(data_page, Encoding::PLAIN, self.plain_pages);
        }
        (encodings, pages)
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use arrow::{
        array::{FixedSizeListArray, Float32Array, StringArray, UInt64Array},
        datatypes::Field,
    };

    use super::*;
    use crate::schema::leaf;

    /// The memory estimates for embedding files rely on this.
    #[test]
    fn plain_pages_fit_into_the_reserved_space() -> Result<()> {
        let properties = WriterProperties {
            data_page_v2: true,
            dictionary: false,
            page_rows: 1_024,
            ..WriterProperties::default()
        };
        let list = |length: usize, rows: usize| -> ArrayRef {
            let items = Float32Array::from(vec![0.5; rows * length]);
            let item = Arc::new(Field::new("element", DataType::Float32, false));
            Arc::new(FixedSizeListArray::new(
                item,
                length as i32,
                Arc::new(items),
                None,
            ))
        };
        for rows in [1, 1_025, 8_192] {
            let arrays: [ArrayRef; 7] = [
                list(1, rows),
                list(2, rows),
                list(7, rows),
                list(500, rows),
                Arc::new(StringArray::from(vec![""; rows])),
                Arc::new(UInt64Array::from(vec![None; rows])),
                Arc::new(
                    (0..rows as u64)
                        .map(|row| (row % 3 != 1).then_some(row))
                        .collect::<UInt64Array>(),
                ),
            ];
            for array in arrays {
                let nullable = array.null_count() > 0;
                let field = Field::new("column", array.data_type().clone(), nullable);
                let mut writer = ColumnWriter::new(leaf(0, &field)?, &properties);
                writer.reserve_pages(&array)?;
                let reserved = writer.pages.capacity();
                writer.write(&array, 0..rows, &properties)?;
                writer.close_page(&properties)?;
                assert_eq!(writer.pages.capacity(), reserved, "{rows} rows of {field}");
            }
        }
        Ok(())
    }
}
