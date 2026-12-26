#![forbid(unsafe_code)]
//! Parquet files for Marklab's Arrow tables.
//!
//! The reader accepts files from any writer: data pages of both versions, every encoding and
//! every compression codec except LZO. It decodes flat columns. The writer makes uncompressed
//! files and is deterministic, because Marklab identifies embedding artifacts by their bytes.

mod bits;
mod codec;
pub mod compact;
mod copy;
mod error;
#[allow(clippy::all)]
#[rustfmt::skip]
pub mod format;
mod metadata;
mod reader;
mod schema;
mod source;
mod values;
mod writer;

pub use error::ParquetError;
pub use metadata::{ColumnChunkMetaData, ParquetMetaData, RowGroupMetaData};
pub use reader::{decode_row_group, ParquetRecordBatchReader, ParquetRecordBatchReaderBuilder};
pub use writer::{ArrowWriter, WriterProperties};
