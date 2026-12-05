use std::io::{Cursor, Read, Seek};

use marklab_project::ContentDigest;
use parquet::file::metadata::ParquetMetaData;

use crate::columnar::parquet::format::{SchemaElement, Type};
#[cfg(test)]
use crate::columnar::{
    parquet::{
        columns::validate_page_declarations,
        format::{Encoding, FieldRepetitionType, PageHeader, PageType},
        profile::MAXIMUM_PAGE_BYTES,
    },
    ParquetFailure,
};
use crate::{
    ExpectedPatchSet, PatchEmbeddingContext, PatchFootprint, PatchFootprintSet, PatchOverlapEdge,
    PatchOverlapGraph,
};

pub(super) use super::super::physical::parquet_failure;
use super::profile::{metadata_entries, SpatialParquetProfile};
use crate::columnar::{
    logical::{aggregate_decoded_bytes, LogicalRow},
    multiscale::{
        enforce_decoded_budget, enforce_file_budget, validate_footprint_domain,
        validate_overlap_domain,
    },
    parquet::{
        columns::{self, prepare_profile, FooterLimits, PreparedProfile},
        profile::ROW_GROUP_ROWS,
    },
    ColumnarError, EmbeddingColumnarBudgets,
};

macro_rules! preflight_summary {
    ($name:ident, $doc:literal) => {
        #[doc = $doc]
        #[derive(Clone, Copy, Debug, Eq, PartialEq)]
        pub struct $name {
            row_count: u64,
            row_group_count: u32,
            encoded_byte_len: u64,
            content_digest: ContentDigest,
            pub(super) retained_preflight_bytes: usize,
        }

        impl $name {
            pub(super) fn from_common(common: &CommonParquetPreflight) -> Self {
                Self {
                    row_count: common.row_count,
                    row_group_count: common.row_group_count,
                    encoded_byte_len: common.encoded_byte_len,
                    content_digest: common.content_digest,
                    retained_preflight_bytes: common.retained_preflight_bytes,
                }
            }

            /// Exact canonical row count.
            pub fn row_count(self) -> u64 {
                self.row_count
            }

            /// Number of canonical row groups.
            pub fn row_group_count(self) -> u32 {
                self.row_group_count
            }

            /// Exact encoded Parquet file length.
            pub fn encoded_byte_len(self) -> u64 {
                self.encoded_byte_len
            }

            /// SHA-256 of the exact preflighted bytes.
            pub fn content_digest(self) -> ContentDigest {
                self.content_digest
            }
        }
    };
}

pub(super) use preflight_summary;

preflight_summary!(
    PatchFootprintParquetPreflight,
    "Validated structural declaration for one canonical multiscale Parquet table."
);
preflight_summary!(
    PatchOverlapParquetPreflight,
    "Validated structural declaration for one canonical multiscale Parquet table."
);

pub(super) struct CommonParquetPreflight {
    pub(super) row_count: u64,
    pub(super) row_group_count: u32,
    pub(super) encoded_byte_len: u64,
    pub(super) content_digest: ContentDigest,
    pub(super) retained_preflight_bytes: usize,
    pub(super) metadata: ParquetMetaData,
}

/// Raw-preflight borrowed canonical footprint Parquet bytes.
pub fn preflight_patch_footprint_set_parquet_bytes(
    bytes: &[u8],
    expected: &ExpectedPatchSet,
    context: &PatchEmbeddingContext,
    footprints: &PatchFootprintSet,
    budgets: EmbeddingColumnarBudgets,
) -> Result<PatchFootprintParquetPreflight, ColumnarError> {
    let encoded = u64::try_from(bytes.len()).map_err(|_| ColumnarError::SizeOverflow)?;
    enforce_file_budget(encoded, budgets)?;
    let prepared = prepare_reader(
        &mut Cursor::new(bytes),
        encoded,
        ContentDigest::from_bytes(bytes),
        SpatialParquetProfile::Footprint,
        expected,
        context,
        footprints,
        None,
        budgets,
    )?;
    Ok(PatchFootprintParquetPreflight::from_common(&prepared))
}

/// Raw-preflight borrowed canonical overlap Parquet bytes.
pub fn preflight_patch_overlap_graph_parquet_bytes(
    bytes: &[u8],
    expected: &ExpectedPatchSet,
    context: &PatchEmbeddingContext,
    footprints: &PatchFootprintSet,
    overlap: &PatchOverlapGraph,
    budgets: EmbeddingColumnarBudgets,
) -> Result<PatchOverlapParquetPreflight, ColumnarError> {
    let encoded = u64::try_from(bytes.len()).map_err(|_| ColumnarError::SizeOverflow)?;
    enforce_file_budget(encoded, budgets)?;
    let prepared = prepare_reader(
        &mut Cursor::new(bytes),
        encoded,
        ContentDigest::from_bytes(bytes),
        SpatialParquetProfile::Overlap,
        expected,
        context,
        footprints,
        Some(overlap),
        budgets,
    )?;
    Ok(PatchOverlapParquetPreflight::from_common(&prepared))
}

#[allow(clippy::too_many_arguments)]
pub(super) fn prepare_reader<R: Read + Seek + ?Sized>(
    reader: &mut R,
    encoded_byte_len: u64,
    content_digest: ContentDigest,
    profile: SpatialParquetProfile,
    expected: &ExpectedPatchSet,
    context: &PatchEmbeddingContext,
    footprints: &PatchFootprintSet,
    overlap: Option<&PatchOverlapGraph>,
    budgets: EmbeddingColumnarBudgets,
) -> Result<CommonParquetPreflight, ColumnarError> {
    enforce_file_budget(encoded_byte_len, budgets)?;
    match profile {
        SpatialParquetProfile::Footprint => {
            validate_footprint_domain(expected, context, footprints)?
        }
        SpatialParquetProfile::Overlap => validate_overlap_domain(
            expected,
            context,
            footprints,
            overlap.ok_or(ColumnarError::ArtifactBindingMismatch)?,
        )?,
    }
    let metadata = metadata_entries(profile, expected, footprints, overlap);
    let (row_count, prepared) = match profile {
        SpatialParquetProfile::Footprint => {
            let rows = footprints.footprints();
            let prepared =
                prepare_rows(reader, encoded_byte_len, rows, profile, &metadata, budgets)?;
            (rows.len(), prepared)
        }
        SpatialParquetProfile::Overlap => {
            let rows = overlap
                .ok_or(ColumnarError::ArtifactBindingMismatch)?
                .edges();
            let prepared =
                prepare_rows(reader, encoded_byte_len, rows, profile, &metadata, budgets)?;
            (rows.len(), prepared)
        }
    };
    Ok(CommonParquetPreflight {
        row_count: u64::try_from(row_count).map_err(|_| ColumnarError::SizeOverflow)?,
        row_group_count: u32::try_from(prepared.row_group_count)
            .map_err(|_| ColumnarError::SizeOverflow)?,
        encoded_byte_len,
        content_digest,
        retained_preflight_bytes: prepared.retained_preflight_bytes,
        metadata: prepared.metadata,
    })
}

/// Charge the decoded rows, then preflight the footer, row groups and pages against them.
fn prepare_rows<R: LogicalRow, S: Read + Seek + ?Sized>(
    reader: &mut S,
    encoded_byte_len: u64,
    rows: &[R],
    profile: SpatialParquetProfile,
    metadata: &[(String, String)],
    budgets: EmbeddingColumnarBudgets,
) -> Result<PreparedProfile, ColumnarError> {
    enforce_decoded_budget(aggregate_decoded_bytes(rows, ROW_GROUP_ROWS)?, budgets)?;
    prepare_profile(
        reader,
        encoded_byte_len,
        rows,
        profile.root(),
        metadata,
        FooterLimits::PerRowGroup,
        budgets,
    )
}

pub(in crate::columnar::parquet) fn validate_schema(
    schema: &[SchemaElement],
    profile: SpatialParquetProfile,
) -> Result<(), ColumnarError> {
    match profile {
        SpatialParquetProfile::Footprint => {
            columns::validate_schema::<PatchFootprint>(schema, profile.root())
        }
        SpatialParquetProfile::Overlap => {
            columns::validate_schema::<PatchOverlapEdge>(schema, profile.root())
        }
    }
}

pub(in crate::columnar::parquet) fn column_profile(
    profile: SpatialParquetProfile,
    index: usize,
) -> Result<(Type, &'static str), ColumnarError> {
    match profile {
        SpatialParquetProfile::Footprint => columns::column_profile::<PatchFootprint>(index),
        SpatialParquetProfile::Overlap => columns::column_profile::<PatchOverlapEdge>(index),
    }
}

#[cfg(test)]
mod tests {
    use crate::columnar::parquet::format::{
        ColumnChunk, ColumnMetaData, CompressionCodec, ConvertedType, DataPageHeaderV2,
        LogicalType, PageEncodingStats, Statistics, StringType,
    };
    use crate::columnar::parquet::{
        physical::{page_header_length_is_valid, validate_footer_length},
        profile::{MAXIMUM_FOOTER_BYTES, MAXIMUM_PAGE_HEADER_BYTES},
    };

    use super::super::super::physical::validate_column_features;
    use super::*;

    fn footprint_schema_elements() -> Vec<SchemaElement> {
        vec![
            SchemaElement {
                type_: None,
                type_length: None,
                repetition_type: None,
                name: "marklab_patch_footprint_table".to_owned(),
                num_children: Some(3),
                converted_type: None,
                scale: None,
                precision: None,
                field_id: None,
                logical_type: None,
            },
            SchemaElement {
                type_: Some(Type::BYTE_ARRAY),
                type_length: None,
                repetition_type: Some(FieldRepetitionType::REQUIRED),
                name: "patch_id".to_owned(),
                num_children: None,
                converted_type: Some(ConvertedType::UTF8),
                scale: None,
                precision: None,
                field_id: None,
                logical_type: Some(LogicalType::STRING(StringType::new())),
            },
            SchemaElement {
                type_: Some(Type::INT64),
                type_length: None,
                repetition_type: Some(FieldRepetitionType::REQUIRED),
                name: "origin_x_px".to_owned(),
                num_children: None,
                converted_type: None,
                scale: None,
                precision: None,
                field_id: None,
                logical_type: None,
            },
            SchemaElement {
                type_: Some(Type::INT64),
                type_length: None,
                repetition_type: Some(FieldRepetitionType::REQUIRED),
                name: "origin_y_px".to_owned(),
                num_children: None,
                converted_type: None,
                scale: None,
                precision: None,
                field_id: None,
                logical_type: None,
            },
        ]
    }

    fn canonical_column() -> (ColumnChunk, ColumnMetaData) {
        let metadata = ColumnMetaData {
            type_: Type::BYTE_ARRAY,
            encodings: vec![Encoding::PLAIN, Encoding::RLE],
            path_in_schema: vec!["patch_id".to_owned()],
            codec: CompressionCodec::UNCOMPRESSED,
            num_values: 1,
            total_uncompressed_size: 8,
            total_compressed_size: 8,
            key_value_metadata: None,
            data_page_offset: 4,
            index_page_offset: None,
            dictionary_page_offset: None,
            statistics: None,
            encoding_stats: Some(vec![PageEncodingStats::new(
                PageType::DATA_PAGE_V2,
                Encoding::PLAIN,
                1,
            )]),
            bloom_filter_offset: None,
            bloom_filter_length: None,
            size_statistics: None,
            geospatial_statistics: None,
        };
        let column = ColumnChunk {
            file_path: None,
            file_offset: 0,
            meta_data: Some(metadata.clone()),
            offset_index_offset: None,
            offset_index_length: None,
            column_index_offset: None,
            column_index_length: None,
            crypto_metadata: None,
            encrypted_column_metadata: None,
        };
        (column, metadata)
    }

    fn canonical_page() -> PageHeader {
        PageHeader {
            type_: PageType::DATA_PAGE_V2,
            uncompressed_page_size: 8,
            compressed_page_size: 8,
            crc: None,
            data_page_header: None,
            index_page_header: None,
            dictionary_page_header: None,
            data_page_header_v2: Some(DataPageHeaderV2 {
                num_values: 1,
                num_nulls: 0,
                num_rows: 1,
                encoding: Encoding::PLAIN,
                definition_levels_byte_length: 0,
                repetition_levels_byte_length: 0,
                is_compressed: Some(false),
                statistics: None,
            }),
        }
    }

    #[test]
    fn multiscale_parquet_schema_rejects_annotation_and_extra_column_drift() {
        let canonical = footprint_schema_elements();
        validate_schema(&canonical, SpatialParquetProfile::Footprint)
            .expect("canonical footprint schema");

        let mut annotation = canonical.clone();
        annotation[1].logical_type = None;
        assert!(matches!(
            validate_schema(&annotation, SpatialParquetProfile::Footprint),
            Err(ColumnarError::Parquet {
                reason: ParquetFailure::InvalidSchema,
            })
        ));

        let mut extra = canonical;
        extra.push(extra[3].clone());
        assert!(matches!(
            validate_schema(&extra, SpatialParquetProfile::Footprint),
            Err(ColumnarError::Parquet {
                reason: ParquetFailure::InvalidSchema,
            })
        ));
    }

    #[test]
    fn multiscale_parquet_column_guards_reject_codec_dictionary_index_and_statistics() {
        let (column, metadata) = canonical_column();
        validate_column_features(&column, &metadata).expect("canonical column features");

        let mut compressed = metadata.clone();
        compressed.codec = CompressionCodec::SNAPPY;
        let mut dictionary = metadata.clone();
        dictionary.encodings.push(Encoding::RLE_DICTIONARY);
        let mut dictionary_page = metadata.clone();
        dictionary_page.dictionary_page_offset = Some(4);
        let mut statistics = metadata.clone();
        statistics.statistics = Some(Statistics::default());
        for hostile in [compressed, dictionary, dictionary_page, statistics] {
            assert!(matches!(
                validate_column_features(&column, &hostile),
                Err(ColumnarError::Parquet {
                    reason: ParquetFailure::ForbiddenFeature,
                })
            ));
        }

        let mut index = column;
        index.offset_index_offset = Some(4);
        index.offset_index_length = Some(8);
        assert!(matches!(
            validate_column_features(&index, &metadata),
            Err(ColumnarError::Parquet {
                reason: ParquetFailure::ForbiddenFeature,
            })
        ));
    }

    #[test]
    fn multiscale_parquet_footer_page_header_page_and_range_bounds_are_exact() {
        assert_eq!(
            validate_footer_length(MAXIMUM_FOOTER_BYTES, MAXIMUM_FOOTER_BYTES + 4)
                .expect("maximum footer"),
            4
        );
        assert!(validate_footer_length(MAXIMUM_FOOTER_BYTES + 1, usize::MAX).is_err());
        assert!(page_header_length_is_valid(MAXIMUM_PAGE_HEADER_BYTES));
        assert!(!page_header_length_is_valid(MAXIMUM_PAGE_HEADER_BYTES + 1));

        let canonical = canonical_page();
        assert_eq!(
            validate_page_declarations(&canonical, 8, 8, 24, 24, 0, 1).expect("canonical page"),
            1
        );
        assert!(validate_page_declarations(
            &canonical,
            MAXIMUM_PAGE_BYTES + 1,
            MAXIMUM_PAGE_BYTES + 1,
            MAXIMUM_PAGE_BYTES + 1,
            MAXIMUM_PAGE_BYTES + 1,
            0,
            1,
        )
        .is_err());
        assert!(validate_page_declarations(&canonical, 8, 8, 25, 24, 0, 1).is_err());

        let mut compressed = canonical.clone();
        compressed
            .data_page_header_v2
            .as_mut()
            .expect("data page")
            .is_compressed = Some(true);
        let mut statistics = canonical.clone();
        statistics
            .data_page_header_v2
            .as_mut()
            .expect("data page")
            .statistics = Some(Statistics::default());
        let mut crc = canonical;
        crc.crc = Some(1);
        for hostile in [compressed, statistics, crc] {
            assert!(validate_page_declarations(&hostile, 8, 8, 24, 24, 0, 1).is_err());
        }
    }
}
