use arrow::datatypes::Schema;
#[cfg(test)]
use arrow_ipc::Endianness;

use crate::{
    ExpectedPatchSet, PatchEmbeddingContext, PatchFootprint, PatchFootprintSet, PatchOverlapEdge,
    PatchOverlapGraph,
};

use super::super::super::multiscale::{
    footprint_metadata, overlap_metadata, validate_footprint_domain, validate_overlap_domain,
    ArrowIpcFailure, ColumnarError,
};
use super::super::columns::{validate_fields, validate_schema_metadata};
use crate::{columnar::logical::arrow_fields, multiscale::physical::SpatialPhysicalEncoding};

pub(super) const METADATA_LIMIT: usize = 64 * 1024;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum SpatialArrowProfile {
    Footprint,
    Overlap,
}

pub(super) fn footprint_schema(
    expected: &ExpectedPatchSet,
    context: &PatchEmbeddingContext,
    footprints: &PatchFootprintSet,
) -> Result<Schema, ColumnarError> {
    validate_footprint_domain(expected, context, footprints)?;
    Ok(Schema::new_with_metadata(
        arrow_fields::<PatchFootprint>(),
        footprint_metadata(SpatialPhysicalEncoding::Arrow, expected, footprints),
    ))
}

pub(super) fn overlap_schema(
    expected: &ExpectedPatchSet,
    context: &PatchEmbeddingContext,
    footprints: &PatchFootprintSet,
    overlap: &PatchOverlapGraph,
) -> Result<Schema, ColumnarError> {
    validate_overlap_domain(expected, context, footprints, overlap)?;
    Ok(Schema::new_with_metadata(
        arrow_fields::<PatchOverlapEdge>(),
        overlap_metadata(
            SpatialPhysicalEncoding::Arrow,
            expected,
            footprints,
            overlap,
        ),
    ))
}

pub(super) fn validate_flatbuffer_schema(
    schema: arrow_ipc::Schema<'_>,
    profile: SpatialArrowProfile,
    expected: &ExpectedPatchSet,
    context: &PatchEmbeddingContext,
    footprints: &PatchFootprintSet,
    overlap: Option<&PatchOverlapGraph>,
) -> Result<(), ColumnarError> {
    validate_schema_shape(schema, profile)?;
    let encoding = SpatialPhysicalEncoding::Arrow;
    match profile {
        SpatialArrowProfile::Footprint => {
            validate_schema_metadata(schema, &footprint_metadata(encoding, expected, footprints))?;
            validate_footprint_domain(expected, context, footprints)
        }
        SpatialArrowProfile::Overlap => {
            let overlap = overlap.ok_or(ColumnarError::ArtifactBindingMismatch)?;
            validate_schema_metadata(
                schema,
                &overlap_metadata(encoding, expected, footprints, overlap),
            )?;
            validate_overlap_domain(expected, context, footprints, overlap)
        }
    }
}

fn validate_schema_shape(
    schema: arrow_ipc::Schema<'_>,
    profile: SpatialArrowProfile,
) -> Result<(), ColumnarError> {
    match profile {
        SpatialArrowProfile::Footprint => validate_fields::<PatchFootprint>(schema),
        SpatialArrowProfile::Overlap => validate_fields::<PatchOverlapEdge>(schema),
    }
}

pub(super) fn expected_schema(
    profile: SpatialArrowProfile,
    expected: &ExpectedPatchSet,
    context: &PatchEmbeddingContext,
    footprints: &PatchFootprintSet,
    overlap: Option<&PatchOverlapGraph>,
) -> Result<Schema, ColumnarError> {
    match profile {
        SpatialArrowProfile::Footprint => footprint_schema(expected, context, footprints),
        SpatialArrowProfile::Overlap => overlap_schema(
            expected,
            context,
            footprints,
            overlap.ok_or(ColumnarError::ArtifactBindingMismatch)?,
        ),
    }
}

pub(super) fn arrow_failure(reason: ArrowIpcFailure) -> ColumnarError {
    ColumnarError::Arrow { reason }
}

#[cfg(test)]
mod tests {
    use arrow::datatypes::{DataType, Field, Schema};
    use arrow_ipc::{
        convert::IpcSchemaEncoder, root_as_schema, writer::DictionaryTracker, Feature,
        Schema as FlatSchema, SchemaArgs,
    };
    use flatbuffers::FlatBufferBuilder;

    use super::*;

    fn encoded_schema(schema: &Schema) -> Vec<u8> {
        let mut dictionaries = DictionaryTracker::new(true);
        IpcSchemaEncoder::new()
            .with_dictionary_tracker(&mut dictionaries)
            .schema_to_fb(schema)
            .finished_data()
            .to_vec()
    }

    #[test]
    fn multiscale_arrow_schema_shape_rejects_extra_fields_and_field_dictionaries() {
        let extra = Schema::new(vec![
            Field::new("patch_id", DataType::Utf8, false),
            Field::new("origin_x_px", DataType::Int64, false),
            Field::new("origin_y_px", DataType::Int64, false),
            Field::new("extra", DataType::Int64, false),
        ]);
        let extra_bytes = encoded_schema(&extra);
        assert!(matches!(
            validate_schema_shape(
                root_as_schema(&extra_bytes).expect("extra-field schema"),
                SpatialArrowProfile::Footprint,
            ),
            Err(ColumnarError::Arrow {
                reason: ArrowIpcFailure::InvalidSchema,
            })
        ));

        let dictionary = Schema::new(vec![
            Field::new(
                "patch_id",
                DataType::Dictionary(Box::new(DataType::Int32), Box::new(DataType::Utf8)),
                false,
            ),
            Field::new("origin_x_px", DataType::Int64, false),
            Field::new("origin_y_px", DataType::Int64, false),
        ]);
        let dictionary_bytes = encoded_schema(&dictionary);
        assert!(matches!(
            validate_schema_shape(
                root_as_schema(&dictionary_bytes).expect("dictionary schema"),
                SpatialArrowProfile::Footprint,
            ),
            Err(ColumnarError::Arrow {
                reason: ArrowIpcFailure::InvalidSchema,
            })
        ));
    }

    #[test]
    fn multiscale_arrow_schema_shape_rejects_declared_features() {
        let mut builder = FlatBufferBuilder::new();
        let empty_fields =
            builder.create_vector::<flatbuffers::WIPOffset<arrow_ipc::Field<'_>>>(&[]);
        let features = builder.create_vector(&[Feature::COMPRESSED_BODY]);
        let schema = FlatSchema::create(
            &mut builder,
            &SchemaArgs {
                endianness: Endianness::Little,
                fields: Some(empty_fields),
                custom_metadata: None,
                features: Some(features),
            },
        );
        builder.finish(schema, None);
        assert!(matches!(
            validate_schema_shape(
                root_as_schema(builder.finished_data()).expect("feature schema"),
                SpatialArrowProfile::Footprint,
            ),
            Err(ColumnarError::Arrow {
                reason: ArrowIpcFailure::InvalidSchema,
            })
        ));
    }
}
