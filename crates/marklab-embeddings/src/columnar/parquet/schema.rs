use crate::columnar::parquet::format::{
    ColumnOrder, ConvertedType, FieldRepetitionType, LogicalType, SchemaElement, Type,
};

/// Whether each leaf column has an order that Marklab's writer produces: the order its type
/// defines, or, for `FLOAT` and `DOUBLE` columns, the IEEE 754 total order that parquet 60 writes
/// where parquet 56 wrote the type-defined order.
pub(super) fn has_writer_column_orders(schema: &[SchemaElement], orders: &[ColumnOrder]) -> bool {
    let leaves = schema.iter().filter_map(|element| element.type_);
    leaves.clone().count() == orders.len()
        && leaves.zip(orders).all(|(leaf, order)| match order {
            ColumnOrder::TYPEORDER(_) => true,
            ColumnOrder::IEEE754TOTALORDER(_) => matches!(leaf, Type::FLOAT | Type::DOUBLE),
        })
}

/// Whether `schema` is the embedding-table schema under `root`: a required UTF-8 `id_column`, a
/// required list of required single-precision `element` values, and a required UTF-8
/// `embedding_status`.
pub(super) fn is_embedding_schema(schema: &[SchemaElement], root: &str, id_column: &str) -> bool {
    schema.len() == 6
        && is_group(&schema[0], root, None, 3, None, false)
        && is_required_utf8(&schema[1], id_column)
        && is_group(
            &schema[2],
            "embedding",
            Some(FieldRepetitionType::REQUIRED),
            1,
            Some(ConvertedType::LIST),
            true,
        )
        && is_group(
            &schema[3],
            "list",
            Some(FieldRepetitionType::REPEATED),
            1,
            None,
            false,
        )
        && is_f32_element(&schema[4])
        && is_required_utf8(&schema[5], "embedding_status")
}

fn is_f32_element(element: &SchemaElement) -> bool {
    element.type_ == Some(Type::FLOAT)
        && element.type_length.is_none()
        && element.repetition_type == Some(FieldRepetitionType::REQUIRED)
        && element.name == "element"
        && element.num_children.is_none()
        && element.converted_type.is_none()
        && element.scale.is_none()
        && element.precision.is_none()
        && element.field_id.is_none()
        && element.logical_type.is_none()
}

/// Whether `element` is a group named `name` with `children` children, the given repetition and
/// converted type, and the `LIST` logical type when `list` is set (no logical type otherwise).
fn is_group(
    element: &SchemaElement,
    name: &str,
    repetition: Option<FieldRepetitionType>,
    children: i32,
    converted: Option<ConvertedType>,
    list: bool,
) -> bool {
    element.type_.is_none()
        && element.type_length.is_none()
        && element.repetition_type == repetition
        && element.name == name
        && element.num_children == Some(children)
        && element.converted_type == converted
        && element.scale.is_none()
        && element.precision.is_none()
        && element.field_id.is_none()
        && if list {
            matches!(element.logical_type, Some(LogicalType::LIST(_)))
        } else {
            element.logical_type.is_none()
        }
}

pub(super) fn is_required_utf8(element: &SchemaElement, name: &str) -> bool {
    element.type_ == Some(Type::BYTE_ARRAY)
        && element.type_length.is_none()
        && element.repetition_type == Some(FieldRepetitionType::REQUIRED)
        && element.name == name
        && element.num_children.is_none()
        && element.converted_type == Some(ConvertedType::UTF8)
        && element.scale.is_none()
        && element.precision.is_none()
        && element.field_id.is_none()
        && matches!(element.logical_type, Some(LogicalType::STRING(_)))
}

pub(super) fn is_flat_group(element: &SchemaElement, name: &str, children: i32) -> bool {
    element.type_.is_none()
        && element.type_length.is_none()
        && element.repetition_type.is_none()
        && element.name == name
        && element.num_children == Some(children)
        && element.converted_type.is_none()
        && element.scale.is_none()
        && element.precision.is_none()
        && element.field_id.is_none()
        && element.logical_type.is_none()
}

pub(super) fn is_unsigned_u64(
    element: &SchemaElement,
    name: &str,
    repetition: FieldRepetitionType,
) -> bool {
    element.type_ == Some(Type::INT64)
        && element.type_length.is_none()
        && element.repetition_type == Some(repetition)
        && element.name == name
        && element.num_children.is_none()
        && element.converted_type == Some(ConvertedType::UINT_64)
        && element.scale.is_none()
        && element.precision.is_none()
        && element.field_id.is_none()
        && matches!(
            element.logical_type,
            Some(LogicalType::INTEGER(ref integer))
                if integer.bit_width == 64 && !integer.is_signed
        )
}

pub(super) fn is_required_i64(element: &SchemaElement, name: &str) -> bool {
    element.type_ == Some(Type::INT64)
        && element.type_length.is_none()
        && element.repetition_type == Some(FieldRepetitionType::REQUIRED)
        && element.name == name
        && element.num_children.is_none()
        && element.converted_type.is_none()
        && element.scale.is_none()
        && element.precision.is_none()
        && element.field_id.is_none()
        && element.logical_type.is_none()
}
