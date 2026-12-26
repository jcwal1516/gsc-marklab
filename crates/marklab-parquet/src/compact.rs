use std::io::{Cursor, Read};

use thrift::{
    protocol::{
        TCompactOutputProtocol, TFieldIdentifier, TInputProtocol, TListIdentifier, TMapIdentifier,
        TMessageIdentifier, TSetIdentifier, TStructIdentifier, TType,
    },
    Error, ProtocolError, ProtocolErrorKind,
};

use crate::{
    bits::{from_zigzag, mask, read_varint},
    format::TSerializable,
};

/// Deepest nesting accepted in files from other writers.
const MAXIMUM_DEPTH: usize = 64;
/// Most elements in one collection of a file from another writer. The generated types allocate
/// a collection before they read it.
const MAXIMUM_COLLECTION_ELEMENTS: usize = 1 << 20;

#[derive(Clone, Copy)]
pub struct CompactLimits {
    pub maximum_depth: usize,
    /// Fields over the whole input.
    pub maximum_fields: usize,
    pub maximum_collection_elements: usize,
    pub maximum_total_elements: usize,
    pub maximum_string_bytes: usize,
    pub maximum_total_string_bytes: usize,
}

struct StructState {
    previous_field_id: i16,
}

/// Compact-Thrift input that rejects untrusted sizes before any generated allocation.
pub struct BoundedCompactProtocol<'a> {
    input: Cursor<&'a [u8]>,
    limits: CompactLimits,
    strict: bool,
    structs: Vec<StructState>,
    pending_bool: Option<bool>,
    observed_fields: usize,
    observed_elements: usize,
    observed_string_bytes: usize,
}

impl<'a> BoundedCompactProtocol<'a> {
    /// Reads one exact encoding: unknown fields, unordered fields and padded integers are errors.
    pub fn new(bytes: &'a [u8], limits: CompactLimits) -> Self {
        Self::with_strictness(bytes, limits, true)
    }

    /// Reads metadata from any writer, skipping fields this version of the format does not know.
    ///
    /// Every element takes at least one byte, so the input length bounds the aggregate sizes.
    pub(crate) fn permissive(bytes: &'a [u8]) -> Self {
        let limits = CompactLimits {
            maximum_depth: MAXIMUM_DEPTH,
            maximum_fields: bytes.len(),
            maximum_collection_elements: bytes.len().min(MAXIMUM_COLLECTION_ELEMENTS),
            maximum_total_elements: bytes.len(),
            maximum_string_bytes: bytes.len(),
            maximum_total_string_bytes: bytes.len(),
        };
        Self::with_strictness(bytes, limits, false)
    }

    fn with_strictness(bytes: &'a [u8], limits: CompactLimits, strict: bool) -> Self {
        Self {
            input: Cursor::new(bytes),
            limits,
            strict,
            structs: Vec::new(),
            pending_bool: None,
            observed_fields: 0,
            observed_elements: 0,
            observed_string_bytes: 0,
        }
    }

    pub fn consumed_bytes(&self) -> thrift::Result<usize> {
        usize::try_from(self.input.position())
            .map_err(|_| protocol_error(ProtocolErrorKind::SizeLimit))
    }

    fn read_raw_byte(&mut self) -> thrift::Result<u8> {
        let mut byte = [0_u8; 1];
        self.input.read_exact(&mut byte).map_err(Error::from)?;
        Ok(byte[0])
    }

    fn read_varint(&mut self, width: u32) -> thrift::Result<u64> {
        let invalid = || protocol_error(ProtocolErrorKind::InvalidData);
        let bytes = *self.input.get_ref();
        let start = self.consumed_bytes()?;
        let mut end = start;
        let value = read_varint(bytes, &mut end).map_err(|_| invalid())?;
        let padded = end - start > 1 && bytes[end - 1] == 0;
        if value > mask(width) || (self.strict && padded) {
            return Err(invalid());
        }
        self.input.set_position(end as u64);
        Ok(value)
    }

    fn read_zigzag(&mut self, width: u32) -> thrift::Result<i64> {
        self.read_varint(width).map(from_zigzag)
    }

    fn read_collection_header(&mut self) -> thrift::Result<(TType, i32)> {
        let header = self.read_raw_byte()?;
        let element_type = collection_type(header & 0x0f)?;
        let short_count = usize::from(header >> 4);
        let count = if short_count == 15 {
            usize::try_from(self.read_varint(32)?)
                .map_err(|_| protocol_error(ProtocolErrorKind::SizeLimit))?
        } else {
            short_count
        };
        self.charge_elements(count)?;
        Ok((
            element_type,
            i32::try_from(count).map_err(|_| protocol_error(ProtocolErrorKind::SizeLimit))?,
        ))
    }

    fn charge_elements(&mut self, count: usize) -> thrift::Result<()> {
        if count > self.limits.maximum_collection_elements {
            return Err(protocol_error(ProtocolErrorKind::SizeLimit));
        }
        self.observed_elements = self
            .observed_elements
            .checked_add(count)
            .ok_or_else(|| protocol_error(ProtocolErrorKind::SizeLimit))?;
        if self.observed_elements > self.limits.maximum_total_elements {
            return Err(protocol_error(ProtocolErrorKind::SizeLimit));
        }
        Ok(())
    }
}

pub(crate) fn to_compact<T: TSerializable>(value: &T) -> thrift::Result<Vec<u8>> {
    let mut bytes = Vec::new();
    {
        let mut protocol = TCompactOutputProtocol::new(&mut bytes);
        value.write_to_out_protocol(&mut protocol)?;
    }
    Ok(bytes)
}

pub fn is_canonical_compact<T: TSerializable>(value: &T, bytes: &[u8]) -> thrift::Result<bool> {
    Ok(to_compact(value)? == bytes)
}

impl TInputProtocol for BoundedCompactProtocol<'_> {
    fn read_message_begin(&mut self) -> thrift::Result<TMessageIdentifier> {
        Err(protocol_error(ProtocolErrorKind::NotImplemented))
    }

    fn read_message_end(&mut self) -> thrift::Result<()> {
        Err(protocol_error(ProtocolErrorKind::NotImplemented))
    }

    fn read_struct_begin(&mut self) -> thrift::Result<Option<TStructIdentifier>> {
        if self.structs.len() >= self.limits.maximum_depth {
            return Err(protocol_error(ProtocolErrorKind::DepthLimit));
        }
        self.structs.push(StructState {
            previous_field_id: 0,
        });
        Ok(None)
    }

    fn read_struct_end(&mut self) -> thrift::Result<()> {
        self.structs
            .pop()
            .ok_or_else(|| protocol_error(ProtocolErrorKind::InvalidData))?;
        Ok(())
    }

    fn read_field_begin(&mut self) -> thrift::Result<TFieldIdentifier> {
        let header = self.read_raw_byte()?;
        let compact_type = header & 0x0f;
        let field_type = compact_type_to_type(compact_type)?;
        if field_type == TType::Stop {
            return Ok(
                TFieldIdentifier::new::<Option<String>, String, Option<i16>>(
                    None,
                    TType::Stop,
                    None,
                ),
            );
        }
        self.observed_fields = self
            .observed_fields
            .checked_add(1)
            .ok_or_else(|| protocol_error(ProtocolErrorKind::SizeLimit))?;
        if self.observed_fields > self.limits.maximum_fields {
            return Err(protocol_error(ProtocolErrorKind::SizeLimit));
        }
        self.pending_bool = match compact_type {
            1 => Some(true),
            2 => Some(false),
            _ => None,
        };
        let delta = i16::from(header >> 4);
        let previous = self
            .structs
            .last()
            .ok_or_else(|| protocol_error(ProtocolErrorKind::InvalidData))?
            .previous_field_id;
        let field_id = if delta == 0 {
            self.read_i16()?
        } else {
            previous
                .checked_add(delta)
                .ok_or_else(|| protocol_error(ProtocolErrorKind::InvalidData))?
        };
        if field_id <= 0 || (self.strict && field_id <= previous) {
            return Err(protocol_error(ProtocolErrorKind::InvalidData));
        }
        self.structs
            .last_mut()
            .ok_or_else(|| protocol_error(ProtocolErrorKind::InvalidData))?
            .previous_field_id = field_id;
        Ok(
            TFieldIdentifier::new::<Option<String>, String, Option<i16>>(
                None,
                field_type,
                Some(field_id),
            ),
        )
    }

    fn read_field_end(&mut self) -> thrift::Result<()> {
        Ok(())
    }

    fn read_bool(&mut self) -> thrift::Result<bool> {
        if let Some(value) = self.pending_bool.take() {
            return Ok(value);
        }
        match self.read_raw_byte()? {
            1 => Ok(true),
            2 => Ok(false),
            _ => Err(protocol_error(ProtocolErrorKind::InvalidData)),
        }
    }

    fn read_bytes(&mut self) -> thrift::Result<Vec<u8>> {
        let length = usize::try_from(self.read_varint(32)?)
            .map_err(|_| protocol_error(ProtocolErrorKind::SizeLimit))?;
        if length > self.limits.maximum_string_bytes {
            return Err(protocol_error(ProtocolErrorKind::SizeLimit));
        }
        self.observed_string_bytes = self
            .observed_string_bytes
            .checked_add(length)
            .ok_or_else(|| protocol_error(ProtocolErrorKind::SizeLimit))?;
        if self.observed_string_bytes > self.limits.maximum_total_string_bytes {
            return Err(protocol_error(ProtocolErrorKind::SizeLimit));
        }
        let mut bytes = Vec::new();
        bytes
            .try_reserve_exact(length)
            .map_err(|_| protocol_error(ProtocolErrorKind::SizeLimit))?;
        bytes.resize(length, 0);
        self.input.read_exact(&mut bytes).map_err(Error::from)?;
        Ok(bytes)
    }

    fn read_i8(&mut self) -> thrift::Result<i8> {
        Ok(self.read_raw_byte()? as i8)
    }

    fn read_i16(&mut self) -> thrift::Result<i16> {
        i16::try_from(self.read_zigzag(16)?)
            .map_err(|_| protocol_error(ProtocolErrorKind::InvalidData))
    }

    fn read_i32(&mut self) -> thrift::Result<i32> {
        i32::try_from(self.read_zigzag(32)?)
            .map_err(|_| protocol_error(ProtocolErrorKind::InvalidData))
    }

    fn read_i64(&mut self) -> thrift::Result<i64> {
        self.read_zigzag(64)
    }

    fn read_double(&mut self) -> thrift::Result<f64> {
        let mut bytes = [0_u8; 8];
        self.input.read_exact(&mut bytes).map_err(Error::from)?;
        Ok(f64::from_le_bytes(bytes))
    }

    // The supported Parquet metadata schema has no Thrift UUID fields.
    fn read_uuid(&mut self) -> thrift::Result<uuid::Uuid> {
        Err(protocol_error(ProtocolErrorKind::InvalidData))
    }

    fn read_string(&mut self) -> thrift::Result<String> {
        String::from_utf8(self.read_bytes()?)
            .map_err(|_| protocol_error(ProtocolErrorKind::InvalidData))
    }

    fn read_list_begin(&mut self) -> thrift::Result<TListIdentifier> {
        let (element_type, count) = self.read_collection_header()?;
        Ok(TListIdentifier::new(element_type, count))
    }

    fn read_list_end(&mut self) -> thrift::Result<()> {
        Ok(())
    }

    fn read_set_begin(&mut self) -> thrift::Result<TSetIdentifier> {
        let (element_type, count) = self.read_collection_header()?;
        Ok(TSetIdentifier::new(element_type, count))
    }

    fn read_set_end(&mut self) -> thrift::Result<()> {
        Ok(())
    }

    fn read_map_begin(&mut self) -> thrift::Result<TMapIdentifier> {
        let count = usize::try_from(self.read_varint(32)?)
            .map_err(|_| protocol_error(ProtocolErrorKind::SizeLimit))?;
        self.charge_elements(count)?;
        let count =
            i32::try_from(count).map_err(|_| protocol_error(ProtocolErrorKind::SizeLimit))?;
        if count == 0 {
            return Ok(TMapIdentifier::new(None, None, 0));
        }
        let types = self.read_raw_byte()?;
        Ok(TMapIdentifier::new(
            Some(collection_type(types >> 4)?),
            Some(collection_type(types & 0x0f)?),
            count,
        ))
    }

    fn read_map_end(&mut self) -> thrift::Result<()> {
        Ok(())
    }

    fn read_byte(&mut self) -> thrift::Result<u8> {
        self.read_raw_byte()
    }

    fn skip(&mut self, field_type: TType) -> thrift::Result<()> {
        if self.strict {
            return Err(protocol_error(ProtocolErrorKind::InvalidData));
        }
        self.skip_till_depth(field_type, MAXIMUM_DEPTH as i8)
    }
}

fn compact_type_to_type(value: u8) -> thrift::Result<TType> {
    match value {
        0 => Ok(TType::Stop),
        1 | 2 => Ok(TType::Bool),
        3 => Ok(TType::I08),
        4 => Ok(TType::I16),
        5 => Ok(TType::I32),
        6 => Ok(TType::I64),
        7 => Ok(TType::Double),
        8 => Ok(TType::String),
        9 => Ok(TType::List),
        10 => Ok(TType::Set),
        11 => Ok(TType::Map),
        12 => Ok(TType::Struct),
        _ => Err(protocol_error(ProtocolErrorKind::InvalidData)),
    }
}

fn collection_type(value: u8) -> thrift::Result<TType> {
    if value == 1 {
        Ok(TType::Bool)
    } else {
        compact_type_to_type(value)
    }
}

fn protocol_error(kind: ProtocolErrorKind) -> Error {
    Error::Protocol(ProtocolError {
        kind,
        message: "bounded compact-Thrift input rejected".to_owned(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn limits() -> CompactLimits {
        CompactLimits {
            maximum_depth: 2,
            maximum_fields: 4,
            maximum_collection_elements: 4,
            maximum_total_elements: 6,
            maximum_string_bytes: 4,
            maximum_total_string_bytes: 6,
        }
    }

    #[test]
    fn rejects_truncated_nonminimal_and_overflowing_varints() {
        for bytes in [&[0x80][..], &[0x84, 0x00], &[0xff, 0xff, 0xff, 0xff, 0x10]] {
            let mut protocol = BoundedCompactProtocol::new(bytes, limits());
            assert!(protocol.read_i32().is_err(), "accepted {bytes:?}");
        }
    }

    #[test]
    fn rejects_per_value_and_aggregate_string_limits_before_allocation() {
        let mut too_large = BoundedCompactProtocol::new(&[5], limits());
        assert!(too_large.read_bytes().is_err());

        let bytes = [4, b'a', b'b', b'c', b'd', 3, b'e', b'f', b'g'];
        let mut aggregate = BoundedCompactProtocol::new(&bytes, limits());
        assert_eq!(aggregate.read_bytes().expect("first string"), b"abcd");
        assert!(aggregate.read_bytes().is_err());
    }

    #[test]
    fn rejects_giant_collections_duplicate_fields_depth_and_skip() {
        let mut collection = BoundedCompactProtocol::new(&[0xf5, 5], limits());
        assert!(collection.read_list_begin().is_err());

        let mut duplicate = BoundedCompactProtocol::new(&[0x15, 0x00, 0x05, 0x02], limits());
        duplicate.read_struct_begin().expect("root struct");
        assert_eq!(duplicate.read_field_begin().expect("field").id, Some(1));
        assert_eq!(duplicate.read_i32().expect("value"), 0);
        assert!(duplicate.read_field_begin().is_err());

        let mut depth = BoundedCompactProtocol::new(
            &[],
            CompactLimits {
                maximum_depth: 1,
                ..limits()
            },
        );
        depth.read_struct_begin().expect("root struct");
        assert!(depth.read_struct_begin().is_err());

        let mut skipped = BoundedCompactProtocol::new(&[], limits());
        assert!(skipped.skip(TType::String).is_err());

        let mut uuid = BoundedCompactProtocol::new(&[0x1d; 17], limits());
        uuid.read_struct_begin().expect("root struct");
        assert!(uuid.read_field_begin().is_err());
        assert!(uuid.read_uuid().is_err());
    }

    #[test]
    fn permissive_input_skips_unknown_fields_but_keeps_size_limits() {
        // Field 1: i32 7 with a padded varint. Field 2: struct { 1: "ab", 2: [i32 1, i32 2] }.
        // Field 3: map { "k": true }. Field 4: i32 5.
        let bytes = [
            0x15, 0x8e, 0x00, 0x1c, 0x18, 2, b'a', b'b', 0x19, 0x25, 2, 4, 0x00, 0x1b, 1, 0x81, 1,
            b'k', 1, 0x15, 10, 0x00,
        ];
        let mut protocol = BoundedCompactProtocol::permissive(&bytes);
        protocol.read_struct_begin().expect("root struct");
        assert_eq!(protocol.read_field_begin().expect("field").id, Some(1));
        assert_eq!(protocol.read_i32().expect("padded value"), 7);
        for id in [2, 3] {
            let field = protocol.read_field_begin().expect("unknown field");
            assert_eq!(field.id, Some(id));
            protocol.skip(field.field_type).expect("skipped field");
        }
        assert_eq!(protocol.read_field_begin().expect("field").id, Some(4));
        assert_eq!(protocol.read_i32().expect("value"), 5);
        assert_eq!(
            protocol.read_field_begin().expect("stop").field_type,
            TType::Stop
        );
        assert_eq!(protocol.consumed_bytes().expect("position"), bytes.len());

        // A list that declares more elements than there are bytes left to hold them.
        let mut oversized = BoundedCompactProtocol::permissive(&[0xf5, 0xff, 0x7f]);
        assert!(oversized.read_list_begin().is_err());
        let mut long_string = BoundedCompactProtocol::permissive(&[0x7f, b'a']);
        assert!(long_string.read_bytes().is_err());
    }
}
