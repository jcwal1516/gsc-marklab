use std::io::{self, Write};

pub(crate) mod alloc;
pub(crate) mod digest;
pub(crate) mod finite;
pub(crate) mod matrix;
pub(crate) mod seeds;
pub(crate) mod stats;

/// Translation cache keys bind the geo version because polygon overlap determines the
/// correction.
pub(crate) const GEO_IDENTITY: &str = "geo=0.33.1";

pub(crate) fn bounded_label(value: &str) -> bool {
    marklab_core::is_valid_identifier(value)
}

pub(crate) fn identifier_error(subject: impl std::fmt::Display) -> String {
    format!("{subject} {}", marklab_core::IDENTIFIER_RULE)
}

pub(crate) fn bounded_label_within(value: &str, maximum_bytes: usize) -> bool {
    !value.is_empty()
        && value.len() <= maximum_bytes
        && value.trim() == value
        && !value.chars().any(char::is_control)
}

/// Code of a categorical level: its position in the declared level order.
pub(crate) fn level_code(levels: &[String], requested: &str) -> Option<u32> {
    let position = levels.iter().position(|level| level == requested)?;
    u32::try_from(position).ok()
}

/// Write one field behind its big-endian `u128` byte length, as `ContentDigest::from_framed` does.
pub(crate) fn write_framed(writer: &mut impl Write, bytes: &[u8]) -> io::Result<()> {
    writer.write_all(&(bytes.len() as u128).to_be_bytes())?;
    writer.write_all(bytes)
}

#[cfg(test)]
pub(crate) fn test_pattern_meta(case_id: &str) -> crate::data::PatternMeta {
    crate::data::PatternMeta {
        case_id: case_id.into(),
        timepoint: "post".into(),
        protein: "MSH6".into(),
        slide_id: None,
        section_id: None,
        stain_batch: None,
        block_id: None,
        region_id: None,
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn geo_identity_matches_the_locked_geo_release() {
        let lock = include_str!(concat!(env!("CARGO_MANIFEST_DIR"), "/Cargo.lock"));
        let locked = lock
            .split("[[package]]")
            .find(|entry| entry.contains("\nname = \"geo\"\n"))
            .and_then(|entry| {
                entry
                    .lines()
                    .find_map(|line| line.strip_prefix("version = "))
            })
            .expect("geo is locked");

        assert_eq!(
            super::GEO_IDENTITY,
            format!("geo={}", locked.trim_matches('"'))
        );
    }
}
