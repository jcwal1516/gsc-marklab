pub(crate) mod alloc;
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
