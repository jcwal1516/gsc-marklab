pub(crate) mod alloc;
pub(crate) mod finite;
pub(crate) mod matrix;
pub(crate) mod seeds;
pub(crate) mod stats;

/// Locked `geo` release whose polygon overlap defines translation edge correction.
///
/// It is part of translation cache identities so a `geo` upgrade cannot reuse old results.
pub(crate) const GEO_IDENTITY: &str = "geo=0.33.1";

/// Whether `value` is a declared identifier, name or provenance text a recipe may carry:
/// nonempty, at most 256 UTF-8 bytes, without surrounding whitespace or control characters.
pub(crate) fn bounded_label(value: &str) -> bool {
    bounded_label_within(value, 256)
}

/// [`bounded_label`] with a caller-chosen byte ceiling.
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
