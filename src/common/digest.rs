use marklab_project::{ContentDigest, ContentDigestWriter};

use super::write_framed;

/// Typed fields framed as `ContentDigest::from_framed` does, hashed as they arrive. The domain,
/// field order and encodings are cache identity: counts are big-endian `u128`, floats are
/// big-endian IEEE bits.
pub(crate) struct DigestFields(ContentDigestWriter);

impl DigestFields {
    pub(crate) fn new(domain: &[u8]) -> Self {
        Self(ContentDigest::builder()).bytes(domain)
    }

    pub(crate) fn bytes(mut self, value: &[u8]) -> Self {
        write_framed(&mut self.0, value).expect("fewer than 2^64 digest bytes");
        self
    }

    pub(crate) fn count(self, value: usize) -> Self {
        self.bytes(&(value as u128).to_be_bytes())
    }

    pub(crate) fn counts(self, values: impl IntoIterator<Item = usize>) -> Self {
        values.into_iter().fold(self, Self::count)
    }

    pub(crate) fn seed(self, value: u64) -> Self {
        self.bytes(&value.to_be_bytes())
    }

    /// Both row indices share one field.
    pub(crate) fn edge(self, left: u64, right: u64) -> Self {
        self.bytes(&((u128::from(left) << 64) | u128::from(right)).to_be_bytes())
    }

    pub(crate) fn float(self, value: f64) -> Self {
        self.bytes(&value.to_bits().to_be_bytes())
    }

    pub(crate) fn floats(self, values: &[f64]) -> Self {
        values.iter().copied().fold(self, Self::float)
    }

    pub(crate) fn finish(self) -> ContentDigest {
        self.0.finish().0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn typed_fields_match_their_documented_framing() {
        let expected = ContentDigest::from_framed([
            b"domain".as_slice(),
            &[0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 2],
            &[0x3f, 0xf8, 0, 0, 0, 0, 0, 0],
            &[0, 0, 0, 0, 0, 0, 0, 7],
            b"",
            &[0, 0, 0, 0, 0, 0, 0, 3, 0, 0, 0, 0, 0, 0, 2, 1],
            &[b'x'; 200],
        ]);
        let actual = DigestFields::new(b"domain")
            .count(258)
            .floats(&[1.5])
            .seed(7)
            .bytes(b"")
            .edge(3, 513)
            .bytes(&[b'x'; 200])
            .finish();
        assert_eq!(actual, expected);
    }
}
