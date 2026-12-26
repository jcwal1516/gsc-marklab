use marklab_project::ContentDigest;

/// Typed fields for `ContentDigest::from_framed`. The domain, field order and encodings are
/// cache identity: counts are big-endian `u128`, floats are big-endian IEEE bits.
pub(crate) struct DigestFields(Vec<Vec<u8>>);

impl DigestFields {
    pub(crate) fn new(domain: &[u8]) -> Self {
        Self(vec![domain.to_vec()])
    }

    pub(crate) fn bytes(mut self, value: &[u8]) -> Self {
        self.0.push(value.to_vec());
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

    pub(crate) fn float(self, value: f64) -> Self {
        self.bytes(&value.to_bits().to_be_bytes())
    }

    pub(crate) fn floats(self, values: &[f64]) -> Self {
        values.iter().copied().fold(self, Self::float)
    }

    pub(crate) fn finish(self) -> ContentDigest {
        ContentDigest::from_framed(self.0.iter().map(Vec::as_slice))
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
            b"level",
        ]);
        let actual = DigestFields::new(b"domain")
            .count(258)
            .floats(&[1.5])
            .seed(7)
            .bytes(b"level")
            .finish();
        assert_eq!(actual, expected);
    }
}
