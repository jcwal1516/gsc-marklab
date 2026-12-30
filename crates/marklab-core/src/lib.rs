#![forbid(unsafe_code)]
//! Identity types for Marklab analysis bundles, deterministic simulation-seed derivation,
//! rounding bounds for tail counts, and the [`backend`] contracts that bind Python worker
//! results to their environment.

pub mod backend;

mod coordinate_identity;
mod enclosure;
mod identity;
pub mod vocabulary;

pub use coordinate_identity::{
    CoordinateFrameId, CoordinateIdentityError, CoordinateIdentityKind, TransformId, UncertaintyId,
};

pub use enclosure::Enclosure;
pub use identity::{
    is_valid_identifier, BlockId, CellId, CoreId, HierarchyId, HierarchyKind, IdentityError,
    PatchId, PatientId, RegionId, SectionId, SiteId, SlideId, SpecimenId, TimepointId,
    IDENTIFIER_RULE,
};

/// Derive a 256-bit simulation seed from the namespace followed by the seed's little-endian bytes.
///
/// The namespace bytes, including any trailing NUL, are part of the deterministic contract.
pub fn derive_simulation_seed(namespace: &[u8], seed: u64) -> [u8; 32] {
    use sha2::{Digest, Sha256};

    let mut hash = Sha256::new();
    hash.update(namespace);
    hash.update(seed.to_le_bytes());
    hash.finalize().into()
}

/// Derived seeds are part of the result contract, and each random stream needs its own namespace.
pub fn derive_seed_in_namespace(base_seed: u64, namespace: u64, replicate: usize) -> u64 {
    splitmix64(splitmix64(base_seed ^ namespace) ^ replicate as u64)
}

/// SplitMix64 output for the generator state `value`, taken before its increment.
#[inline]
pub fn splitmix64(value: u64) -> u64 {
    let mut mixed = value.wrapping_add(0x9e37_79b9_7f4a_7c15);
    mixed = (mixed ^ (mixed >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    mixed = (mixed ^ (mixed >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    mixed ^ (mixed >> 31)
}

/// Map the high 53 bits of a generator word to `[0, 1)`.
#[inline]
pub fn unit_interval(word: u64) -> f64 {
    (word >> 11) as f64 * (1.0 / ((1_u64 << 53) as f64))
}

#[cfg(test)]
mod tests {
    use super::splitmix64;

    #[test]
    fn splitmix64_matches_the_published_reference_sequence() {
        let mut state = 1_234_567_u64;
        for expected in [
            6_457_827_717_110_365_317,
            3_203_168_211_198_807_973,
            9_817_491_932_198_370_423,
            4_593_380_528_125_082_431,
            16_408_922_859_458_223_821,
        ] {
            assert_eq!(splitmix64(state), expected);
            state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        }
    }
}
