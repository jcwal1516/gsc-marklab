use marklab_project::{ArtifactReadSeek, ContentDigest};

use super::{
    EmbeddingNpyMatrix, EmbeddingNpySummary, NpyVersion, SourceBundleBudgets, SourceBundleError,
    CELLVIT_DIMENSION,
};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CellVitNpySummary(pub(super) EmbeddingNpySummary);

impl CellVitNpySummary {
    pub fn from_reader(
        reader: &mut dyn ArtifactReadSeek,
        budgets: SourceBundleBudgets,
    ) -> Result<Self, SourceBundleError> {
        super::visit_reader(reader, budgets, &mut |_row, _column, _value| Ok(()))
    }

    pub fn version(self) -> NpyVersion {
        self.0.version()
    }
    pub fn row_count(self) -> u64 {
        self.0.row_count()
    }
    pub fn dimension(self) -> u32 {
        self.0.dimension()
    }
    pub fn present_count(self) -> u64 {
        self.0.present_count()
    }
    pub fn encoded_byte_len(self) -> u64 {
        self.0.encoded_byte_len()
    }
    pub fn content_digest(self) -> ContentDigest {
        self.0.content_digest()
    }
}

#[derive(Clone, Copy, Debug)]
pub struct CellVitNpyMatrix<'a>(EmbeddingNpyMatrix<'a>);

impl<'a> CellVitNpyMatrix<'a> {
    pub fn from_bytes(
        bytes: &'a [u8],
        budgets: SourceBundleBudgets,
    ) -> Result<Self, SourceBundleError> {
        EmbeddingNpyMatrix::from_bytes_with_dimension(bytes, budgets, Some(CELLVIT_DIMENSION))
            .map(Self)
    }
    pub fn row_count(self) -> u64 {
        self.0.row_count()
    }
    pub fn dimension(self) -> u32 {
        self.0.dimension()
    }
    pub fn summary(self) -> CellVitNpySummary {
        CellVitNpySummary(self.0.summary())
    }
    /// Decode one finite component without an aligned typed cast.
    pub fn value(self, row: u64, column: u32) -> Result<f32, SourceBundleError> {
        self.0.value(row, column)
    }
}
