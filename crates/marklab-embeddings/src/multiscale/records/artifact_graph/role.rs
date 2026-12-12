//! Translate the shared record and reader checks into each graph's public errors.
#[cfg(feature = "parquet")]
use super::{
    cell_patch, patch_region, CellPatchInputArtifactGraphError, CellPatchInputArtifactRole,
    PatchRegionInputArtifactGraphError, PatchRegionInputArtifactRole,
};
use super::{
    record::{self, Profile},
    MultiscaleEmbeddingArtifactGraphError, MultiscaleEmbeddingArtifactRole,
};
use crate::ArtifactAvailabilityFailure;

pub(super) enum Failure {
    MissingRecord,
    SchemaMismatch,
    SemanticMetadataMismatch,
    ContentKindMismatch,
    TableManifestMismatch,
    UnexpectedTableManifest,
    DependencyMismatch,
    PayloadIdentityMismatch,
    Unavailable(ArtifactAvailabilityFailure),
}

pub(super) trait GraphRole: Copy {
    type Error;
    #[cfg(feature = "parquet")]
    const ALIAS: Self::Error;

    fn profile(self) -> Profile;
    fn error(self, failure: Failure) -> Self::Error;
}

// Only the general graph distinguishes multiple table roles in its manifest error.
macro_rules! graph_role {
    ($role:ident, $error:ident, $profile:path, $value:ident => $manifest:expr) => {
        impl GraphRole for $role {
            type Error = $error;
            #[cfg(feature = "parquet")]
            const ALIAS: Self::Error = $error::RoleAlias;

            fn profile(self) -> Profile {
                $profile(self)
            }

            fn error(self, failure: Failure) -> Self::Error {
                let $value = self;
                match failure {
                    Failure::MissingRecord => $error::MissingRecord { role: self },
                    Failure::SchemaMismatch => $error::SchemaMismatch { role: self },
                    Failure::SemanticMetadataMismatch => {
                        $error::SemanticMetadataMismatch { role: self }
                    }
                    Failure::ContentKindMismatch => $error::ContentKindMismatch { role: self },
                    Failure::TableManifestMismatch => $manifest,
                    Failure::UnexpectedTableManifest => {
                        $error::UnexpectedTableManifest { role: self }
                    }
                    Failure::DependencyMismatch => $error::DependencyMismatch { role: self },
                    Failure::PayloadIdentityMismatch => {
                        $error::PayloadIdentityMismatch { role: self }
                    }
                    Failure::Unavailable(reason) => $error::Unavailable { role: self, reason },
                }
            }
        }
    };
}

graph_role!(
    MultiscaleEmbeddingArtifactRole, MultiscaleEmbeddingArtifactGraphError, record::profile,
    role => MultiscaleEmbeddingArtifactGraphError::TableManifestMismatch { role }
);
#[cfg(feature = "parquet")]
graph_role!(
    CellPatchInputArtifactRole, CellPatchInputArtifactGraphError, cell_patch::profile,
    _role => CellPatchInputArtifactGraphError::TableManifestMismatch
);
#[cfg(feature = "parquet")]
graph_role!(
    PatchRegionInputArtifactRole, PatchRegionInputArtifactGraphError, patch_region::profile,
    _role => PatchRegionInputArtifactGraphError::TableManifestMismatch
);
