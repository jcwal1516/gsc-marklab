use std::convert::Infallible;

use marklab_project::{
    ArtifactCatalog, ArtifactId, ArtifactReadSeek, ArtifactRecord, LocalArtifactStore,
    VerifiedReaderError,
};

use super::{
    record::required_record,
    role::{Failure, GraphRole},
};
use crate::{
    canonical_reader::CanonicalReaderError, provenance::artifact_availability_failure,
    ArtifactAvailabilityFailure,
};

#[cfg(feature = "parquet")]
use crate::{
    columnar::{
        validate_patch_footprint_set_arrow_from_store,
        validate_patch_footprint_set_parquet_from_store, ColumnarError, EmbeddingColumnarBudgets,
    },
    multiscale::{
        context::PatchEmbeddingContext,
        expected::ExpectedPatchSet,
        footprint::PatchFootprintSet,
        physical::{FOOTPRINT_ARROW_KIND, FOOTPRINT_PARQUET_KIND},
    },
};

pub(super) fn require_canonical_payload_for<R: GraphRole, F>(
    store: &LocalArtifactStore,
    catalog: &ArtifactCatalog,
    role: R,
    id: ArtifactId,
    compare: F,
) -> Result<(), R::Error>
where
    F: FnOnce(&mut dyn ArtifactReadSeek) -> Result<(), CanonicalReaderError>,
{
    require_canonical_payload(store, required_record(catalog, role, id)?, role, compare)
}

pub(super) fn require_canonical_payload<R: GraphRole, F>(
    store: &LocalArtifactStore,
    record: &ArtifactRecord,
    role: R,
    compare: F,
) -> Result<(), R::Error>
where
    F: FnOnce(&mut dyn ArtifactReadSeek) -> Result<(), CanonicalReaderError>,
{
    store
        .with_verified_reader(record, compare)
        .map_err(|error| canonical_reader_error(role, error))
}

fn canonical_reader_error<R: GraphRole>(
    role: R,
    error: VerifiedReaderError<CanonicalReaderError>,
) -> R::Error {
    match error {
        VerifiedReaderError::Store(error) => {
            role.error(Failure::Unavailable(artifact_availability_failure(&error)))
        }
        VerifiedReaderError::Callback(CanonicalReaderError::Mismatch) => {
            role.error(Failure::PayloadIdentityMismatch)
        }
        VerifiedReaderError::Callback(CanonicalReaderError::Read) => role.error(
            Failure::Unavailable(ArtifactAvailabilityFailure::StoreAccess),
        ),
    }
}

pub(super) fn require_available<R: GraphRole>(
    store: &LocalArtifactStore,
    record: &ArtifactRecord,
    role: R,
) -> Result<(), R::Error> {
    store
        .with_verified_reader(record, |_reader| Ok::<(), Infallible>(()))
        .map_err(|error| match error {
            VerifiedReaderError::Store(error) => {
                role.error(Failure::Unavailable(artifact_availability_failure(&error)))
            }
            VerifiedReaderError::Callback(error) => match error {},
        })
}

pub(super) fn require_available_for<R: GraphRole>(
    store: &LocalArtifactStore,
    catalog: &ArtifactCatalog,
    role: R,
    id: ArtifactId,
) -> Result<(), R::Error> {
    require_available(store, required_record(catalog, role, id)?, role)
}

#[cfg(feature = "parquet")]
pub(super) fn require_available_roles<R: GraphRole>(
    store: &LocalArtifactStore,
    catalog: &ArtifactCatalog,
    role_ids: &[(R, ArtifactId)],
    available: &[R],
) -> Result<(), R::Error> {
    role_ids
        .iter()
        .filter(|(role, _)| available.contains(role))
        .try_for_each(|&(role, id)| require_available_for(store, catalog, role, id))
}

#[cfg(feature = "parquet")]
pub(super) fn validate_physical_footprints<R: GraphRole>(
    store: &LocalArtifactStore,
    (role, record): (R, &ArtifactRecord),
    expected: &ExpectedPatchSet,
    context: &PatchEmbeddingContext,
    footprints: &PatchFootprintSet,
    budgets: EmbeddingColumnarBudgets,
    physical_error: impl FnOnce(ColumnarError) -> R::Error,
) -> Result<(), R::Error> {
    let result = match record.content().kind() {
        FOOTPRINT_ARROW_KIND => validate_patch_footprint_set_arrow_from_store(
            store, record, expected, context, footprints, budgets,
        )
        .map(|_| ()),
        FOOTPRINT_PARQUET_KIND => validate_patch_footprint_set_parquet_from_store(
            store, record, expected, context, footprints, budgets,
        )
        .map(|_| ()),
        _ => return Err(role.error(Failure::ContentKindMismatch)),
    };
    result.map_err(|error| match error {
        VerifiedReaderError::Store(error) => {
            role.error(Failure::Unavailable(artifact_availability_failure(&error)))
        }
        VerifiedReaderError::Callback(reason) => physical_error(reason),
    })
}

#[cfg(test)]
mod tests {
    use marklab_project::VerifiedReaderError;

    use super::{canonical_reader_error, CanonicalReaderError};
    use crate::{
        ArtifactAvailabilityFailure, MultiscaleEmbeddingArtifactGraphError,
        MultiscaleEmbeddingArtifactRole,
    };

    #[test]
    fn canonical_reader_io_failure_maps_to_the_redacted_store_category() {
        let error = canonical_reader_error(
            MultiscaleEmbeddingArtifactRole::SourceEntities,
            VerifiedReaderError::Callback(CanonicalReaderError::Read),
        );
        assert_eq!(
            error,
            MultiscaleEmbeddingArtifactGraphError::Unavailable {
                role: MultiscaleEmbeddingArtifactRole::SourceEntities,
                reason: ArtifactAvailabilityFailure::StoreAccess,
            }
        );
    }
}
