use marklab_project::{ArtifactCatalog, ArtifactId, ArtifactRecord};

#[cfg(feature = "parquet")]
use crate::multiscale::physical::MatrixPhysicalProfile;
use crate::multiscale::physical::{self, SpatialArtifactRole, SpatialPhysicalEncoding};

#[cfg(feature = "parquet")]
use super::MultiscaleEmbeddingArtifactGraphError;
use super::{
    role::{Failure, GraphRole},
    MultiscaleEmbeddingArtifactRole,
};

pub(super) fn required_record<R: GraphRole>(
    catalog: &ArtifactCatalog,
    role: R,
    id: ArtifactId,
) -> Result<&ArtifactRecord, R::Error> {
    catalog
        .get(id)
        .ok_or_else(|| role.error(Failure::MissingRecord))
}

pub(super) enum Profile {
    Payload(&'static str, &'static str),
    Table(SpatialArtifactRole),
}

pub(super) fn require_record_profile<R: GraphRole>(
    record: &ArtifactRecord,
    role: R,
    row_count: Option<u64>,
) -> Result<(), R::Error> {
    let profile = role.profile();
    let schema = match profile {
        Profile::Payload(schema, _) => schema,
        Profile::Table(table) => physical::schema_id(table),
    };
    if record.schema().id() != schema || record.schema().version() != 1 {
        return Err(role.error(Failure::SchemaMismatch));
    }
    if !record.semantic_metadata().is_empty() {
        return Err(role.error(Failure::SemanticMetadataMismatch));
    }
    match profile {
        Profile::Table(table) => {
            let rows = row_count.ok_or_else(|| role.error(Failure::TableManifestMismatch))?;
            if ![
                SpatialPhysicalEncoding::Arrow,
                SpatialPhysicalEncoding::Parquet,
            ]
            .into_iter()
            .any(|encoding| record.content().kind() == physical::content_kind(table, encoding))
            {
                return Err(role.error(Failure::ContentKindMismatch));
            }
            if !physical::record_matches(record, table, rows) {
                return Err(role.error(Failure::TableManifestMismatch));
            }
        }
        Profile::Payload(_, kind) => {
            if record.content().kind() != kind {
                return Err(role.error(Failure::ContentKindMismatch));
            }
            if record.table().is_some() {
                return Err(role.error(Failure::UnexpectedTableManifest));
            }
        }
    }
    Ok(())
}

pub(super) fn require_dependencies<R: GraphRole>(
    record: &ArtifactRecord,
    role: R,
    expected: &[ArtifactId],
) -> Result<(), R::Error> {
    if record.dependencies() != expected {
        return Err(role.error(Failure::DependencyMismatch));
    }
    Ok(())
}

pub(super) fn profile(role: MultiscaleEmbeddingArtifactRole) -> Profile {
    use MultiscaleEmbeddingArtifactRole::*;
    match role {
        Provenance => Profile::Payload(
            "marklab.multiscale_embedding_provenance",
            "application/vnd.marklab.multiscale-embedding-provenance.v1+json",
        ),
        Checkpoint => Profile::Payload("marklab.model_checkpoint", "application/octet-stream"),
        SourceSnapshot => Profile::Payload("marklab.source_snapshot", "application/octet-stream"),
        LicenseRecord => Profile::Payload("marklab.license_record", "text/plain"),
        InputNormalization => Profile::Payload(
            "marklab.patch_embedding_input_normalization",
            "application/vnd.marklab.patch-embedding-input-normalization.v1+json",
        ),
        Preprocessing => Profile::Payload("marklab.embedding_preprocessing", "application/json"),
        RunConfig => Profile::Payload("marklab.embedding_run_config", "application/json"),
        Environment => Profile::Payload("marklab.execution_environment", "application/json"),
        Converter => Profile::Payload("marklab.converter_manifest", "application/json"),
        SourceEntities => Profile::Payload(
            "marklab.patch_source_entity_set",
            "application/vnd.marklab.patch-source-entity-set.v1+json",
        ),
        SourceVectors => Profile::Payload(
            "marklab.patch_embedding_source_vectors",
            "application/vnd.marklab.patch-source-vectors.v1+binary",
        ),
        ExpectedPatches => Profile::Payload(
            "marklab.expected_patch_set",
            "application/vnd.marklab.expected-patch-set.v1+json",
        ),
        IdentityMap => Profile::Payload(
            "marklab.patch_identity_map",
            "application/vnd.marklab.patch-identity-map.v1+json",
        ),
        SourceRowLink => Profile::Payload(
            "marklab.patch_embedding_source_row_link",
            "application/vnd.marklab.patch-embedding-source-row-link.v1+json",
        ),
        PatchContext => Profile::Payload(
            "marklab.patch_embedding_context",
            "application/vnd.marklab.patch-embedding-context.v1+json",
        ),
        PatchSupport | RegionSupport | SlideSupport => Profile::Payload(
            "marklab.multiscale_embedding_support",
            "application/vnd.marklab.multiscale-embedding-support.v1+json",
        ),
        ExpectedRegions => Profile::Payload(
            "marklab.expected_region_set",
            "application/vnd.marklab.expected-region-set.v1+json",
        ),
        Derivation => Profile::Payload(
            "marklab.multiscale_embedding_derivation",
            "application/vnd.marklab.multiscale-embedding-derivation.v1+json",
        ),
        ExpectedSlides => Profile::Payload(
            "marklab.expected_slide_set",
            "application/vnd.marklab.expected-slide-set.v1+json",
        ),
        SourcePatchTable => Profile::Payload("marklab.patch_embedding_table", ""),
        SourceRegionTable => Profile::Payload("marklab.region_embedding_table", ""),
        PatchRegionLink => Profile::Payload("marklab.patch_region_link", ""),
        PatchFootprints => Profile::Table(SpatialArtifactRole::Footprint),
        PatchOverlapGraph => Profile::Table(SpatialArtifactRole::Overlap),
    }
}

#[cfg(feature = "parquet")]
pub(super) fn require_footprint_dependencies<R: GraphRole>(
    catalog: &ArtifactCatalog,
    role: R,
    id: ArtifactId,
    expected_patches: ArtifactId,
    context: ArtifactId,
) -> Result<(), R::Error> {
    let mut expected = [expected_patches, context];
    expected.sort_unstable();
    require_dependencies(required_record(catalog, role, id)?, role, &expected)
}

/// Reject a role table in which two roles name one artifact.
#[cfg(feature = "parquet")]
pub(super) fn require_distinct_roles<R: GraphRole, const N: usize>(
    roles: &[(R, ArtifactId); N],
) -> Result<(), R::Error> {
    let mut ids = roles.map(|(_, id)| id);
    ids.sort_unstable();
    if ids.windows(2).any(|pair| pair[0] == pair[1]) {
        return Err(R::ALIAS);
    }
    Ok(())
}

#[cfg(feature = "parquet")]
pub(super) fn require_source_matrix_profile(
    record: &ArtifactRecord,
    role: MultiscaleEmbeddingArtifactRole,
    profile: MatrixPhysicalProfile,
    row_count: u64,
    dimension: u32,
) -> Result<(), MultiscaleEmbeddingArtifactGraphError> {
    let expected_schema = match role {
        MultiscaleEmbeddingArtifactRole::SourcePatchTable => "marklab.patch_embedding_table",
        MultiscaleEmbeddingArtifactRole::SourceRegionTable => "marklab.region_embedding_table",
        _ => {
            return Err(MultiscaleEmbeddingArtifactGraphError::DomainBindingMismatch { role });
        }
    };
    if record.schema().id() != expected_schema || record.schema().version() != 1 {
        return Err(MultiscaleEmbeddingArtifactGraphError::SchemaMismatch { role });
    }
    if ![
        SpatialPhysicalEncoding::Arrow,
        SpatialPhysicalEncoding::Parquet,
    ]
    .into_iter()
    .any(|encoding| record.content().kind() == profile.content_kind(encoding))
    {
        return Err(MultiscaleEmbeddingArtifactGraphError::ContentKindMismatch { role });
    }
    if !record.semantic_metadata().is_empty() {
        return Err(MultiscaleEmbeddingArtifactGraphError::SemanticMetadataMismatch { role });
    }
    if ![
        SpatialPhysicalEncoding::Arrow,
        SpatialPhysicalEncoding::Parquet,
    ]
    .into_iter()
    .any(|encoding| profile.record_matches_encoding(record, encoding, row_count, dimension))
    {
        return Err(MultiscaleEmbeddingArtifactGraphError::TableManifestMismatch { role });
    }
    Ok(())
}
