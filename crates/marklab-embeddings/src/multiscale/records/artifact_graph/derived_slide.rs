use marklab_project::{ArtifactCatalog, ArtifactId, LocalArtifactStore};

use super::{
    managed::{require_available_roles, require_canonical_payload_for},
    record::{
        require_dependencies_for, require_distinct_roles, require_record_profile, require_roots,
        require_source_matrix_profile, required_record,
    },
    role::binding_mismatch,
    MultiscaleEmbeddingArtifactGraphError, MultiscaleEmbeddingArtifactRole,
    VerifiedDerivedSlideEmbeddingArtifactGraph,
};
use crate::multiscale::{
    matrix_artifact::slide_lineage_digest,
    physical::MatrixPhysicalProfile,
    records::{
        provenance::DerivedSlideArtifactRoles, MultiscaleEmbeddingDerivationContract,
        MultiscaleEmbeddingProvenance,
    },
    EmbeddingEntityKind, ExpectedSlideSet, VerifiedSlideEmbeddingSupportArtifact,
};

impl MultiscaleEmbeddingProvenance {
    /// Validate the exact patch-sourced derived-slide graph over one verified slide-support
    /// capability.
    pub fn validate_derived_slide_from_patches_artifact_graph(
        &self,
        provenance_artifact_id: ArtifactId,
        expected_slides: &ExpectedSlideSet,
        derivation: &MultiscaleEmbeddingDerivationContract,
        slide_support: VerifiedSlideEmbeddingSupportArtifact,
        catalog: &ArtifactCatalog,
        store: &LocalArtifactStore,
    ) -> Result<VerifiedDerivedSlideEmbeddingArtifactGraph, MultiscaleEmbeddingArtifactGraphError>
    {
        let roles = self.derived_slide_from_patches_artifact_roles().ok_or(
            MultiscaleEmbeddingArtifactGraphError::UnsupportedDerivedSlideProvenanceVariant,
        )?;
        validate_derived_slide_graph(
            self,
            provenance_artifact_id,
            expected_slides,
            derivation,
            slide_support,
            roles,
            EmbeddingEntityKind::Patch,
            catalog,
            store,
        )
    }

    /// Validate the exact region-sourced derived-slide graph over one verified slide-support
    /// capability.
    pub fn validate_derived_slide_from_regions_artifact_graph(
        &self,
        provenance_artifact_id: ArtifactId,
        expected_slides: &ExpectedSlideSet,
        derivation: &MultiscaleEmbeddingDerivationContract,
        slide_support: VerifiedSlideEmbeddingSupportArtifact,
        catalog: &ArtifactCatalog,
        store: &LocalArtifactStore,
    ) -> Result<VerifiedDerivedSlideEmbeddingArtifactGraph, MultiscaleEmbeddingArtifactGraphError>
    {
        let roles = self.derived_slide_from_regions_artifact_roles().ok_or(
            MultiscaleEmbeddingArtifactGraphError::UnsupportedDerivedSlideProvenanceVariant,
        )?;
        validate_derived_slide_graph(
            self,
            provenance_artifact_id,
            expected_slides,
            derivation,
            slide_support,
            roles,
            EmbeddingEntityKind::Region,
            catalog,
            store,
        )
    }
}

#[allow(clippy::too_many_arguments)]
fn validate_derived_slide_graph(
    provenance: &MultiscaleEmbeddingProvenance,
    provenance_artifact_id: ArtifactId,
    expected_slides: &ExpectedSlideSet,
    derivation: &MultiscaleEmbeddingDerivationContract,
    slide_support: VerifiedSlideEmbeddingSupportArtifact,
    roles: DerivedSlideArtifactRoles,
    expected_source_kind: EmbeddingEntityKind,
    catalog: &ArtifactCatalog,
    store: &LocalArtifactStore,
) -> Result<VerifiedDerivedSlideEmbeddingArtifactGraph, MultiscaleEmbeddingArtifactGraphError> {
    let support = slide_support;
    if provenance.owning_slide_id() != expected_slides.owning_slide_id()
        || support.owning_slide_binding_digest != slide_lineage_digest(provenance.owning_slide_id())
        || provenance.pooling_or_aggregation() != "arithmetic_mean"
        || derivation.algorithm() != "arithmetic_mean"
        || support.source_entity_kind != expected_source_kind
        || roles.source_table != support.source_table_artifact_id
        || roles.slide_support != support.artifact_id
        || support.source_dimension != provenance.output_dimension()
    {
        return binding_mismatch(MultiscaleEmbeddingArtifactRole::Provenance);
    }

    let source_role = source_role(expected_source_kind)?;
    let role_ids = [
        (
            MultiscaleEmbeddingArtifactRole::Provenance,
            provenance_artifact_id,
        ),
        (MultiscaleEmbeddingArtifactRole::RunConfig, roles.run_config),
        (
            MultiscaleEmbeddingArtifactRole::Environment,
            roles.environment,
        ),
        (MultiscaleEmbeddingArtifactRole::Converter, roles.converter),
        (source_role, roles.source_table),
        (
            MultiscaleEmbeddingArtifactRole::ExpectedSlides,
            roles.expected_slides,
        ),
        (
            MultiscaleEmbeddingArtifactRole::SlideSupport,
            roles.slide_support,
        ),
        (
            MultiscaleEmbeddingArtifactRole::Derivation,
            roles.derivation_contract,
        ),
    ];
    require_distinct_roles(&role_ids)?;
    for (role, id) in role_ids {
        let record = required_record(catalog, role, id)?;
        if role == source_role {
            require_source_matrix_profile(
                record,
                role,
                MatrixPhysicalProfile::from_entity_kind(expected_source_kind),
                support.source_row_count,
                support.source_dimension,
            )?;
        } else {
            require_record_profile(record, role, None)?;
        }
    }

    require_roots(
        catalog,
        &role_ids,
        &[
            MultiscaleEmbeddingArtifactRole::RunConfig,
            MultiscaleEmbeddingArtifactRole::Environment,
            MultiscaleEmbeddingArtifactRole::Converter,
            MultiscaleEmbeddingArtifactRole::ExpectedSlides,
            MultiscaleEmbeddingArtifactRole::Derivation,
        ],
    )?;
    require_dependencies_for(
        catalog,
        source_role,
        roles.source_table,
        [
            support.source_expected_artifact_id,
            support.source_support_artifact_id,
            support.source_provenance_artifact_id,
        ],
    )?;
    require_dependencies_for(
        catalog,
        MultiscaleEmbeddingArtifactRole::SlideSupport,
        roles.slide_support,
        [
            support.source_support_artifact_id,
            support.source_table_artifact_id,
        ],
    )?;
    let [_, provenance_dependencies @ ..] = role_ids.map(|(_, id)| id);
    require_dependencies_for(
        catalog,
        MultiscaleEmbeddingArtifactRole::Provenance,
        provenance_artifact_id,
        provenance_dependencies,
    )?;

    require_canonical_payload_for(
        store,
        catalog,
        MultiscaleEmbeddingArtifactRole::Provenance,
        provenance_artifact_id,
        |reader| provenance.compare_canonical_json_reader(reader),
    )?;
    require_canonical_payload_for(
        store,
        catalog,
        MultiscaleEmbeddingArtifactRole::ExpectedSlides,
        roles.expected_slides,
        |reader| expected_slides.compare_canonical_json_reader(reader),
    )?;
    require_canonical_payload_for(
        store,
        catalog,
        MultiscaleEmbeddingArtifactRole::Derivation,
        roles.derivation_contract,
        |reader| derivation.compare_canonical_json_reader(reader),
    )?;
    require_available_roles(
        store,
        catalog,
        &role_ids,
        &[
            MultiscaleEmbeddingArtifactRole::RunConfig,
            MultiscaleEmbeddingArtifactRole::Environment,
            MultiscaleEmbeddingArtifactRole::Converter,
            source_role,
            MultiscaleEmbeddingArtifactRole::SlideSupport,
        ],
    )?;

    Ok(VerifiedDerivedSlideEmbeddingArtifactGraph {
        provenance_artifact_id,
        provenance_logical_digest: provenance.logical_digest(),
        provenance_dependency_count: 7,
        owning_slide_binding_digest: support.owning_slide_binding_digest,
        source_entity_kind: expected_source_kind,
        source_table_artifact_id: support.source_table_artifact_id,
        source_table_logical_digest: support.source_table_logical_digest,
        source_table_row_count: support.source_row_count,
        source_support_artifact_id: support.source_support_artifact_id,
        source_support_logical_digest: support.source_support_logical_digest,
        expected_slides_artifact_id: roles.expected_slides,
        expected_slides_logical_digest: expected_slides.logical_digest(),
        slide_support_artifact_id: support.artifact_id,
        slide_support_logical_digest: support.logical_digest,
        derivation_artifact_id: roles.derivation_contract,
        derivation_logical_digest: derivation.logical_digest(),
        output_dimension: provenance.output_dimension(),
    })
}

fn source_role(
    kind: EmbeddingEntityKind,
) -> Result<MultiscaleEmbeddingArtifactRole, MultiscaleEmbeddingArtifactGraphError> {
    match kind {
        EmbeddingEntityKind::Patch => Ok(MultiscaleEmbeddingArtifactRole::SourcePatchTable),
        EmbeddingEntityKind::Region => Ok(MultiscaleEmbeddingArtifactRole::SourceRegionTable),
        EmbeddingEntityKind::Slide => binding_mismatch(MultiscaleEmbeddingArtifactRole::Provenance),
    }
}
