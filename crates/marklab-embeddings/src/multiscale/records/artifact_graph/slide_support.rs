use marklab_project::{ArtifactCatalog, ArtifactId, LocalArtifactStore};

use super::{
    managed::{require_available, require_canonical_payload},
    record::{
        require_dependencies_for, require_record_profile, require_source_matrix_profile,
        required_record,
    },
    role::binding_mismatch,
    MultiscaleEmbeddingArtifactGraphError, MultiscaleEmbeddingArtifactRole,
};
use crate::multiscale::{
    matrix_artifact::{
        slide_lineage_digest, VerifiedPatchEmbeddingSupportArtifact,
        VerifiedPatchEmbeddingTableArtifact, VerifiedRegionEmbeddingSupportArtifact,
        VerifiedRegionEmbeddingTableArtifact, VerifiedSlideEmbeddingSupportArtifact,
    },
    physical::MatrixPhysicalProfile,
    EmbeddingEntityKind, MultiscaleEmbeddingSupport, PatchEmbeddingTable, RegionEmbeddingTable,
};

impl MultiscaleEmbeddingSupport {
    /// Verify one managed `slide_from_patches` support record from the exact source table and
    /// patch-support receipts.
    pub fn verify_slide_from_patches_artifact(
        &self,
        support_artifact_id: ArtifactId,
        source_table: &PatchEmbeddingTable,
        patch_support: VerifiedPatchEmbeddingSupportArtifact,
        verified_source_table: VerifiedPatchEmbeddingTableArtifact,
        catalog: &ArtifactCatalog,
        store: &LocalArtifactStore,
    ) -> Result<VerifiedSlideEmbeddingSupportArtifact, MultiscaleEmbeddingArtifactGraphError> {
        let declared = self.slide_from_patches_bindings().ok_or(
            MultiscaleEmbeddingArtifactGraphError::DomainBindingMismatch {
                role: MultiscaleEmbeddingArtifactRole::SlideSupport,
            },
        )?;
        let lower = patch_support;
        let source = verified_source_table;
        if self.owning_slide_id() != source_table.owning_slide_id()
            || declared.patch_support.artifact_id() != lower.artifact_id
            || declared.patch_support.logical_digest() != lower.logical_digest
            || declared.source_patch_table.artifact_id() != source.artifact_id
            || declared.source_patch_table.logical_digest() != source.logical_digest
            || source_table.logical_digest() != source.logical_digest
            || source_table.qc_summary() != source.qc_summary
            || source_table.expected_entities_artifact_id() != source.expected_patches_artifact_id
            || source_table.expected_entities_logical_digest()
                != source.expected_patches_logical_digest
            || source_table.support_artifact_id() != source.support_artifact_id
            || source_table.support_logical_digest() != source.support_logical_digest
            || source_table.provenance_artifact_id() != source.provenance_artifact_id
            || source_table.provenance_logical_digest() != source.provenance_logical_digest
            || source_table.dimension() != source.dimension
            || source.support_artifact_id != lower.artifact_id
            || source.support_logical_digest != lower.logical_digest
            || source.expected_patches_artifact_id != lower.expected_patches_artifact_id
            || source.expected_patches_logical_digest != lower.expected_patches_logical_digest
            || source.qc_summary.row_count() != lower.row_count
        {
            return binding_mismatch(MultiscaleEmbeddingArtifactRole::SlideSupport);
        }
        verify_records(
            self,
            VerifiedSlideEmbeddingSupportArtifact {
                artifact_id: support_artifact_id,
                logical_digest: self.logical_digest(),
                owning_slide_binding_digest: slide_lineage_digest(source_table.owning_slide_id()),
                source_entity_kind: EmbeddingEntityKind::Patch,
                source_support_artifact_id: lower.artifact_id,
                source_support_logical_digest: lower.logical_digest,
                source_table_artifact_id: source.artifact_id,
                source_table_logical_digest: source.logical_digest,
                source_expected_artifact_id: source.expected_patches_artifact_id,
                source_provenance_artifact_id: source.provenance_artifact_id,
                source_row_count: source.qc_summary.row_count(),
                source_dimension: source.dimension,
            },
            MultiscaleEmbeddingArtifactRole::PatchSupport,
            [
                lower.patch_context_artifact_id,
                lower.patch_footprints_artifact_id,
                lower.patch_overlap_artifact_id,
            ],
            (
                MultiscaleEmbeddingArtifactRole::SourcePatchTable,
                MatrixPhysicalProfile::Patch,
            ),
            catalog,
            store,
        )
    }

    /// Verify one managed `slide_from_regions` support record from the exact source table and
    /// region-support receipts.
    pub fn verify_slide_from_regions_artifact(
        &self,
        support_artifact_id: ArtifactId,
        source_table: &RegionEmbeddingTable,
        region_support: VerifiedRegionEmbeddingSupportArtifact,
        verified_source_table: VerifiedRegionEmbeddingTableArtifact,
        catalog: &ArtifactCatalog,
        store: &LocalArtifactStore,
    ) -> Result<VerifiedSlideEmbeddingSupportArtifact, MultiscaleEmbeddingArtifactGraphError> {
        let declared = self.slide_from_regions_bindings().ok_or(
            MultiscaleEmbeddingArtifactGraphError::DomainBindingMismatch {
                role: MultiscaleEmbeddingArtifactRole::SlideSupport,
            },
        )?;
        let lower = region_support;
        let source = verified_source_table;
        if self.owning_slide_id() != source_table.owning_slide_id()
            || declared.region_support.artifact_id() != lower.artifact_id
            || declared.region_support.logical_digest() != lower.logical_digest
            || declared.source_region_table.artifact_id() != source.artifact_id
            || declared.source_region_table.logical_digest() != source.logical_digest
            || source_table.logical_digest() != source.logical_digest
            || source_table.qc_summary() != source.qc_summary
            || source_table.expected_entities_artifact_id() != source.expected_regions_artifact_id
            || source_table.expected_entities_logical_digest()
                != source.expected_regions_logical_digest
            || source_table.support_artifact_id() != source.region_support_artifact_id
            || source_table.support_logical_digest() != source.region_support_logical_digest
            || source_table.provenance_artifact_id() != source.provenance_artifact_id
            || source_table.provenance_logical_digest() != source.provenance_logical_digest
            || source_table.dimension() != source.dimension
            || source.region_support_artifact_id != lower.artifact_id
            || source.region_support_logical_digest != lower.logical_digest
            || source.expected_regions_artifact_id != lower.expected_regions_artifact_id
            || source.expected_regions_logical_digest != lower.expected_regions_logical_digest
        {
            return binding_mismatch(MultiscaleEmbeddingArtifactRole::SlideSupport);
        }
        verify_records(
            self,
            VerifiedSlideEmbeddingSupportArtifact {
                artifact_id: support_artifact_id,
                logical_digest: self.logical_digest(),
                owning_slide_binding_digest: slide_lineage_digest(source_table.owning_slide_id()),
                source_entity_kind: EmbeddingEntityKind::Region,
                source_support_artifact_id: lower.artifact_id,
                source_support_logical_digest: lower.logical_digest,
                source_table_artifact_id: source.artifact_id,
                source_table_logical_digest: source.logical_digest,
                source_expected_artifact_id: source.expected_regions_artifact_id,
                source_provenance_artifact_id: source.provenance_artifact_id,
                source_row_count: source.qc_summary.row_count(),
                source_dimension: source.dimension,
            },
            MultiscaleEmbeddingArtifactRole::RegionSupport,
            [
                lower.patch_support_artifact_id,
                lower.patch_region_link_artifact_id,
            ],
            (
                MultiscaleEmbeddingArtifactRole::SourceRegionTable,
                MatrixPhysicalProfile::Region,
            ),
            catalog,
            store,
        )
    }
}

fn verify_records<const N: usize>(
    support: &MultiscaleEmbeddingSupport,
    artifact: VerifiedSlideEmbeddingSupportArtifact,
    lower_role: MultiscaleEmbeddingArtifactRole,
    lower_dependencies: [ArtifactId; N],
    (source_role, source_profile): (MultiscaleEmbeddingArtifactRole, MatrixPhysicalProfile),
    catalog: &ArtifactCatalog,
    store: &LocalArtifactStore,
) -> Result<VerifiedSlideEmbeddingSupportArtifact, MultiscaleEmbeddingArtifactGraphError> {
    let role = MultiscaleEmbeddingArtifactRole::SlideSupport;
    let lower_id = artifact.source_support_artifact_id;
    let source_id = artifact.source_table_artifact_id;
    if [lower_id, source_id].contains(&artifact.artifact_id) || lower_id == source_id {
        return binding_mismatch(role);
    }
    let support_record = required_record(catalog, role, artifact.artifact_id)?;
    let lower_record = required_record(catalog, lower_role, lower_id)?;
    let source_record = required_record(catalog, source_role, source_id)?;
    require_record_profile(support_record, role, None)?;
    require_record_profile(lower_record, lower_role, None)?;
    require_source_matrix_profile(
        source_record,
        source_role,
        source_profile,
        artifact.source_row_count,
        artifact.source_dimension,
    )?;

    require_dependencies_for(catalog, role, artifact.artifact_id, [lower_id, source_id])?;
    require_dependencies_for(catalog, lower_role, lower_id, lower_dependencies)?;
    require_dependencies_for(
        catalog,
        source_role,
        source_id,
        [
            artifact.source_expected_artifact_id,
            lower_id,
            artifact.source_provenance_artifact_id,
        ],
    )?;

    require_canonical_payload(store, support_record, role, |reader| {
        support.compare_canonical_json_reader(reader)
    })?;
    require_available(store, lower_record, lower_role)?;
    require_available(store, source_record, source_role)?;
    Ok(artifact)
}
