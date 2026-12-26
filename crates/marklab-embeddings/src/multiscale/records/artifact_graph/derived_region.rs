use marklab_project::{ArtifactCatalog, ArtifactId, LocalArtifactStore};

use super::{
    managed::{require_available_roles, require_canonical_payload_for},
    record::{
        require_dependencies_for, require_distinct_roles, require_patch_region_profile,
        require_record_profile, require_roots, require_source_matrix_profile, required_record,
    },
    role::binding_mismatch,
    MultiscaleEmbeddingArtifactGraphError, MultiscaleEmbeddingArtifactRole,
    VerifiedDerivedRegionEmbeddingArtifactGraph,
};
use crate::multiscale::{
    matrix_artifact::{
        VerifiedPatchEmbeddingTableArtifact, VerifiedRegionEmbeddingSupportArtifact,
    },
    physical::MatrixPhysicalProfile,
    records::{MultiscaleEmbeddingDerivationContract, MultiscaleEmbeddingProvenance},
    ExpectedRegionSet,
};

#[cfg(test)]
#[path = "derived_region_tests.rs"]
mod tests;

impl MultiscaleEmbeddingProvenance {
    /// Validate the exact derived-region graph over verified patch-table and region-support
    /// capabilities.
    ///
    /// This graph contains no output region table. A later finalizer must recompute every region
    /// row before a physical table receipt can be issued.
    #[allow(clippy::too_many_arguments)]
    pub fn validate_derived_region_artifact_graph(
        &self,
        provenance_artifact_id: ArtifactId,
        expected_regions: &ExpectedRegionSet,
        derivation: &MultiscaleEmbeddingDerivationContract,
        source_patch_table: VerifiedPatchEmbeddingTableArtifact,
        region_support: VerifiedRegionEmbeddingSupportArtifact,
        catalog: &ArtifactCatalog,
        store: &LocalArtifactStore,
    ) -> Result<VerifiedDerivedRegionEmbeddingArtifactGraph, MultiscaleEmbeddingArtifactGraphError>
    {
        let roles = self.derived_region_artifact_roles().ok_or(
            MultiscaleEmbeddingArtifactGraphError::UnsupportedDerivedRegionProvenanceVariant,
        )?;
        let source = source_patch_table;
        let support = region_support;
        if self.owning_slide_id() != expected_regions.owning_slide_id()
            || self.pooling_or_aggregation() != "weighted_mean"
            || derivation.algorithm() != "weighted_mean"
            || roles.source_patch_table != source.artifact_id
            || roles.patch_region_link != support.patch_region_link_artifact_id
            || roles.expected_regions != support.expected_regions_artifact_id
            || roles.region_support != support.artifact_id
            || source.expected_patches_artifact_id != support.expected_patches_artifact_id
            || source.expected_patches_logical_digest != support.expected_patches_logical_digest
            || source.support_artifact_id != support.patch_support_artifact_id
            || source.support_logical_digest != support.patch_support_logical_digest
            || source.dimension != self.output_dimension()
            || support.expected_regions_logical_digest != expected_regions.logical_digest()
        {
            return binding_mismatch(MultiscaleEmbeddingArtifactRole::Provenance);
        }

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
            (
                MultiscaleEmbeddingArtifactRole::SourcePatchTable,
                roles.source_patch_table,
            ),
            (
                MultiscaleEmbeddingArtifactRole::PatchRegionLink,
                roles.patch_region_link,
            ),
            (
                MultiscaleEmbeddingArtifactRole::ExpectedRegions,
                roles.expected_regions,
            ),
            (
                MultiscaleEmbeddingArtifactRole::RegionSupport,
                roles.region_support,
            ),
            (
                MultiscaleEmbeddingArtifactRole::Derivation,
                roles.derivation_contract,
            ),
        ];
        require_distinct_roles(&role_ids)?;
        for (role, id) in role_ids {
            let record = required_record(catalog, role, id)?;
            match role {
                MultiscaleEmbeddingArtifactRole::SourcePatchTable => {
                    require_source_matrix_profile(
                        record,
                        role,
                        MatrixPhysicalProfile::Patch,
                        source.qc_summary.row_count(),
                        source.dimension,
                    )?;
                }
                MultiscaleEmbeddingArtifactRole::PatchRegionLink => {
                    require_patch_region_profile(record, support.nonzero_relation_count)?;
                }
                _ => require_record_profile(record, role, None)?,
            }
        }

        require_roots(
            catalog,
            &role_ids,
            &[
                MultiscaleEmbeddingArtifactRole::RunConfig,
                MultiscaleEmbeddingArtifactRole::Environment,
                MultiscaleEmbeddingArtifactRole::Converter,
                MultiscaleEmbeddingArtifactRole::ExpectedRegions,
                MultiscaleEmbeddingArtifactRole::Derivation,
            ],
        )?;
        require_dependencies_for(
            catalog,
            MultiscaleEmbeddingArtifactRole::SourcePatchTable,
            roles.source_patch_table,
            [
                source.expected_patches_artifact_id,
                source.support_artifact_id,
                source.provenance_artifact_id,
            ],
        )?;
        require_dependencies_for(
            catalog,
            MultiscaleEmbeddingArtifactRole::PatchRegionLink,
            roles.patch_region_link,
            [
                support.expected_patches_artifact_id,
                support.expected_regions_artifact_id,
                support.patch_context_artifact_id,
                support.patch_footprints_artifact_id,
                support.link_converter_artifact_id,
                support.link_assessment_artifact_id,
            ],
        )?;
        require_dependencies_for(
            catalog,
            MultiscaleEmbeddingArtifactRole::RegionSupport,
            roles.region_support,
            [
                support.patch_support_artifact_id,
                support.patch_region_link_artifact_id,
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
            |reader| self.compare_canonical_json_reader(reader),
        )?;
        require_canonical_payload_for(
            store,
            catalog,
            MultiscaleEmbeddingArtifactRole::ExpectedRegions,
            roles.expected_regions,
            |reader| expected_regions.compare_canonical_json_reader(reader),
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
                MultiscaleEmbeddingArtifactRole::SourcePatchTable,
                MultiscaleEmbeddingArtifactRole::PatchRegionLink,
                MultiscaleEmbeddingArtifactRole::RegionSupport,
            ],
        )?;

        Ok(VerifiedDerivedRegionEmbeddingArtifactGraph {
            provenance_artifact_id,
            provenance_logical_digest: self.logical_digest(),
            provenance_dependency_count: 8,
            source_patch_table_artifact_id: source.artifact_id,
            source_patch_table_logical_digest: source.logical_digest,
            source_patch_provenance_logical_digest: source.provenance_logical_digest,
            source_patch_table_row_count: source.qc_summary.row_count(),
            source_expected_patches_artifact_id: source.expected_patches_artifact_id,
            source_patch_support_artifact_id: source.support_artifact_id,
            patch_region_link_artifact_id: support.patch_region_link_artifact_id,
            patch_region_link_logical_digest: support.patch_region_link_logical_digest,
            expected_regions_artifact_id: support.expected_regions_artifact_id,
            expected_regions_logical_digest: support.expected_regions_logical_digest,
            region_support_artifact_id: support.artifact_id,
            region_support_logical_digest: support.logical_digest,
            derivation_artifact_id: roles.derivation_contract,
            derivation_logical_digest: derivation.logical_digest(),
            output_dimension: self.output_dimension(),
        })
    }
}
