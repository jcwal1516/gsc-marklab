use marklab_data::MeasurementStatus;
use marklab_numerics::canonical_zero;
use marklab_project::{ArtifactId, ContentDigest};
use thiserror::Error;

use super::{
    matrix_artifact::slide_lineage_digest, table::squared_distance,
    DerivedSlideEmbeddingTableCandidate, EmbeddingEntityKind, MultiscaleEmbeddingProvenance,
    MultiscaleEmbeddingProvenanceVariant, VerifiedDerivedSlideEmbeddingArtifactGraph,
    VerifiedRegionEmbeddingTableArtifact,
};
use crate::EmbeddingStatus;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SlideEmbeddingAggregationPathDiscrepancyStatus {
    Available,
    InsufficientComparablePaths,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SlideEmbeddingAggregationPathDiscrepancy {
    status: SlideEmbeddingAggregationPathDiscrepancyStatus,
    patch_path_status: EmbeddingStatus,
    region_path_status: EmbeddingStatus,
    patch_measurement_status: MeasurementStatus,
    region_measurement_status: MeasurementStatus,
    dimension: u32,
    mean_squared_component_difference: Option<f64>,
    expected_slides_artifact_id: ArtifactId,
    expected_slides_logical_digest: ContentDigest,
    source_patch_table_artifact_id: ArtifactId,
    source_patch_table_logical_digest: ContentDigest,
    region_table_artifact_id: ArtifactId,
    region_table_logical_digest: ContentDigest,
    patch_region_link_artifact_id: ArtifactId,
    patch_region_link_logical_digest: ContentDigest,
    patch_slide_support_artifact_id: ArtifactId,
    patch_slide_support_logical_digest: ContentDigest,
    region_slide_support_artifact_id: ArtifactId,
    region_slide_support_logical_digest: ContentDigest,
    patch_slide_candidate_logical_digest: ContentDigest,
    region_slide_candidate_logical_digest: ContentDigest,
    patch_slide_provenance_artifact_id: ArtifactId,
    patch_slide_provenance_logical_digest: ContentDigest,
    region_slide_provenance_artifact_id: ArtifactId,
    region_slide_provenance_logical_digest: ContentDigest,
}

impl SlideEmbeddingAggregationPathDiscrepancy {
    pub fn status(self) -> SlideEmbeddingAggregationPathDiscrepancyStatus {
        self.status
    }

    pub fn patch_path_status(self) -> EmbeddingStatus {
        self.patch_path_status
    }

    pub fn region_path_status(self) -> EmbeddingStatus {
        self.region_path_status
    }

    pub fn patch_measurement_status(self) -> MeasurementStatus {
        self.patch_measurement_status
    }

    pub fn region_measurement_status(self) -> MeasurementStatus {
        self.region_measurement_status
    }

    pub fn dimension(self) -> u32 {
        self.dimension
    }

    pub fn mean_squared_component_difference(self) -> Option<f64> {
        self.mean_squared_component_difference
    }

    pub fn expected_slides_artifact_id(self) -> ArtifactId {
        self.expected_slides_artifact_id
    }

    pub fn expected_slides_logical_digest(self) -> ContentDigest {
        self.expected_slides_logical_digest
    }

    pub fn source_patch_table_artifact_id(self) -> ArtifactId {
        self.source_patch_table_artifact_id
    }

    pub fn source_patch_table_logical_digest(self) -> ContentDigest {
        self.source_patch_table_logical_digest
    }

    pub fn region_table_artifact_id(self) -> ArtifactId {
        self.region_table_artifact_id
    }

    pub fn region_table_logical_digest(self) -> ContentDigest {
        self.region_table_logical_digest
    }

    pub fn patch_region_link_artifact_id(self) -> ArtifactId {
        self.patch_region_link_artifact_id
    }

    pub fn patch_region_link_logical_digest(self) -> ContentDigest {
        self.patch_region_link_logical_digest
    }

    pub fn patch_slide_support_artifact_id(self) -> ArtifactId {
        self.patch_slide_support_artifact_id
    }

    pub fn patch_slide_support_logical_digest(self) -> ContentDigest {
        self.patch_slide_support_logical_digest
    }

    pub fn region_slide_support_artifact_id(self) -> ArtifactId {
        self.region_slide_support_artifact_id
    }

    pub fn region_slide_support_logical_digest(self) -> ContentDigest {
        self.region_slide_support_logical_digest
    }

    pub fn patch_slide_candidate_logical_digest(self) -> ContentDigest {
        self.patch_slide_candidate_logical_digest
    }

    pub fn region_slide_candidate_logical_digest(self) -> ContentDigest {
        self.region_slide_candidate_logical_digest
    }

    pub fn patch_slide_provenance_artifact_id(self) -> ArtifactId {
        self.patch_slide_provenance_artifact_id
    }

    pub fn patch_slide_provenance_logical_digest(self) -> ContentDigest {
        self.patch_slide_provenance_logical_digest
    }

    pub fn region_slide_provenance_artifact_id(self) -> ArtifactId {
        self.region_slide_provenance_artifact_id
    }

    pub fn region_slide_provenance_logical_digest(self) -> ContentDigest {
        self.region_slide_provenance_logical_digest
    }
}

#[derive(Clone, Debug, Eq, Error, PartialEq)]
pub enum SlideEmbeddingAggregationPathDiscrepancyError {
    #[error(
        "slide path discrepancy requires patch-sourced slide provenance, observed {observed:?}"
    )]
    UnsupportedPatchProvenanceVariant {
        observed: MultiscaleEmbeddingProvenanceVariant,
    },
    #[error(
        "slide path discrepancy requires region-sourced slide provenance, observed {observed:?}"
    )]
    UnsupportedRegionProvenanceVariant {
        observed: MultiscaleEmbeddingProvenanceVariant,
    },
    #[error("slide path discrepancy patch-path bindings disagree")]
    PatchPathBindingMismatch,
    #[error("slide path discrepancy region-path bindings disagree")]
    RegionPathBindingMismatch,
    /// The two valid paths do not share one exact slide, expected set, dimension, and derivation.
    #[error("slide path discrepancy common context disagrees")]
    CommonContextMismatch,
    /// The region-table receipt does not bridge both paths to one source patch table.
    #[error("slide path discrepancy source lineage disagrees")]
    SourceLineageMismatch,
    #[error(
        "slide path discrepancy component operations {required} exceed caller maximum {maximum}"
    )]
    ComponentOperationBudgetExceeded { required: u64, maximum: u64 },
}

/// Compare both completed deterministic slide aggregation paths over one exact patch lineage.
///
/// All candidate, graph, provenance, common-context, and source-lineage bindings are checked before
/// the exact dimension work cap. Present vectors are then compared sequentially in stored component
/// order using `f64`, with one final division. Runtime is `O(D)` with `O(1)` additional retained
/// state and no allocation. The result is descriptive aggregation-path discrepancy only; it proves
/// no agreement, accuracy, embedding quality, geometry, spatial dependence, inference, path
/// preference, real-source result, or biological meaning.
#[allow(clippy::too_many_arguments)]
pub fn slide_embedding_aggregation_path_discrepancy(
    patch_candidate: &DerivedSlideEmbeddingTableCandidate,
    patch_graph: VerifiedDerivedSlideEmbeddingArtifactGraph,
    patch_provenance: &MultiscaleEmbeddingProvenance,
    region_candidate: &DerivedSlideEmbeddingTableCandidate,
    region_graph: VerifiedDerivedSlideEmbeddingArtifactGraph,
    region_provenance: &MultiscaleEmbeddingProvenance,
    region_receipt: VerifiedRegionEmbeddingTableArtifact,
    maximum_component_operations: u64,
) -> Result<SlideEmbeddingAggregationPathDiscrepancy, SlideEmbeddingAggregationPathDiscrepancyError>
{
    validate_variants(patch_provenance, region_provenance)?;
    validate_path(
        patch_candidate,
        patch_graph,
        patch_provenance,
        EmbeddingEntityKind::Patch,
    )
    .then_some(())
    .ok_or(SlideEmbeddingAggregationPathDiscrepancyError::PatchPathBindingMismatch)?;
    validate_path(
        region_candidate,
        region_graph,
        region_provenance,
        EmbeddingEntityKind::Region,
    )
    .then_some(())
    .ok_or(SlideEmbeddingAggregationPathDiscrepancyError::RegionPathBindingMismatch)?;
    validate_common_context(patch_candidate, patch_graph, region_candidate, region_graph)?;
    validate_lineage(patch_graph, region_graph, region_receipt)?;

    let patch_row = patch_candidate
        .table()
        .row(0)
        .map_err(|_| SlideEmbeddingAggregationPathDiscrepancyError::PatchPathBindingMismatch)?;
    let region_row = region_candidate
        .table()
        .row(0)
        .map_err(|_| SlideEmbeddingAggregationPathDiscrepancyError::RegionPathBindingMismatch)?;
    if patch_row.slide_id() != patch_candidate.table().owning_slide_id()
        || region_row.slide_id() != region_candidate.table().owning_slide_id()
    {
        return Err(SlideEmbeddingAggregationPathDiscrepancyError::CommonContextMismatch);
    }

    let required = u64::from(patch_candidate.dimension());
    if required > maximum_component_operations {
        return Err(
            SlideEmbeddingAggregationPathDiscrepancyError::ComponentOperationBudgetExceeded {
                required,
                maximum: maximum_component_operations,
            },
        );
    }

    let patch_path_status = patch_row.status();
    let region_path_status = region_row.status();
    let (status, mean_squared_component_difference) =
        match (patch_row.vector(), region_row.vector()) {
            (Some(patch), Some(region)) => {
                let mean = squared_distance(patch, region) / f64::from(patch_candidate.dimension());
                (
                    SlideEmbeddingAggregationPathDiscrepancyStatus::Available,
                    Some(canonical_zero(mean)),
                )
            }
            _ => (
                SlideEmbeddingAggregationPathDiscrepancyStatus::InsufficientComparablePaths,
                None,
            ),
        };

    Ok(SlideEmbeddingAggregationPathDiscrepancy {
        status,
        patch_path_status,
        region_path_status,
        patch_measurement_status: patch_provenance.measurement_status(),
        region_measurement_status: region_provenance.measurement_status(),
        dimension: patch_candidate.dimension(),
        mean_squared_component_difference,
        expected_slides_artifact_id: patch_graph.expected_slides_artifact_id,
        expected_slides_logical_digest: patch_graph.expected_slides_logical_digest,
        source_patch_table_artifact_id: region_receipt.source_patch_table_artifact_id(),
        source_patch_table_logical_digest: region_receipt.source_patch_table_logical_digest(),
        region_table_artifact_id: region_receipt.artifact_id(),
        region_table_logical_digest: region_receipt.logical_digest(),
        patch_region_link_artifact_id: region_receipt.patch_region_link_artifact_id(),
        patch_region_link_logical_digest: region_receipt.patch_region_link_logical_digest(),
        patch_slide_support_artifact_id: patch_graph.slide_support_artifact_id,
        patch_slide_support_logical_digest: patch_graph.slide_support_logical_digest,
        region_slide_support_artifact_id: region_graph.slide_support_artifact_id,
        region_slide_support_logical_digest: region_graph.slide_support_logical_digest,
        patch_slide_candidate_logical_digest: patch_candidate.logical_digest(),
        region_slide_candidate_logical_digest: region_candidate.logical_digest(),
        patch_slide_provenance_artifact_id: patch_graph.provenance_artifact_id,
        patch_slide_provenance_logical_digest: patch_provenance.logical_digest(),
        region_slide_provenance_artifact_id: region_graph.provenance_artifact_id,
        region_slide_provenance_logical_digest: region_provenance.logical_digest(),
    })
}

fn validate_variants(
    patch: &MultiscaleEmbeddingProvenance,
    region: &MultiscaleEmbeddingProvenance,
) -> Result<(), SlideEmbeddingAggregationPathDiscrepancyError> {
    let patch_variant = patch.variant();
    if patch_variant != MultiscaleEmbeddingProvenanceVariant::DerivedSlideFromPatches {
        return Err(
            SlideEmbeddingAggregationPathDiscrepancyError::UnsupportedPatchProvenanceVariant {
                observed: patch_variant,
            },
        );
    }
    let region_variant = region.variant();
    if region_variant != MultiscaleEmbeddingProvenanceVariant::DerivedSlideFromRegions {
        return Err(
            SlideEmbeddingAggregationPathDiscrepancyError::UnsupportedRegionProvenanceVariant {
                observed: region_variant,
            },
        );
    }
    Ok(())
}

fn validate_path(
    candidate: &DerivedSlideEmbeddingTableCandidate,
    graph: VerifiedDerivedSlideEmbeddingArtifactGraph,
    provenance: &MultiscaleEmbeddingProvenance,
    source_kind: EmbeddingEntityKind,
) -> bool {
    let table = candidate.table();
    #[cfg(feature = "parquet")]
    if candidate.graph != graph {
        return false;
    }
    table.row_count() == 1
        && table.owning_slide_id() == provenance.owning_slide_id()
        && slide_lineage_digest(table.owning_slide_id()) == graph.owning_slide_binding_digest
        && graph.source_entity_kind == source_kind
        && table.expected_entities_artifact_id() == graph.expected_slides_artifact_id
        && table.expected_entities_logical_digest() == graph.expected_slides_logical_digest
        && table.support_artifact_id() == graph.slide_support_artifact_id
        && table.support_logical_digest() == graph.slide_support_logical_digest
        && table.provenance_artifact_id() == graph.provenance_artifact_id
        && table.provenance_logical_digest() == graph.provenance_logical_digest
        && table.provenance_logical_digest() == provenance.logical_digest()
        && table.dimension() == graph.output_dimension
        && table.dimension() == provenance.output_dimension()
        && provenance.pooling_or_aggregation() == "arithmetic_mean"
        && provenance.measurement_status() == MeasurementStatus::DerivedSummary
}

fn validate_common_context(
    patch_candidate: &DerivedSlideEmbeddingTableCandidate,
    patch_graph: VerifiedDerivedSlideEmbeddingArtifactGraph,
    region_candidate: &DerivedSlideEmbeddingTableCandidate,
    region_graph: VerifiedDerivedSlideEmbeddingArtifactGraph,
) -> Result<(), SlideEmbeddingAggregationPathDiscrepancyError> {
    let patch = patch_candidate.table();
    let region = region_candidate.table();
    if patch.owning_slide_id() != region.owning_slide_id()
        || patch.expected_entities_artifact_id() != region.expected_entities_artifact_id()
        || patch.expected_entities_logical_digest() != region.expected_entities_logical_digest()
        || patch.dimension() == 0
        || patch.dimension() != region.dimension()
        || patch_graph.owning_slide_binding_digest != region_graph.owning_slide_binding_digest
        || patch_graph.derivation_artifact_id != region_graph.derivation_artifact_id
        || patch_graph.derivation_logical_digest != region_graph.derivation_logical_digest
    {
        return Err(SlideEmbeddingAggregationPathDiscrepancyError::CommonContextMismatch);
    }
    Ok(())
}

fn validate_lineage(
    patch_graph: VerifiedDerivedSlideEmbeddingArtifactGraph,
    region_graph: VerifiedDerivedSlideEmbeddingArtifactGraph,
    region_receipt: VerifiedRegionEmbeddingTableArtifact,
) -> Result<(), SlideEmbeddingAggregationPathDiscrepancyError> {
    if patch_graph.source_table_artifact_id != region_receipt.source_patch_table_artifact_id()
        || patch_graph.source_table_logical_digest
            != region_receipt.source_patch_table_logical_digest()
    {
        return Err(SlideEmbeddingAggregationPathDiscrepancyError::SourceLineageMismatch);
    }
    if region_graph.source_table_artifact_id != region_receipt.artifact_id()
        || region_graph.source_table_logical_digest != region_receipt.logical_digest()
        || region_graph.source_support_artifact_id != region_receipt.region_support_artifact_id()
        || region_graph.source_support_logical_digest
            != region_receipt.region_support_logical_digest()
        || region_graph.source_table_row_count != region_receipt.row_count()
        || region_graph.output_dimension != region_receipt.dimension()
    {
        return Err(SlideEmbeddingAggregationPathDiscrepancyError::RegionPathBindingMismatch);
    }
    Ok(())
}
