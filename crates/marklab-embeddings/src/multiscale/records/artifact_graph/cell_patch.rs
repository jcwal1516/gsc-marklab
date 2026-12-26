use std::fmt;

use marklab_project::{ArtifactCatalog, ArtifactId, LocalArtifactStore};
use thiserror::Error;

use crate::{
    columnar::{ColumnarError, EmbeddingColumnarBudgets},
    multiscale::{
        cell_patch::{CellPatchAssignmentMode, CellPatchLink},
        context::PatchEmbeddingContext,
        expected::ExpectedPatchSet,
        footprint::PatchFootprintSet,
        records::CellPatchLinkProducer,
    },
    ArtifactAvailabilityFailure, ExpectedCellSet,
};

use super::{
    managed::{
        require_available_roles, require_canonical_payload, require_canonical_payload_for,
        validate_physical_footprints,
    },
    record::{
        self, require_dependencies_for, require_distinct_roles, require_record_profile,
        require_roots, required_record, Profile,
    },
    role::binding_mismatch,
    MultiscaleEmbeddingArtifactRole as Shared,
};

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
#[non_exhaustive]
pub enum CellPatchInputArtifactRole {
    ExpectedCells,
    ExpectedPatches,
    PatchContext,
    PatchFootprints,
    Producer,
    /// Opaque source cell-anchor coordinate bytes.
    SourceCoordinates,
    RunConfig,
    Environment,
    Converter,
}

impl fmt::Display for CellPatchInputArtifactRole {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(match self {
            Self::ExpectedCells => "expected cells",
            Self::ExpectedPatches => "expected patches",
            Self::PatchContext => "patch context",
            Self::PatchFootprints => "patch footprints",
            Self::Producer => "cell-patch producer",
            Self::SourceCoordinates => "source coordinates",
            Self::RunConfig => "run config",
            Self::Environment => "environment",
            Self::Converter => "converter",
        })
    }
}

#[derive(Clone, Copy, Debug, Error, Eq, PartialEq)]
#[non_exhaustive]
pub enum CellPatchInputArtifactGraphError {
    #[error("required {role} artifact is absent from the catalog")]
    MissingRecord { role: CellPatchInputArtifactRole },
    #[error("required {role} artifact has the wrong schema or version")]
    SchemaMismatch { role: CellPatchInputArtifactRole },
    #[error("required {role} artifact has the wrong content kind")]
    ContentKindMismatch { role: CellPatchInputArtifactRole },
    #[error("required {role} artifact has an unexpected table manifest")]
    UnexpectedTableManifest { role: CellPatchInputArtifactRole },
    #[error("required patch footprints artifact has the wrong table manifest")]
    TableManifestMismatch,
    #[error("required {role} artifact semantic metadata must be empty")]
    SemanticMetadataMismatch { role: CellPatchInputArtifactRole },
    #[error("required {role} artifact has the wrong direct dependencies")]
    DependencyMismatch { role: CellPatchInputArtifactRole },
    #[error("cell-patch input artifact roles must be distinct")]
    RoleAlias,
    #[error("decoded cell-patch values disagree about the {role} binding")]
    DomainBindingMismatch { role: CellPatchInputArtifactRole },
    #[error("required {role} artifact does not match the canonical domain payload")]
    PayloadIdentityMismatch { role: CellPatchInputArtifactRole },
    #[error("patch footprint physical validation failed: {reason}")]
    FootprintPhysical { reason: ColumnarError },
    #[error("required {role} artifact is unavailable from the managed store: {reason:?}")]
    Unavailable {
        role: CellPatchInputArtifactRole,
        reason: ArtifactAvailabilityFailure,
    },
}

/// Runtime-only proof of exact, vector-independent cell-patch inputs.
///
/// This proves the nine-role record graph, canonical expected-set/context/producer payloads,
/// managed integrity, and a full footprint raw-plus-stock decode. Opaque coordinate availability
/// does not prove anchor correspondence or promote a source adapter.
#[derive(Clone, Copy, Eq, PartialEq)]
pub struct VerifiedCellPatchInputArtifactGraph {
    pub(crate) mode: CellPatchAssignmentMode,
    pub(crate) expected_cells_artifact_id: ArtifactId,
    pub(crate) expected_patches_artifact_id: ArtifactId,
    pub(crate) patch_context_artifact_id: ArtifactId,
    pub(crate) patch_footprints_artifact_id: ArtifactId,
    pub(crate) producer_artifact_id: ArtifactId,
    pub(crate) link_logical_digest: marklab_project::ContentDigest,
    pub(crate) assignment_count: u64,
    pub(crate) edge_count: u64,
}

impl fmt::Debug for VerifiedCellPatchInputArtifactGraph {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("VerifiedCellPatchInputArtifactGraph")
            .field("mode", &self.mode)
            .field("assignment_count", &self.assignment_count)
            .field("edge_count", &self.edge_count)
            .finish_non_exhaustive()
    }
}

impl VerifiedCellPatchInputArtifactGraph {
    pub fn assignment_count(self) -> u64 {
        self.assignment_count
    }

    pub fn edge_count(self) -> u64 {
        self.edge_count
    }

    pub fn logical_digest(self) -> marklab_project::ContentDigest {
        self.link_logical_digest
    }

    pub fn producer_artifact_id(self) -> ArtifactId {
        self.producer_artifact_id
    }
}

impl CellPatchLinkProducer {
    /// Validate the independent cell-patch input graph and fully decode its footprint artifact.
    ///
    /// # Errors
    ///
    /// Returns a role-only error for record, dependency, payload, domain, physical footprint, or
    /// managed availability drift. Opaque coordinate values, paths, IDs, and payload excerpts are
    /// never included.
    #[allow(clippy::too_many_arguments)]
    pub fn validate_cell_patch_input_artifact_graph(
        &self,
        producer_artifact_id: ArtifactId,
        expected_cells: &ExpectedCellSet,
        expected_patches: &ExpectedPatchSet,
        context: &PatchEmbeddingContext,
        footprints: &PatchFootprintSet,
        link: &CellPatchLink,
        catalog: &ArtifactCatalog,
        store: &LocalArtifactStore,
        budgets: EmbeddingColumnarBudgets,
    ) -> Result<VerifiedCellPatchInputArtifactGraph, CellPatchInputArtifactGraphError> {
        validate_domain_bindings(
            self,
            producer_artifact_id,
            expected_cells,
            expected_patches,
            context,
            footprints,
            link,
        )?;
        let ids = role_ids(self, producer_artifact_id, link);
        require_distinct_roles(&ids)?;
        let footprint_rows = u64::try_from(footprints.row_count())
            .map_err(|_| CellPatchInputArtifactGraphError::TableManifestMismatch)?;
        for (role, id) in ids {
            require_record_profile(
                required_record(catalog, role, id)?,
                role,
                Some(footprint_rows),
            )?;
        }
        let producer_record = required_record(
            catalog,
            CellPatchInputArtifactRole::Producer,
            producer_artifact_id,
        )?;
        if producer_record.content().digest() != link.producer_content_digest() {
            return binding_mismatch(CellPatchInputArtifactRole::Producer);
        }
        validate_dependencies(self, link, &ids, catalog)?;
        require_canonical_payload_for(
            store,
            catalog,
            CellPatchInputArtifactRole::ExpectedCells,
            link.expected_cells_artifact_id(),
            |reader| expected_cells.compare_canonical_reader(reader),
        )?;
        require_canonical_payload_for(
            store,
            catalog,
            CellPatchInputArtifactRole::ExpectedPatches,
            link.expected_patches_artifact_id(),
            |reader| expected_patches.compare_canonical_json_reader(reader),
        )?;
        require_canonical_payload_for(
            store,
            catalog,
            CellPatchInputArtifactRole::PatchContext,
            link.patch_context_artifact_id(),
            |reader| context.compare_canonical_json_reader(reader),
        )?;
        require_canonical_payload(
            store,
            producer_record,
            CellPatchInputArtifactRole::Producer,
            |reader| self.compare_canonical_json_reader(reader),
        )?;
        require_available_roles(
            store,
            catalog,
            &ids,
            &[
                CellPatchInputArtifactRole::SourceCoordinates,
                CellPatchInputArtifactRole::RunConfig,
                CellPatchInputArtifactRole::Environment,
                CellPatchInputArtifactRole::Converter,
            ],
        )?;
        let role = CellPatchInputArtifactRole::PatchFootprints;
        let footprint_record = required_record(catalog, role, link.patch_footprints_artifact_id())?;
        validate_physical_footprints(
            store,
            (role, footprint_record),
            expected_patches,
            context,
            footprints,
            budgets,
            |reason| CellPatchInputArtifactGraphError::FootprintPhysical { reason },
        )?;
        Ok(VerifiedCellPatchInputArtifactGraph {
            mode: link.mode(),
            expected_cells_artifact_id: link.expected_cells_artifact_id(),
            expected_patches_artifact_id: link.expected_patches_artifact_id(),
            patch_context_artifact_id: link.patch_context_artifact_id(),
            patch_footprints_artifact_id: link.patch_footprints_artifact_id(),
            producer_artifact_id,
            link_logical_digest: link.logical_digest(),
            assignment_count: u64::try_from(link.assignment_count()).map_err(|_| {
                CellPatchInputArtifactGraphError::DomainBindingMismatch {
                    role: CellPatchInputArtifactRole::ExpectedCells,
                }
            })?,
            edge_count: u64::try_from(link.edge_count()).map_err(|_| {
                CellPatchInputArtifactGraphError::DomainBindingMismatch {
                    role: CellPatchInputArtifactRole::PatchFootprints,
                }
            })?,
        })
    }
}

fn validate_domain_bindings(
    producer: &CellPatchLinkProducer,
    producer_artifact_id: ArtifactId,
    expected_cells: &ExpectedCellSet,
    expected_patches: &ExpectedPatchSet,
    context: &PatchEmbeddingContext,
    footprints: &PatchFootprintSet,
    link: &CellPatchLink,
) -> Result<(), CellPatchInputArtifactGraphError> {
    if link.expected_cells_logical_digest() != expected_cells.logical_digest()
        || link.assignment_count() != expected_cells.cells().len()
        || link
            .assignments()
            .iter()
            .zip(expected_cells.cells())
            .any(|(assignment, expected)| assignment.cell_id() != expected)
    {
        return binding_mismatch(CellPatchInputArtifactRole::ExpectedCells);
    }
    if link.expected_patches_artifact_id() != footprints.expected_patches_artifact_id()
        || link.expected_patches_logical_digest() != expected_patches.logical_digest()
        || footprints.expected_patches_logical_digest() != expected_patches.logical_digest()
        || expected_patches.owning_slide_id() != link.owning_slide_id()
    {
        return binding_mismatch(CellPatchInputArtifactRole::ExpectedPatches);
    }
    if link.patch_context_artifact_id() != footprints.patch_context_artifact_id()
        || link.patch_context_logical_digest() != context.logical_digest()
        || footprints.patch_context_logical_digest() != context.logical_digest()
        || context.owning_slide_id() != link.owning_slide_id()
    {
        return binding_mismatch(CellPatchInputArtifactRole::PatchContext);
    }
    if link.patch_footprints_logical_digest() != footprints.logical_digest() {
        return binding_mismatch(CellPatchInputArtifactRole::PatchFootprints);
    }
    if link.producer_artifact_id() != producer_artifact_id
        || link.mode() != producer.assignment_mode()
    {
        return binding_mismatch(CellPatchInputArtifactRole::Producer);
    }
    Ok(())
}

fn role_ids(
    producer: &CellPatchLinkProducer,
    producer_artifact_id: ArtifactId,
    link: &CellPatchLink,
) -> [(CellPatchInputArtifactRole, ArtifactId); 9] {
    [
        (
            CellPatchInputArtifactRole::ExpectedCells,
            link.expected_cells_artifact_id(),
        ),
        (
            CellPatchInputArtifactRole::ExpectedPatches,
            link.expected_patches_artifact_id(),
        ),
        (
            CellPatchInputArtifactRole::PatchContext,
            link.patch_context_artifact_id(),
        ),
        (
            CellPatchInputArtifactRole::PatchFootprints,
            link.patch_footprints_artifact_id(),
        ),
        (CellPatchInputArtifactRole::Producer, producer_artifact_id),
        (
            CellPatchInputArtifactRole::SourceCoordinates,
            producer.source_coordinates_artifact_id(),
        ),
        (
            CellPatchInputArtifactRole::RunConfig,
            producer.run_config_artifact_id(),
        ),
        (
            CellPatchInputArtifactRole::Environment,
            producer.environment_artifact_id(),
        ),
        (
            CellPatchInputArtifactRole::Converter,
            producer.converter_artifact_id(),
        ),
    ]
}

pub(super) fn profile(role: CellPatchInputArtifactRole) -> Profile {
    use CellPatchInputArtifactRole::*;
    match role {
        ExpectedPatches => record::profile(Shared::ExpectedPatches),
        PatchContext => record::profile(Shared::PatchContext),
        PatchFootprints => record::profile(Shared::PatchFootprints),
        Converter => record::profile(Shared::Converter),
        ExpectedCells => Profile::Payload(
            "marklab.cell_embedding_expected_cells",
            "application/vnd.marklab.embedding-expected-cells.v1",
        ),
        Producer => Profile::Payload(
            "marklab.cell_patch_link_producer",
            "application/vnd.marklab.cell-patch-link-producer.v1+json",
        ),
        SourceCoordinates => Profile::Payload(
            "marklab.cell_anchor_source_coordinates",
            "application/vnd.marklab.cell-anchor-source-coordinates.v1+binary",
        ),
        RunConfig => record::profile(Shared::RunConfig),
        Environment => record::profile(Shared::Environment),
    }
}

fn validate_dependencies(
    producer: &CellPatchLinkProducer,
    link: &CellPatchLink,
    role_ids: &[(CellPatchInputArtifactRole, ArtifactId)],
    catalog: &ArtifactCatalog,
) -> Result<(), CellPatchInputArtifactGraphError> {
    require_roots(
        catalog,
        role_ids,
        &[
            CellPatchInputArtifactRole::ExpectedCells,
            CellPatchInputArtifactRole::ExpectedPatches,
            CellPatchInputArtifactRole::PatchContext,
            CellPatchInputArtifactRole::SourceCoordinates,
            CellPatchInputArtifactRole::RunConfig,
            CellPatchInputArtifactRole::Environment,
            CellPatchInputArtifactRole::Converter,
        ],
    )?;
    require_dependencies_for(
        catalog,
        CellPatchInputArtifactRole::PatchFootprints,
        link.patch_footprints_artifact_id(),
        [
            link.expected_patches_artifact_id(),
            link.patch_context_artifact_id(),
        ],
    )?;
    require_dependencies_for(
        catalog,
        CellPatchInputArtifactRole::Producer,
        link.producer_artifact_id(),
        [
            producer.source_coordinates_artifact_id(),
            producer.run_config_artifact_id(),
            producer.environment_artifact_id(),
            producer.converter_artifact_id(),
        ],
    )
}
