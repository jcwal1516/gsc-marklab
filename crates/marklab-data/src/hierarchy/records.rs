use std::collections::HashMap;

use marklab_core::{HierarchyId, HierarchyKind};
use thiserror::Error;

use crate::{HierarchyNode, RepeatedMeasureSet, ReplicationRole, ReplicationRoleKind};

use super::{
    construction::{kind_index, lineage_contains},
    HIERARCHY_KIND_COUNT,
};

#[derive(Debug)]
pub struct CohortHierarchy {
    pub(super) nodes: Box<[HierarchyNode]>,
    pub(super) index: HashMap<HierarchyId, usize>,
    pub(super) parent_indices: Box<[Option<usize>]>,
    pub(super) resolved_biological_units: Box<[Option<usize>]>,
    pub(super) biological_parent_indices: Box<[Option<usize>]>,
    pub(super) repeated_measure_sets: Box<[RepeatedMeasureSet]>,
    pub(super) summary: CohortDesignSummary,
}

impl CohortHierarchy {
    pub fn contains(&self, id: &HierarchyId) -> bool {
        self.index.contains_key(id)
    }

    pub fn node(&self, id: &HierarchyId) -> Option<&HierarchyNode> {
        self.index.get(id).map(|index| &self.nodes[*index])
    }

    /// Resolve the nearest explicitly declared biological unit for an object.
    ///
    /// Use [`Self::belongs_to_biological_unit`] when selecting an enclosing
    /// declared level, such as a patient above a biological specimen.
    pub fn resolved_biological_unit(&self, id: &HierarchyId) -> Option<&HierarchyId> {
        let index = *self.index.get(id)?;
        self.resolved_biological_units[index].map(|source| self.nodes[source].id())
    }

    /// Whether an object belongs to the named biological unit at any declared level.
    ///
    /// Returns `false` when either ID is absent or the second ID is not declared
    /// as a biological unit. No level is selected implicitly.
    pub fn belongs_to_biological_unit(
        &self,
        id: &HierarchyId,
        biological_unit: &HierarchyId,
    ) -> bool {
        let Some(index) = self.index.get(id).copied() else {
            return false;
        };
        let Some(unit_index) = self.index.get(biological_unit).copied() else {
            return false;
        };
        if !matches!(
            self.nodes[unit_index].replication_role(),
            ReplicationRole::BiologicalUnit
        ) {
            return false;
        }
        lineage_contains(
            self.resolved_biological_units[index],
            unit_index,
            &self.biological_parent_indices,
        )
    }

    pub fn repeated_measure_sets(&self) -> &[RepeatedMeasureSet] {
        &self.repeated_measure_sets
    }

    pub fn design_summary(&self) -> &CohortDesignSummary {
        &self.summary
    }

    pub fn parent(&self, id: &HierarchyId) -> Option<&HierarchyId> {
        let index = *self.index.get(id)?;
        self.parent_indices[index].map(|parent| self.nodes[parent].id())
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CohortDesignSummary {
    pub(super) object_counts: [usize; HIERARCHY_KIND_COUNT],
    pub(super) biological_unit_count: usize,
    pub(super) biological_subsample_count: usize,
    pub(super) technical_replicate_count: usize,
    pub(super) active_site_count: usize,
    pub(super) pair_set_count: usize,
    pub(super) repeated_set_count: usize,
    pub(super) multicore_biological_unit_count: usize,
    pub(super) multiregion_biological_unit_count: usize,
}

impl CohortDesignSummary {
    pub fn object_count(&self, kind: HierarchyKind) -> usize {
        self.object_counts[kind_index(kind)]
    }

    pub fn biological_unit_count(&self) -> usize {
        self.biological_unit_count
    }

    pub fn biological_subsample_count(&self) -> usize {
        self.biological_subsample_count
    }

    pub fn technical_replicate_count(&self) -> usize {
        self.technical_replicate_count
    }

    /// Enrollment/cohort sites reached by at least one declared biological unit.
    pub fn active_site_count(&self) -> usize {
        self.active_site_count
    }

    pub fn is_multisite(&self) -> bool {
        self.active_site_count > 1
    }

    /// Number of explicit repeated-measure sets with exactly two observations.
    pub fn pair_set_count(&self) -> usize {
        self.pair_set_count
    }

    /// Number of explicit repeated-measure sets with more than two observations.
    pub fn repeated_set_count(&self) -> usize {
        self.repeated_set_count
    }

    /// Biological units resolving at least two declared cores.
    pub fn multicore_biological_unit_count(&self) -> usize {
        self.multicore_biological_unit_count
    }

    /// Biological units resolving at least two non-nested regions.
    pub fn multiregion_biological_unit_count(&self) -> usize {
        self.multiregion_biological_unit_count
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum BiologicalSourceError {
    Missing,
    SelfReference,
    NotBiological,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum RepeatedMeasureLinkError {
    MissingBiologicalUnit,
    SourceNotBiological,
    /// The same biological unit already owns a set of this observation kind.
    DuplicateSet,
    MissingObservation {
        observation: HierarchyId,
    },
    DuplicateObservation {
        observation: HierarchyId,
    },
    ObservationDoesNotResolve {
        observation: HierarchyId,
        resolved: Option<HierarchyId>,
    },
}

#[derive(Clone, Debug, Error, Eq, PartialEq)]
pub enum HierarchyError {
    #[error("cohort hierarchy must declare at least one biological unit")]
    NoBiologicalUnit,
    #[error("duplicate hierarchy identity {id}")]
    DuplicateId { id: HierarchyId },
    #[error("conflicting parents for {id}: {first_parent:?} versus {second_parent:?}")]
    ConflictingParent {
        id: HierarchyId,
        first_parent: Option<HierarchyId>,
        second_parent: Option<HierarchyId>,
    },
    #[error("conflicting replication roles for {id}")]
    ConflictingReplicationRole { id: HierarchyId },
    #[error("missing parent for {child}: {parent:?}")]
    MissingParent {
        child: HierarchyId,
        /// Missing referenced parent, or `None` when the relation was omitted.
        parent: Option<HierarchyId>,
    },
    #[error("unsupported hierarchy nesting: {child} under {parent}")]
    UnsupportedNesting {
        child: HierarchyId,
        parent: HierarchyId,
    },
    #[error("hierarchy contains a parent cycle involving {nodes:?}")]
    Cycle { nodes: Vec<HierarchyId> },
    #[error("unsupported replication role {role:?} for {node}")]
    UnsupportedReplicationRole {
        node: HierarchyId,
        role: ReplicationRoleKind,
    },
    #[error("invalid biological source {biological_source} for {node}: {reason:?}")]
    InvalidBiologicalSource {
        node: HierarchyId,
        biological_source: HierarchyId,
        reason: BiologicalSourceError,
    },
    #[error("observation {observation} has no resolved biological unit")]
    UnresolvedBiologicalUnit { observation: HierarchyId },
    #[error("invalid repeated-measure set for {biological_unit}: {reason:?}")]
    InvalidRepeatedMeasureSet {
        biological_unit: HierarchyId,
        reason: RepeatedMeasureLinkError,
    },
}
