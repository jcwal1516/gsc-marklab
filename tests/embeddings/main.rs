//! Embedding import, artifact-graph and columnar tests, built as one test binary.
//!
//! Each `mod` below is one test file in this directory; `tests/workspace_contract.rs` fails if a
//! file here is not declared. Shared files from `tests/support/` are declared once, in `support`.

#[path = "../support"]
mod support {
    #[cfg(feature = "parquet")]
    pub mod cell_patch_columnar;
    #[cfg(feature = "parquet")]
    pub mod columnar_adversarial;
    #[cfg(feature = "parquet")]
    pub mod declared_scalar;
    #[allow(dead_code)]
    pub mod multiscale_columnar;
    #[cfg(feature = "parquet")]
    pub mod multiscale_matrix_columnar;
    #[cfg(feature = "parquet")]
    pub mod patch_region_columnar;
    #[cfg(feature = "cli")]
    pub mod runtime_features;

    #[cfg(feature = "parquet")]
    pub(crate) use columnar_adversarial::parquet_format;
}

// cellvit_embedding_artifact_graph's submodules name this module from the crate root.
#[cfg(feature = "parquet")]
use support::declared_scalar as declared_scalar_support;

// Shared by patch_region_link and the patch-region columnar tests. Its items are `pub(super)`,
// so it is declared here, where that means the whole crate.
#[path = "patch_region_link/support.rs"]
mod patch_region_link_support;

mod cell_patch_columnar_adversarial;
mod cell_patch_columnar_resources;
mod cell_patch_complementarity_project_cli;
mod cell_patch_input_artifact_graph;
mod cell_patch_link;
mod cellvit_embedding_artifact_graph;
mod cellvit_embedding_provenance;
mod cellvit_embedding_table;
mod cellvit_source_csv;
mod cellvit_source_import;
mod cellvit_source_npy;
mod cellvit_source_reconciliation;
mod columnar_read;
mod embedding_cross_covariance_project_cli;
mod embedding_spatial_dependence_envelope_project_cli;
mod local_embedding_roughness_project_cli;
#[allow(clippy::module_inception)]
#[path = "multiscale_embedding_artifact_graph.rs"]
mod multiscale_embedding_artifact_graph;
mod multiscale_embedding_differential;
mod multiscale_embedding_kernel_project_cli;
#[allow(clippy::module_inception)]
#[path = "multiscale_embedding_records.rs"]
mod multiscale_embedding_records;
mod multiscale_embedding_tables;
mod multiscale_matrix_columnar_adversarial;
mod multiscale_matrix_columnar_resources;
mod patch_overlap_embedding_dispersion;
mod patch_region_columnar_adversarial;
mod patch_region_columnar_resources;
mod patch_region_input_artifact_graph;
mod patch_region_link;
