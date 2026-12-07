//! CLI, API, configuration, identifier, policy and runtime contracts, built as one test binary.
//!
//! Each `mod` below is one test file in this directory; `tests/workspace_contract.rs` fails if a
//! file here is not declared. Shared files from `tests/support/` are declared once, in `support`.

#[path = "../support"]
mod support {
    pub mod pattern;
    #[cfg(feature = "cli")]
    pub mod worker_sources;
}

mod api_contract;
mod binary_file_contract;
mod cli;
mod cli_discovery;
mod cli_file_contract;
mod config_v02;
mod coordinate_frames;
mod data_hierarchy;
mod diagnostics_interfaces;
mod identifier_and_position_rule_cli;
mod identifier_rule;
mod measurement_status;
mod numerics_stable_primitives_cli;
mod performance_contract;
mod policy_execution_mode_cli;
mod policy_result_maturity_cli;
mod policy_validation_ladder_cli;
mod project_workflow;
mod python_backend_runtime;
mod python_worker_startup;
mod result_document;
mod workflow_contract;
