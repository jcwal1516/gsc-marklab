//! Pathology study, multiplex, space, classifier and spectrum tests, built as one test binary.
//!
//! Each `mod` below is one test file in this directory; `tests/workspace_contract.rs` fails if a
//! file here is not declared. Shared files from `tests/support/` are declared once, in `support`.

#[path = "../support"]
mod support {
    pub mod multiplex_study;
}

mod classifier_cli;
mod multiplex_panel;
mod multiplex_study;
mod multiplex_study_cli;
mod pathology_architecture;
mod pathology_maps;
mod pathology_regional_assay_cli;
mod pathology_studies;
mod space;
mod spectrum_preprocess_cli;
