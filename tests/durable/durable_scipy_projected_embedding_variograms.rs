#![cfg(feature = "cli")]

use crate::support::{
    bayes_inputs::projected_variograms::{embeddings, BINS, PROJECTED_VARIOGRAMS},
    input_files::InputFiles,
};

#[test]
fn projected_variograms_replay_without_a_second_scipy_execution() {
    let inputs = InputFiles::new(&[("--input", &embeddings()), ("--bins", BINS)]);
    let variograms =
        format!("projected-embedding-variograms {PROJECTED_VARIOGRAMS} --maximum-pair-visits 12");
    assert_eq!(
        inputs.run_bytes(&format!("bayes {variograms}")),
        inputs.replay_bytes(&variograms)
    );
}
