#![cfg(feature = "cli")]

use crate::support::input_files::InputFiles;

#[test]
fn smc_abc_replays_across_processes_without_repeating_simulations() {
    let inputs = InputFiles::new(&[(
        "--input",
        r#"{"initial":[{"position_um":0.0,"density":0.25},{"position_um":1.0,"density":0.25},{"position_um":2.0,"density":0.25}]}"#,
    )]);
    let smc = "smc-abc-growth-front --diffusion-um2-per-time 0 --carrying-capacity 1 \
         --final-time 1.0986122886681098 --time-step 0.1 --front-threshold-fraction 0.5 \
         --observed-final-mass 1 --mass-scale 0.02 --growth-rate-prior-min 0.5 \
         --growth-rate-prior-max 1.5 --epsilon-schedule 5,2,1 --particles 64 \
         --maximum-proposals-per-stage 10000 --maximum-cell-steps-per-proposal 1000 \
         --seed 20260825";
    assert_eq!(
        inputs.run(&format!("bayes {smc}")),
        inputs.assert_replays(smc)
    );
    inputs.assert_executes_again(
        &smc.replace("--growth-rate-prior-max 1.5", "--growth-rate-prior-max 1.6"),
    );
}
