#![cfg(feature = "cli")]

use crate::support::command::run_twice;

#[test]
fn rejection_abc_cli_publishes_byte_identical_replays_and_claims() {
    let input = serde_json::json!({
        "initial": [
            {"position_um": 0.0, "density": 0.25},
            {"position_um": 1.0, "density": 0.25},
            {"position_um": 2.0, "density": 0.25}
        ]
    });
    let result = run_twice(
        "bayes rejection-abc-growth-front --diffusion-um2-per-time 0 --carrying-capacity 1 \
         --final-time 1.0986122886681098 --time-step 0.1 --front-threshold-fraction 0.5 \
         --observed-final-mass 1 --mass-scale 0.02 --growth-rate-prior-min 0.5 \
         --growth-rate-prior-max 1.5 --epsilon 1 --accepted-draws 30 --maximum-proposals 10000 \
         --maximum-cell-steps-per-proposal 1000 --seed 20260825",
        input.to_string(),
    );
    assert_eq!(result["format"], "marklab.rejection_abc_growth_front");
    assert_eq!(result["accepted"].as_array().unwrap().len(), 30);
    assert_eq!(
        result["random_seed_namespace"],
        "rejection_abc_growth_front_v1_chacha20"
    );
    assert_eq!(
        result["claim_status"],
        "synthetic_abc_specialization_not_biological_calibration"
    );
}
