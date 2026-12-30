#![cfg(feature = "cli")]

use crate::support::command::run;

#[test]
fn constant_treatment_matches_the_exact_exponential_decay() {
    let result = run(
        "simulate spatial-competition --diffusion-a-um2-per-time 0 --diffusion-b-um2-per-time 0 \
         --growth-a-per-time 0 --growth-b-per-time 0 --carrying-a 1 --carrying-b 1 \
         --competition-a-from-b 0 --competition-b-from-a 0 \
         --treatment-a-per-time 0.6931471805599453 --treatment-b-per-time 0 --final-time 1 \
         --time-step 0.1 --extinction-threshold-fraction 0.1 --record-every-steps 2 \
         --maximum-cell-species-steps 60",
        "position_um,density_a,density_b\n0,1,0.25\n1,1,0.25\n2,1,0.25\n",
    );
    assert_eq!(result["format"], "marklab.spatial_competition");
    for row in result["final_state"].as_array().expect("state") {
        assert!((row["density_a"].as_f64().unwrap() - 0.5).abs() < 1e-12);
        assert!((row["density_b"].as_f64().unwrap() - 0.25).abs() < 1e-12);
    }
    assert_eq!(result["outcome"], "coexistence");
    assert_eq!(result["solver"]["positivity_violations"], 0);
    assert_eq!(result["solver"]["completed_steps"], 10);
    assert_eq!(result["solver"]["cell_species_steps"], 60);
    assert_eq!(
        result["claim_status"],
        "experimental_ecological_simulation_not_causal_treatment_effect"
    );
}

#[test]
fn asymmetric_competition_records_species_a_exclusion() {
    let result = run(
        "simulate spatial-competition --diffusion-a-um2-per-time 0 --diffusion-b-um2-per-time 0 \
         --growth-a-per-time 1 --growth-b-per-time 1 --carrying-a 1 --carrying-b 1 \
         --competition-a-from-b 2 --competition-b-from-a 0.25 --treatment-a-per-time 0 \
         --treatment-b-per-time 0 --final-time 10 --time-step 0.01 \
         --extinction-threshold-fraction 0.1 --record-every-steps 100 \
         --maximum-cell-species-steps 10000",
        "position_um,density_a,density_b\n0,0.4,0.4\n1,0.4,0.4\n2,0.4,0.4\n",
    );
    assert_eq!(result["outcome"], "species_a_excluded");
    assert!(result["final_maximum_density_a"].as_f64().unwrap() < 0.1);
    assert!(result["final_maximum_density_b"].as_f64().unwrap() > 0.8);
    assert!(result["extinction_events"]
        .as_array()
        .unwrap()
        .iter()
        .any(|event| event["species"] == "a"));
}

#[test]
fn each_species_diffuses_at_its_own_rate() {
    let result = run(
        "simulate spatial-competition --diffusion-a-um2-per-time 0.25 \
         --diffusion-b-um2-per-time 0.05 --growth-a-per-time 0 --growth-b-per-time 0 \
         --carrying-a 1 --carrying-b 1 --competition-a-from-b 0 --competition-b-from-a 0 \
         --treatment-a-per-time 0 --treatment-b-per-time 0 --final-time 0.1 --time-step 0.1 \
         --extinction-threshold-fraction 0.1 --record-every-steps 1 --maximum-cell-species-steps 6",
        "position_um,density_a,density_b\n0,1,1\n0.5,0,0\n1,0,0\n",
    );
    // D dt / h^2 is 0.1 for A and 0.02 for B. The boundary node loses twice that.
    let expected = [(0.8, 0.96), (0.1, 0.02), (0.0, 0.0)];
    let rows = result["final_state"].as_array().expect("state");
    assert_eq!(rows.len(), expected.len());
    for (row, (a, b)) in rows.iter().zip(expected) {
        assert!(
            (row["density_a"].as_f64().unwrap() - a).abs() < 1e-12,
            "{row}"
        );
        assert!(
            (row["density_b"].as_f64().unwrap() - b).abs() < 1e-12,
            "{row}"
        );
    }
}
