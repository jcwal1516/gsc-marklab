#![cfg(feature = "cli")]

use crate::support::{
    bayes_inputs::gridded_lgcp::{three_by_three, THREE_BY_THREE},
    input_files::InputFiles,
};

#[test]
fn seeded_lgcp_posterior_patterns_are_exactly_cell_bounded_and_repeatable() {
    let (events, grid) = three_by_three();
    let inputs = InputFiles::new(&[("--events", &events), ("--grid", &grid)]);
    let command = format!(
        "bayes simulate-gridded-lgcp-posterior-predictive {THREE_BY_THREE} --seed 16101 \
         --replicates 8 --prediction-seed 16102 --maximum-total-points 100000"
    );
    let first_bytes = inputs.run_bytes(&command);
    assert_eq!(first_bytes, inputs.run_bytes(&command));
    let result: serde_json::Value =
        serde_json::from_slice(&first_bytes).expect("LGCP predictive JSON");
    assert_eq!(
        result["format"],
        "marklab.bayesian_gridded_lgcp_posterior_predictive"
    );
    assert_eq!(result["fit_state"], "complete");
    assert_eq!(
        result["claim_status"],
        "experimental_discretized_prediction"
    );
    let patterns = result["patterns"].as_array().expect("patterns");
    assert_eq!(patterns.len(), 8);
    let mut totals = Vec::new();
    for (replicate, pattern) in patterns.iter().enumerate() {
        assert_eq!(pattern["replicate"].as_u64().unwrap(), replicate as u64);
        let counts = pattern["cell_counts"].as_array().expect("cell counts");
        assert_eq!(counts.len(), 9);
        let total = pattern["total_count"].as_u64().unwrap();
        assert_eq!(
            counts
                .iter()
                .map(|value| value.as_u64().unwrap())
                .sum::<u64>(),
            total
        );
        let points = pattern["points"].as_array().expect("points");
        assert_eq!(points.len() as u64, total);
        for point in points {
            let x = point["x_um"].as_f64().unwrap();
            let y = point["y_um"].as_f64().unwrap();
            let ix = point["ix"].as_u64().unwrap();
            let iy = point["iy"].as_u64().unwrap();
            assert!((0.0..3.0).contains(&x));
            assert!((0.0..3.0).contains(&y));
            assert_eq!(ix, x.floor() as u64);
            assert_eq!(iy, y.floor() as u64);
        }
        totals.push(total);
    }
    assert!(totals.iter().sum::<u64>() <= 100_000);
    assert!(totals.windows(2).any(|pair| pair[0] != pair[1]));
    assert_eq!(
        result["approximation"]["location_rule"],
        "uniform_within_exact_full_cell"
    );
    assert_eq!(
        result["approximation"]["continuous_intensity_bound"],
        "not_available"
    );
}
