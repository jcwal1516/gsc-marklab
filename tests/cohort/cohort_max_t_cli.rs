#![cfg(feature = "cli")]

use std::{fs, path::Path};

use super::cohort_max_t_project_cli::table;
use crate::support::command::{command, run, MARKLAB};

#[test]
fn max_t_cli_matches_observed_hand_oracle() {
    let result = run(
        "cohort max-t --group-a A --group-b B --permutations 99 --seed 41 --alpha 0.05",
        "patient_id,group,endpoint,value\n\
a-1,A,e1,8\n\
a-1,A,e2,4\n\
a-2,A,e1,9\n\
a-2,A,e2,7\n\
b-1,B,e1,1\n\
b-1,B,e2,2\n\
b-2,B,e1,2\n\
b-2,B,e2,3\n",
    );
    assert_eq!(result["format"], "marklab.cohort_max_t");
    assert_eq!(result["version"], 1);
    assert_eq!(result["design"]["randomization_unit"], "patient");
    assert!(result["design"].get("blocked").is_none());
    assert!(result["design"].get("block_count").is_none());
    assert_eq!(result["endpoints"][0]["endpoint"], "e1");
    assert_eq!(result["endpoints"][0]["effect_group_a_minus_group_b"], 7.0);
    assert!(
        (result["endpoints"][0]["studentized_statistic"]
            .as_f64()
            .expect("e1 statistic")
            - 9.899_494_936_611_665)
            .abs()
            < 1e-12
    );
    assert_eq!(result["endpoints"][1]["endpoint"], "e2");
    assert_eq!(result["endpoints"][1]["effect_group_a_minus_group_b"], 3.0);
    assert!(
        (result["endpoints"][1]["studentized_statistic"]
            .as_f64()
            .expect("e2 statistic")
            - 1.897_366_596_101_027_5)
            .abs()
            < 1e-12
    );
    assert_eq!(result["permutations"], 99);
}

#[test]
fn max_t_cli_accepts_complete_patient_blocks_for_the_endpoint_family() {
    let result = run(
        "cohort max-t --group-a A --group-b B --permutations 99 --seed 41 --alpha 0.05",
        table(),
    );
    assert_eq!(result["format"], "marklab.cohort_max_t");
    assert_eq!(result["design"]["randomization_unit"], "patient");
    assert_eq!(result["design"]["null_family"], "population_independence");
    assert_eq!(result["design"]["blocked"], true);
    assert_eq!(result["design"]["block_count"], 2);
    assert_eq!(result["groups"]["group_a_patients"], 4);
    assert_eq!(result["groups"]["group_b_patients"], 4);
    assert_eq!(result["permutations"], 99);
}

#[test]
fn max_t_cli_exposes_step_down_adjustment_for_the_complete_endpoint_family() {
    let line = "cohort max-t --group-a A --group-b B --permutations 199 --seed 41 --alpha 0.05";
    let csv = "patient_id,group,endpoint,value\n\
a-1,A,strong,8\n\
a-1,A,middle,4\n\
a-1,A,weak,2\n\
a-2,A,strong,9\n\
a-2,A,middle,7\n\
a-2,A,weak,5\n\
b-1,B,strong,1\n\
b-1,B,middle,2\n\
b-1,B,weak,3\n\
b-2,B,strong,2\n\
b-2,B,middle,3\n\
b-2,B,weak,4\n";
    let single_step = run(line, csv);
    let step_down = run(&format!("{line} --step-down"), csv);

    assert_eq!(step_down["design"]["correction"], "step_down_max_t");
    assert_eq!(step_down["design"]["randomization_unit"], "patient");
    assert_eq!(
        step_down["endpoints"]
            .as_array()
            .expect("step-down array")
            .len(),
        single_step["endpoints"]
            .as_array()
            .expect("single-step array")
            .len()
    );
    for index in 0..3 {
        assert_eq!(
            step_down["endpoints"][index]["endpoint"],
            single_step["endpoints"][index]["endpoint"]
        );
        assert!(
            step_down["endpoints"][index]["adjusted_p_value"]
                .as_f64()
                .expect("step-down p-value")
                <= single_step["endpoints"][index]["adjusted_p_value"]
                    .as_f64()
                    .expect("single-step p-value")
        );
    }
    let mut ordered = step_down["endpoints"]
        .as_array()
        .expect("endpoint array")
        .iter()
        .map(|endpoint| {
            (
                endpoint["studentized_statistic"]
                    .as_f64()
                    .expect("statistic")
                    .abs(),
                endpoint["adjusted_p_value"]
                    .as_f64()
                    .expect("step-down p-value"),
            )
        })
        .collect::<Vec<_>>();
    ordered.sort_by(|left, right| right.0.total_cmp(&left.0));
    assert!(ordered.windows(2).all(|pair| pair[0].1 <= pair[1].1));
}

#[test]
fn max_t_cli_reads_tables_up_to_512_mib() {
    let directory = tempfile::tempdir().expect("tempdir");
    let output = directory.path().join("result.json");
    let max_t = |input: &Path| {
        command(
            MARKLAB,
            "cohort max-t --group-a A --group-b B --permutations 9 --seed 41 --alpha 0.05",
            &[("--input", input), ("--out", &output)],
        )
        .assert()
    };

    let patients = 300_000;
    let mut table = String::from("patient_id,group,endpoint,value\n");
    for index in 0..patients {
        let group = if index % 2 == 0 { "A" } else { "B" };
        for endpoint in 0..2 {
            table.push_str(&format!(
                "patient-{index:016},{group},e{endpoint},{}\n",
                (index * 7 + endpoint) % 11
            ));
        }
    }
    assert!(table.len() > 17 * 1024 * 1024);
    let large = directory.path().join("large.csv");
    fs::write(&large, table).expect("large table");
    max_t(&large).success();
    let result: serde_json::Value =
        serde_json::from_slice(&fs::read(&output).expect("result")).expect("JSON");
    assert_eq!(result["groups"]["group_a_patients"], patients / 2);
    assert_eq!(result["endpoints"].as_array().expect("endpoints").len(), 2);

    let oversized = directory.path().join("oversized.csv");
    fs::File::create(&oversized)
        .expect("oversized table")
        .set_len(512 * 1024 * 1024 + 1)
        .expect("sparse length");
    max_t(&oversized)
        .failure()
        .stderr(predicates::str::contains(
            "input exceeds the 536870912-byte limit",
        ));
}
