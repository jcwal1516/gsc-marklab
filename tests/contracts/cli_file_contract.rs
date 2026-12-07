//! Inputs must be regular files read within their limits, and outputs are published
//! exclusively: a second run to the same path fails and leaves the first file untouched.

use std::{fmt::Write as _, fs, path::Path};

use assert_cmd::Command;
use predicates::str::contains;

const CELLS: &str = "x_um,y_um,mark,case_id,timepoint,protein,valid_tumor,valid_ihc\n\
0.0,0.0,1,case_001,post,MSH6,true,true\n\
1.0,0.0,0,case_001,post,MSH6,true,true\n\
2.0,0.0,1,case_001,post,MSH6,true,true\n\
3.0,0.0,0,case_001,post,MSH6,true,true\n";
const MASK: &str =
    r#"{"type":"MultiPolygon","coordinates":[[[[-1,-1],[4,-1],[4,1],[-1,1],[-1,-1]]]]}"#;

fn marklab() -> Command {
    Command::cargo_bin("marklab").expect("binary")
}

fn path(path: &Path) -> &str {
    path.to_str().expect("UTF-8 path")
}

fn write_config(path: &Path, memory_budget_mib: usize) {
    fs::write(
        path,
        format!(
            r#"
[analysis]
mark_label = "marked"
use_probabilistic_marks = false
analyze_components = "auto"

[validation]
n_min = 4
n_marked_min = 1
n_unmarked_min = 1
p_min = 0.01
p_max = 0.99
area_min_um2 = 1.0
k_shell_min = 1
largest_interpretable_scale_fraction = 0.33
valid_mask_fraction_min = 0.5

[spectrum]
k_shells = 8
low_k_shells = 2
fit_low_k_alpha = true
anisotropy_low_k_shells = 3

[periodogram]
enabled = false

[multiscale_residual]
enabled = false
territory_detection = false
min_territory_z = 2.5

[permutation]
b = 9
seed = 123
stratified = false
strata_fields = []

[inference]
family_wise_alpha = 0.25

[performance]
threads = 1
memory_budget_mib = {memory_budget_mib}
k_chunk_modes = 16
strict_repro = false
save_intermediates = false

[output]
write_parquet_curves = false
write_geojson_territories = true
write_figures = false
write_run_manifest = true
"#
        ),
    )
    .expect("write config");
}

fn analyze(cells: &Path, mask: &Path, config: &Path, out: &Path) -> Command {
    let mut command = marklab();
    command.args([
        "analyze",
        "--cells",
        path(cells),
        "--mask",
        path(mask),
        "--config",
        path(config),
        "--out",
        path(out),
        "--threads",
        "1",
    ]);
    command
}

#[test]
fn analyze_rejects_a_directory_as_the_cell_table() {
    let dir = tempfile::tempdir().expect("temporary directory");
    let cells = dir.path().join("cells.csv");
    let mask = dir.path().join("mask.geojson");
    let config = dir.path().join("config.toml");
    fs::create_dir(&cells).expect("directory named like a cell table");
    fs::write(&mask, MASK).expect("mask");
    write_config(&config, 512);

    analyze(&cells, &mask, &config, &dir.path().join("out"))
        .assert()
        .failure()
        .stderr(contains(format!(
            "cell table {} must be a regular file",
            cells.display()
        )));
}

#[test]
fn analyze_stops_loading_once_the_retained_cells_exceed_the_memory_budget() {
    let dir = tempfile::tempdir().expect("temporary directory");
    let cells = dir.path().join("cells.csv");
    let mask = dir.path().join("mask.geojson");
    let config = dir.path().join("config.toml");
    // 17 bytes of point storage per cell: 70,000 cells exceed a 1 MiB budget. A malformed row
    // after them shows the load stopped there instead of reading the whole table first.
    let mut table =
        String::from("x_um,y_um,mark,case_id,timepoint,protein,valid_tumor,valid_ihc\n");
    for index in 0..70_000 {
        let (x, y) = (index % 300, index / 300);
        writeln!(table, "{x},{y},{},case_001,post,MSH6,true,true", index % 2).expect("row");
    }
    table.push_str("not-a-number,0,0,case_001,post,MSH6,true,true\n");
    fs::write(&cells, table).expect("cells");
    fs::write(
        &mask,
        r#"{"type":"MultiPolygon","coordinates":[[[[-1,-1],[301,-1],[301,301],[-1,301],[-1,-1]]]]}"#,
    )
    .expect("mask");
    write_config(&config, 1);

    analyze(&cells, &mask, &config, &dir.path().join("out"))
        .assert()
        .failure()
        .stderr(contains("exceeds configured budget 1 MiB"));
}

#[test]
fn analyze_refuses_to_replace_an_existing_timings_file() {
    let dir = tempfile::tempdir().expect("temporary directory");
    let cells = dir.path().join("cells.csv");
    let mask = dir.path().join("mask.geojson");
    let config = dir.path().join("config.toml");
    let timings = dir.path().join("timings.json");
    fs::write(&cells, CELLS).expect("cells");
    fs::write(&mask, MASK).expect("mask");
    write_config(&config, 512);

    analyze(&cells, &mask, &config, &dir.path().join("first"))
        .args(["--timings", path(&timings)])
        .assert()
        .success();
    let first = fs::read(&timings).expect("timings");

    analyze(&cells, &mask, &config, &dir.path().join("second"))
        .args(["--timings", path(&timings)])
        .assert()
        .failure()
        .stderr(contains(format!(
            "output already exists: {}",
            timings.display()
        )));
    assert_eq!(fs::read(&timings).expect("timings"), first);
    // The existing timings file is refused before any work, so no output directory appears.
    assert!(!dir.path().join("second").exists());
}

#[test]
fn simulate_refuses_to_replace_an_existing_cell_table() {
    let dir = tempfile::tempdir().expect("temporary directory");
    let out = dir.path().join("random.csv");
    let simulate = |seed: &str| {
        let mut command = marklab();
        command.args([
            "simulate",
            "random-labeling",
            "--n",
            "10",
            "--p",
            "0.3",
            "--seed",
            seed,
            "--out",
            path(&out),
        ]);
        command
    };

    simulate("7").assert().success();
    let first = fs::read(&out).expect("simulation");

    simulate("8").assert().failure().stderr(contains(format!(
        "output already exists: {}",
        out.display()
    )));
    assert_eq!(fs::read(&out).expect("simulation"), first);
}

#[test]
fn profile_plan_refuses_to_replace_an_existing_plan() {
    let dir = tempfile::tempdir().expect("temporary directory");
    let out = dir.path().join("plan.md");
    let profile_plan = |workload: &str| {
        let mut command = marklab();
        command.args(["profile-plan", "--workload", workload, "--out", path(&out)]);
        command
    };

    profile_plan("first").assert().success();
    let first = fs::read(&out).expect("plan");

    profile_plan("second")
        .assert()
        .failure()
        .stderr(contains(format!(
            "output already exists: {}",
            out.display()
        )));
    assert_eq!(fs::read(&out).expect("plan"), first);
}
