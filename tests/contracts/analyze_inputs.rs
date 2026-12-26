use std::{
    fs,
    path::{Path, PathBuf},
};

use assert_cmd::Command;
use serde_json::Value;
use tempfile::TempDir;

pub(crate) const CELLS: &str = "x_um,y_um,mark,case_id,timepoint,protein,valid_tumor,valid_ihc\n\
0.0,0.0,1,case_001,post,MSH6,true,true\n\
1.0,0.0,0,case_001,post,MSH6,true,true\n\
2.0,0.0,1,case_001,post,MSH6,true,true\n\
3.0,0.0,0,case_001,post,MSH6,true,true\n";
pub(crate) const MASK: &str =
    r#"{"type":"MultiPolygon","coordinates":[[[[-1,-1],[4,-1],[4,1],[-1,1],[-1,-1]]]]}"#;

pub(crate) fn write_config(path: &Path, memory_budget_mib: usize) {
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

/// A directory with `CELLS`, `MASK` and a 512 MiB configuration, and the paths of the three.
pub(crate) fn inputs() -> (TempDir, PathBuf, PathBuf, PathBuf) {
    let directory = tempfile::tempdir().expect("temporary directory");
    let cells = directory.path().join("cells.csv");
    let mask = directory.path().join("mask.geojson");
    let config = directory.path().join("config.toml");
    fs::write(&cells, CELLS).expect("cells");
    fs::write(&mask, MASK).expect("mask");
    write_config(&config, 512);
    (directory, cells, mask, config)
}

pub(crate) fn edit_config(config: &Path, from: &str, to: &str) {
    let text = fs::read_to_string(config).expect("config");
    assert!(text.contains(from), "config lacks {from:?}");
    fs::write(config, text.replace(from, to)).expect("config");
}

pub(crate) fn marklab() -> Command {
    Command::cargo_bin("marklab").expect("binary")
}

pub(crate) fn analyze(
    cells: &Path,
    mask: &Path,
    config: &Path,
    out: &Path,
    threads: &str,
) -> Command {
    let mut command = marklab();
    command.arg("analyze").arg("--cells").arg(cells);
    command.arg("--mask").arg(mask).arg("--config").arg(config);
    command.arg("--out").arg(out).args(["--threads", threads]);
    command
}

pub(crate) fn read_json(path: &Path) -> Value {
    let bytes = fs::read(path).unwrap_or_else(|error| panic!("{}: {error}", path.display()));
    serde_json::from_slice(&bytes).expect("JSON")
}
