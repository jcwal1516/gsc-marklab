use std::{fs, path::Path};

use assert_cmd::Command;
use serde_json::Value;

pub const MARKLAB: &str = env!("CARGO_BIN_EXE_marklab");

/// `binary` with the white-space separated words of `line`, then each `files` flag and its path.
pub fn command(binary: impl AsRef<Path>, line: &str, files: &[(&str, &Path)]) -> Command {
    let mut command = Command::new(binary.as_ref());
    command.args(line.split_whitespace());
    for (flag, path) in files {
        command.arg(flag).arg(path);
    }
    command
}

/// Run `marklab <line> --input <input> --out <output>` and return the JSON it writes.
#[track_caller]
pub fn run(line: &str, input: impl AsRef<[u8]>) -> Value {
    let directory = tempfile::tempdir().expect("tempdir");
    let output = directory.path().join("output");
    on_input(directory.path(), line, input.as_ref(), &output)
        .assert()
        .success();
    serde_json::from_slice(&fs::read(output).expect("result")).expect("JSON result")
}

/// `run` twice in fresh processes, which must write identical bytes.
#[track_caller]
pub fn run_twice(line: &str, input: impl AsRef<[u8]>) -> Value {
    serde_json::from_slice(&run_twice_bytes(line, input.as_ref())).expect("JSON result")
}

/// `run_twice`, returning the bytes. Both runs read one input file, because some results record
/// its path.
#[track_caller]
pub fn run_twice_bytes(line: &str, input: &[u8]) -> Vec<u8> {
    let directory = tempfile::tempdir().expect("tempdir");
    let [first, second] = ["first", "second"].map(|name| {
        let output = directory.path().join(name);
        on_input(directory.path(), line, input, &output)
            .assert()
            .success();
        fs::read(output).expect("result")
    });
    assert!(first == second, "{line} must replay");
    first
}

/// The same command must fail with `message` on standard error and write no result.
#[track_caller]
pub fn reject(line: &str, input: impl AsRef<[u8]>, message: &str) {
    let directory = tempfile::tempdir().expect("tempdir");
    let output = directory.path().join("output");
    on_input(directory.path(), line, input.as_ref(), &output)
        .assert()
        .code(1)
        .stderr(predicates::str::contains(message));
    assert!(!output.exists(), "{line} wrote a result: {message}");
}

fn on_input(directory: &Path, line: &str, contents: &[u8], output: &Path) -> Command {
    let input = directory.join("input");
    fs::write(&input, contents).expect("input");
    command(MARKLAB, line, &[("--input", &input), ("--out", output)])
}
