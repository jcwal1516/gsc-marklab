#![allow(dead_code, reason = "each test binary uses a different part")]

use std::{
    fs,
    io::{self, Write},
    process::Command,
};

/// Accepts a few bytes per call, so a writer that ignores short writes corrupts its output.
#[derive(Default)]
pub(crate) struct FragmentingWriter {
    pub(crate) bytes: Vec<u8>,
    calls: usize,
}

impl Write for FragmentingWriter {
    fn write(&mut self, buffer: &[u8]) -> io::Result<usize> {
        const FRAGMENTS: [usize; 7] = [1, 3, 2, 7, 5, 11, 4];
        let maximum = FRAGMENTS[self.calls % FRAGMENTS.len()];
        self.calls += 1;
        let written = buffer.len().min(maximum);
        self.bytes.extend_from_slice(&buffer[..written]);
        Ok(written)
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

#[track_caller]
pub(crate) fn fresh_process_output(child: &str, output_variable: &str) -> Vec<u8> {
    let directory = tempfile::tempdir().expect("temporary directory");
    let executable = std::env::current_exe().expect("current test executable");
    let [first, second] = ["first", "second"].map(|name| {
        let path = directory.path().join(name);
        let status = Command::new(&executable)
            .arg("--exact")
            .arg(child)
            .env(output_variable, &path)
            .status()
            .expect("run fresh writer process");
        assert!(status.success(), "{name} {child} failed: {status}");
        fs::read(path).expect("child output")
    });
    assert_eq!(first, second);
    first
}
