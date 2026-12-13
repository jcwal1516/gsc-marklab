//! The worker source digest that requests bind, as the Python workers compute it.

use std::{path::Path, process::Command};

const PROGRAM: &str = "import sys; from pathlib import Path; worker = Path(sys.argv[1]); \
sys.path.insert(0, str(worker.parent)); \
from marklab_worker_support.protocol import worker_digests; print(worker_digests(worker)[1])";

/// `protocol.worker_digests(worker)[1]` from the `workers/python` tree that holds `worker`.
pub fn worker_source_sha256(worker: &Path) -> String {
    let checkout = Path::new(env!("CARGO_MANIFEST_DIR"));
    let interpreter = marklab::backend::python_backend_interpreter(checkout).expect("interpreter");
    let output = Command::new(interpreter)
        .args(["-I", "-B", "-c", PROGRAM])
        .arg(worker)
        .output()
        .expect("run the worker digest");
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    String::from_utf8(output.stdout)
        .expect("UTF-8 digest")
        .trim()
        .to_owned()
}
