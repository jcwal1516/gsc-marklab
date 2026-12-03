#!/usr/bin/env python3
"""Pinned forward uncertainty propagation for conditional spatial mark interactions."""

import json
import sys
from pathlib import Path

import numpy as np
import scipy

sys.path.append(str(Path(__file__).resolve().parent))

from marklab_worker_support import conditional_mark, uncertain_marks
from marklab_worker_support.protocol import (
    MIB,
    exact,
    file_sha256,
    obj,
    read_request,
    require_versions,
    run_worker,
    sha256_hex,
    validate_backend,
    worker_digests,
    write_result,
)


def main():
    require_versions(numpy=np.__version__, scipy=scipy.__version__)
    raw = read_request(17 * MIB)
    request = obj(json.loads(raw), {"format", "version", "backend", "input"}, "request")
    exact(request["format"], "marklab.uncertain_mark_interactions_request", "request.format")
    exact(request["version"], 1, "request.version")
    lock, entry = worker_digests(__file__)
    source_digests = (
        entry + file_sha256(uncertain_marks.__file__) + file_sha256(conditional_mark.__file__)
    )
    validate_backend(
        request["backend"],
        "backend",
        name="scipy",
        version=scipy.__version__,
        lock_sha256=lock,
        worker_sha256=sha256_hex(source_digests.encode("ascii")),
    )
    result = uncertain_marks.run(request["input"])
    result["backend"] = request["backend"]
    result["request_sha256"] = sha256_hex(raw)
    write_result(result)


if __name__ == "__main__":
    run_worker(main, "uncertain-mark worker")
