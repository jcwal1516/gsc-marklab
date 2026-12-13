#!/usr/bin/env python3
"""Isolated, pinned worker for general paired-feature fit/transform/evaluation."""

import json
import sys
from pathlib import Path

import jax
import numpy as np
import scipy

sys.path.append(str(Path(__file__).resolve().parent))

from marklab_worker_support.joint_embedding import run
from marklab_worker_support.protocol import (
    MIB,
    envelope,
    read_request,
    require_versions,
    run_worker,
    sha256_hex,
    worker_digests,
    write_result,
)


def main():
    require_versions(jax=jax.__version__, numpy=np.__version__, scipy=scipy.__version__)
    raw = read_request(34 * MIB)
    lock_digest, worker_digest = worker_digests(__file__)
    request = envelope(
        json.loads(raw),
        {"format", "version", "backend", "action", "input", "model"},
        "marklab.joint_embedding_request",
        ("jax", jax.__version__, lock_digest, worker_digest),
    )
    result = run(request["action"], request["input"], request["model"])
    result["backend"] = request["backend"]
    result["request_sha256"] = sha256_hex(raw)
    write_result(result)


if __name__ == "__main__":
    run_worker(main, "joint-embedding worker")
