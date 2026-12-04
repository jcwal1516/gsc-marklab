"""Execute a bounded pathology regional-assay recipe in Marklab's Python environment."""

import json
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent))

import numpy
import scipy
import shapely

from marklab_worker_support.protocol import (
    MIB,
    ContractError,
    envelope,
    read_request,
    require_versions,
    run_worker,
    sha256_hex,
    worker_digests,
    write_result,
)
from marklab_worker_support.regional_assay import analyze


def unique_fields(pairs):
    fields = {}
    for key, value in pairs:
        if key in fields:
            raise ContractError(f"Duplicate JSON field {key!r}")
        fields[key] = value
    return fields


def main():
    require_versions(numpy=numpy.__version__, scipy=scipy.__version__, shapely=shapely.__version__)
    raw = read_request(17 * MIB)
    lock_digest, worker_digest = worker_digests(__file__)
    request = envelope(
        json.loads(raw, object_pairs_hook=unique_fields),
        {"format", "version", "backend", "recipe"},
        "marklab.regional_assay_request",
        ("scipy", scipy.__version__, lock_digest, worker_digest),
    )
    result = analyze(request["recipe"])
    result.update(
        format="marklab.regional_assay",
        version=1,
        claim_status="research_only",
        runtime={
            "numpy": numpy.__version__,
            "scipy": scipy.__version__,
            "shapely": shapely.__version__,
        },
        backend=request["backend"],
        request_sha256=sha256_hex(raw),
    )
    write_result(result, max_bytes=16 * MIB)


if __name__ == "__main__":
    run_worker(main, "regional assay")
