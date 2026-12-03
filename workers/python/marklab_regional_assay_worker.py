"""Execute a bounded pathology regional-assay recipe in Marklab's Python environment."""

import json
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent))

import numpy
import scipy
import shapely

from marklab_worker_support import versions
from marklab_worker_support.protocol import (
    MIB,
    read_request,
    require_versions,
    run_worker,
    write_result,
)
from marklab_worker_support.regional_assay import analyze


def unique_fields(pairs):
    fields = {}
    for key, value in pairs:
        if key in fields:
            raise ValueError(f"Duplicate JSON field {key!r}")
        fields[key] = value
    return fields


def main():
    require_versions(numpy=numpy.__version__, scipy=scipy.__version__)
    if shapely.__version__ != versions.SHAPELY:
        raise ValueError(f"Regional assay geometry requires the pinned Shapely {versions.SHAPELY}")
    request = json.loads(read_request(16 * MIB), object_pairs_hook=unique_fields)
    result = analyze(request)
    result.update(
        format="marklab.regional_assay",
        version=1,
        claim_status="research_only",
        runtime={
            "numpy": numpy.__version__,
            "scipy": scipy.__version__,
            "shapely": shapely.__version__,
        },
    )
    write_result(result, max_bytes=16 * MIB)


if __name__ == "__main__":
    run_worker(main, "regional assay")
