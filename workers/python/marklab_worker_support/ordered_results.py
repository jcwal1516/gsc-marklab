"""Entry point of the workers whose results keep insertion order and have no final newline.

``protocol.serve`` sorts keys and ends with a newline, so switching a worker from one to the
other changes its output bytes.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

from .protocol import MIB, integer, read_request, sha256_hex, worker_digests, write_result


def serve(
    worker_file: str | Path,
    max_input_bytes: int,
    validate: Callable[[Any, str, str], dict[str, Any]],
    run: Callable[[dict[str, Any]], dict[str, Any]],
    result_format: str,
) -> None:
    """Answer one request from stdin with a version-one ``result_format`` result.

    ``validate(request, lock_sha256, worker_sha256)`` returns the checked request. ``run`` returns
    the fields that follow ``format``, ``version``, ``backend`` and ``request_sha256``.
    """
    lock_sha256, worker_sha256 = worker_digests(worker_file)
    raw = read_request(max_input_bytes)
    request = validate(json.loads(raw), lock_sha256, worker_sha256)
    resources = request["resources"]
    output_limit = integer(
        resources["maximum_output_bytes"], "resources.maximum_output_bytes", 1, 16 * MIB
    )
    integer(resources["timeout_seconds"], "resources.timeout_seconds", 1, 3_600)
    result = {
        "format": result_format,
        "version": 1,
        "backend": request["backend"],
        "request_sha256": sha256_hex(raw),
        **run(request),
    }
    write_result(result, max_bytes=output_limit, sort_keys=False, newline=False)
