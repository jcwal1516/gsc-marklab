from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

import jax
import numpy as np
import scipy

from .protocol import (
    ContractError,
    exact,
    read_request,
    require_versions,
    sha256_hex,
    write_result,
)


def start(maximum_bytes: int) -> tuple[Any, bytes]:
    require_versions(jax=jax.__version__, numpy=np.__version__, scipy=scipy.__version__)
    jax.config.update("jax_enable_x64", True)
    raw = read_request(maximum_bytes)
    return json.loads(raw), raw


def start_model(maximum_bytes: int, request_format: str) -> tuple[Any, bytes]:
    """Model workers name the identity field that differs; registration workers do not."""
    request, raw = start(maximum_bytes)
    exact(request["format"], request_format, "request.format")
    exact(request["version"], 1, "request.version")
    return request, raw


def serve_registration(
    maximum_bytes: int, request_format: str, register: Callable[[Any, str], dict[str, Any]]
) -> None:
    request, raw = start(maximum_bytes)
    if request["format"] != request_format or request["version"] != 1:
        raise ContractError("request identity mismatch")
    write_result(register(request, sha256_hex(raw)))
