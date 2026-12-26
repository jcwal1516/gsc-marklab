"""A worker reads one JSON request from stdin and writes one canonical JSON result to stdout. On
failure it prints one line to stderr and exits with status 2. The Rust caller computes the same
digests that ``worker_digests`` computes and places them in the request's backend block.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import sys
from collections.abc import Callable, Collection
from pathlib import Path
from typing import Any, NoReturn

from . import versions

MIB = 1024 * 1024

DEFAULT_MAX_OUTPUT_BYTES = 16 * MIB
"""Output ceiling for workers whose contract sets none; equals the Rust transport limit."""

CONTRACT_ERRORS = (KeyError, TypeError, ValueError)
"""Failures that contract-checking workers report; other exceptions propagate unchanged."""

BACKEND_KEYS = frozenset(
    {"name", "version", "python_version", "environment_lock_sha256", "worker_sha256"}
)


class ContractError(ValueError):
    """The request, a derived input, or a result violates the worker contract."""


def exact(value: Any, expected: Any, path: str) -> None:
    if value != expected:
        raise ContractError(f"{path} must equal {expected!r}")


def obj(value: Any, keys: Collection[str], path: str) -> dict[str, Any]:
    if not isinstance(value, dict) or set(value) != set(keys):
        actual = set(value) if isinstance(value, dict) else set()
        missing = sorted(set(keys) - actual)
        unknown = sorted(actual - set(keys))
        raise ContractError(f"{path} fields differ: missing={missing}, unknown={unknown}")
    return value


def fields(value: Any, required: set[str], optional: set[str], path: str) -> dict[str, Any]:
    if (
        not isinstance(value, dict)
        or not required <= value.keys()
        or value.keys() - required - optional
    ):
        raise ContractError(f"{path}: missing or unknown fields")
    return value


MAX_IDENTIFIER_BYTES = 255
"""UTF-8 byte ceiling of one identifier; equals ``marklab_core::MAX_ID_BYTES``."""

# Rust's ``str::trim`` removes exactly the Unicode White_Space code points listed here, and
# ``char::is_control`` is exactly general category Cc (U+0000-U+001F and U+007F-U+009F, a set
# Unicode never changes). Python's ``str.strip()`` also removes U+001C-U+001F, so stripping and
# comparing would differ from Rust only on code points that the control check rejects anyway.
# Spelling both sets out keeps the answer identical to Rust whatever Unicode database this
# Python carries.
_WHITE_SPACE = frozenset("\t\n\x0b\x0c\r \x85\xa0                　")


def _is_control(character: str) -> bool:
    return character <= "\x1f" or "\x7f" <= character <= "\x9f"


def is_identifier(value: Any) -> bool:
    """Equal to ``marklab_core::is_valid_identifier``. A string holding a lone surrogate has no
    UTF-8 form, and no Rust string can hold one, so it is rejected.
    """
    if (
        not isinstance(value, str)
        or not value
        or len(value) > MAX_IDENTIFIER_BYTES
        or value[0] in _WHITE_SPACE
        or value[-1] in _WHITE_SPACE
        or any(_is_control(character) for character in value)
    ):
        return False
    try:
        return len(value.encode("utf-8")) <= MAX_IDENTIFIER_BYTES
    except UnicodeEncodeError:
        return False


def identifier(value: Any, path: str) -> str:
    if not is_identifier(value):
        raise ContractError(
            f"{path} must be a nonempty identifier of at most 255 bytes without surrounding "
            "whitespace or control characters"
        )
    return value


def identities(value: Any, path: str, low: int, high: int) -> list[str]:
    if (
        not isinstance(value, list)
        or not low <= len(value) <= high
        or not all(is_identifier(item) for item in value)
        or len(set(value)) != len(value)
    ):
        raise ContractError(f"{path} identities are invalid")
    return value


def close(left: float, right: float) -> bool:
    return math.isclose(left, right, rel_tol=1e-12, abs_tol=1e-12)


def number(value: Any, path: str, low: float = -math.inf, high: float = math.inf) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ContractError(f"{path} must be numeric")
    result = float(value)
    if not math.isfinite(result):
        raise ContractError(f"{path} must be finite")
    if not low <= result <= high:
        raise ContractError(f"{path} must be in [{low}, {high}]")
    return result


def integer(value: Any, path: str, low: int, high: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not low <= value <= high:
        raise ContractError(f"{path} must be an integer in [{low}, {high}]")
    return value


def sha256_digest(value: Any, path: str) -> str:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise ContractError(f"{path} must be a lowercase SHA-256 digest")
    return value


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def file_sha256(path: str | Path) -> str:
    return sha256_hex(Path(path).read_bytes())


SOURCE_MANIFEST_HEADER = b"marklab-worker-source-v1\n"
SUPPORT_PACKAGE = "marklab_worker_support"


def worker_digests(worker_file: str | Path) -> tuple[str, str]:
    r"""Return the environment-lock digest and the worker source digest of ``worker_file``.

    The lock digest is the SHA-256 of ``uv.lock`` beside the worker. The source digest is the
    SHA-256 of a manifest: ``marklab-worker-source-v1\n``, then one ``relpath\0sha256hex\n``
    line for the worker and then, sorted by path bytes, for every other regular ``.py`` file
    directly beside it (except ``test_*`` files) or anywhere under the support package. Paths
    are relative to the worker's directory with ``/`` separators; any component that is
    ``__pycache__`` or starts with ``.`` is skipped, and symbolic links are neither followed
    nor included. The Rust caller computes the same digests (``worker_process::worker_assets``).
    """
    worker = Path(worker_file)
    directory = worker.parent
    sources = [
        (name, path)
        for name, path, is_dir in _source_entries(directory)
        if not is_dir and name != worker.name and not name.startswith("test_")
    ]
    support = directory / SUPPORT_PACKAGE
    if support.is_dir() and not support.is_symlink():
        sources.extend(_support_sources(support, SUPPORT_PACKAGE))
    sources.sort(key=lambda source: source[0].encode())
    manifest = bytearray(SOURCE_MANIFEST_HEADER)
    for relative, path in [(worker.name, worker), *sources]:
        manifest += relative.encode() + b"\0" + file_sha256(path).encode() + b"\n"
    return file_sha256(directory / "uv.lock"), sha256_hex(bytes(manifest))


def _source_entries(directory: Path) -> list[tuple[str, Path, bool]]:
    admitted = []
    with os.scandir(directory) as entries:
        for entry in entries:
            if entry.name.startswith(".") or entry.name == "__pycache__":
                continue
            if entry.is_dir(follow_symlinks=False):
                admitted.append((entry.name, Path(entry.path), True))
            elif entry.is_file(follow_symlinks=False) and entry.name.endswith(".py"):
                admitted.append((entry.name, Path(entry.path), False))
    return admitted


def _support_sources(directory: Path, relative: str) -> list[tuple[str, Path]]:
    sources = []
    for name, path, is_dir in _source_entries(directory):
        if is_dir:
            sources.extend(_support_sources(path, f"{relative}/{name}"))
        else:
            sources.append((f"{relative}/{name}", path))
    return sources


def python_version() -> str:
    return f"{sys.version_info.major}.{sys.version_info.minor}"


def require_versions(**observed: str) -> None:
    if python_version() != versions.PYTHON:
        raise ContractError(
            f"backend version drift: Python expected {versions.PYTHON}, found {python_version()}"
        )
    for package, found in observed.items():
        expected = versions.PINS[package]
        if found != expected:
            raise ContractError(
                f"backend version drift: {package} expected {expected}, found {found}"
            )


def validate_backend(
    value: Any,
    path: str,
    *,
    name: str,
    version: str,
    lock_sha256: str,
    worker_sha256: str,
) -> dict[str, Any]:
    backend = obj(value, BACKEND_KEYS, path)
    exact(backend["name"], name, f"{path}.name")
    exact(backend["version"], version, f"{path}.version")
    exact(backend["python_version"], versions.PYTHON, f"{path}.python_version")
    exact(backend["environment_lock_sha256"], lock_sha256, f"{path}.environment_lock_sha256")
    exact(backend["worker_sha256"], worker_sha256, f"{path}.worker_sha256")
    return backend


def backend_identity(name: str, version: str, lock_sha256: str, worker_sha256: str) -> dict:
    return {
        "name": name,
        "version": version,
        "python_version": python_version(),
        "environment_lock_sha256": lock_sha256,
        "worker_sha256": worker_sha256,
    }


def derive_seed(domain: str, *parts: object, width: int = 4) -> int:
    """``domain`` names the worker and contract version so that seeds are independent across
    workers.
    """
    message = "\0".join([domain, *(str(part) for part in parts)])
    return int.from_bytes(hashlib.sha256(message.encode()).digest()[:width], "little")


def seeder(domain: str, *, indexed: bool = False, width: int = 4) -> Callable[..., int]:
    """With ``indexed`` the index is always hashed, so a call without an index derives the same seed
    as a call with index zero.
    """

    def indexed_seed_for(seed: int, purpose: str, index: int = 0) -> int:
        return derive_seed(domain, seed, purpose, index, width=width)

    def seed_for(seed: int, *parts: object) -> int:
        return derive_seed(domain, seed, *parts, width=width)

    return indexed_seed_for if indexed else seed_for


def read_request(max_bytes: int) -> bytes:
    raw = sys.stdin.buffer.read(max_bytes + 1)
    if not raw:
        raise ContractError("request is empty")
    if len(raw) > max_bytes:
        raise ContractError(f"request exceeds the {max_bytes}-byte input limit")
    return raw


def write_result(
    result: Any,
    *,
    max_bytes: int = DEFAULT_MAX_OUTPUT_BYTES,
    sort_keys: bool = True,
    newline: bool = True,
) -> None:
    encoded = json.dumps(result, allow_nan=False, sort_keys=sort_keys, separators=(",", ":"))
    payload = (encoded + "\n" if newline else encoded).encode()
    if len(payload) > max_bytes:
        raise ContractError(f"result exceeds the {max_bytes}-byte output limit")
    sys.stdout.flush()
    sys.stdout.buffer.write(payload)
    sys.stdout.buffer.flush()


def run_worker(
    main: Callable[[], int | None],
    failure_label: str,
    *,
    errors: tuple[type[BaseException], ...] = (Exception,),
) -> NoReturn:
    try:
        status = main()
    except errors as error:
        print(f"{failure_label}: {type(error).__name__}: {error}", file=sys.stderr)
        raise SystemExit(2) from error
    raise SystemExit(status)


def envelope(
    request: Any,
    keys: Collection[str],
    request_format: str,
    backend: tuple[str, str, str, str],
    *,
    backend_path: str = "backend",
    integer_version: bool = False,
) -> dict[str, Any]:
    """Check a request's field set, ``format``, ``version`` and ``backend``, in that order.

    ``integer_version`` also refuses ``true`` and ``1.0``.
    """
    request = obj(request, keys, "request")
    exact(request["format"], request_format, "request.format")
    if integer_version:
        integer(request["version"], "request.version", 1, 1)
    else:
        exact(request["version"], 1, "request.version")
    name, version, lock_sha256, worker_sha256 = backend
    validate_backend(
        request["backend"],
        backend_path,
        name=name,
        version=version,
        lock_sha256=lock_sha256,
        worker_sha256=worker_sha256,
    )
    return request


def numpyro_envelope(
    request: Any,
    data_keys: Collection[str],
    request_format: str,
    lock_sha256: str,
    worker_sha256: str,
    *,
    backend_path: str = "backend",
) -> dict[str, Any]:
    request = envelope(
        request,
        {"format", "version", "backend", "jax_version", *data_keys},
        request_format,
        ("numpyro", versions.NUMPYRO, lock_sha256, worker_sha256),
        backend_path=backend_path,
    )
    exact(request["jax_version"], versions.JAX, "request.jax_version")
    return request


def serve(
    worker_file: str | Path,
    max_input_bytes: int,
    validate: Callable[[Any, str, str], Any],
    fit: Callable[[Any, str, str, str], Any],
    *,
    output_limit: int | str = DEFAULT_MAX_OUTPUT_BYTES,
) -> None:
    """``output_limit`` is the result's byte bound, or the name of the configuration field that
    holds it.
    """
    lock_sha256, worker_sha256 = worker_digests(worker_file)
    raw = read_request(max_input_bytes)
    configuration = validate(json.loads(raw), lock_sha256, worker_sha256)
    result = fit(configuration, sha256_hex(raw), lock_sha256, worker_sha256)
    if isinstance(output_limit, str):
        output_limit = configuration[output_limit]
    write_result(result, max_bytes=output_limit)
