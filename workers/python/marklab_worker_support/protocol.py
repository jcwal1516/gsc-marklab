"""Request validation and result output shared by the workers.

A worker reads one JSON request from stdin, validates it against an exact contract, and writes
one canonical JSON result (no NaN or infinity, compact separators) to stdout. On failure it
prints one line to stderr and exits with status 2. The Rust caller computes the same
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
    """Require ``value == expected``."""
    if value != expected:
        raise ContractError(f"{path} must equal {expected!r}")


def obj(value: Any, keys: Collection[str], path: str) -> dict[str, Any]:
    """Require a JSON object whose field names are exactly ``keys``."""
    if not isinstance(value, dict) or set(value) != set(keys):
        actual = set(value) if isinstance(value, dict) else set()
        missing = sorted(set(keys) - actual)
        unknown = sorted(actual - set(keys))
        raise ContractError(f"{path} fields differ: missing={missing}, unknown={unknown}")
    return value


def fields(value: Any, required: set[str], optional: set[str], path: str) -> dict[str, Any]:
    """Require a JSON object with every ``required`` field and none beyond ``optional``."""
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
_WHITE_SPACE = frozenset(
    "\t\n\x0b\x0c\r \x85\xa0          "
    "      　"
)


def _is_control(character: str) -> bool:
    return character <= "\x1f" or "\x7f" <= character <= "\x9f"


def is_identifier(value: Any) -> bool:
    """Whether ``value`` satisfies ``marklab_core::is_valid_identifier``.

    An identifier is a nonempty string of at most 255 UTF-8 bytes with no leading or trailing
    White_Space and no control character. A string holding a lone surrogate has no UTF-8 form,
    and no Rust string can hold one, so it is rejected.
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
    """Require an identifier under the rule of ``is_identifier``; never strip or truncate it."""
    if not is_identifier(value):
        raise ContractError(
            f"{path} must be a nonempty identifier of at most 255 bytes without surrounding "
            "whitespace or control characters"
        )
    return value


def number(value: Any, path: str, low: float = -math.inf, high: float = math.inf) -> float:
    """Require a finite JSON number (not a boolean) in ``[low, high]``; return it as a float."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ContractError(f"{path} must be numeric")
    result = float(value)
    if not math.isfinite(result):
        raise ContractError(f"{path} must be finite")
    if not low <= result <= high:
        raise ContractError(f"{path} must be in [{low}, {high}]")
    return result


def integer(value: Any, path: str, low: int, high: int) -> int:
    """Require a JSON integer (not a boolean) in ``[low, high]``."""
    if isinstance(value, bool) or not isinstance(value, int) or not low <= value <= high:
        raise ContractError(f"{path} must be an integer in [{low}, {high}]")
    return value


def sha256_digest(value: Any, path: str) -> str:
    """Require a lowercase hexadecimal SHA-256 digest."""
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
    """Regular ``.py`` files and real subdirectories, skipping dot names and ``__pycache__``."""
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
    """Refuse to run unless Python and each named package match ``versions.PINS``.

    Keywords name ``versions.PINS`` entries and give the version found at run time, for
    example ``require_versions(numpyro=numpyro.__version__, jax=jax.__version__)``.
    """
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
    """Validate a request backend block against this worker's identity."""
    backend = obj(value, BACKEND_KEYS, path)
    exact(backend["name"], name, f"{path}.name")
    exact(backend["version"], version, f"{path}.version")
    exact(backend["python_version"], versions.PYTHON, f"{path}.python_version")
    exact(backend["environment_lock_sha256"], lock_sha256, f"{path}.environment_lock_sha256")
    exact(backend["worker_sha256"], worker_sha256, f"{path}.worker_sha256")
    return backend


def backend_identity(name: str, version: str, lock_sha256: str, worker_sha256: str) -> dict:
    """The backend block a worker reports in its result."""
    return {
        "name": name,
        "version": version,
        "python_version": python_version(),
        "environment_lock_sha256": lock_sha256,
        "worker_sha256": worker_sha256,
    }


def derive_seed(domain: str, *parts: object, width: int = 4) -> int:
    """Derive a sampler seed from a request seed.

    The seed is the first ``width`` bytes, read little-endian, of the SHA-256 of ``domain`` and
    ``parts`` (formatted with ``str``) joined by NUL characters. ``domain`` names the worker and
    contract version so that seeds are independent across workers.
    """
    message = "\0".join([domain, *(str(part) for part in parts)])
    return int.from_bytes(hashlib.sha256(message.encode()).digest()[:width], "little")


def seeder(domain: str, *, indexed: bool = False, width: int = 4) -> Callable[..., int]:
    """Return a worker's ``seed_for``: ``derive_seed`` bound to its ``domain`` and ``width``.

    ``seed_for(seed, *parts)`` hashes the parts in call order. With ``indexed`` the function is
    ``seed_for(seed, purpose, index=0)`` and always hashes the index, so a call without an index
    derives the same seed as a call with index zero.
    """

    def indexed_seed_for(seed: int, purpose: str, index: int = 0) -> int:
        return derive_seed(domain, seed, purpose, index, width=width)

    def seed_for(seed: int, *parts: object) -> int:
        return derive_seed(domain, seed, *parts, width=width)

    return indexed_seed_for if indexed else seed_for


def read_request(max_bytes: int) -> bytes:
    """Read the raw request from stdin, rejecting empty input and input above ``max_bytes``."""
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
    """Write ``result`` as compact JSON, refusing NaN, infinity, and output above ``max_bytes``.

    ``max_bytes`` bounds every byte written, including the optional trailing newline.
    """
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
    """Run ``main`` and exit with its status.

    An exception of a type in ``errors`` is reported on stderr as one line prefixed with
    ``failure_label`` and ends the process with status 2. Other exceptions propagate.
    """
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

    ``keys`` is the request's whole field set. The version must equal 1; ``integer_version``
    also refuses ``true`` and ``1.0``. ``backend`` is ``(name, version, lock_sha256,
    worker_sha256)`` as ``validate_backend`` takes them, checked under ``backend_path``.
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


def serve(
    worker_file: str | Path,
    max_input_bytes: int,
    validate: Callable[[Any, str, str], Any],
    fit: Callable[[Any, str, str, str], Any],
    *,
    output_limit: int | str = DEFAULT_MAX_OUTPUT_BYTES,
) -> None:
    """Answer one request from stdin: validate it, fit it and write the result to stdout.

    ``validate(request, lock_sha256, worker_sha256)`` returns the configuration that
    ``fit(configuration, request_sha256, lock_sha256, worker_sha256)`` turns into the result.
    ``output_limit`` is the result's byte bound, or the name of the configuration field that
    holds it. Errors propagate to the caller, normally ``run_worker``.
    """
    lock_sha256, worker_sha256 = worker_digests(worker_file)
    raw = read_request(max_input_bytes)
    configuration = validate(json.loads(raw), lock_sha256, worker_sha256)
    result = fit(configuration, sha256_hex(raw), lock_sha256, worker_sha256)
    if isinstance(output_limit, str):
        output_limit = configuration[output_limit]
    write_result(result, max_bytes=output_limit)
