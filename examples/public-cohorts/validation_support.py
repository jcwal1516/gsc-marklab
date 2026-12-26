"""Reference calculations stay in each script, so that no two validations share an oracle."""

from __future__ import annotations

import json
import urllib.request
from pathlib import Path


REPOSITORY = Path(__file__).resolve().parents[2]


def external_directory(path: Path, label: str) -> Path:
    path = path.resolve()
    if path == REPOSITORY or REPOSITORY in path.parents:
        raise ValueError(f"{label} must remain outside the checkout")
    return path


def new_external_directory(path: Path, label: str) -> Path:
    path = external_directory(path, label)
    if path.exists():
        raise ValueError(f"{label} must be a new directory")
    path.mkdir(parents=True)
    return path


def reused_raw_data_directory(path: Path) -> Path:
    path = external_directory(path, "raw-data directory")
    if not path.is_dir():
        raise ValueError("reused raw-data directory must already exist")
    return path


def bounded_download(url: str, destination: Path, maximum: int) -> int:
    request = urllib.request.Request(url, headers={"User-Agent": "Marklab-format-validation"})
    count = 0
    with urllib.request.urlopen(request, timeout=60) as response, destination.open("xb") as stream:
        while chunk := response.read(1024 * 1024):
            count += len(chunk)
            if count > maximum:
                raise ValueError(f"download exceeds the {maximum}-byte bound")
            stream.write(chunk)
    if count == 0:
        raise ValueError("download is empty")
    return count


def maximum_coordinate_error(left, right) -> float:
    return max(
        (
            abs(a - b)
            for point_a, point_b in zip(left, right, strict=True)
            for a, b in zip(point_a, point_b, strict=True)
        ),
        default=0.0,
    )


def report(output: Path, summary: dict) -> None:
    text = json.dumps(summary, indent=2)
    (output / "validation.json").write_text(text + "\n", encoding="utf-8")
    print(text)
