import csv
import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
EXAMPLE = ROOT / "examples/he_euler_curve.py"
MEDIUM_OD = math.log10(4.0)
HIGH_OD = math.log10(16.0)


def make_fixture(directory):
    rgb = np.full((8, 8, 3), 255, dtype=np.uint8)
    rgb[1:4, 1:4, 0] = 15
    rgb[2, 2, 0] = 255  # Hollow ring at the higher threshold.
    rgb[5, 5, 0] = 63
    rgb[6, 6, 0] = 63
    tile = directory / "tile.png"
    Image.fromarray(rgb).save(tile)

    support = np.ones((8, 8), dtype=np.uint8) * 255
    support[6:, :] = 0
    support[0:2, 2] = 0
    mask = directory / "mask.png"
    Image.fromarray(support).save(mask)

    ambiguous = support.copy()
    ambiguous[0, 0] = 1
    ambiguous_mask = directory / "ambiguous-mask.png"
    Image.fromarray(ambiguous).save(ambiguous_mask)
    return tile, mask, ambiguous_mask


def run_example(tile, output, thresholds, connectivity, support=None):
    command = [
        sys.executable, str(EXAMPLE), "--tile", str(tile),
        "--hematoxylin-vector", "1", "0", "0", "--eosin-vector", "0", "1", "0",
        "--white-rgb", "255", "255", "255", "--foreground-connectivity", str(connectivity),
    ]
    for threshold in thresholds:
        command.extend(("--threshold", repr(threshold)))
    if support is not None:
        command.extend(("--support", str(support)))
    return subprocess.run(
        command + ["--out", str(output)],
        check=False,
        capture_output=True,
        text=True,
    )


def read_rows(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


class HematoxylinEulerCurveTest(unittest.TestCase):
    def test_rectangle_exact_threshold_and_four_eight_connectivity(self):
        with tempfile.TemporaryDirectory() as directory_name:
            directory = Path(directory_name)
            tile, _, _ = make_fixture(directory)
            four_output = directory / "four.csv"
            four = run_example(tile, four_output, [MEDIUM_OD, HIGH_OD], 4)
            self.assertEqual(four.returncode, 0, four.stderr)
            rows = read_rows(four_output)
            self.assertEqual([float(row["threshold_od"]) for row in rows], [MEDIUM_OD, HIGH_OD])
            self.assertEqual(
                [
                    (
                        row["support_kind"],
                        int(row["foreground_connectivity"]),
                        int(row["supported_pixels"]),
                        int(row["foreground_pixels"]),
                        int(row["euler_number"]),
                    )
                    for row in rows
                ],
                [("full_rectangle", 4, 64, 10, 2), ("full_rectangle", 4, 64, 8, 0)],
            )

            eight_output = directory / "eight.csv"
            eight = run_example(tile, eight_output, [MEDIUM_OD], 8)
            self.assertEqual(eight.returncode, 0, eight.stderr)
            row = read_rows(eight_output)[0]
            self.assertEqual((int(row["foreground_pixels"]), int(row["euler_number"])), (10, 1))

    def test_mask_clipping_exclusive_output_and_ambiguous_mask(self):
        with tempfile.TemporaryDirectory() as directory_name:
            directory = Path(directory_name)
            tile, mask, ambiguous_mask = make_fixture(directory)
            output = directory / "masked.csv"
            result = run_example(tile, output, [MEDIUM_OD, HIGH_OD], 4, mask)
            self.assertEqual(result.returncode, 0, result.stderr)
            rows = read_rows(output)
            self.assertEqual(
                [
                    (
                        row["support_kind"],
                        int(row["supported_pixels"]),
                        int(row["foreground_pixels"]),
                        int(row["euler_number"]),
                    )
                    for row in rows
                ],
                [("binary_mask", 46, 8, 2), ("binary_mask", 46, 7, 1)],
            )

            preserved = output.read_bytes()
            repeated = run_example(tile, output, [MEDIUM_OD, HIGH_OD], 4, mask)
            self.assertNotEqual(repeated.returncode, 0)
            self.assertEqual(output.read_bytes(), preserved)

            rejected = directory / "rejected.csv"
            invalid = run_example(tile, rejected, [MEDIUM_OD], 4, ambiguous_mask)
            self.assertNotEqual(invalid.returncode, 0)
            self.assertIn("binary 0/1 or 0/255", invalid.stderr)
            self.assertFalse(rejected.exists())


if __name__ == "__main__":
    unittest.main()
