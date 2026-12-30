import copy
import json
import subprocess
import sys
import unittest
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

WORKERS = Path(__file__).resolve().parents[2] / "workers/python"
sys.path.insert(0, str(WORKERS))
from marklab_worker_support import versions
from marklab_worker_support.protocol import sha256_hex, worker_digests
from marklab_worker_support.regional_assay import analyze

WORKER = WORKERS / "marklab_regional_assay_worker.py"


def evaluate():
    sections = []
    for i in range(8):
        section = dict(
            patient=f"P{i}",
            block="B",
            section="S",
            frame="micrometres",
            registration_uncertainty_um=1,
            cohort="A" if i < 5 else "B",
            regions=[],
        )
        for j in range(6):
            x = (j * 3) % 7
            section["regions"].append(
                dict(
                    id=str(j),
                    assay_id=f"sample-{i}-{j}",
                    center_um=[100 * j, 50],
                    features=[0.0, float(i + x)],
                    measurement=(i + x) / 20,
                )
            )
        sections.append(section)
    return dict(
        operation="evaluate",
        assay=dict(
            name="expression",
            compartment="test",
            unit="AU",
            measure="continuous",
            denominator="one captured region",
        ),
        support="nonoverlapping capture regions",
        baseline=["constant"],
        added=["signal"],
        within="section",
        shift_um=100,
        min_shift_pairs=3,
        external_cohort="B",
        sections=sections,
        seed=4,
        bootstrap=100,
        ridge=0.1,
    )


class TestRegionalAssay(unittest.TestCase):
    def test_external_rank_localization_and_leakage(self):
        request = evaluate()
        result = analyze(request)
        self.assertEqual(result["n_training_patients"], 5)
        self.assertEqual(result["n_evaluated_patients"], 3)
        self.assertAlmostEqual(result["within"]["full_concordance"]["estimate"], 1)
        self.assertAlmostEqual(
            result["within"]["baseline_concordance"]["estimate"], 0.5
        )
        self.assertAlmostEqual(result["between"]["full_spearman"], 1)
        self.assertGreater(
            result["spatial_control"]["paired_difference"]["estimate"], 0.5
        )
        perturbed = copy.deepcopy(request)
        for section in perturbed["sections"][5:]:
            for row in section["regions"]:
                row["measurement"] = 1 - row["measurement"]
        for a, b in zip(
            result["predictions"], analyze(perturbed)["predictions"], strict=True
        ):
            self.assertEqual(
                (a["assay_id"], a["baseline"], a["full"]),
                (b["assay_id"], b["baseline"], b["full"]),
            )
        request["sections"][-1]["patient"] = "P0"
        with self.assertRaises(ValueError):
            analyze(request)

    def test_inactive_features_are_reported_and_feature_units_do_not_matter(self):
        request = evaluate()
        result = analyze(request)
        fits = {
            f"{level}_{model}": {"baseline": ["constant"]}
            for level in ("local", "between")
            for model in ("baseline", "full")
        }
        self.assertEqual(
            result["inactive_features"],
            [dict(held_out_patients=["P5", "P6", "P7"], fits=fits)],
        )
        rescaled = copy.deepcopy(request)
        for section in rescaled["sections"]:
            for region in section["regions"]:
                region["features"][1] *= 1e-12
        scaled = analyze(rescaled)
        self.assertEqual(scaled["inactive_features"], result["inactive_features"])
        for a, b in zip(result["predictions"], scaled["predictions"], strict=True):
            self.assertAlmostEqual(a["full"], b["full"], places=12)
        for a, b in zip(
            result["between"]["patients"], scaled["between"]["patients"], strict=True
        ):
            self.assertAlmostEqual(a["full"], b["full"], places=12)
        request["operation"] = "fit"
        self.assertEqual(analyze(request)["inactive_features"], fits)

    def test_frozen_model_scores_unlabelled_regions(self):
        spec = evaluate()
        expected = analyze(spec)
        spec["operation"] = "fit"
        model = analyze(spec)["model"]
        images = []
        for section in spec["sections"][5:]:
            images.append(
                {
                    **section,
                    "regions": [
                        {k: r[k] for k in ("id", "center_um", "features")}
                        for r in section["regions"]
                    ],
                }
            )
        recipe = dict(
            operation="apply",
            model=model,
            features=["constant", "signal"],
            support="H&E-defined regions",
            sections=images,
        )
        actual = analyze(recipe)
        self.assertEqual(len(actual["predictions"]), len(expected["predictions"]))
        for a, b in zip(actual["predictions"], expected["predictions"], strict=True):
            self.assertAlmostEqual(a["full"], b["full"])
        for a, b in zip(
            actual["patients"], expected["between"]["patients"], strict=True
        ):
            self.assertAlmostEqual(a["full"], b["full"])
        recipe["features"].reverse()
        with self.assertRaisesRegex(ValueError, "feature"):
            analyze(recipe)

    def test_score_external_readout_without_fitting(self):
        r = evaluate()
        keep = (
            "assay",
            "support",
            "within",
            "shift_um",
            "min_shift_pairs",
            "seed",
            "bootstrap",
            "sections",
        )
        spec = {k: r[k] for k in keep}
        result = analyze(
            dict(operation="score", score_names=["counts", "shape"], **spec)
        )
        self.assertEqual(result["within"]["full_concordance"]["estimate"], 1)
        self.assertAlmostEqual(result["between"]["full_spearman"], 1)

    def test_displaced_control_pairs_every_tile_at_any_pixel_size(self):
        tiles, displacement, tile_px = 30, 2, 512
        rng = np.random.default_rng(12)
        score = rng.normal(size=(tiles, tiles))
        measured = score + rng.normal(size=(tiles, tiles))
        near, far = slice(None, -displacement), slice(displacement, None)
        every = slice(None)
        # Pairs by grid index along each axis, so the expected values use no coordinates.
        along = [((near, every), (far, every)), ((every, near), (every, far))]
        pairs = tiles * (tiles - displacement)
        expected = {
            "aligned": np.mean(
                [
                    spearmanr(score[here], measured[here], axis=None)[0]
                    for here, _ in along
                ]
            ),
            "shifted": np.mean(
                [
                    spearmanr(score[here], measured[there], axis=None)[0]
                    for here, there in along
                ]
            ),
        }
        base = evaluate()
        spec = {k: base[k] for k in ("assay", "support", "within", "seed")}
        for um_per_px in (0.25, 0.4418, 0.263):
            regions = [
                dict(
                    id=f"{i}-{j}",
                    assay_id=f"{i}-{j}",
                    center_um=[
                        (i + 0.5) * tile_px * um_per_px,
                        (j + 0.5) * tile_px * um_per_px,
                    ],
                    features=[0.0, score[i, j]],
                    measurement=measured[i, j],
                )
                for i in range(tiles)
                for j in range(tiles)
            ]
            section = {**base["sections"][0], "regions": regions}
            for required, patients in [(pairs, 1), (pairs + 1, 0)]:
                with self.subTest(um_per_px=um_per_px, required=required):
                    control = analyze(
                        dict(
                            operation="score",
                            score_names=["constant", "signal"],
                            sections=[section],
                            shift_um=displacement * tile_px * um_per_px,
                            min_shift_pairs=required,
                            bootstrap=0,
                            **spec,
                        )
                    )["spatial_control"]
                    self.assertEqual(control["shifted"]["n"], patients)
                    if patients:
                        for name, value in expected.items():
                            self.assertAlmostEqual(
                                control[name]["estimate"], value, places=12
                            )

    def test_barcode_disagreement_and_polygon_hole(self):
        request = dict(
            operation="footprints",
            frame="slide",
            uncertainty_um=0,
            observations=[dict(id=str(i), xy_um=[i, i]) for i in range(5)],
            regions=[
                dict(
                    id="R", barcodes=["0", "1", "2"], reference_barcodes=["1", "2", "3"]
                )
            ],
        )
        out = analyze(request)
        self.assertEqual(out["regions"][0]["members"], ["1", "2"])
        self.assertEqual(out["regions"][0]["disputed"], ["0", "3"])
        polygon = dict(
            type="Polygon",
            coordinates=[
                [[0, 0], [5, 0], [5, 5], [0, 5], [0, 0]],
                [[1, 1], [1, 3], [3, 3], [3, 1], [1, 1]],
            ],
        )
        request["regions"] = [dict(id="R", polygon=polygon)]
        self.assertEqual(analyze(request)["regions"][0]["members"], ["4"])
        geometry = analyze(
            dict(
                operation="geometry",
                frame="slide",
                tolerance_um=1,
                predicted=polygon,
                reference=polygon,
                kind="mask",
            )
        )
        self.assertEqual(geometry["dice"], 1)
        line = dict(type="LineString", coordinates=[[0, 0], [0, 10]])
        shifted = dict(type="LineString", coordinates=[[2, 0], [2, 10]])
        self.assertEqual(
            analyze(
                dict(
                    operation="geometry",
                    frame="slide",
                    tolerance_um=1,
                    predicted=line,
                    reference=shifted,
                    kind="front",
                )
            )["reference_coverage"],
            0,
        )

    def test_capture_disk_crossing_outer_edge_is_unavailable(self):
        square = {
            "type": "Polygon",
            "coordinates": [[[0, 0], [10, 0], [10, 10], [0, 10], [0, 0]]],
        }
        centers = [[5, 5], [1, 5], [-1, 5], [-4, 5]]
        req = dict(
            operation="footprints",
            frame="test",
            uncertainty_um=0.5,
            observations=[
                dict(id=str(i), xy_um=xy, radius_um=2) for i, xy in enumerate(centers)
            ],
            regions=[dict(id="cut", polygon=square)],
        )
        result = analyze(req)["regions"][0]
        self.assertEqual(result["members"], ["0"])
        self.assertEqual(result["uncertain_boundary"], ["1", "2"])

    def test_front_location_ranking_and_physical_tolerance(self):
        recipe = dict(
            operation="geometry",
            kind="front_labels",
            frame="um",
            tolerance_um=100,
            locations=[
                dict(distance_um=d, is_border=b)
                for d, b in [(-20, True), (200, True), (200, False), (350, False)]
            ],
        )
        result = analyze(recipe)
        self.assertAlmostEqual(result["proximity_auroc"], 0.875)
        self.assertEqual(result["border_within_tolerance"], 0.5)

    def test_summarize_respects_measured_denominators(self):
        request = dict(
            operation="summarize",
            frame="registered field",
            uncertainty_um=0,
            observations=[
                dict(
                    id=str(i),
                    xy_um=[i, 0],
                    values=dict(shape=i, epithelial=int(i > 0), positive=int(i == 2)),
                )
                for i in range(4)
            ],
            regions=[dict(id="sample", barcodes=["0", "1", "2", "3"])],
            measurements=[
                dict(
                    name="shape", column="shape", statistic="median", where="epithelial"
                ),
                dict(
                    name="positives",
                    column="positive",
                    statistic="sum",
                    where="epithelial",
                ),
            ],
        )
        r = analyze(request)["regions"][0]["measurements"]
        self.assertEqual(r["shape"], {"value": 2, "support": 3})
        self.assertEqual(r["positives"], {"value": 1, "support": 3})

    def test_repeated_assay_cannot_be_counted_as_independent(self):
        request = evaluate()
        request["sections"][-1]["regions"][0]["assay_id"] = "sample-0-0"
        with self.assertRaisesRegex(ValueError, "assay_id"):
            analyze(request)

    def test_worker_refuses_a_request_bound_to_other_worker_sources(self):
        lock_digest, worker_digest = worker_digests(WORKER)
        recipe = evaluate()
        recipe["bootstrap"] = 0
        for bound_digest, status in [(worker_digest, 0), ("0" * 64, 2)]:
            backend = dict(
                name="scipy",
                version=versions.SCIPY,
                python_version=versions.PYTHON,
                environment_lock_sha256=lock_digest,
                worker_sha256=bound_digest,
            )
            raw = json.dumps(
                dict(
                    format="marklab.regional_assay_request",
                    version=1,
                    backend=backend,
                    recipe=recipe,
                )
            ).encode()
            with self.subTest(status=status):
                completed = subprocess.run(
                    [sys.executable, "-P", "-s", "-B", str(WORKER)],
                    input=raw,
                    capture_output=True,
                    timeout=300,
                    check=False,
                )
                self.assertEqual(completed.returncode, status, completed.stderr)
                if status:
                    self.assertIn(b"backend.worker_sha256 must equal", completed.stderr)
                    self.assertEqual(completed.stdout, b"")
                else:
                    result = json.loads(completed.stdout)
                    self.assertEqual(result["backend"], backend)
                    self.assertEqual(result["request_sha256"], sha256_hex(raw))
