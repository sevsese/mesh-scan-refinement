import csv
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

import benchmark_ring
import circular_crease
import reconstruct as mesh
import refine


def bore_settings():
    return {"name": "bore_lip", "side": "bore", "origin": [0.018, -0.02, 0],
            "axis": [0, 0, 1], "wall_support": [[0.52, -0.17], [0.70, 0.16]],
            "plane_support": [[0.8, 0.30], [0.97, 0.41]], "band": 0.14, "max_move": 0.075}


class CircularCreaseTest(unittest.TestCase):
    def test_manual_cli_recovers_ring_with_seat_and_original_vertex_correspondence(self):
        case = benchmark_ring.ring_case()
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            source, out = root / "ring.stl", root / "result"
            mesh.write_stl(source, case.observed, case.faces)
            spec, baseline = root / "marked.json", root / "settings.json"
            spec.write_text(json.dumps({source.name: {"circular_creases": [bore_settings()]}}))
            baseline.write_text(json.dumps({source.name: {"protect": {"seat": benchmark_ring.SEAT}}}))
            argv = ["refine.py", "--input", str(source), "--output", str(out), "--settings", str(spec),
                    "--baseline-settings", str(baseline)]
            with patch("sys.argv", argv):
                refine.main()
            vertices, faces, _ = mesh.read_stl(out / "ring_C.stl")
            corresponding = np.empty_like(case.clean)
            corresponding[case.faces.ravel()] = vertices[faces.ravel()]
            with (out / "circular_creases.csv").open(newline="", encoding="utf-8-sig") as stream:
                report, = csv.DictReader(stream)
        metrics = case.metrics(corresponding)
        self.assertEqual(report["status"], "ACCEPTED")
        self.assertAlmostEqual(float(report["radius"]), benchmark_ring.BORE, delta=0.005)
        self.assertLess(float(report["sector_distance_after_QA"]), float(report["sector_distance_before"]))
        self.assertLess(metrics["bore_lip_position_rms"], case.metrics(case.observed)["bore_lip_position_rms"] / 2)
        self.assertEqual(metrics["seat_max_displacement"], 0)
        self.assertLess(metrics["outer_fillet_surface_rms"], 0.003)

    def test_partial_or_misaligned_support_is_rejected(self):
        case = benchmark_ring.ring_case()
        spec = bore_settings()
        half = case.faces[(case.observed[case.faces, 0] > 0).all(axis=1)]
        with self.assertRaisesRegex(ValueError, "full cylinder"):
            circular_crease.fit(case.observed, half, spec, 0.035)
        with self.assertRaises(ValueError):
            circular_crease.fit(case.observed, case.faces, dict(spec, axis=[1, 0, 0]), 0.035)

    def test_exact_cad_and_axial_camera(self):
        case = benchmark_ring.ring_case()
        metrics = case.metrics(case.clean)
        self.assertLess(metrics["bore_lip_position_rms"], 1e-6)
        self.assertLess(metrics["outer_fillet_surface_rms"], 1e-6)
        self.assertLess(metrics["outer_fillet_normal_rms_deg"], 1e-6)
        for z in (-1, 1):
            axes = mesh.basis([0, 0, z])
            np.testing.assert_allclose(axes.T @ axes, np.eye(3))
        with self.assertRaises(ValueError):
            mesh.basis([0, 0, 0])
