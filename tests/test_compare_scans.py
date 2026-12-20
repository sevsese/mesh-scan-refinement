import csv
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

import compare_scans as audit
import hybrid_scan
import reconstruct as mesh
import refine


class CompareScansTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _, cls.vertices, cls.faces = mesh.synthetic_cube()
        cls.region = dict(name="corner", origin_x=[1, 0], origin_y=[1, 0], run=[-0.78, 0.78],
                          flanks=[[[-0.10, -0.60], [0.07, -0.21]], [[-0.60, -0.10], [-0.21, 0.07]]],
                          region=[[-0.50, -0.50], [0.10, 0.10]], band=0.30, max_move=0.11)

    def test_independent_triangulations_fixed_source_model_and_unresolved_variant(self):
        v, f, spec = self.vertices, self.faces, self.region
        # Split every face at its center without changing the piecewise planar shape.
        center = len(v) + np.arange(len(f))
        refined = np.vstack((v, v[f].mean(axis=1)))
        triangles = np.vstack([np.column_stack((f[:, i], f[:, (i+1) % 3], center)) for i in range(3)])
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, variant, absent = (root / name for name in ("source.stl", "split.stl", "elsewhere.stl"))
            output, settings = root / "audit", root / "regions.json"
            mesh.write_stl(source, v, f)
            mesh.write_stl(variant, refined, triangles)
            mesh.write_stl(absent, v + 10, f)
            settings.write_text(json.dumps({source.name: {"creases": [spec]}}), encoding="utf-8")
            audit.main(["--input", str(source), "--variant", "Split", str(variant), "--variant", "Elsewhere",
                        str(absent), "--settings", str(settings), "--output", str(output)])
            with (output / "profiles.csv").open(encoding="utf-8-sig", newline="") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 15)
            self.assertEqual({row["source_sha256"] for row in rows}, {hashlib.sha256(source.read_bytes()).hexdigest()})
            v0, f0, _ = mesh.read_stl(source)
            v1, f1, _ = mesh.read_stl(variant)
            _, model, _ = refine.ridge(v0, f0, spec, np.zeros(len(v0), bool), v0)
            for index, (section, lo, hi) in enumerate(audit.SECTIONS):
                original, split, elsewhere = (rows[index+offset] for offset in (0, 5, 10))
                self.assertEqual(split["section"], section)
                self.assertEqual(split["start"], original["start"])
                self.assertEqual(split["end"], original["end"])
                self.assertEqual(float(split["start"]), spec["run"][0] + np.ptp(spec["run"])*(lo+1)/2)
                for row, vertices, faces in [(original, v0, f0), (split, v1, f1)]:
                    width = refine.profile(vertices, faces, spec, model, (lo, hi), 12 if section == "full" else 6)[2]
                    if width is None:
                        self.assertEqual(row["status"], "unresolved")
                    else:
                        self.assertAlmostEqual(float(row["width"]), width, places=10)
                self.assertEqual(elsewhere["status"], "unresolved")
                self.assertEqual(elsewhere["width_delta"], "")
                self.assertEqual(elsewhere["width"], "")
            self.assertEqual(rows[0]["status"], "confirmed")
            self.assertAlmostEqual(float(rows[5]["width_delta"]), float(rows[5]["width"])-float(rows[0]["width"]))
            with Image.open(output / rows[0]["plot"]) as plot:
                plot.verify()

    def test_rotated_automatic_regions_and_unsupported_source(self):
        # Source-local X,Y,Z become world Z,X,Y. Apply an additional world offset
        # along local X so using world coordinates without the saved axes would fail.
        axes = np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]])
        local = self.vertices + np.array([3, 0, 0])
        vertices = (local @ axes).astype(np.float32)
        spec = dict(self.region, origin_x=[4, 0], axes=axes.tolist())
        missing = dict(spec, name="outside", origin_y=[50, 0])
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, settings = root / "sample.stl", root / "hybrid_regions.json"
            mesh.write_stl(source, vertices, self.faces)
            settings.write_text(json.dumps([spec, missing]), encoding="utf-8")
            rows = audit.compare(source, [("Copy", source)], settings, root / "out")
            v, f, _ = mesh.read_stl(source)
            _, model, _ = refine.ridge(v, f, spec, np.zeros(len(v), bool), v)
            expected = hybrid_scan.width(v, f, spec, model)
            full = [row for row in rows if row["crease"] == "corner" and row["section"] == "full"]
            self.assertEqual(len(full), 2)
            self.assertIsNotNone(expected)
            for row in full:
                self.assertAlmostEqual(row["width"], expected, places=10)
                self.assertEqual(row["width_delta"], 0)
                self.assertEqual(row["threshold"], "18-82% flank turn")
            unresolved = [row for row in rows if row["crease"] == "outside"]
            self.assertEqual(len(unresolved), 10)
            self.assertTrue(all(row["status"] == "unresolved" and row["width"] is None for row in unresolved))
            self.assertTrue(all("Source flank fit" in row["detail"] for row in unresolved))


if __name__ == "__main__":
    unittest.main()
