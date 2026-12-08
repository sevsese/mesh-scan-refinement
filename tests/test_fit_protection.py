import csv
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

import hybrid_scan
import reconstruct as mesh
from sensitivity_benchmark import COUPONS, Observation


class FitProtectionTest(unittest.TestCase):
    def test_mask_cap_and_cad_normals_after_stl_round_trip(self):
        # A rotated raised rib with planar CAD shoulders and a noisy, rounded scan.
        obs = Observation(next(c for c in COUPONS if c.name == "sharp_crown"))
        cad, _ = obs.references[0]
        center = obs.to_world(np.array([[-0.70, -0.30, 0.0]]))[0]
        bounds = np.stack((center - 0.18, center + 0.18))
        cap = 0.004

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "rotated.stl"
            mesh.write_stl(source, obs.observed, obs.faces)
            before, source_faces, _ = mesh.read_stl(source)
            before_corners = before[source_faces]
            np.testing.assert_array_equal(before_corners, obs.observed[obs.faces])

            settings = root / "settings.json"
            settings.write_text(json.dumps({source.name: {"protect": {"fit": bounds.tolist()}}}), encoding="utf-8")
            output = root / "results"
            command = [sys.executable, hybrid_scan.__file__, "--input", str(source), "--output", str(output),
                       "--settings", str(settings), "--max-displacement", str(cap), "--compare"]
            processed = subprocess.run(command, cwd=root, capture_output=True, text=True, timeout=120)
            self.assertEqual(processed.returncode, 0, processed.stdout + processed.stderr)

            centers, cad_normals, _ = mesh.geometry(cad.clean, obs.faces)
            local = obs.to_valley_frame(centers)
            shoulder = ((np.abs(local[:, 0]) > 0.65) & (np.abs(local[:, 0]) < 0.9)
                        & (np.abs(local[:, 1]) < 0.85) & (np.abs(local[:, 2]) < 0.01))
            self.assertGreater(shoulder.sum(), 100)

            def normal_error(vertices, faces):
                normal = mesh.geometry(vertices, faces)[1][shoulder]
                reference = cad_normals[shoulder]
                return np.degrees(np.arctan2(mesh.norm(np.cross(normal, reference)),
                                             mesh.dot(normal, reference))).mean()

            initial_error = normal_error(before, source_faces)
            protected = mesh.inside(before, bounds)
            self.assertGreater(protected.sum(), 20)
            fit_corners = protected[source_faces]
            directory = output / source.stem
            with (directory / "report.csv").open(encoding="utf-8-sig", newline="") as stream:
                report = list(csv.DictReader(stream))
            self.assertEqual({r["method"] for r in report}, {"Hybrid", "Geometry"})
            for row in report:
                with self.subTest(method=row["method"]):
                    self.assertEqual(row["qa"], "NONINCIDENT_TEST_PASS")
                    after, faces, _ = mesh.read_stl(directory / row["output"])
                    corners = after[faces]
                    # Welding indices may differ after readback. STL facet order preserves correspondence.
                    np.testing.assert_array_equal(corners[fit_corners], before_corners[fit_corners])
                    movement = np.linalg.norm(corners - before_corners, axis=2)
                    self.assertGreater(movement.max(), 0.99 * cap)
                    self.assertLessEqual(movement.max(), cap + 1e-6)
                    self.assertAlmostEqual(movement.max(), float(row["displacement_max"]), places=6)
                    self.assertLess(normal_error(after, faces), initial_error)


if __name__ == "__main__":
    unittest.main()
