import csv
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

import reconstruct as mesh
import refine


class AlignmentCliTest(unittest.TestCase):
    def test_existing_reconstruction_splits_edges_and_preserves_the_protected_end(self):
        _, scan, faces = mesh.synthetic_cube()
        # Stagger the samples across the rounded edge so the fitted crease cuts
        # triangle interiors along the exposed half as well as the protected half.
        near_edge = (scan[:, 0] > 0.9) & (scan[:, 1] > 0.9)
        scan[near_edge, 0] += 0.014
        scan[near_edge, 1] -= 0.014
        crease = {
            "name": "outer_edge", "origin_x": [1, 0], "origin_y": [1, 0], "run": [-0.78, 0.78],
            "flanks": [[[-0.10, -0.60], [0.07, -0.21]], [[-0.60, -0.10], [-0.21, 0.07]]],
            "region": [[-0.50, -0.50], [0.10, 0.10]], "band": 0.30, "max_move": 0.11,
        }
        protected = [[0.50, 0.50, 0.0], [1.50, 1.50, 1.0]]
        pinned = mesh.inside(scan, protected)
        shift, _, _ = refine.ridge(scan, faces, crease, pinned, scan)
        fitted, _ = mesh.constrain_step(scan, faces, shift)

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, previous, out = root / "cube.stl", root / "cube_C.stl", root / "aligned"
            mesh.write_stl(source, scan, faces)
            mesh.write_stl(previous, fitted, faces)
            settings, baseline = root / "creases.json", root / "baseline.json"
            cameras = [{"center": [1, 1, 0], "direction": [1, 1, 0.2], "span": 1.5, "label": "Edge"}]
            settings.write_text(json.dumps({source.name: {"creases": [crease], "cameras": cameras * 2}}))
            baseline.write_text(json.dumps({source.name: {"protect": {"mount": protected}}}))
            argv = ["refine.py", "--input", str(source), "--align-existing", str(previous),
                    "--settings", str(settings), "--baseline-settings", str(baseline), "--output", str(out)]
            with patch("sys.argv", argv):
                refine.main()

            aligned, triangles, _ = mesh.read_stl(out / "cube_D.stl")
            with (out / "alignment.csv").open(encoding="utf-8-sig", newline="") as stream:
                row, = csv.DictReader(stream)

        before = set(map(tuple, fitted))
        after = set(map(tuple, aligned))
        self.assertTrue(before < after)
        additions = np.asarray(list(after - before))
        self.assertFalse(mesh.inside(additions, protected).any())
        self.assertEqual(len(additions), int(row["inserted_vertices"]))
        self.assertEqual(int(row["intersection_pairs"]), 0)
        self.assertEqual(mesh.Topology(triangles, len(aligned)).stats(), mesh.Topology(faces, len(scan)).stats())


if __name__ == "__main__":
    unittest.main()
