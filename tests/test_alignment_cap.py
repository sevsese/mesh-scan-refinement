import csv
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from benchmark_profiles import profile_cases
import hybrid_scan
import reconstruct as mesh
import refine


class AlignmentCapTest(unittest.TestCase):
    def test_round_trip_inherits_the_export_cap_after_repair_and_reorientation(self):
        case = next(profile_cases())
        scan = case.observed.copy()
        # Stagger the valley samples so the fitted axis cuts triangle interiors.
        scan[:, 0] += .017 * np.clip(1 - np.abs(scan[:, 0]) / .18, 0, 1) * np.clip((scan[:, 2]+.65)/.2, 0, 1)
        limit = .012
        with tempfile.TemporaryDirectory() as temp, np.load(hybrid_scan.DEFAULT_WEIGHTS) as weights:
            root = Path(temp)
            source = root / "part.stl"
            mesh.write_stl(source, scan, case.faces[1:, ::-1])
            args = SimpleNamespace(output=root / "results", max_lines=8, max_displacement=limit,
                                   compare=False, visualize=False)
            row, = hybrid_scan.scan(source, args, weights, {})
            saved = args.output / source.stem / row["output"]
            record = json.loads((saved.parent / "hybrid_export.json").read_text(encoding="utf-8"))
            self.assertEqual(record["max_displacement"], limit)
            start, _, _ = mesh.read_stl(saved)
            self.assertEqual(len(start), len(scan) + 1)
            argv = ["hybrid_scan.py", "--input", str(source), "--align-existing", str(saved),
                    "--max-displacement", "0.1"]
            with patch.object(sys, "argv", argv):
                self.assertEqual(hybrid_scan.cli(), 0)
            aligned = saved.parent / "aligned"
            target = aligned / "part_hybrid_aligned.stl"
            v, _, _ = mesh.read_stl(target)
            self.assertTrue(set(map(tuple, start)) < set(map(tuple, v)))
            with (aligned / "alignment.csv").open(encoding="utf-8-sig", newline="") as stream:
                report = list(csv.DictReader(stream))
            self.assertEqual(sum(int(r["inserted_vertices"]) for r in report), len(v) - len(start))
            self.assertGreater(int(report[0]["alignment_capped_vertices"]), 0)
            self.assertEqual(float(report[0]["max_displacement"]), limit)
            self.assertLess(float(report[0]["displacement_max"]), limit + 1e-6)
            digest = mesh.file_sha256(target)
            with self.assertRaisesRegex(ValueError, "Existing hybrid STL exceeds"):
                hybrid_scan.align_saved(source, saved, {}, max_displacement=.002)
            self.assertEqual(mesh.file_sha256(target), digest)

            write = mesh.write_stl
            def damage_export(path, vertices, faces, **kwargs):
                damaged = vertices.copy()
                damaged[0, 2] += .003
                write(path, damaged, faces, **kwargs)

            with patch.object(mesh, "write_stl", side_effect=damage_export):
                with self.assertRaisesRegex(ValueError, "coordinates changed"):
                    hybrid_scan.align_saved(source, saved, {})
            self.assertEqual(mesh.file_sha256(target), digest)

            # Old files can request a cap, but a shuffled facet order cannot establish the map.
            previous, faces, _ = mesh.read_stl(saved)
            faces[[0, 1]] = faces[[1, 0]]
            shuffled = root / "shuffled.stl"
            mesh.write_stl(shuffled, previous, faces)
            with self.assertRaisesRegex(ValueError, "facet correspondence"):
                refine.align_existing(source, shuffled, root / "wrong", {"creases": []}, max_displacement=.1)
            self.assertFalse((root / "wrong").exists())

    def test_new_vertices_keep_their_source_coordinates_through_two_splits(self):
        h = .05
        u, t = np.meshgrid(np.arange(-3.5, 4.) * h, np.arange(-12, 13) * h, indexing="ij")
        # Original plane has w=0; the already deformed mesh has w=0.004.
        grid = np.arange(u.size).reshape(u.shape)
        faces = np.vstack((np.stack((grid[:-1, :-1], grid[1:, :-1], grid[1:, 1:]), -1).reshape(-1, 3),
                           np.stack((grid[:-1, :-1], grid[1:, 1:], grid[:-1, 1:]), -1).reshape(-1, 3)))
        source = np.stack((-u/np.sqrt(2), u/np.sqrt(2), t), -1).reshape(-1, 3).astype(np.float32)
        vertices = source + np.array([.004 / np.sqrt(2), .004 / np.sqrt(2), 0], np.float32)
        spec = {"origin_x": [0., 0.], "origin_y": [0., 0.], "run": [-.6, .6],
                "region": [[-.2, -.2], [.2, .2]]}
        cap = refine.AlignmentCap(source, .008)
        for location in (0., .013):
            # Plane intersection at u=location, w=0.03.
            model = np.array([[.03-location, 1, 0, 0, 0], [.03+location, -1, 0, 0, 0]])
            previous = vertices.copy()
            with patch.object(cap, "split", wraps=cap.split) as split:
                vertices, faces, inserted = refine.split_crease(vertices, faces, spec, model, h, cap=cap)
            if location != 0:
                self.assertTrue(np.any(split.call_args.args[0] >= len(source)))
            self.assertGreater(inserted, 0)
            np.testing.assert_array_equal(vertices[:len(previous)], previous)
            self.assertLessEqual(cap.verify(vertices, "test"), .0080001)
            # An independent check of physical height above the original plane.
            height = vertices[len(previous):, :2].sum(axis=1) / np.sqrt(2)
            self.assertAlmostEqual(height.max(), .008, places=6)
            np.testing.assert_allclose(cap.source[:, :2].sum(axis=1), 0, atol=1e-12)
        self.assertGreater(cap.clipped, 0)


if __name__ == "__main__":
    unittest.main()
