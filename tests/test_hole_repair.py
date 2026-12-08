import csv
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

import hybrid_scan
import reconstruct as mesh
import refine
from benchmark_profiles import profile_cases


class HoleRepairTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        part = next(profile_cases())
        cls.v, cls.f = part.observed, part.faces
        cls.centers = cls.v[cls.f].mean(axis=1)
        cls.missing = []
        for location in ((-.6, -.7, -.85), (.6, .7, -.85), (.25, -.55, -.85)):
            cls.missing.append(np.argmin(mesh.norm(cls.centers - location)))
        cls.h = .05

    def test_all_or_nothing_for_two_and_three_holes_and_disabled_repair(self):
        for count in (1, 2, 3):
            faces = np.delete(self.f, self.missing[:count], axis=0)
            top = mesh.Topology(faces, len(self.v))
            self.assertEqual(len(top.boundary), 3*count)
            for limit in range(count):
                v, f = mesh.close_tiny_hole(self.v, faces, top, self.h, limit)
                self.assertIs(v, self.v)
                self.assertIs(f, faces)
            a, fa = mesh.close_tiny_hole(self.v, faces, top, self.h, count)
            b, fb = mesh.close_tiny_hole(self.v, faces, top, self.h, count+1)
            np.testing.assert_array_equal(a, b)
            np.testing.assert_array_equal(fa, fb)
            self.assertEqual(len(a)-len(self.v), count)
            self.assertEqual(len(fa)-len(faces), 3*count)
            np.testing.assert_array_equal(fa[len(faces):, 2], np.repeat(np.arange(len(self.v), len(a)), 3))
            self.assertEqual(mesh.Topology(fa, len(a)).stats(), mesh.Topology(self.f, len(self.v)).stats())

    def test_oversized_boundary_and_intersecting_cap_reject_every_repair(self):
        large = ((np.abs(self.centers[:, 2]+.85) < 1e-6) & (np.abs(self.centers[:, 0]) < .16)
                 & (np.abs(self.centers[:, 1]) < .16))
        large[self.missing[0]] = True
        faces = self.f[~large]
        v, f = mesh.close_tiny_hole(self.v, faces, mesh.Topology(faces, len(self.v)), self.h, 12)
        self.assertIs(v, self.v)
        self.assertIs(f, faces)

        # A separate closed tetrahedron passes through one missing triangle.
        # The other, unobstructed hole must also be left open.
        offsets = np.array([[-.003, -.003, -.004], [.003, -.003, -.004],
                            [0., .003, -.004], [0., 0., .004]], np.float32)
        v = np.vstack((self.v, self.centers[self.missing[0]] + offsets))
        tetra = np.array([[0, 2, 1], [0, 1, 3], [1, 2, 3], [2, 0, 3]], np.int32)
        for count in (1, 2):
            with self.subTest(count=count):
                faces = np.vstack((np.delete(self.f, self.missing[:count], axis=0), len(self.v) + tetra))
                original, triangles = mesh.close_tiny_hole(v, faces, mesh.Topology(faces, len(v)), self.h, count)
                self.assertIs(original, v)
                self.assertIs(triangles, faces)

    def test_self_crossing_boundary_cannot_be_filled_by_a_fan(self):
        # A pentagram has a consistent local turn but winds twice about its center.
        theta = 4*np.pi*np.arange(5)/5
        top = np.column_stack((np.cos(theta), np.sin(theta), np.ones(5)))
        v = np.vstack((top, top - [0, 0, 1], [0, 0, 0])).astype(np.float32)
        i = np.arange(5, dtype=np.int32)
        j = np.roll(i, -1)
        f = np.vstack((np.column_stack((i+5, j+5, j)), np.column_stack((i+5, j, i)),
                       np.column_stack((j+5, i+5, np.full(5, 10, np.int32)))))
        topology = mesh.Topology(f, len(v))
        self.assertEqual(len(topology.boundary), 5)
        self.assertFalse(topology.flips or topology.nonmanifold or len(topology.bad_fans))
        v2, f2 = mesh.close_tiny_hole(v, f, topology, 1)
        self.assertIs(v2, v)
        self.assertIs(f2, f)

    def test_hybrid_export_and_capped_alignment_reproduce_two_repairs(self):
        with tempfile.TemporaryDirectory() as work, np.load(hybrid_scan.DEFAULT_WEIGHTS) as weights:
            work = Path(work)
            source = work / "scan.stl"
            mesh.write_stl(source, self.v, np.delete(self.f, self.missing[:2], axis=0))
            args = SimpleNamespace(output=work / "out", compare=False, max_lines=8, max_displacement=.11,
                                   max_hole_count=2, visualize=False)
            row, = hybrid_scan.scan(source, args, weights, {})
            self.assertEqual(row["qa"], "NONINCIDENT_TEST_PASS")
            self.assertEqual(row["repaired_holes"], 2)
            folder = args.output / source.stem
            result = folder / row["output"]
            original, source_faces, _ = mesh.read_stl(source)
            repaired, facets, _, _, _ = refine.prepare_hybrid_source(original, source_faces, max_hole_count=2)
            reloaded, out_faces, _ = mesh.read_stl(result)
            mapping = refine.ordered_vertex_map(facets, out_faces, len(reloaded))
            cap_vertices = np.isin(mapping, facets[len(source_faces):].ravel())
            np.testing.assert_array_equal(reloaded[cap_vertices], repaired[mapping[cap_vertices]])

            hybrid_scan.align_saved(source, result, {})
            with (folder / "aligned" / "alignment.csv").open(encoding="utf-8-sig", newline="") as stream:
                report = list(csv.DictReader(stream))
            self.assertTrue(report)
            self.assertTrue(all(int(r["repaired_holes"]) == 2 and float(r["displacement_max"]) <= .11001 for r in report))
            with self.assertRaisesRegex(ValueError, "max-hole-count differs"):
                hybrid_scan.align_saved(source, result, {}, max_hole_count=1)
            metadata = folder / "hybrid_export.json"
            record = json.loads(metadata.read_text(encoding="utf-8"))
            self.assertEqual(record["max_hole_count"], 2)
            self.assertEqual(record["repaired_holes"], 2)
            record["repaired_holes"] = 1
            metadata.write_text(json.dumps(record), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "repair differs"):
                hybrid_scan.align_saved(source, result, {})


if __name__ == "__main__":
    unittest.main()
