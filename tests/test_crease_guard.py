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


def parabolic_section(radii, concave, axes, scale=1.0):
    """Triangulated straight flanks joined by a finite parabolic fillet."""
    h = 0.04 * scale
    u, along = np.meshgrid(h * np.arange(-8, 9), h * np.arange(-22, 23), indexing="ij")
    radius = h * np.where(along < 0.25 * 22 * h, radii[0], radii[1])
    w = np.where(np.abs(u) < radius, (radius + u*u/radius) / 2, np.abs(u))
    if not concave:
        w = -w
    z_center = 3.8 * scale
    local = np.stack((1.2*scale + (w-u)*np.sqrt(.5), -2.4*scale + (w+u)*np.sqrt(.5),
                      z_center + along), axis=-1)
    vertices = local.reshape(-1, 3) @ axes
    grid = np.arange(len(vertices)).reshape(u.shape)
    a, b = grid[:-1, :-1].ravel(), grid[1:, :-1].ravel()
    c, d = grid[1:, 1:].ravel(), grid[:-1, 1:].ravel()
    faces = np.vstack((np.column_stack((a, b, c)), np.column_stack((a, c, d))))
    points, normals, _ = mesh.geometry(vertices, faces)
    spec = {"axes": axes.tolist(), "origin_x": [1.2*scale, 0], "origin_y": [-2.4*scale, 0],
            "run": [z_center - 22*h, z_center + 22*h], "concave": concave, "max_move": 1.75*h}
    model = np.array([[0, 1, 0, 0, 0], [0, -1, 0, 0, 0]])
    return points, normals, spec, model, h


class CreaseGuardTest(unittest.TestCase):
    def test_source_turn_tracks_both_polarities_in_rotated_scaled_frames(self):
        axes, _ = np.linalg.qr(np.array([[2., -1, 3], [3, 5, 1], [1, 1, -2]]))
        for concave in (True, False):
            for frame, scale in ((np.eye(3), 1.), (axes, .37), (axes, 7.3)):
                with self.subTest(concave=concave, scale=scale):
                    narrow = parabolic_section((0.6, 0.6), concave, frame, scale)
                    broad = parabolic_section((5, 5), concave, frame, scale)
                    mixed = parabolic_section((0.6, 5), concave, frame, scale)
                    sharp = hybrid_scan.source_turn_profile(*narrow)
                    rounded = hybrid_scan.source_turn_profile(*broad)
                    variable = hybrid_scan.source_turn_profile(*mixed)
                    self.assertEqual(sharp["source_turn_sections"], 3)
                    self.assertGreater(sharp["source_turn_fraction_min"], 0.95)
                    self.assertLess(rounded["source_turn_fraction_median"], 0.65)
                    self.assertGreater(variable["source_turn_fraction_median"], 0.95)
                    self.assertLess(variable["source_turn_fraction_min"], 0.65)

    def test_missing_longitudinal_support_is_reported(self):
        points, normals, spec, model, h = parabolic_section((.6, .6), True, np.eye(3))
        keep = points[:, 2] < np.mean(spec["run"])
        sparse = hybrid_scan.source_turn_profile(points[keep], normals[keep], spec, model, h)
        self.assertEqual(sparse["source_turn_sections"], 2)
        empty = hybrid_scan.source_turn_profile(points[:0], normals[:0], spec, model, h)
        self.assertEqual(empty["source_turn_sections"], 0)
        self.assertIsNone(empty["source_turn_fraction_min"])

    def test_localized_turn_is_optional_for_both_methods(self):
        groove, control = profile_cases()
        with np.load(hybrid_scan.DEFAULT_WEIGHTS, allow_pickle=False) as weights:
            for case in (groove, control):
                for strict in (False, True):
                    variants = hybrid_scan.benchmark_variants(case.observed, case.faces, weights,
                                                              require_localized_turn=strict)
                    for method, result, specs in variants:
                        if method in ("Geometry", "Hybrid"):
                            with self.subTest(case=case.name, method=method, strict=strict):
                                metrics = case.metrics(result, specs)
                                if case is groove:
                                    self.assertGreater(metrics["groove_axis_coverage"], .9)
                                elif strict:
                                    self.assertEqual(metrics["smooth_false_lines"], 0)
                                    self.assertLess(metrics["smooth_peak_excess_turn_deg_median"], 3)
                                else:
                                    self.assertEqual(metrics["smooth_false_lines"], 1)

    def test_rounding_box_keeps_capped_baseline_in_export_and_blocks_old_alignment(self):
        _, case = profile_cases()
        box = [[-.65, -.7, -.43], [.65, .7, .08]]
        settings = {"preserve_rounding": {"smooth panel": box},
                    "protect": {"mount": [[.41, -.1, -.08], [.52, .12, .08]]}}
        with tempfile.TemporaryDirectory() as root, np.load(hybrid_scan.DEFAULT_WEIGHTS) as weights:
            root = Path(root)
            path = root / "part.stl"
            mesh.write_stl(path, case.observed, case.faces)
            args = SimpleNamespace(output=root / "legacy", compare=True, max_lines=8, max_displacement=None,
                                   require_localized_turn=False, visualize=False)
            hybrid_scan.scan(path, args, weights, {})
            saved = args.output / "part" / "part_hybrid.stl"
            hybrid_scan.align_saved(path, saved, settings)
            aligned = saved.parent / "aligned"
            before, _, _ = mesh.read_stl(saved)
            after, _, _ = mesh.read_stl(aligned / "part_hybrid_aligned.stl")
            np.testing.assert_array_equal(before, after)
            with (aligned / "alignment.csv").open(encoding="utf-8-sig", newline="") as stream:
                report = list(csv.DictReader(stream))
            self.assertTrue(report)
            self.assertTrue(all(r["rounding_axis_blocked"] == "True" and r["inserted_vertices"] == "0"
                                for r in report))

            args.output = root / "masked"
            args.max_displacement = .0012
            summary = hybrid_scan.scan(path, args, weights, settings)
            v, f, _ = mesh.read_stl(path)
            top = mesh.Topology(f, len(v))
            a, b = top.edges.T
            h = np.median(mesh.norm(v[a] - v[b]))
            pinned = hybrid_scan.pinned_vertices(v, f, f, top, settings)
            base, _ = hybrid_scan.measure(v, f, top, h, pinned)
            step = base - v
            scale = np.minimum(1, args.max_displacement / np.maximum(mesh.norm(step), 1e-20))
            expected = v + step * scale[:, None]
            inside = mesh.inside(v, box)
            for row in summary:
                self.assertEqual(row["qa"], "NONINCIDENT_TEST_PASS")
                self.assertGreater(row["rounding_blocked_axes"], 0)
                self.assertEqual(row["rounding_vertices"], inside.sum())
                self.assertGreater(row["rounding_capped_vertices"], 0)
                self.assertEqual(row["rounding_reverted_vertices"], 0)
                out, faces, _ = mesh.read_stl(args.output / path.stem / row["output"])
                np.testing.assert_array_equal(out[faces][inside[f]], expected[f][inside[f]])
                np.testing.assert_array_equal(out[faces][pinned[f]], v[f][pinned[f]])

    def test_rounding_box_leaves_other_cube_edges_available(self):
        _, v, faces = mesh.synthetic_cube()
        box = [[.8, .8, -.2], [1.2, 1.2, .2]]
        settings = {"preserve_rounding": {"one edge": box}}
        with tempfile.TemporaryDirectory() as root, np.load(hybrid_scan.DEFAULT_WEIGHTS) as weights:
            path = Path(root) / "cube.stl"
            mesh.write_stl(path, v, faces)
            args = SimpleNamespace(output=Path(root) / "out", compare=True, max_lines=14, max_displacement=None,
                                   visualize=False, require_localized_turn=False)
            for row in hybrid_scan.scan(path, args, weights, settings):
                self.assertEqual(row["accepted_lines"], 11)
                self.assertGreater(row["rounding_blocked_axes"], 0)
                regions = args.output / path.stem / (row["method"].lower() + "_regions.json")
                specs = json.loads(regions.read_text(encoding="utf-8"))
                self.assertFalse(any(refine.axis_hits_rounding(spec, refine.rounding_bounds(settings))
                                     for spec in specs))

    def test_bounds_and_finite_axis(self):
        spec = {"origin_x": [0., 0.], "origin_y": [0., 0.], "run": [-1., 1.]}
        for box, expected in (([[-1, -1, 1], [1, 1, 2]], True),
                              ([[-1, -1, 1.01], [1, 1, 2]], False),
                              ([[.01, -.1, 0], [.2, .1, .2]], False)):
            self.assertIs(refine.axis_hits_rounding(spec, (np.array(box),)), expected)
        for invalid in ([], {"bad": [[0, 0, 0], [1, -1, 2]]}, {"bad": [[0, 0, 0], [1, 2, np.inf]]}):
            with self.assertRaisesRegex(ValueError, "preserve_rounding"):
                refine.rounding_bounds({"preserve_rounding": invalid})

    def test_alignment_preserves_a_triangle_cut_by_a_box_between_vertices(self):
        h = .05
        u, along = np.meshgrid(np.arange(-3.5, 4.) * h, np.arange(-12, 13) * h, indexing="ij")
        height = -np.abs(u)
        vertices = np.stack(((height - u) / np.sqrt(2), (height + u) / np.sqrt(2), along),
                            axis=-1).reshape(-1, 3).astype(np.float32)
        grid = np.arange(len(vertices)).reshape(u.shape)
        a, b = grid[:-1, :-1].ravel(), grid[1:, :-1].ravel()
        c, d = grid[1:, 1:].ravel(), grid[:-1, 1:].ravel()
        faces = np.vstack((np.column_stack((a, b, c)), np.column_stack((a, c, d))))
        spec = {"origin_x": [0., 0.], "origin_y": [0., 0.], "run": [-.6, .6],
                "region": [[-.2, -.2], [.2, .2]]}
        model = np.array([[0, 1, 0, 0, 0], [0, -1, 0, 0, 0]])
        triangle = faces[3 * (u.shape[1] - 1) + 12]
        center = vertices[triangle].mean(axis=0)
        box = np.stack((center - .0001, center + .0001))
        self.assertFalse(mesh.inside(vertices, box).any())
        self.assertFalse(refine.axis_hits_rounding(spec, (box,)))
        _, plain_faces, plain = refine.split_crease(vertices, faces, spec, model, h)
        self.assertFalse(np.any(np.all(plain_faces == triangle, axis=1)))
        _, kept_faces, kept = refine.split_crease(vertices, faces, spec, model, h, rounding_boxes=(box,))
        self.assertTrue(np.any(np.all(kept_faces == triangle, axis=1)))
        self.assertGreater(kept, 0)
        self.assertLess(kept, plain)


if __name__ == "__main__":
    unittest.main()
