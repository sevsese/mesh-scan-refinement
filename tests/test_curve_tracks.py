import csv
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from benchmark_profiles import profile_cases
import compare_scans
import curve_tracks
import curved_benchmark as benchmark
import hybrid_scan
import reconstruct as mesh
import refine


class CurveTrackTest(unittest.TestCase):
    def test_local_crossing_edges_match_whole_mesh_topology(self):
        _, vertices, faces = mesh.synthetic_cube()
        h = .045
        distance = vertices[:, 0] - .19
        eligible = np.abs(vertices[:, 1] - .43) < .28
        topology = mesh.Topology(faces, len(vertices))
        expected = refine.crossing_edges(vertices, topology, eligible, distance, h)
        actual = refine.local_crossing_edges(vertices, faces, eligible, distance, h)
        self.assertGreater(len(expected), 0)
        np.testing.assert_array_equal(actual, expected)

    def test_local_groove_search_separates_concave_votes_from_convex_votes(self):
        z = np.arange(92, dtype=np.float32)
        concave = np.column_stack((np.zeros_like(z), np.zeros_like(z), z))
        convex = concave + [25., 0., 0.]
        points = np.vstack((concave, convex))
        normal_a = np.tile([1., 0., 0.], (len(points), 1))
        normal_b = np.tile([0., 1., 0.], (len(points), 1))
        direction = np.r_[np.ones(len(z)), -np.ones(len(z))][:, None]
        votes = np.column_stack((points, normal_a, normal_b,
                                 points + direction*[0., 2., 0.], points + direction*[2., 0., 0.]))
        groups = list(hybrid_scan.groove_groups(votes, np.ones(len(votes)), 1.))
        self.assertTrue(groups)
        self.assertTrue(all((ids < len(z)).all() for _, ids, _ in groups))

    def test_adaptive_curve_uses_only_contiguous_supported_sections(self):
        kept = hybrid_scan.supported_interval([.70, .83, .86, .91, .70, .84], [0., 60.], 1.)
        np.testing.assert_allclose(kept, [14., 38.])
        self.assertIsNone(hybrid_scan.supported_interval([.85, .67, .90, .70, .88, .92], [0., 60.], 1.))
        self.assertIsNone(hybrid_scan.supported_interval([.70, .83, .86, .91, .70, .84], [0., 30.], 1.))

    def test_adaptive_recovery_does_not_sharpen_rounded_control(self):
        case = next(case for case in profile_cases() if case.name == "rounded_control")
        with np.load(hybrid_scan.DEFAULT_WEIGHTS) as weights:
            variants = hybrid_scan.benchmark_variants(
                case.observed, case.faces, weights, follow_curves=True, adaptive_curves=True,
            )
            result, specs = next((v, s) for name, v, s in variants if name == "Hybrid")
        self.assertEqual(case.metrics(result, specs)["smooth_false_lines"], 0)

    def test_graph_keeps_separate_lines_and_skips_overcrowded_cells(self):
        run = np.arange(40, dtype=np.float32)
        first = np.column_stack((np.zeros_like(run), np.zeros_like(run), run))
        second = first + [2., 0., 0.]
        crowded = np.tile([60., 0., 0.], (1000, 1))
        points = np.vstack((first, second, crowded))
        votes = np.column_stack((points, np.tile([1., 0., 0., 0., 1., 0.], (len(points), 1))))
        order = np.random.default_rng(42).permutation(len(votes))
        groups = curve_tracks.connected_runs(votes[order], np.ones(len(votes)), 1.)
        self.assertEqual(sorted(len(group) for group in groups), [40, 40])
        self.assertEqual(sorted(np.ptp(points[order[group], 0]) for group in groups), [0., 0.])

    def test_analytical_curved_cad_and_intentional_rounding(self):
        wave = benchmark.SHAPES[1]
        for smooth in (False, True):
            part = benchmark.Coupon(wave, smooth)
            stats = mesh.Topology(part.faces, len(part.observed)).stats()
            self.assertEqual(stats.pop("components"), 1)
            self.assertFalse(any(stats.values()))
            self.assertGreater(mesh.volume(part.observed, part.faces), 0)
            curved_line = np.column_stack((wave.trajectory(benchmark.SECTION_Y), benchmark.SECTION_Y,
                                           np.full(49, -.4)))
            self.assertGreater(benchmark.track_deflection(curved_line), .09)
            metrics = part.score(part.clean, [curved_line])
            self.assertLess(metrics["profile_height_rms"], .001)
            if smooth:
                self.assertEqual(metrics["false_tracks"], 1)
            else:
                self.assertGreater(metrics["fitted_track_coverage"], .99)
                self.assertLess(metrics["bottom_rms"], .001)

    def test_maximum_lines_stops_before_curve_search(self):
        def unexpected(*args):
            yield from ()
            self.fail("Curve search started after max_lines was reached")

        part = benchmark.Coupon(benchmark.SHAPES[1], False)
        with patch.object(hybrid_scan, "curve_groups", unexpected), np.load(hybrid_scan.DEFAULT_WEIGHTS) as weights:
            results = list(hybrid_scan.benchmark_variants(part.observed, part.faces, weights, max_lines=1,
                                                         follow_curves=True))
        self.assertEqual([len(specs) for _, _, specs in results], [0, 0, 1, 1])

    def test_curved_fallback_recovers_rotated_groove_and_preserves_rounded_control(self):
        shape = next(shape for shape in benchmark.SHAPES if shape.name == "tight_wave")
        for smooth in (False, True):
            part = benchmark.Coupon(shape, smooth)
            sample = mesh.geometry(part.observed, part.faces)[:2]
            measurements = {}
            with np.load(hybrid_scan.DEFAULT_WEIGHTS) as weights:
                for follow in (False, True):
                    for method, result, specs in hybrid_scan.benchmark_variants(
                        part.observed, part.faces, weights, require_localized_turn=True, follow_curves=follow,
                    ):
                        if method in ("Geometry", "Hybrid"):
                            paths = [benchmark.fitted_track(s, refine.fit_flanks(*sample, s)[0]) for s in specs]
                            measurements[method, follow] = part.score(result, paths)
            for method in ("Geometry", "Hybrid"):
                base, followed = measurements[method, False], measurements[method, True]
                if smooth:
                    self.assertEqual(followed["false_tracks"], 0)
                    self.assertLessEqual(followed["peak_excess_turn_deg_median"], base["peak_excess_turn_deg_median"] + .01)
                else:
                    self.assertLess(followed["bottom_rms"], .95 * base["bottom_rms"])
                    self.assertGreater(followed["fitted_track_coverage"], base["fitted_track_coverage"] + .2)

    def test_curve_export_regions_support_alignment_and_comparison(self):
        part = benchmark.Coupon(benchmark.SHAPES[1], False)
        with tempfile.TemporaryDirectory() as work, np.load(hybrid_scan.DEFAULT_WEIGHTS) as weights:
            work = Path(work)
            path = work / "wave.stl"
            mesh.write_stl(path, part.observed, part.faces)
            args = SimpleNamespace(output=work / "out", compare=False, max_lines=8, max_displacement=None,
                                   require_localized_turn=False, follow_curves=True, visualize=False)
            row, = hybrid_scan.scan(path, args, weights, {})
            self.assertTrue(row["require_localized_turn"])
            self.assertEqual(row["qa"], "NONINCIDENT_TEST_PASS")
            folder = args.output / path.stem
            with (folder / "hybrid_lines.csv").open(encoding="utf-8-sig", newline="") as stream:
                lines = list(csv.DictReader(stream))
            self.assertTrue(any(r["status"] == "ACCEPTED" and r["proposal_source"] == "connected" for r in lines))
            result = folder / row["output"]
            hybrid_scan.align_saved(path, result, {})
            aligned = folder / "aligned" / "wave_hybrid_aligned.stl"
            regions = folder / "hybrid_regions.json"
            reports = compare_scans.compare(path, [("Hybrid", result), ("Aligned", aligned)], regions, work / "profiles")
            specs = json.loads(regions.read_text(encoding="utf-8"))
            self.assertEqual({r["crease"] for r in reports}, {s["name"] for s in specs})
            self.assertTrue(any(r["variant"] == "Aligned" and r["status"] == "confirmed" for r in reports))


if __name__ == "__main__":
    unittest.main()
