import unittest

import numpy as np

from benchmark_profiles import profile_cases
from reconstruct import Topology, volume


def longitudinal_line(x, z, run=(-0.7, 0.7)):
    return {"axes": [[1, 0, 0], [0, 0, 1], [0, 1, 0]], "origin_x": [x, 0],
            "origin_y": [z, 0], "run": run}


class BenchmarkProfileTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.groove, cls.control = profile_cases()

    def test_closed_reproducible_scans(self):
        for case, repeated in zip((self.groove, self.control), profile_cases()):
            with self.subTest(case=case.name):
                stats = Topology(case.faces, len(case.clean)).stats()
                self.assertEqual(stats.pop("components"), 1)
                self.assertFalse(any(stats.values()))
                self.assertGreater(volume(case.observed, case.faces), 0)
                np.testing.assert_array_equal(case.observed, repeated.observed)
                self.assertLess(case.metrics(case.clean, [])["profile_height_rms"], 1e-6)
                self.assertGreater(case.metrics(case.observed, [])["profile_height_rms"], 1e-3)

    def test_groove_metrics_distinguish_shift_and_depth(self):
        case = self.groove
        line = longitudinal_line(0, -0.4)
        reference = case.metrics(case.clean, [line])
        self.assertEqual(reference["groove_axis_coverage"], 1)
        self.assertLess(reference["groove_bottom_location_rms"], 1e-6)
        translated = case.clean + np.array([0.05, 0, 0])
        shifted = case.metrics(translated, [longitudinal_line(0.1, -0.4)])
        self.assertEqual(shifted["groove_axis_coverage"], 0)
        self.assertAlmostEqual(shifted["groove_bottom_location_rms"], 0.05, places=6)
        self.assertLess(shifted["groove_depth_mae"], 1e-6)
        self.assertLess(shifted["groove_half_depth_width_mae"], 1e-6)
        lifted = case.metrics(case.clean + np.array([0, 0, 0.08]), [line])
        self.assertAlmostEqual(lifted["groove_bottom_location_rms"], 0.08, places=6)
        self.assertLess(lifted["groove_depth_mae"], 1e-6)
        self.assertLess(lifted["groove_half_depth_width_mae"], 1e-6)
        partial = case.metrics(case.clean, [longitudinal_line(0, -0.4, (-0.7, 0))])
        self.assertTrue(0.5 <= partial["groove_axis_coverage"] < 0.55)
        crossing = dict(line, axes=[[0, 1, 0], [0, 0, 1], [1, 0, 0]])
        self.assertEqual(case.metrics(case.clean, [crossing])["groove_axis_coverage"], 0)

    def test_control_excludes_outer_edges_and_detects_a_sharpened_profile(self):
        case = self.control
        lines = [longitudinal_line(0.95, 0), longitudinal_line(0, -0.85),
                 longitudinal_line(0, -0.25, (-1.3, 1.3))]
        control = case.metrics(case.clean, lines)
        self.assertEqual(control["smooth_false_lines"], 1)
        self.assertLess(control["smooth_excess_turn_deg_p95"], 1e-3)
        self.assertLess(control["smooth_peak_excess_turn_deg_median"], 1e-3)
        sharp = case.metrics(self.groove.clean, [])
        self.assertGreater(sharp["smooth_excess_turn_deg_p95"], 10)
        # Add a single sharp crease at x=0 on the otherwise smooth control.
        one_crease = case.clean.copy()
        one_crease[:, 2] += 0.4 * np.abs(one_crease[:, 0])
        self.assertGreater(case.metrics(one_crease, [])["smooth_peak_excess_turn_deg_median"], 20)


if __name__ == "__main__":
    unittest.main()
