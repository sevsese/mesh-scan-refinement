import unittest

import numpy as np

from reconstruct import Topology, volume
from sensitivity_benchmark import COUPONS, Observation


class SensitivityBenchmarkTest(unittest.TestCase):
    def test_reference_units_and_orientation(self):
        for coupon in COUPONS:
            obs = Observation(coupon)
            for case, _ in obs.references:
                target = "sharp" if case.radius == 0 else "smooth"
                with self.subTest(scan=coupon.name, cad=target):
                    rows = {r["cad"]: r for r in obs.score(case.clean, [])}
                    self.assertLess(rows[target]["profile_height_rms"], 1e-6)
                    if target == "smooth":
                        self.assertLess(rows[target]["smooth_peak_excess_turn_deg_median"], 1e-3)
                    else:
                        displacement = 0.06 * obs.rotation[:, 2]
                        shifted = next(r for r in obs.score(case.clean + displacement, []) if r["cad"] == target)
                        self.assertAlmostEqual(shifted["groove_bottom_location_rms"], 0.06, places=5)

    def test_identical_input_with_incompatible_references(self):
        obs = Observation(COUPONS[0])
        sharp, smooth = [case for case, _ in obs.references]
        self.assertIs(sharp.observed, smooth.observed)
        np.testing.assert_array_equal(sharp.observed, Observation(COUPONS[0]).observed)
        self.assertGreater(abs(sharp.clean - smooth.clean).max(), 0.05)
        smooth_rows = {r["cad"]: r for r in obs.score(smooth.clean, [])}
        self.assertGreater(smooth_rows["sharp"]["groove_depth_mae"], 0.05)
        self.assertLess(smooth_rows["smooth"]["profile_height_rms"], 1e-6)

    def test_crown_roi_in_world_space(self):
        obs = Observation(COUPONS[-1])
        stats = Topology(obs.faces, len(obs.observed)).stats()
        self.assertEqual(stats.pop("components"), 1)
        self.assertFalse(any(stats.values()))
        self.assertGreater(volume(obs.observed, obs.faces), 0)
        axes = obs.rotation[:, [0, 2, 1]].T
        axis_endpoints = obs.to_world(np.array([[0, -0.75, 0.4], [0, 0.75, 0.4]])) @ axes.T
        spec = {"axes": axes, "run": axis_endpoints[:, 2],
                "origin_x": [axis_endpoints[0, 0], 0], "origin_y": [axis_endpoints[0, 1], 0]}
        sharp = next(obs.score(obs.observed, [spec]))
        self.assertEqual(sharp["groove_axis_coverage"], 1)


if __name__ == "__main__":
    unittest.main()
