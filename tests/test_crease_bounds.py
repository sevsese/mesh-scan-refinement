import unittest

import numpy as np

import reconstruct as mesh
import refine


class CreaseBoundsTest(unittest.TestCase):
    def test_bounds_cover_every_local_sample_in_sloped_rotated_regions(self):
        rng = np.random.default_rng(1285)
        axes, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        boxes = [[[-0.24, 0.02], [0.19, 0.62]], [[0.08, -0.75], [0.51, 0.12]]]
        for basis in (np.eye(3), axes, axes[::-1]):
            spec = {"axes": basis.tolist(), "run": [-3.1, 1.9],
                    "origin_x": [1.73, -0.35], "origin_y": [-2.4, 0.19]}
            points = rng.uniform(-5, 5, size=(100_000, 3)).astype(np.float32)
            x, y, t = refine.frame(points, spec)
            exact = np.zeros(len(points), bool)
            for lo, hi in boxes:
                exact |= ((x >= lo[0]) & (x <= hi[0]) & (y >= lo[1]) & (y <= hi[1]) & (np.abs(t) <= 1))
            nearby = mesh.inside(points, refine.crease_bounds(spec, boxes))
            self.assertGreater(exact.sum(), 20)
            self.assertTrue(nearby[exact].all())
            self.assertLess(nearby.sum(), len(points) // 5)

    def test_box_keeps_closed_endpoints_and_excludes_immediately_outside_coordinates(self):
        points = np.array([[0, -1, 2], [1, 1, 4], [1.00001, 0, 3]], dtype=np.float32)
        bounds = [[0, -1, 2], [1, 1, 4]]
        np.testing.assert_array_equal(mesh.inside(points, bounds), [True, True, False])
        bounds[1][0] -= 1e-10
        self.assertFalse(mesh.inside(points, bounds)[1])
