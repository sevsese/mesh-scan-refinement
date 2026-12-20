import unittest

import numpy as np

import reconstruct as mesh


class MeshKernelTest(unittest.TestCase):
    def test_independent_flank_walks_stop_at_targets_boundaries_and_step_limit(self):
        x = np.arange(22)
        vertices = np.column_stack((x, np.zeros_like(x), np.zeros_like(x))).astype(np.float32)
        rings = np.column_stack((np.maximum(x-1, 0), x, np.minimum(x+1, 21)))
        origins = np.array([3, 0, 7, 17, 0])
        axes = np.array([[-1, 0, 0], [-1, 0, 0], [1, 0, 0], [1, 0, 0], [1, 0, 0]], dtype=np.float32)
        distance = np.array([2, 4, .1, 8, 18], dtype=np.float32)
        np.testing.assert_array_equal(mesh.trace_flank(vertices, rings, origins, axes, distance),
                                      [1, 0, 7, 21, 11])

    def test_grid_pairs_match_direct_triangle_checks_across_many_cells(self):
        triangles = np.array([[[-1, -1, 0], [1, -1, 0], [0, 1, 0]],
                              [[0, -.8, -1], [0, .8, -1], [0, 0, 1]],
                              [[1.1, 0, .5], [2, .5, 1.5], [2, .5, -.8]],
                              [[-.5, -.5, .15], [.5, -.5, .15], [0, .5, .15]]], dtype=np.float32)
        vertices = triangles.reshape(-1, 3)
        faces = np.arange(len(vertices), dtype=np.int32).reshape(-1, 3)
        for spacing in (.12, .5, 1.5):
            with self.subTest(spacing=spacing):
                pairs = mesh.intersections(vertices, faces, spacing)
                self.assertEqual(pairs, {(0, 1), (1, 3)})
