import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

import reconstruct as mesh
from def_probe import (CONFIG, MODULES, MODEL_RESOLUTION, PATCH_POINTS, average_precision,
                       line_distances, load_model, run_stl_patch, sample_patch, sampling_grid, score)


class DefProbeTest(unittest.TestCase):
    def test_incompatible_source_stops_before_model_loading(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for path in (CONFIG, *MODULES):
                local = root / "sharpf" / "neural" / path
                local.parent.mkdir(parents=True, exist_ok=True)
                local.write_text("raise AssertionError('unexpected module execution')", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "DEF sources differ"):
                load_model(root, root / "missing.ckpt", "cpu", None, None)

    def test_patch_overlap_coverage_and_reference_lines(self):
        points, patches, roi = sampling_grid()
        self.assertEqual(patches.shape, (3, 4096))
        np.testing.assert_array_equal(np.unique(patches), np.arange(len(points)))
        self.assertEqual(roi.sum(), 2808)
        on_lines = np.array([[0, -0.5, -0.4], [-0.4, 0.1, 0], [0.4, 0.65, 0]])
        np.testing.assert_array_equal(line_distances(on_lines), [0, 0, 0])
        self.assertAlmostEqual(line_distances(on_lines[:1] + [0.03, 0, 0.04])[0], 0.05)

    def test_average_precision_groups_ties_and_treats_low_as_positive(self):
        labels = np.array([True, False, True, False])
        self.assertAlmostEqual(average_precision(np.array([0.1, 0.1, 0.2, 0.3]), labels), (0.5 + 2/3)/2)
        self.assertAlmostEqual(average_precision(np.array([0., 1., 0., 1.]), labels), 1)
        self.assertAlmostEqual(average_precision(np.ones(4), labels), labels.mean())
        self.assertIsNone(average_precision(np.ones(4), np.zeros(4, bool)))

    def test_nominal_conversion_and_empty_detection(self):
        # A CAD distance in STL units and a network distance in training units
        # can fall on opposite sides of the one-resolution cutoff.
        one, four = score("tiny", np.array([0.021, 0.080]), np.array([0.024, 0.5]))
        self.assertEqual((one["cad_positives"], one["detected"]), (1, 0))
        self.assertIsNone(one["precision"])
        self.assertEqual((four["tp"], four["fp"]), (1, 0))

    def test_triangle_sampling_respects_area_winding_and_seed(self):
        vertices = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0],
                             [0, 0, 2], [0, 2, 2], [2, 0, 2]], np.float32)
        faces = np.array([[0, 1, 2], [3, 4, 5], [0, 0, 0]])
        xyz, normals, ids, bary, attempts = sample_patch(vertices, faces, seed=72)
        self.assertEqual(len(ids), PATCH_POINTS)
        self.assertEqual(attempts, PATCH_POINTS)
        self.assertEqual(set(ids), {0, 1})
        self.assertAlmostEqual(np.mean(ids == 1), 0.8, delta=0.025)
        self.assertTrue(np.all(bary >= 0))
        np.testing.assert_allclose(bary.sum(axis=1), 1)
        np.testing.assert_allclose(xyz, np.einsum("ni,nij->nj", bary, vertices[faces[ids]]))
        np.testing.assert_allclose(normals, mesh.geometry(vertices, faces)[1][ids])
        np.testing.assert_array_equal(xyz, sample_patch(vertices, faces, seed=72)[0])
        self.assertFalse(np.array_equal(xyz, sample_patch(vertices, faces, seed=73)[0]))

    def test_box_uses_actual_triangle_intersection(self):
        vertices = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], np.float32)
        faces = np.array([[0, 1, 2]])
        box = np.array([[0.10, 0.15, -0.1], [0.35, 0.40, 0.1]])
        xyz, _, ids, bary, _ = sample_patch(vertices, faces, box)
        self.assertTrue(np.all((xyz >= box[0]) & (xyz <= box[1])))
        np.testing.assert_allclose(xyz, np.einsum("ni,nij->nj", bary, vertices[faces[ids]]))
        # Facet AABB overlaps this box even though the entire facet misses it.
        with self.assertRaisesRegex(ValueError, "Too little sampled surface"):
            sample_patch(vertices, faces, [0.8, 0.8, -0.1, 0.9, 0.9, 0.1])
        with self.assertRaisesRegex(ValueError, "strictly increasing"):
            sample_patch(vertices, faces, [0, 0, 0, 1, 1, 0])

    def test_local_export_keeps_attribution_and_only_converts_with_pitch(self):
        def fake_forward(xyz, *unused):
            centered = xyz.astype(np.float32)
            center = centered.mean(axis=0)
            radius = float(np.max(np.linalg.norm(centered - center, axis=1)))
            return np.linspace(0, 1, len(xyz), dtype=np.float32), center, radius

        with tempfile.TemporaryDirectory() as temp, patch("def_probe.predict_patch", side_effect=fake_forward):
            directory = Path(temp)
            path = directory / "part.stl"
            vertices = np.array([[10000, 0, 2], [10000, 2, 2], [10002, 0, 2]], np.float32)
            mesh.write_stl(path, vertices, np.array([[0, 1, 2]]))
            args = SimpleNamespace(patch_stl=path, bounds=None, seed=9, sampling_pitch=None, output=directory)
            for pitch in (None, 0.045):
                args.sampling_pitch = pitch
                run_stl_patch(args, None, None, "cpu", SimpleNamespace(__version__="test"))
                info = json.loads((directory / "patch_run.json").read_text())
                with np.load(directory / "patch_distances.npz") as data:
                    self.assertEqual(str(data["source_sha256"]), mesh.file_sha256(path))
                    self.assertEqual(info["source_sha256"], str(data["source_sha256"]))
                    self.assertEqual(info["seed"], 9)
                    self.assertEqual(info["mode"], "local_stl_patch")
                    np.testing.assert_allclose(data["xyz"], data["barycentric"] @ vertices)
                    np.testing.assert_allclose(data["patch_center"], info["frame"]["world_center"])
                    np.testing.assert_array_equal(data["face_id"], np.zeros(PATCH_POINTS))
                    np.testing.assert_array_equal(data["normals"][:, 2], -np.ones(PATCH_POINTS))
                    self.assertNotIn("cad_distance", data)
                    if pitch is None:
                        self.assertNotIn("converted_distances", data)
                        self.assertNotIn("user_sampling_pitch_stl", info)
                    else:
                        np.testing.assert_allclose(data["converted_distances"], data["distances"] * (pitch / MODEL_RESOLUTION))
                        self.assertEqual(info["user_sampling_pitch_stl"], pitch)
            self.assertFalse((directory / "detection.csv").exists())


if __name__ == "__main__":
    unittest.main()
