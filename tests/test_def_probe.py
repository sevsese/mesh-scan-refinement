from pathlib import Path
import tempfile
import unittest

import numpy as np

from def_probe import CONFIG, MODULES, average_precision, line_distances, load_model, sampling_grid, score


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


if __name__ == "__main__":
    unittest.main()
