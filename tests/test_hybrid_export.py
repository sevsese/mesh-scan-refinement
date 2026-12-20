import csv
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

import hybrid_scan
import reconstruct as mesh
from benchmark_profiles import profile_cases


class HybridExportTest(unittest.TestCase):
    def test_alignment_uses_verified_files_regions_and_both_sets_of_masks(self):
        case = next(profile_cases())
        with tempfile.TemporaryDirectory() as directory, np.load(hybrid_scan.DEFAULT_WEIGHTS) as weights:
            root = Path(directory)
            source = root / "part.stl"
            mesh.write_stl(source, case.observed, case.faces)
            # Both masks are away from the central V so it can still be recovered.
            mount = [[-0.8, -0.5, -0.86], [-0.5, 0.5, -0.8]]
            fillet = [[0.7, -0.3, -0.1], [0.8, 0.3, 0.1]]
            config = {"protect": {"mount": mount}, "preserve_rounding": {"outside": fillet}}
            args = SimpleNamespace(output=root / "results", max_lines=8, max_displacement=None,
                                   require_localized_turn=False, compare=False, visualize=False)
            row, = hybrid_scan.scan(source, args, weights, config)
            out = args.output / source.stem
            hybrid = out / row["output"]
            regions = out / "hybrid_regions.json"
            record_path = out / "hybrid_export.json"
            record = json.loads(record_path.read_text(encoding="utf-8"))
            self.assertEqual(mesh.file_sha256(hybrid), record["stl_sha256"])
            self.assertEqual(mesh.file_sha256(source), record["source_sha256"])
            self.assertEqual(mesh.file_sha256(regions), record["regions_sha256"])
            self.assertGreater(len(record["confirmed_regions"]), 0)
            extra = [[0.1, 0, 0], [0.2, 0.1, 0.1]]
            with patch.object(hybrid_scan.refine, "align_existing") as align:
                hybrid_scan.align_saved(source, hybrid, {"protect": {"mount": extra}})
                options = align.call_args.args[3]
                self.assertEqual(sorted(options["protect"].values()), sorted([mount, extra]))
                self.assertEqual(list(options["preserve_rounding"].values()), [fillet])
                self.assertEqual([s["name"] for s in options["creases"]], record["confirmed_regions"])
            with self.assertRaisesRegex(ValueError, "differs from"):
                hybrid_scan.align_saved(hybrid, hybrid, {})
            wrong = out / "other.stl"
            mesh.write_stl(wrong, case.clean, case.faces)
            with self.assertRaisesRegex(ValueError, "differs from"):
                hybrid_scan.align_saved(source, wrong, {})
            with regions.open("a", encoding="utf-8") as stream:
                stream.write("\n")
            with self.assertRaisesRegex(ValueError, "differs from"):
                hybrid_scan.align_saved(source, hybrid, {})

            # Old exports have just the list of regions and caller-supplied settings.
            record_path.rename(root / "first-record.json")
            with patch.object(hybrid_scan.refine, "align_existing") as align:
                hybrid_scan.align_saved(source, hybrid, config)
                self.assertEqual(align.call_args.args[3]["protect"], config["protect"])

            args.max_displacement = 0.000001
            row, = hybrid_scan.scan(source, args, weights, config)
            self.assertGreater(row["accepted_lines"], 0)
            self.assertEqual(row["confirmed_after_QA"], 0)
            with self.assertRaisesRegex(ValueError, "No crease remains confirmed"):
                hybrid_scan.align_saved(source, hybrid, {})
            with (out / "hybrid_lines.csv").open(newline="", encoding="utf-8-sig") as stream:
                accepted = [r for r in csv.DictReader(stream) if r["status"] == "ACCEPTED"]
            self.assertTrue(all(r["confirmed_after_QA"] == "False" for r in accepted))

    def test_failed_round_trip_preserves_previous_export(self):
        case = next(profile_cases())
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "result.stl"
            topology = mesh.Topology(case.faces, len(case.clean)).stats()
            mesh.write_stl(target, case.clean, case.faces, expected_topology=topology)
            before = mesh.file_sha256(target)
            collapsed = case.observed.copy()
            collapsed[0] = collapsed[1]
            with self.assertRaisesRegex(ValueError, "topology changed"):
                mesh.write_stl(target, collapsed, case.faces, expected_topology=topology)
            self.assertEqual(mesh.file_sha256(target), before)
            self.assertEqual(list(target.parent.iterdir()), [target])
