"""Repeat a noisy tight_wave STL under rigid rotations and changes of scale."""

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

import curved_benchmark as curved
import hybrid_scan
import reconstruct as mesh
import refine
from sensitivity_benchmark import _rotation


IDENTITY = (0, 0, 0)
# Euler angles in degrees, applied around X, then Y, then Z.
POSES = (
    ("identity", IDENTITY, 1.), ("z90", (0, 0, 90), 1.),
    ("x30", (30, 0, 0), 1.), ("y45", (0, 45, 0), 1.),
    ("multi1", (17, -23, 37), 1.), ("multi2", (-41, 29, -67), 1.),
)
SCALES = (("unit", IDENTITY, 1.), ("tenth", IDENTITY, .1), ("ten", IDENTITY, 10.))


def original_vertex_order(vertices, faces, coupon):
    if len(vertices) != len(coupon.observed):
        raise ValueError("The export changed the coupon topology")
    # Query the read-back STL index for every original coupon vertex.
    indices = refine.ordered_vertex_map(faces, coupon.faces, len(vertices))
    return vertices[indices].astype(np.float64)


def measure(source, folder, coupon, rotation, scale):
    before, faces, _ = mesh.read_stl(source)
    with (folder / "report.csv").open(newline="", encoding="utf-8-sig") as file:
        report, = csv.DictReader(file)
    after, result_faces, _ = mesh.read_stl(folder / report["output"])
    restored = original_vertex_order(after, result_faces, coupon) @ rotation / scale
    original = original_vertex_order(before, faces, coupon) @ rotation / scale
    sample = mesh.geometry(before, faces)[:2]
    regions = json.loads((folder / "hybrid_regions.json").read_text(encoding="utf-8"))
    export = json.loads((folder / "hybrid_export.json").read_text(encoding="utf-8"))
    confirmed = set(export["confirmed_regions"])
    tracks = [curved.fitted_track(spec, refine.fit_flanks(*sample, spec)[0]) @ rotation / scale
              for spec in regions if spec["name"] in confirmed]
    if len(regions) != int(report["accepted_lines"]) or len(tracks) != int(report["confirmed_after_QA"]):
        raise ValueError("Exported axes disagree with the Hybrid report")
    metrics = coupon.score(restored, tracks)
    sections = len(curved.SECTION_Y)
    return restored, {
        "hypotheses": int(report["local_hypotheses"]), "accepted": len(regions), "confirmed": len(tracks),
        "qa": report["qa"], "intersection_pairs": int(report["intersection_pairs"]),
        "covered_sections": round(sections * metrics["fitted_track_coverage"]), "reference_sections": sections,
        "source_roundoff_max": float(np.linalg.norm(original - coupon.observed, axis=1).max()), **metrics,
    }


def run(output, weights=hybrid_scan.DEFAULT_WEIGHTS):
    coupon = curved.Coupon(next(shape for shape in curved.SHAPES if shape.name == "tight_wave"), smooth=False)
    rows = []
    with TemporaryDirectory(prefix="mesh-pose-") as directory:
        for experiment, mode, transforms in (("pose", "strict", POSES), ("pose", "follow", POSES),
                                            ("scale", "follow", SCALES)):
            batch = Path(directory) / f"{experiment}-{mode}"
            inputs = batch / "input"
            results = batch / "results"
            inputs.mkdir(parents=True)
            for name, angles, scale in transforms:
                coordinates = (coupon.observed @ _rotation(angles).T * scale).astype(np.float32)
                mesh.write_stl(inputs / f"{name}.stl", coordinates, coupon.faces)
            flag = "--follow-curves" if mode == "follow" else "--require-localized-turn"
            subprocess.run([sys.executable, hybrid_scan.__file__, "--input", str(inputs), "--output",
                            str(results), "--weights", str(weights.resolve()), flag], check=True)
            baseline = None
            for name, angles, scale in transforms:
                restored, metrics = measure(inputs / f"{name}.stl", results / name, coupon, _rotation(angles), scale)
                if baseline is None:  # Both series start with the unchanged input.
                    baseline = restored
                delta = np.linalg.norm(restored - baseline, axis=1)
                rows.append({"experiment": experiment, "mode": mode, "transform": name, "scale": scale,
                             "x_deg": angles[0], "y_deg": angles[1], "z_deg": angles[2], **metrics,
                             "vertex_delta_max": float(delta.max()), "vertex_delta_p95": float(np.quantile(delta, .95))})
    path = output / "tight_wave_pose_scale.csv"
    mesh.write_csv(path, rows)
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=hybrid_scan.DEFAULT_WEIGHTS)
    parser.add_argument("--output", type=Path, default=Path("results/pose"))
    args = parser.parse_args()
    print(run(args.output, args.weights))
