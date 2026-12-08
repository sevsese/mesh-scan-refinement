"""Revolved CAD part with a sharp bore lip, an intentional fillet and a seating face."""

from dataclasses import dataclass
import csv
import json
from pathlib import Path
import tempfile

import numpy as np

import reconstruct as mesh


BORE = 0.60
OUTER = 1.24
TOP = 0.36
FILLET = 0.17
SEAT = [[-1.4, -1.4, -0.5], [1.4, 1.4, -0.31]]


@dataclass
class Ring:
    clean: np.ndarray
    observed: np.ndarray
    faces: np.ndarray
    lip: np.ndarray
    fillet: np.ndarray

    def metrics(self, vertices):
        radius = np.hypot(vertices[:, 0], vertices[:, 1])
        lip_error = np.hypot(radius[self.lip] - BORE, vertices[self.lip, 2] - TOP)
        arc_radius = np.hypot(radius[self.fillet] - (OUTER - FILLET),
                              vertices[self.fillet, 2] - (TOP - FILLET))
        arc_faces = self.faces[self.fillet[self.faces].all(axis=1)]
        _, reference_normals, area = mesh.geometry(self.clean, arc_faces)
        _, normals, _ = mesh.geometry(vertices, arc_faces)
        angle = np.degrees(np.arctan2(mesh.norm(np.cross(reference_normals, normals)),
                                      mesh.dot(reference_normals, normals)))
        seat = mesh.inside(self.observed, SEAT)
        return {
            "bore_lip_samples": len(lip_error),
            "bore_lip_position_rms": float(np.sqrt(np.mean(lip_error**2))),
            "bore_lip_position_p95": float(np.quantile(lip_error, .95)),
            "outer_fillet_surface_rms": float(np.sqrt(np.mean((arc_radius - FILLET)**2))),
            "outer_fillet_normal_rms_deg": float(np.sqrt(np.average(angle**2, weights=area))),
            "seat_vertices": int(seat.sum()),
            "seat_max_displacement": float(mesh.norm(vertices[seat] - self.observed[seat]).max()),
        }


def ring_case():
    # Traverse the meridian once without repeating its corners. Rotating this
    # closed loop makes the bore, rim and mounting face a single watertight mesh.
    stations = 24
    rise = np.linspace(-TOP, TOP, stations + 1)
    span = np.linspace(BORE, OUTER, stations + 1)
    radius = np.r_[np.full(stations, OUTER), span[:0:-1], np.full(stations, BORE), span[:-1]]
    height = np.r_[rise[:-1], np.full(stations, TOP), rise[:0:-1], np.full(stations, -TOP)]
    theta = np.arange(160) * 2 * np.pi / 160
    grid = np.arange(len(theta)*len(height), dtype=np.int32).reshape(len(theta), len(height))
    a, b = grid.ravel(), np.roll(grid, -1, axis=0).ravel()
    c, d = np.roll(grid, (-1, -1), axis=(0, 1)).ravel(), np.roll(grid, -1, axis=1).ravel()
    faces = np.vstack((np.column_stack((a, b, c)), np.column_stack((a, c, d))))
    outer_arc = (radius > OUTER - FILLET) & (height > TOP - FILLET)

    def surface(bore_blur):
        r, z = radius.copy(), height.copy()
        for mask, center_r, rounding in (
            (outer_arc, OUTER - FILLET, FILLET),
            ((radius < BORE + bore_blur) & (height > TOP - bore_blur), BORE + bore_blur, bore_blur),
        ):
            dr, dz = radius[mask] - center_r, height[mask] - (TOP - rounding)
            distance = np.hypot(dr, dz)
            r[mask] = center_r + rounding * dr / distance
            z[mask] = TOP - rounding + rounding * dz / distance
        x, y = np.outer(np.cos(theta), r), np.outer(np.sin(theta), r)
        return np.stack((x, y, np.broadcast_to(z, x.shape)), axis=-1).reshape(-1, 3).astype(np.float32)

    clean = surface(0.0)
    observed = surface(0.085)
    _, normals, area = mesh.geometry(observed, faces)
    normal = mesh.normals_at_vertices(normals, faces, len(observed), area)
    rng = np.random.default_rng(8149)
    stripe = 0.0015 * np.sin(7 * np.repeat(theta, len(height)) + 21 * observed[:, 2])
    observed += normal * (stripe + rng.normal(0, 0.0025, len(observed))).astype(np.float32)[:, None]
    return Ring(clean, observed, faces, grid[:, 2 * stations], np.tile(outer_arc, len(theta)))


def write_example(directory, case):
    directory.mkdir(parents=True, exist_ok=True)
    source = directory / "ring.stl"
    mesh.write_stl(source, case.observed, case.faces)
    # These windows select wall and face samples. The fitted radius, center
    # and end-plane height are unknown to the reconstructor.
    crease = {"name": "bore_lip", "side": "bore", "origin": [0.018, -0.02, 0],
              "axis": [0, 0, 1], "wall_support": [[0.52, -0.17], [0.70, 0.16]],
              "plane_support": [[0.8, 0.30], [0.97, 0.41]], "band": 0.14, "max_move": 0.075}
    settings = directory / "refine_settings.json"
    baseline = directory / "settings.json"
    settings.write_text(json.dumps({source.name: {"circular_creases": [crease]}}, indent=2), encoding="utf-8")
    baseline.write_text(json.dumps({source.name: {"protect": {"seat": SEAT}}}, indent=2), encoding="utf-8")
    return source, settings, baseline


def marked_variant(case):
    import refine

    with tempfile.TemporaryDirectory() as name:
        root = Path(name)
        source, settings, baseline = write_example(root, case)
        out = root / "marked"
        refine.main(["--input", str(source), "--settings", str(settings), "--baseline-settings", str(baseline),
                     "--output", str(out)])
        vertices, faces, _ = mesh.read_stl(out / "ring_C.stl")
        # Facet order is retained during export, welded vertex indices can change.
        mapped = np.empty_like(case.clean)
        mapped[case.faces.ravel()] = vertices[faces.ravel()]
        with (out / "circular_creases.csv").open(newline="", encoding="utf-8-sig") as stream:
            row, = csv.DictReader(stream)
    return mapped, row


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Write the synthetic mounting ring and its annotated support regions")
    parser.add_argument("--output", type=Path, default=Path("results/ring-example"))
    args = parser.parse_args()
    for path in write_example(args.output, ring_case()):
        print(path)
