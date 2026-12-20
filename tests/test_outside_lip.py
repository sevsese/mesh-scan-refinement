import csv
import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np

import circular_crease
import reconstruct as mesh
import refine


RADIUS, LEVEL = 1.37, 0.86
AXIS = np.array([3., -7., 4.]) / np.sqrt(74)
U = np.array([7., 3., 0.]) / np.sqrt(58)
FRAME = np.column_stack((U, np.cross(AXIS, U), AXIS))
OFFSET = np.array([2.31, -1.72, 0.45])


def stepped_cylinder(*, stagger=False):
    """Closed solid with a wider mounting foot and an angularly varying blurred top rim."""
    stations = 144
    theta = 2*np.pi*np.arange(stations)/stations + 0.011
    rs = np.r_[np.linspace(0.06, RADIUS, 35), np.full(32, RADIUS),
               np.linspace(RADIUS, 1.58, 8)[1:], np.full(8, 1.58), np.linspace(1.58, 0.06, 40)[1:]]
    zs = np.r_[np.full(35, LEVEL), np.linspace(LEVEL, -0.26, 33)[1:],
               np.full(7, -0.26), np.linspace(-0.26, -0.65, 9)[1:], np.full(39, -0.65)]
    rings = np.arange(len(rs)*stations, dtype=np.int32).reshape(-1, stations)
    if stagger:
        # The last top row ends inside the CAD circle; the next row is on its wall.
        # A mesh edge thus crosses each meridian's sharp corner without a CAD vertex there.
        rs[34] -= .015
    r = np.broadcast_to(rs[:, None], rings.shape).copy()
    z = np.broadcast_to(zs[:, None], rings.shape).copy()
    fillet = 0.11 + 0.013*np.cos(3*theta + 0.42)
    dr, dz = r-(RADIUS-fillet), z-(LEVEL-fillet)
    corner = (dr >= 0) & (dz >= 0)
    scale = np.divide(fillet, np.hypot(dr, dz), out=np.zeros_like(r), where=corner)
    r[corner] = (RADIUS - fillet + dr*scale)[corner]
    z[corner] = (LEVEL - fillet + dz*scale)[corner]
    local = np.stack((r*np.cos(theta), r*np.sin(theta), z), axis=-1).reshape(-1, 3)
    local = np.vstack((local, [0, 0, LEVEL], [0, 0, -0.65]))
    vertices = (local @ FRAME.T + OFFSET).astype(np.float32)
    next_angle = np.roll(rings, -1, axis=1)
    a, b = rings[:-1].ravel(), rings[1:].ravel()
    c, d = next_angle[1:].ravel(), next_angle[:-1].ravel()
    caps = np.column_stack((np.full(stations, len(local)-2), rings[0], next_angle[0]))
    bottom = np.column_stack((np.full(stations, len(local)-1), next_angle[-1], rings[-1]))
    faces = np.vstack((np.column_stack((a,b,c)), np.column_stack((a,c,d)), caps, bottom)).astype(np.int32)
    _, normals, area = mesh.geometry(vertices, faces)
    n = mesh.normals_at_vertices(normals, faces, len(vertices), area)
    noise = np.random.default_rng(41367).normal(0, .0017, len(vertices)).astype(np.float32)
    observed = vertices + noise[:, None]*n
    # The mounting foot and three samples of the target lip are explicitly fixed.
    pinned = local[:, 2] < -0.20
    pinned[rings[34, :3]] = True
    return observed, faces, rings[34], pinned


def specification():
    return {"name": "outer_lip", "origin": (np.array([.043, -.035, LEVEL+.018]) @ FRAME.T + OFFSET).tolist(),
            "axis": AXIS.tolist(),
            "side": "outside", "wall_support": [[RADIUS-.08, -.49], [RADIUS+.08, -.17]],
            "plane_support": [[RADIUS-.53, -.07], [RADIUS-.20, .04]], "band": .21, "max_move": .085}


def lip_distances(vertices):
    local = (vertices-OFFSET) @ FRAME
    radius = np.hypot(local[:, 0], local[:, 1])
    return np.hypot(radius-RADIUS, local[:, 2]-LEVEL)


def section_errors(vertices, faces):
    """Shortest distance from each known CAD corner to a triangle/meridian intersection segment."""
    local = (vertices-OFFSET) @ FRAME
    r = np.hypot(local[:, 0], local[:, 1])
    near = (np.abs(r-RADIUS) < .24) & (np.abs(local[:, 2]-LEVEL) < .24)
    triangles = local[faces[near[faces].any(axis=1)]]
    target = np.array([RADIUS, LEVEL])
    errors = []
    for angle in .023 + np.arange(60)*2*np.pi/60:
        direction = np.array([np.cos(angle), np.sin(angle)])
        signed = triangles[:, :, :2] @ np.array([-direction[1], direction[0]])
        cross = (signed > 0) != (signed[:, [1, 2, 0]] > 0)
        i, a = np.nonzero(cross)
        b = (a+1) % 3
        t = signed[i, a] / (signed[i, a]-signed[i, b])
        endpoints = triangles[i, a] + t[:, None]*(triangles[i, b]-triangles[i, a])
        segment = np.column_stack((endpoints[:, :2] @ direction, endpoints[:, 2])).reshape(-1, 2, 2)
        p = segment[:, 0]
        delta = segment[:, 1]-p
        fraction = np.clip(mesh.dot(target-p, delta)/np.maximum(mesh.dot(delta, delta), 1e-30), 0, 1)
        errors.append(mesh.norm(p+fraction[:, None]*delta-target).min())
    return np.array(errors)


class OutsideLipTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.v, cls.f, cls.rim, cls.pinned = stepped_cylinder()
        cls.top = mesh.Topology(cls.f, len(cls.v))
        i, j = cls.top.edges.T
        cls.h = float(np.median(mesh.norm(cls.v[i]-cls.v[j])))

    def test_tilted_outside_lip_and_fixed_seating(self):
        v, f, rim, pinned = self.v, self.f, self.rim, self.pinned
        model, _ = circular_crease.fit(v, f, specification(), self.h)
        np.testing.assert_allclose(model.center, OFFSET + LEVEL*AXIS, rtol=0, atol=.003)
        self.assertAlmostEqual(model.radius, RADIUS, delta=.002)
        base, _, _, _ = mesh.denoise(v, f, self.top, self.h, pinned, .65*self.h)
        _, n, area = mesh.geometry(base, f)
        normals = mesh.normals_at_vertices(n, f, len(v), area)
        corrected, _ = mesh.constrain_step(v, f, base + model.correction(base, normals, pinned) - v)
        np.testing.assert_array_equal(corrected[pinned], v[pinned])
        live = rim[~pinned[rim]]
        before, after = lip_distances(base[live]), lip_distances(corrected[live])
        self.assertLess(np.quantile(after, .95), .35*np.quantile(before, .95))
        self.assertLess(np.sqrt(np.mean(after**2)), .30*np.sqrt(np.mean(before**2)))
        # Inspect the complete circumference, including the protected angular samples.
        self.assertTrue(np.all(np.isfinite(model.error_by_sector(corrected))))
        self.assertGreater(mesh.volume(corrected, f), 0)
        self.assertFalse(mesh.intersections(corrected, f, self.h))

    def test_missing_angular_support_is_rejected(self):
        v, f = self.v, self.f
        centers = (v[f].mean(axis=1)-OFFSET) @ FRAME
        angle = np.arctan2(centers[:, 1], centers[:, 0])
        with self.assertRaisesRegex(ValueError, "full cylinder"):
            circular_crease.fit(v, f[np.abs(angle) > np.pi/3], specification(), self.h)
        # Keep the complete wall, while removing one arc of the end face only.
        cut = (np.abs(angle) < np.pi/3) & (centers[:, 2] > LEVEL-.12)
        with self.assertRaisesRegex(ValueError, "full annulus"):
            circular_crease.fit(v, f[~cut], specification(), self.h)
        fitted, _ = circular_crease.fit(v, f, specification(), self.h)
        points = (v-OFFSET) @ FRAME
        covered = np.abs(np.arctan2(points[:, 1], points[:, 0])) > np.pi/3
        with self.assertRaisesRegex(ValueError, "full circular lip"):
            fitted.error_by_sector(v[covered])

    def test_uncapped_alignment_on_inverted_source_improves_offset_rim_sections(self):
        source, faces, rim, _ = stepped_cylinder(stagger=True)
        top = mesh.Topology(faces, len(source))
        spec = specification()
        # Preserve part of the target circle, including the surfaces of the parent triangles.
        center = source[rim[0]].astype(float)
        box = [(center-.10).tolist(), (center+.10).tolist()]
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            scan = root / "scan.stl"
            # C fixes inverted winding. D must fit its support on the same outward normals.
            mesh.write_stl(scan, source, faces[:, ::-1])
            settings, baseline = root / "regions.json", root / "baseline.json"
            settings.write_text(json.dumps({scan.name: {"circular_creases": [spec]}}), encoding="utf-8")
            baseline.write_text(json.dumps({scan.name: {"preserve_rounding": {"patch": box}}}), encoding="utf-8")
            refine.main(["--input", str(scan), "--settings", str(settings), "--baseline-settings", str(baseline),
                         "--output", str(root / "before")])
            previous = root / "before" / "scan_C.stl"
            start, start_faces, _ = mesh.read_stl(previous)
            out = root / "result"
            refine.main(["--input", str(scan), "--align-existing", str(previous), "--settings", str(settings),
                         "--baseline-settings", str(baseline), "--output", str(out)])
            vertices, result_faces, _ = mesh.read_stl(out / "scan_D.stl")
            with (out / "alignment.csv").open(newline="", encoding="utf-8-sig") as stream:
                row, = csv.DictReader(stream)
        self.assertEqual(row["metric"], "median_nearest_vertex_distance_to_circle_by_sector")
        self.assertEqual(int(row["inserted_vertices"]), len(vertices)-len(start))
        old_points = set(map(tuple, start))
        new_points = set(map(tuple, vertices))-old_points
        self.assertEqual(len(new_points), int(row["inserted_vertices"]))
        self.assertGreater(len(new_points), 100)
        self.assertFalse(mesh.inside(np.array(list(new_points)), box).any())
        self.assertTrue(old_points.issubset(set(map(tuple, vertices))))
        self.assertEqual(top.stats(), mesh.Topology(result_faces, len(vertices)).stats())
        before, after = section_errors(start, start_faces), section_errors(vertices, result_faces)
        self.assertLess(np.median(after), .2*np.median(before))
        self.assertGreater(np.count_nonzero(after < before-.001), .8*len(before))
        # Bound local projection and the stricter cumulative source cap separately.
        i, j = top.edges.T
        h = float(np.median(mesh.norm(source[i]-source[j])))
        model, _ = circular_crease.fit(source, faces, spec, h)
        small_move = replace(model, max_move=.001)
        for limit in (.1, .0003):
            cap = refine.AlignmentCap(start, limit)
            aligned, _, added = refine.split_circular_crease(start, start_faces, small_move, h, cap=cap)
            self.assertGreater(added, 100)
            movement = cap.verify(aligned, "circular alignment")
            self.assertAlmostEqual(movement, min(.001, limit), delta=1e-6)
            self.assertEqual(cap.clipped > 0, limit < .001)


if __name__ == "__main__":
    unittest.main()
