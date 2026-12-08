"""Fit a marked circular lip at the intersection of a coaxial wall and an end face."""

from dataclasses import dataclass

import numpy as np

import reconstruct as mesh


SECTORS = 16


def _sectors(xy):
    angle = np.arctan2(xy[:, 1], xy[:, 0])
    return np.floor((angle + np.pi) * SECTORS / (2*np.pi)).astype(int) % SECTORS


def _support(radius, height, normal_agreement, window, label):
    box = np.asarray(window, dtype=float)
    if box.shape != (2, 2) or not np.isfinite(box).all() or np.any(box[0] >= box[1]):
        raise ValueError(f"{label} support needs [radius,height] bounds")
    selected = ((radius >= box[0, 0]) & (radius <= box[1, 0]) & (height >= box[0, 1])
                & (height <= box[1, 1]) & (normal_agreement >= 0.88))
    if np.count_nonzero(selected) < SECTORS * 4:
        raise ValueError(f"Too few supporting faces on the {label}")
    return selected


@dataclass
class CircularLip:
    center: np.ndarray
    axes: np.ndarray
    radius: float
    side: int
    band: float
    max_move: float

    def coordinates(self, vertices):
        xyz = (vertices - self.center) @ self.axes
        radius = np.hypot(xyz[:, 0], xyz[:, 1])
        return xyz, radius, self.side * (radius - self.radius)

    def error_by_sector(self, vertices):
        xyz, _, dr = self.coordinates(vertices)
        distance = np.hypot(dr, xyz[:, 2])
        nearby = distance <= self.band
        closest = np.full(SECTORS, np.inf)
        np.minimum.at(closest, _sectors(xyz[nearby, :2]), distance[nearby])
        if not np.isfinite(closest).all():
            raise ValueError("The scan does not cover the full circular lip")
        return closest

    def correction(self, vertices, normals, pinned):
        xyz, radius, dr = self.coordinates(vertices)
        dz = xyz[:, 2]
        radial = np.divide(xyz[:, :2], radius[:, None], out=np.zeros_like(xyz[:, :2]), where=radius[:, None] > 0)
        outward = self.side * (radial @ self.axes[:, :2].T) + self.axes[:, 2]
        # Both signed surface coordinates increase by the same amount along
        # this bisector. On the sharp lip the larger coordinate is zero.
        blend = np.clip((self.band - np.maximum(np.abs(dr), np.abs(dz))) / (0.45*self.band), 0, 1)
        blend *= blend * (3 - 2*blend)
        distance = np.clip(-np.maximum(dr, dz), -self.max_move / np.sqrt(2), self.max_move / np.sqrt(2))
        blend[pinned | (mesh.dot(outward, normals) < 0.65)] = 0
        return (outward * (blend * distance)[:, None]).astype(vertices.dtype)


def fit(vertices, faces, spec, h, sample=None):
    """Estimate the circle center, radius and plane from observed supporting faces."""
    origin = np.asarray(spec["origin"], dtype=float)
    axis = np.asarray(spec["axis"], dtype=float)
    if (origin.shape != (3,) or axis.shape != (3,) or not np.isfinite([origin, axis]).all()
            or mesh.norm(axis) < 1e-12):
        raise ValueError("A circular crease needs a finite origin and nonzero axis")
    axis = mesh.unit(axis)
    x = mesh.unit(np.cross(np.eye(3)[np.argmin(np.abs(axis))], axis))
    axes = np.column_stack((x, np.cross(axis, x), axis))
    if spec["side"] not in ("bore", "outside"):
        raise ValueError("Circular side must be bore or outside")
    side = -1 if spec["side"] == "bore" else 1
    if not np.isfinite([spec["band"], spec["max_move"]]).all() or min(spec["band"], spec["max_move"]) <= 0:
        raise ValueError("Circular band and max_move must be positive")

    centers, normal = mesh.geometry(vertices, faces)[:2] if sample is None else sample
    coords = (centers - origin) @ axes
    radius = np.hypot(coords[:, 0], coords[:, 1])
    local_normal = normal @ axes
    radial = mesh.dot(coords[:, :2], local_normal[:, :2]) / np.maximum(radius, 1e-20)
    wall = _support(radius, coords[:, 2], side * radial, spec["wall_support"], "wall")
    face = _support(radius, coords[:, 2], local_normal[:, 2], spec["plane_support"], "end face")
    wall_xy = ((vertices[np.unique(faces[wall])] - origin) @ axes)[:, :2]
    center = np.zeros(2)
    ring_radius = float(np.median(np.linalg.norm(wall_xy, axis=1)))
    for _ in range(5):
        delta = wall_xy - center
        r = np.linalg.norm(delta, axis=1)
        sectors = _sectors(delta)
        counts = np.bincount(sectors, minlength=SECTORS)
        if counts.min() < 4:
            raise ValueError("The wall does not support a full cylinder")
        residual = r - ring_radius
        cutoff = max(0.08*h, 2.5 * np.median(np.abs(residual)))
        weight = np.sqrt(np.minimum(1, cutoff / np.maximum(abs(residual), 1e-15)) / counts[sectors])
        jacobian = np.column_stack((-delta / np.maximum(r[:, None], 1e-15), -np.ones(len(r))))
        update, _, rank, _ = np.linalg.lstsq(weight[:, None]*jacobian, -weight*residual, rcond=None)
        if rank != 3:
            raise ValueError("Underdetermined circular support")
        center += update[:2]
        ring_radius += update[2]

    face_sectors = _sectors(coords[face, :2] - center)
    if np.bincount(face_sectors, minlength=SECTORS).min() < 4:
        raise ValueError("The end face does not support a full annulus")
    heights = coords[face, 2]
    level = float(np.median([np.median(heights[face_sectors == k]) for k in range(SECTORS)]))
    wall_error = np.quantile(np.abs(np.linalg.norm(wall_xy-center, axis=1) - ring_radius), 0.9)
    plane_error = np.quantile(np.abs(heights-level), 0.9)
    if ring_radius <= 3*h or max(wall_error, plane_error) > 0.45*h:
        raise ValueError("Support disagrees with a cylinder and perpendicular plane at this spacing")
    model = CircularLip(origin + axes @ np.r_[center, level], axes, ring_radius, side,
                        spec["band"], spec["max_move"])
    return model, {"radius": ring_radius, "plane_height": level, "wall_faces": int(wall.sum()),
                   "plane_faces": int(face.sum()), "wall_residual_p90": float(wall_error),
                   "plane_residual_p90": float(plane_error)}


def apply_marked(source, faces, current, specs, pinned, h):
    centers, normals, area = mesh.geometry(source, faces)
    vertex_normals = mesh.normals_at_vertices(normals, faces, len(source), area)
    diagnostics = []
    folds = 0
    for spec in specs:
        row = {"crease": spec["name"]}
        model = None
        try:
            model, support = fit(source, faces, spec, h, sample=(centers, normals))
            before = model.error_by_sector(current)
            step = model.correction(current, vertex_normals, pinned)
            candidate, stopped = mesh.constrain_step(source, faces, current + step - source)
            after = model.error_by_sector(candidate)
            row.update(support, sector_distance_before=float(np.median(before)),
                       sector_distance_after=float(np.median(after)), sectors_improved=int(np.sum(after < before)))
            if np.median(after) >= 0.9 * np.median(before) or row["sectors_improved"] < 3*SECTORS//4:
                raise ValueError("The fitted circle did not improve in enough sectors")
            current, folds = candidate, folds + stopped
            row["status"] = "ACCEPTED"
        except ValueError as exc:
            row["status"] = str(exc)
        diagnostics.append((model, row))
    return current, diagnostics, folds
