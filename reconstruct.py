"""Feature-aware reconstruction of triangulated STL scans."""

import argparse
from contextlib import contextmanager
import csv
import ctypes
import hashlib
from itertools import chain
import json
from pathlib import Path
import re
import shutil
import struct
import sys
import tempfile
import time

import numpy as np


STL = np.dtype([("n", "<f4", (3,)), ("p", "<f4", (3, 3)), ("a", "<u2")])
PRESETS = {"A": (0.0, 0.0), "conservative": (0.65, 0.43), "aggressive": (1.25, 0.62)}
CORNER = np.array([1, 2, 0])


def dot(a, b):
    return np.einsum("...i,...i->...", a, b)


def norm(a):
    return np.sqrt(dot(a, a))


def unit(a):
    return a / np.maximum(norm(a)[..., None], 1e-30)


def read_stl(path):
    with path.open("rb") as stream:
        header = stream.read(84)
    count = struct.unpack_from("<I", header, 80)[0] if len(header) == 84 else 0
    if count and path.stat().st_size == 84 + 50 * count:
        records = np.memmap(path, mode="r", dtype=STL, offset=84, shape=(count,))
        points = np.array(records["p"]).reshape(-1, 3)
        declared = np.array(records["n"])
    else:
        content = path.read_text(encoding="ascii")
        vertices = re.findall(r"^\s*vertex\s+(\S+)\s+(\S+)\s+(\S+)\s*$", content, re.M)
        points = np.asarray(vertices, dtype=np.float32).reshape(-1, 3)
        if not len(points) or len(points) % 3:
            raise ValueError("Invalid or empty STL")
        declared = None
    if not np.isfinite(points).all():
        raise ValueError("Non-finite STL coordinates")
    points[points == 0] = 0  # Canonicalize signed zeros before exact welding.
    _, first, inverse = np.unique(
        np.ascontiguousarray(points).view("V12").ravel(), return_index=True, return_inverse=True
    )
    return points[first], inverse.reshape(-1, 3).astype(np.int32), declared


@contextmanager
def staged_output(path):
    """Replace a result only after its writer and any round-trip checks succeed."""
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=path.name + ".", suffix=".tmp", delete=False) as stream:
        temporary = Path(stream.name)
    try:
        yield temporary
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def file_sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_stl(path, vertices, faces, *, expected_topology=None, checksum=False):
    with staged_output(path) as temporary:
        with temporary.open("wb") as stream:
            stream.write(b"Scan reconstruction".ljust(80, b"\0"))
            stream.write(struct.pack("<I", len(faces)))
            for start in range(0, len(faces), 160_000):
                points = vertices[faces[start:start + 160_000]]
                records = np.zeros(len(points), dtype=STL)
                records["p"] = points
                records["n"] = unit(np.cross(points[:, 1] - points[:, 0], points[:, 2] - points[:, 0]))
                records.tofile(stream)
        if expected_topology is not None:
            reloaded, triangles, _ = read_stl(temporary)
            if len(reloaded) != len(vertices) or Topology(triangles, len(reloaded)).stats() != expected_topology:
                raise ValueError("STL topology changed during export")
        if checksum:
            return file_sha256(temporary)


def geometry(vertices, faces):
    p = vertices[faces]
    cross = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    return p.mean(axis=1), unit(cross), norm(cross) * 0.5


def labels(n, a, b):
    root = np.arange(n, dtype=np.int32)
    while True:
        ra, rb = root[a], root[b]
        changed = ra != rb
        if not changed.any():
            return root
        np.minimum.at(root, np.maximum(ra[changed], rb[changed]), np.minimum(ra[changed], rb[changed]))
        while True:
            parent = root[root]
            if np.array_equal(root, parent):
                break
            root = parent


class Topology:
    def __init__(self, faces, vertex_count):
        self.faces = faces
        start = faces.ravel()
        end = faces[:, CORNER].ravel()
        keys = np.minimum(start, end).astype(np.uint64) << 32 | np.maximum(start, end).astype(np.uint64)
        order = np.argsort(keys, kind="stable").astype(np.int32)
        sorted_keys = keys[order]
        offsets = np.r_[0, np.flatnonzero(sorted_keys[1:] != sorted_keys[:-1]) + 1, len(order)]
        counts = np.diff(offsets)
        representatives = order[offsets[:-1]]
        self.edges = np.column_stack((start[representatives], end[representatives]))
        self.boundary = order[offsets[:-1][counts == 1]]
        self.nonmanifold = int(np.count_nonzero(counts > 2))
        self.unsafe = np.unique(
            np.r_[self.edges[counts != 2].ravel()]
        )
        offsets = offsets[:-1][counts == 2]
        left, right = order[offsets], order[offsets + 1]
        self.flips = int(np.count_nonzero(start[left] == start[right]))
        self.adjacency = np.repeat(np.arange(len(faces), dtype=np.int32), 3)
        self.adjacency[left], self.adjacency[right] = right // 3, left // 3
        self.adjacency = self.adjacency.reshape(-1, 3)
        self.components = labels(vertex_count, self.edges[:, 0], self.edges[:, 1])
        # Each connected fan of face corners must account for one used vertex.
        lnext = left - left % 3 + CORNER[left % 3].astype(np.int32)
        rnext = right - right % 3 + CORNER[right % 3].astype(np.int32)
        same = start[left] == start[right]
        fans = labels(len(start), np.r_[left, lnext], np.r_[np.where(same, right, rnext),
                                                            np.where(same, rnext, right)])
        fan_count = np.bincount(start[fans == np.arange(len(start))], minlength=vertex_count)
        self.bad_fans = np.flatnonzero(fan_count > 1)

    def stats(self):
        return {
            "boundary_edges": len(self.boundary),
            "nonmanifold_edges": self.nonmanifold,
            "nonmanifold_vertices": len(self.bad_fans),
            "inconsistent_edges": self.flips,
            "components": int(np.count_nonzero(self.components == np.arange(len(self.components)))),
        }


def clear_cap_triangles(vertices, faces, first_cap, h):
    """Test new caps against earlier nonincident triangles in bounded chunks."""
    caps = vertices[faces[first_cap:]]
    epsilon = 8e-6 * h
    cap_low, cap_high = caps.min(axis=1) - epsilon, caps.max(axis=1) + epsilon
    for start in range(0, len(faces), 65_536):
        triangles = faces[start:start+65_536]
        points = vertices[triangles]
        low, high = points.min(axis=1), points.max(axis=1)
        for i, cap in enumerate(caps):
            ids = np.flatnonzero(np.all((low <= cap_high[i]) & (high >= cap_low[i]), axis=1))
            ids = ids[start + ids < first_cap + i]
            ids = ids[~np.any(triangles[ids, :, None] == faces[first_cap+i], axis=(1, 2))]
            if len(ids):
                repeated = np.broadcast_to(cap, (len(ids), 3, 3)).astype(np.float64)
                if triangles_intersect(points[ids].astype(np.float64), repeated, epsilon).any():
                    return False
    return True


def close_tiny_hole(vertices, faces, topology, h, max_hole_count=1):
    if type(max_hole_count) is not int or max_hole_count < 0:
        raise ValueError("max_hole_count must be a nonnegative integer")
    if not 3 <= len(topology.boundary) <= 12*max_hole_count:
        return vertices, faces
    if topology.nonmanifold or len(topology.bad_fans) or topology.flips:
        return vertices, faces
    half = topology.boundary
    start, end = faces[half // 3, half % 3], faces[half // 3, CORNER[half % 3]]
    successors = dict(zip(start, end))
    if len(successors) != len(half) or set(start) != set(end):
        return vertices, faces
    centers, caps, visited = [], [], set()
    # Boundary half-edges are ordered by undirected edge key in Topology.
    # This preserves the historical single-loop vertex and facet ordering.
    for first in start:
        if first in visited:
            continue
        if len(centers) == max_hole_count:
            return vertices, faces
        loop = []
        current = int(first)
        while current not in visited and len(loop) < 12:
            visited.add(current)
            loop.append(current)
            current = int(successors[current])
        if current != first or len(loop) < 3:
            return vertices, faces
        p = vertices[loop]
        center = p.mean(axis=0)
        relative = p - center
        _, _, axes = np.linalg.svd(relative, full_matrices=False)
        crosses = np.cross(relative, np.roll(relative, -1, axis=0)) @ axes[-1]
        planar = relative @ axes[:2].T
        # A self-crossing star can have the same sign at every fan triangle
        # while circling its center more than once.
        sweep = np.arctan2(np.abs(crosses), dot(planar, np.roll(planar, -1, axis=0))).sum()
        if (norm(relative).max() > 4*h or np.abs(relative @ axes[-1]).max() > h
                or not (np.all(crosses > 0) or np.all(crosses < 0)) or not np.isclose(sweep, 2*np.pi)):
            return vertices, faces
        cap = np.column_stack((np.roll(loop, -1), loop, np.full(len(loop), len(vertices) + len(centers))))
        centers.append(center)
        caps.append(cap.astype(np.int32))
    filled = np.vstack((vertices, centers))
    triangles = np.vstack((faces, *caps))
    if not clear_cap_triangles(filled, triangles, len(faces), h):
        return vertices, faces
    return filled, triangles


def normals_at_vertices(face_normals, faces, vertex_count, area=None):
    weighted = face_normals if area is None else face_normals * area[:, None]
    vertex = np.zeros((vertex_count, 3), np.float32)
    for corner in faces.T:
        np.add.at(vertex, corner, weighted)
    return unit(vertex)


def guide_normals(n, centroids, area, adjacency, h):
    broad = n.copy()
    nearby = []
    for adjacent in adjacency.T:
        distance = norm(centroids[adjacent] - centroids) / h
        density = np.clip(area[adjacent] / np.maximum(area, 1e-20), 0.3, 2)
        nearby.append(np.exp(-0.32 * distance ** 2) * density)
    for _ in range(4):
        total = broad.copy()
        for j, adjacent in enumerate(adjacency.T):
            total += broad[adjacent] * nearby[j][:, None]
        broad = unit(total)
    guided = broad.copy()
    weights = [spatial * np.exp(-np.maximum(1 - dot(broad, broad[j]), 0) / 0.044)
               for spatial, j in zip(nearby, adjacency.T)]
    for _ in range(10):
        total = n * 0.20 + guided * 0.80
        for weight, adjacent in zip(weights, adjacency.T):
            total += guided[adjacent] * weight[:, None]
        guided = unit(total)
    return broad, guided


def constrain_step(vertices, faces, step):
    """Pin vertices around triangles that would fold or become slivers."""
    p, n, area = geometry(vertices, faces)
    del p
    step = step.copy()
    active = norm(step) > 0
    work = faces[np.any(active[faces], axis=1)]
    keep = np.any(active[faces], axis=1)
    n, area = n[keep], area[keep]
    pinned = 0
    while len(work):
        q = (vertices + step)[work]
        cross = np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0])
        bad = dot(cross, n) <= area * 0.34
        if not bad.any():
            break
        stopped = np.unique(work[bad])
        stopped = stopped[active[stopped]]
        if not len(stopped):
            break
        step[stopped] = 0
        active[stopped] = False
        pinned += len(stopped)
        keep = np.any(active[work], axis=1)
        work, n, area = work[keep], n[keep], area[keep]
    return vertices + step, pinned


def denoise(vertices, faces, topology, h, pinned, max_move):
    points, raw, area = geometry(vertices, faces)
    broad, guide = guide_normals(raw, points, area, topology.adjacency, h)
    guide_v = normals_at_vertices(guide, faces, len(vertices), area)
    weight = np.clip(area / max(float(np.median(area)), 1e-20), 0.15, 3)
    weights = [weight * np.maximum(dot(guide, guide_v[corner]), 0) ** 4 for corner in faces.T]
    denominator = np.full(len(vertices), 0.25, np.float32)
    for corner, w in zip(faces.T, weights):
        np.add.at(denominator, corner, w)
    result = vertices.copy()
    for _ in range(6):
        center = result[faces].mean(axis=1)
        offset = np.zeros(len(vertices), np.float32)
        for corner, w in zip(faces.T, weights):
            np.add.at(offset, corner, w * dot(center - result[corner], guide))
        result += guide_v * (0.83 * offset / denominator)[:, None]
        delta = result - vertices
        result = vertices + delta * np.minimum(1, max_move / np.maximum(norm(delta), 1e-20))[:, None]
        result[pinned] = vertices[pinned]
    result, folds = constrain_step(vertices, faces, result - vertices)
    return result, guide_v, normals_at_vertices(broad, faces, len(vertices), area), folds


def vertex_ring(edges, size):
    """Padded one-ring. Preserve high-valence vertices by excluding them from fits."""
    source, target = edges.T
    source, target = np.r_[source, target], np.r_[target, source]
    order = np.argsort(source, kind="stable")
    degree = np.bincount(source, minlength=size)
    starts = np.cumsum(degree) - degree
    width = min(16, int(degree.max()))
    slots = np.arange(len(order)) - starts[source[order]]
    keep = slots < width
    rings = np.repeat(np.arange(size, dtype=np.int32)[:, None], width, axis=1)
    rings[source[order[keep]], slots[keep]] = target[order[keep]]
    return rings, degree


def axis_candidates(v, normal, broad, rings, degree, h):
    axes = np.zeros_like(v)
    score = np.zeros(len(v), np.float32)
    local = np.zeros(len(v), np.float32)
    for ids in np.array_split(np.arange(len(v)), max(1, (len(v) + 39_999) // 40_000)):
        ring = rings[ids]
        d = v[ring] - v[ids, None]
        length = norm(d)
        direction = unit(d - dot(d, normal[ids, None])[..., None] * normal[ids, None])
        turn = norm(normal[ring] - normal[ids, None])
        broad_turn = norm(broad[ring] - broad[ids, None])
        weight = np.minimum(turn, broad_turn * 1.65) / np.maximum(length / h, 0.42)
        tensor = np.einsum("ni,nij,nik->njk", weight, direction, direction)
        value, vector = np.linalg.eigh(tensor)
        axes[ids] = vector[:, :, -1]
        score[ids] = np.clip((value[:, 2] - value[:, 1]) / np.maximum(value[:, 2], 1e-8), 0, 1)
        local[ids] = np.sum(length, axis=1) / np.maximum(np.minimum(degree[ids], ring.shape[1]), 1)
    return axes, score, np.clip(local, 0.5 * h, 2 * h)


def trace_flank(v, rings, origins, axis, distance):
    current = origins.copy()
    origin = v[origins]
    active = np.arange(len(current))
    for _ in range(11):
        location = current[active]
        direction, target, start = axis[active], distance[active], origin[active]
        candidates = rings[location]
        step = v[candidates] - v[location, None]
        advance = dot(step, direction[:, None])
        d = v[candidates] - start[:, None]
        along = dot(d, direction[:, None])
        side = norm(d - along[..., None] * direction[:, None])
        cost = np.abs(target[:, None] - along) + 0.85 * side
        cost[advance <= 0.03 * target[:, None]] = np.inf
        choice = cost.argmin(axis=1)
        row = np.arange(len(active))
        move = (cost[row, choice] < target * 0.95) & (dot(v[location] - start, direction) < target * 0.88)
        if not move.any():
            break
        # A stopped walk would see the same neighbors and cost next iteration.
        active = active[move]
        current[active] = candidates[row[move], choice[move]]
    return current


def fit_flank(v, rings, guide, endpoint, scale):
    neighbors = rings[endpoint]
    # Sort and mask duplicates so a high-valence neighbor cannot bias the fit.
    support = np.sort(np.column_stack((endpoint, neighbors, rings[neighbors].reshape(len(endpoint), -1))), axis=1)
    first = np.column_stack((np.ones(len(endpoint), bool), support[:, 1:] != support[:, :-1]))
    p = v[support] - v[endpoint, None]
    agree = dot(guide[support], guide[endpoint, None])
    weight = np.exp(-0.22 * (norm(p) / scale[:, None]) ** 2) * (agree > 0.976) * first
    weights = weight
    for _ in range(3):
        denominator = np.maximum(weights.sum(axis=1), 1e-10)
        center = np.einsum("ni,nij->nj", weights, p) / denominator[:, None]
        centered = p - center[:, None]
        tensor = np.einsum("ni,nij,nik->njk", weights, centered, centered) / denominator[:, None, None]
        value, axes = np.linalg.eigh(tensor)
        fitted = axes[:, :, 0]
        residual = np.abs(dot(centered, fitted[:, None]))
        weights = weight * np.minimum(1, 0.17 * scale[:, None] / np.maximum(residual, 1e-20))
    fitted *= np.where(dot(fitted, guide[endpoint]) >= 0, 1, -1)[:, None]
    valid = ((weight > 0.1).sum(axis=1) >= 7) & (value[:, 1] > (0.31 * scale) ** 2)
    valid &= (value[:, 0] < (0.21 * scale) ** 2) & (dot(fitted, guide[endpoint]) > 0.96)
    return center + v[endpoint], fitted, valid


def reconstruction_field(v, topology, guide, broad, h, pinned, protected, *, votes_only=False):
    rings, degree = vertex_ring(topology.edges, len(v))
    axis, coherence, local = axis_candidates(v, guide, broad, rings, degree, h)
    candidate = (coherence > 0.32) & (degree >= 4) & (degree <= rings.shape[1]) & ~pinned
    delta = np.zeros_like(v)
    confidence = np.zeros(len(v), np.float32)
    unresolved = np.zeros(len(v), bool)
    votes = []
    ids = np.flatnonzero(candidate)
    for ids in np.array_split(ids, max(1, (len(ids) + 1_999) // 2_000)):
        if not len(ids):
            continue
        d = axis[ids]
        scale = local[ids]
        center = v[ids]
        near = 3.25 * scale
        far = 5.15 * scale
        a = trace_flank(v, rings, ids, d, far)
        b = trace_flank(v, rings, ids, -d, far)
        a_near = trace_flank(v, rings, ids, d, near)
        b_near = trace_flank(v, rings, ids, -d, near)
        turn = dot(guide[a], guide[b])
        near_turn = dot(guide[a_near], guide[b_near])
        supported = ((turn < 0.91) & (turn > -0.55) & (near_turn < 0.976)
                     & (dot(v[a] - center, d) > near) & (dot(center - v[b], d) > near)
                     & ~protected[a] & ~protected[b])
        unresolved[ids[supported]] = True
        if not supported.any():
            continue
        ids, d, scale, center, a, b = [part[supported] for part in (ids, d, scale, center, a, b)]
        p1, n1, ok1 = fit_flank(v, rings, guide, a, scale)
        p2, n2, ok2 = fit_flank(v, rings, guide, b, scale)
        cosine = dot(n1, n2)
        angle_ok = (cosine < 0.90) & (cosine > -0.50)
        target1, target2 = dot(p1 - center, n1), dot(p2 - center, n2)
        determinant = np.maximum(1 - cosine ** 2, 1e-8)
        # Minimum translation to the intersection of the two fitted planes.
        intersection = ((target1 - cosine * target2)[:, None] * n1
                        + (target2 - cosine * target1)[:, None] * n2) / determinant[:, None]
        transverse = dot(intersection, d)
        across = np.abs(dot(unit(n1 - n2), d))
        relative = (dot(guide[ids], n1) - dot(guide[ids], n2)) / np.maximum(1 - cosine, 1e-8)
        center_normal = dot(guide[ids], unit(n1 + n2))
        valid = (ok1 & ok2 & angle_ok & (across > 0.80)
                 & (norm(intersection) < 3.0 * scale) & (np.abs(relative) < 1.06)
                 & (center_normal > np.sqrt(np.maximum((1 + cosine) / 2, 0)) - 0.07))
        strength = (np.clip((coherence[ids] - 0.30) / 0.50, 0, 1)
                    * np.clip((across - 0.75) / 0.21, 0, 1)) ** 0.5
        strength *= valid
        if votes_only:
            selected = valid & (np.abs(transverse) < 1.8 * scale) & (np.abs(relative) < 0.96)
            if selected.any():
                plane_sign1 = dot(p2 - p1, n1) / scale
                plane_sign2 = dot(p1 - p2, n2) / scale
                features = np.column_stack((
                    coherence[ids], across, 1 - cosine, 1 - near_turn[supported],
                    1 - turn[supported], np.abs(relative), np.abs(transverse) / scale,
                    norm(intersection) / scale, np.minimum(np.abs(plane_sign1), np.abs(plane_sign2)),
                    np.abs(plane_sign1 - plane_sign2), center_normal,
                ))
                votes.append(np.column_stack((
                    center + intersection, n1, n2, p1, p2, features
                ))[selected])
            continue
        # Move shoulder samples toward their own plane and the middle toward the crease.
        flank1 = relative > 0
        plane = np.where(flank1[:, None], target1[:, None] * n1, target2[:, None] * n2)
        ridge = np.clip(1 - np.abs(relative) * 1.32, 0, 1)
        ridge *= np.clip(1 - np.abs(transverse) / (2.2 * scale), 0, 1)
        candidate_step = ridge[:, None] * intersection + (1 - ridge[:, None]) * plane
        delta[ids] = candidate_step * strength[:, None]
        confidence[ids] = strength

    if votes_only:
        return np.concatenate(votes, axis=0) if votes else np.empty((0, 26), dtype=np.float32)

    # A coherent ridge has support along its tangent, not just across the turn.
    directional = confidence.copy()
    for ids in np.array_split(np.flatnonzero(norm(delta) > 0), max(1, (len(v) + 59_999) // 60_000)):
        ring = rings[ids]
        tangent = unit(np.cross(guide[ids], axis[ids]))
        d = unit(v[ring] - v[ids, None])
        along = dot(d, tangent[:, None])
        agree = np.abs(dot(axis[ring], axis[ids, None]))
        connected = confidence[ring] * (agree > 0.66)
        negative = np.max(connected * (along < -0.48), axis=1)
        positive = np.max(connected * (along > 0.48), axis=1)
        # At endpoints taper the displacement rather than replacing the sharp curve.
        quality = np.sqrt(negative * positive)
        quality = np.clip((quality - 0.12) / 0.48, 0, 1)
        delta[ids] *= quality[:, None]
        directional[ids] *= quality

    # Regularize the displacement itself. This joins independently fitted
    # neighborhoods into continuous creases and tapers corrections at their ends.
    active = norm(delta) > 1e-7
    for _ in range(2):
        neighbors = rings[active]
        active[neighbors.ravel()] = True
        active &= ~pinned
    ids = np.flatnonzero(active)
    ring = rings[ids]
    tangent = unit(np.cross(guide[ids], axis[ids]))
    edge = v[ring] - v[ids, None]
    along = np.abs(dot(unit(edge), tangent[:, None]))
    normals_agree = np.maximum(0, dot(guide[ring], guide[ids, None]))
    weight = (0.42 + 0.95 * along ** 4) * normals_agree ** 6
    weight[ring == ids[:, None]] = 0
    denominator = weight.sum(axis=1)[:, None] + 1.8
    seed = delta[ids].copy()
    for _ in range(5):
        delta[ids] = (seed * 1.8 + np.einsum("ni,nij->nj", weight, delta[ring])) / denominator
    return delta, directional, unresolved, local


def apply_reconstruction(v, faces, field, preset, pinned):
    displacement, confidence, unresolved, local = field
    max_step, blend = PRESETS[preset]
    delta = displacement * blend
    delta *= np.minimum(1, max_step * local / np.maximum(norm(delta), 1e-20))[:, None]
    delta[pinned] = 0
    result, folds = constrain_step(v, faces, delta)
    accepted = norm(result - v) > 1e-7
    return result, confidence, unresolved & ~accepted, accepted & (confidence > 0.20), folds


def inside(vertices, bounds):
    lower, upper = np.asarray(bounds)
    keep = (vertices[:, 0] >= lower[0]) & (vertices[:, 0] <= upper[0])
    for axis in (1, 2):
        keep &= (vertices[:, axis] >= lower[axis]) & (vertices[:, axis] <= upper[axis])
    return keep


def volume(vertices, faces):
    origin = vertices.mean(axis=0, dtype=np.float64)
    result = 0.0
    for start in range(0, len(faces), 180_000):
        p = vertices[faces[start:start + 180_000]] - origin
        result += float(dot(p[:, 0], np.cross(p[:, 1], p[:, 2])).sum())
    return result / 6


def peak_mib():
    if sys.platform == "win32":
        class Counters(ctypes.Structure):
            _fields_ = [("cb", ctypes.c_uint32), ("faults", ctypes.c_uint32),
                        ("peak", ctypes.c_size_t), ("rest", ctypes.c_size_t * 7)]

        counters = Counters()
        counters.cb = ctypes.sizeof(counters)
        ctypes.windll.kernel32.GetCurrentProcess.restype = ctypes.c_void_p
        handle = ctypes.windll.kernel32.GetCurrentProcess()
        if ctypes.windll.psapi.GetProcessMemoryInfo(ctypes.c_void_p(handle), ctypes.byref(counters), counters.cb):
            return round(counters.peak / 2 ** 20, 1)
        return ""
    import resource

    factor = 2 ** (20 if sys.platform == "darwin" else 10)
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / factor, 1)


def roi_metrics(original, result, faces, rois):
    measurements = {}
    for name, roi in rois.items():
        mask = inside(original, roi["bounds"])
        source, target = original[mask], result[mask]
        if not len(source):
            continue
        measurements[name + "_vertices"] = len(source)
        measurements[name + "_p95_move"] = np.percentile(norm(target - source), 95)
        if roi.get("surface") and len(source) >= 12:
            origin = source.mean(axis=0)
            _, _, axes = np.linalg.svd(source - origin, full_matrices=False)
            for label, points in [("before", source), ("after", target)]:
                x, y, z = ((points - origin) @ axes.T).T
                design = np.column_stack((np.ones_like(x), x, y, x * x, x * y, y * y))
                w = np.ones_like(x)
                for _ in range(4):
                    beta = np.linalg.lstsq(design * w[:, None], z * w, rcond=None)[0]
                    residual = z - design @ beta
                    limit = max(float(np.median(np.abs(residual))) * 2.0, 1e-8)
                    w = np.sqrt(np.minimum(1, limit / np.maximum(np.abs(residual), 1e-10)))
                measurements[f"{name}_quad_MAD_{label}"] = np.median(np.abs(residual))
                measurements[f"{name}_residual_range90_{label}"] = np.diff(np.percentile(residual, [5, 95]))[0]
        if "profile" in roi:
            triangles = faces[mask[faces].all(axis=1)]
            if len(triangles) < 18:
                continue
            points, _, _ = geometry(original, triangles)
            axis = unit(np.asarray(roi["profile"], np.float32))
            position = points @ axis
            lo, hi = np.percentile(position, [5, 95])
            intervals = np.linspace(lo, hi, 15)
            for label, model in [("before", original), ("after", result)]:
                _, n, area = geometry(model, triangles)
                profile = []
                for left, right in zip(intervals[:-1], intervals[1:]):
                    selected = (position >= left) & (position < right)
                    if selected.sum() >= 3:
                        profile.append(unit(np.sum(n[selected] * area[selected, None], axis=0)))
                if len(profile) >= 5:
                    profile = np.asarray(profile)
                    turns = np.degrees(np.arccos(np.clip(dot(profile[1:], profile[:-1]), -1, 1)))
                    measurements[f"{name}_peak_turn_deg_{label}"] = turns.max()
                    measurements[f"{name}_turn_total_deg_{label}"] = turns.sum()
                    measurements[f"{name}_peak_per_unit_{label}"] = turns.max() / (intervals[1] - intervals[0])
    return measurements


def triangles_intersect(a, b, eps):
    na = unit(np.cross(a[:, 1] - a[:, 0], a[:, 2] - a[:, 0]))
    nb = unit(np.cross(b[:, 1] - b[:, 0], b[:, 2] - b[:, 0]))
    da = dot(a - b[:, :1], nb[:, None])
    db = dot(b - a[:, :1], na[:, None])
    possible = ((da.min(axis=1) <= eps) & (da.max(axis=1) >= -eps)
                & (db.min(axis=1) <= eps) & (db.max(axis=1) >= -eps))
    hits = np.zeros(len(a), bool)
    idx = np.flatnonzero(possible)
    if not len(idx):
        return hits
    a, b, da, db, na, nb = [item[idx] for item in (a, b, da, db, na, nb)]
    coplanar = (np.abs(da).max(axis=1) <= eps) & (np.abs(db).max(axis=1) <= eps)
    overlap = coplanar.copy()
    for points, other, plane in ((a, b, na), (b, a, nb)):
        edges = points[:, CORNER] - points
        axis = unit(np.cross(edges, plane[:, None]))
        offset = dot(axis[:, :, None], other[:, None] - points[:, :, None])
        overlap &= ~np.any(offset.min(axis=2) > eps, axis=1)
    hits[idx] = overlap

    for source, target, distance, normal in ((a, b, da, nb), (b, a, db, na)):
        edges = target[:, CORNER] - target
        inward = unit(np.cross(normal[:, None], edges))
        for i, j in enumerate(CORNER):
            x, y = distance[:, i], distance[:, j]
            span = x - y
            nearby = (np.minimum(x, y) <= eps) & (np.maximum(x, y) >= -eps) & ~coplanar
            safe = abs(span) > 1e-20
            t = np.divide(x, span, out=np.zeros_like(x), where=safe)
            p = source[:, i] + np.clip(t, 0, 1)[:, None] * (source[:, j] - source[:, i])
            contained = np.all(dot(inward, p[:, None] - target) >= -eps, axis=1)
            hits[idx] |= nearby & contained
    return hits


def intersections(v, f, h):
    """Broad phase on a uniform grid, followed by triangle tests for nonincident pairs."""
    # ponytail: pairs that share a mesh vertex are covered only by the local fold
    # guard. A fully exact validator should also test incident overlap and predicates.
    points = v[f]
    cell = 1.25 * h
    origin = v.min(axis=0)
    low = points.min(axis=1)
    high = points.max(axis=1)
    eps = 8e-6 * h
    del points
    while True:
        start = np.floor((low - origin - eps) / cell).astype(np.int32)
        end = np.floor((high - origin + eps) / cell).astype(np.int32)
        extent = end - start + 1
        counts = np.prod(extent, axis=1, dtype=np.int64)
        if counts.sum() <= max(300_000, 9 * len(f)) and counts.max() <= 200_000:
            break
        cell *= 1.5
    dimension = end.max(axis=0).astype(np.int64) + 3
    stride = np.array([1, dimension[0], dimension[0] * dimension[1]])
    offset = np.cumsum(counts) - counts
    face = np.repeat(np.arange(len(f), dtype=np.int32), counts)
    k = np.arange(len(face), dtype=np.int64) - offset[face]
    dx = k % extent[face, 0]
    k //= extent[face, 0]
    dy = k % extent[face, 1]
    dz = k // extent[face, 1]
    del k
    first_cell = ((start + 1) @ stride)
    keys = first_cell[face] + dx + stride[1] * dy + stride[2] * dz
    del dx, dy, dz
    order = np.argsort(keys, kind="stable")
    keys, face = keys[order], face[order]
    del order
    starts = np.r_[0, np.flatnonzero(keys[1:] != keys[:-1]) + 1, len(keys)]
    pairs = set()
    cell_breaks = np.unique(np.r_[0, np.searchsorted(starts, np.arange(200_000, len(keys), 200_000)), len(starts) - 1])
    for group_a, group_b in zip(cell_breaks[:-1], cell_breaks[1:]):
        left, right = starts[group_a], starts[group_b]
        ids = np.arange(left, right)
        for gap in range(1, np.diff(starts[group_a:group_b + 1]).max(initial=0)):
            ids = ids[ids + gap < right]
            ids = ids[keys[ids] == keys[ids + gap]]
            a, b = face[ids], face[ids + gap]
            common = (np.maximum(start[a], start[b]) + 1) @ stride
            first = (common == keys[ids])
            a, b = a[first], b[first]
            keep = np.all((low[a] <= high[b] + eps) & (low[b] <= high[a] + eps), axis=1)
            a, b = a[keep], b[keep]
            distinct = ~np.any(f[a, :, None] == f[b, None, :], axis=(1, 2))
            a, b = a[distinct], b[distinct]
            if len(a):
                overlap = triangles_intersect(v[f[a]].astype(np.float64), v[f[b]].astype(np.float64), eps)
                pairs.update(zip(a[overlap].tolist(), b[overlap].tolist()))
    return pairs


def guard_intersections(reference, result, faces, h, known):
    stopped = np.zeros(len(reference), bool)
    for _ in range(3):
        found = intersections(result, faces, h)
        new = found - known
        if not new:
            return result, found, int(stopped.sum())
        ids = np.unique(np.asarray(list(new)).ravel())
        vertices = np.unique(faces[ids])
        if np.array_equal(reference[vertices], result[vertices]):
            break
        stopped[vertices] = True
        result = result.copy()
        result[vertices] = reference[vertices]
        result, _ = constrain_step(reference, faces, result - reference)
    return result, intersections(result, faces, h), np.count_nonzero(stopped)


def synthetic_cube():
    count = 45
    grid = np.linspace(-1, 1, count, dtype=np.float32)
    u, w = np.meshgrid(grid, grid, indexing="ij")
    base = np.arange(count ** 2, dtype=np.int32).reshape(count, count)
    q = np.stack((base[:-1, :-1], base[1:, :-1], base[1:, 1:], base[:-1, 1:]), axis=-1).reshape(-1, 4)
    quad = np.vstack((q[:, [0, 1, 2]], q[:, [0, 2, 3]]))
    points, triangles = [], []
    for axis in range(3):
        for side in [-1, 1]:
            p = np.empty((count, count, 3), np.float32)
            p[:, :, axis] = side
            p[:, :, (axis + 1) % 3] = u
            p[:, :, (axis + 2) % 3] = w
            triangles.append((quad if side > 0 else quad[:, ::-1]) + len(points) * count ** 2)
            points.append(p.reshape(-1, 3))
    clean, inverse = np.unique(np.vstack(points), axis=0, return_inverse=True)
    faces = inverse[np.vstack(triangles)].astype(np.int32)
    radius = 0.115
    core = np.clip(clean, -1 + radius, 1 - radius)
    n = unit(clean - core)
    rng = np.random.default_rng(174)
    noisy = core + n * (radius + rng.normal(0, 0.009, len(clean)).astype(np.float32))[:, None]
    return clean, noisy, faces


def benchmark(report):
    clean, noisy, faces = synthetic_cube()
    topology = Topology(faces, len(clean))
    assert not any(topology.stats()[name] for name in ("boundary_edges", "nonmanifold_edges", "inconsistent_edges"))
    h = float(np.median(norm(clean[topology.edges[:, 0]] - clean[topology.edges[:, 1]])))
    pinned = np.zeros(len(clean), bool)
    baseline, guide, broad, _ = denoise(noisy, faces, topology, h, pinned, 0.65 * h)
    models = {"original": noisy, "A": baseline}
    field = reconstruction_field(baseline, topology, guide, broad, h, pinned, pinned)
    for preset in ("conservative", "aggressive"):
        candidate = apply_reconstruction(baseline, faces, field, preset, pinned)[0]
        models[preset] = constrain_step(noisy, faces, candidate - noisy)[0]
    center, normal, _ = geometry(clean, faces)
    edge_mask = (np.abs(clean) >= 0.9999).sum(axis=1) == 2
    flat = (np.abs(center) > 0.80).sum(axis=1) == 1
    rows = []
    for name, v in models.items():
        n = geometry(v, faces)[1]
        angular = np.degrees(np.arccos(np.clip(dot(normal, n), -1, 1)))
        outside = np.maximum(np.abs(v) - 1, 0)
        surface = np.where(np.any(outside > 0, axis=1), norm(outside), 1 - np.max(np.abs(v), axis=1))
        edge = norm((v - clean)[edge_mask] * (np.abs(clean[edge_mask]) > 0.9999))
        rows.append({"variant": name, "faces": len(faces), "normal_error_deg_mean": angular.mean(),
                     "flat_normal_error_deg_mean": angular[flat].mean(),
                     "surface_error_rms": np.sqrt(np.mean(surface ** 2)),
                     "edge_location_error_rms": np.sqrt(np.mean(edge ** 2)),
                     "edge_location_error_p95": np.percentile(edge, 95)})
    write_csv(report, rows)
    for row in rows:
        print(row)
    assert rows[1]["flat_normal_error_deg_mean"] < rows[0]["flat_normal_error_deg_mean"]
    assert all(row["edge_location_error_rms"] < rows[1]["edge_location_error_rms"] for row in rows[2:])


def basis(direction):
    direction = np.asarray(direction, np.float32)
    if direction.shape != (3,) or not np.isfinite(direction).all() or norm(direction) == 0:
        raise ValueError("Camera direction must be a finite nonzero 3-vector")
    forward = unit(direction)
    up = [0, 1, 0] if abs(forward[2]) > 1 - 1e-7 else [0, 0, 1]
    right = unit(np.cross(np.array(up, np.float32), forward))
    return np.column_stack((right, np.cross(forward, right), forward))


def render(v, f, camera, size=(420, 410), colors=None):
    """Orthographic triangle rasterizer with fixed directional lighting."""
    from PIL import Image

    width, height = size
    axes = basis(camera["direction"])
    q = (v - camera["center"]) @ axes
    scale = min(size) / camera["span"]
    q[:, 0] = q[:, 0] * scale + width / 2
    q[:, 1] = -q[:, 1] * scale + height / 2
    high_z, low_z = float(q[:, 2].max()), float(q[:, 2].min())
    q = q[f]
    left = np.maximum(np.ceil(q[:, :, 0].min(axis=1)).astype(np.int32), 0)
    right = np.minimum(np.floor(q[:, :, 0].max(axis=1)).astype(np.int32), width - 1)
    top = np.maximum(np.ceil(q[:, :, 1].min(axis=1)).astype(np.int32), 0)
    bottom = np.minimum(np.floor(q[:, :, 1].max(axis=1)).astype(np.int32), height - 1)
    ids = np.flatnonzero((left <= right) & (top <= bottom))
    q = q[ids]
    a, b, c = q[:, 0], q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]
    determinant = b[:, 0] * c[:, 1] - b[:, 1] * c[:, 0]
    valid = np.abs(determinant) > 1e-8
    ids, a, b, c, determinant = [x[valid] for x in (ids, a, b, c, determinant)]
    left, right, top, bottom = [x[ids] for x in (left, right, top, bottom)]
    buffer = np.zeros(width * height, np.uint64)
    if len(ids):
        rows = np.arange(len(ids))
        spread = max(high_z - low_z + 1, 1)
        for dy in range(int((bottom - top).max()) + 1):
            row = rows[top[rows] + dy <= bottom[rows]]
            # Small triangles dominate. Cull rows and columns as their boxes expire.
            for dx in range(int((right[row] - left[row]).max()) + 1):
                row = row[left[row] + dx <= right[row]]
                x, y = left[row] + dx, top[row] + dy
                tx, ty = x - a[row, 0], y - a[row, 1]
                s = (tx * c[row, 1] - ty * c[row, 0]) / determinant[row]
                t = (ty * b[row, 0] - tx * b[row, 1]) / determinant[row]
                hit = (s >= -1e-6) & (t >= -1e-6) & (s + t <= 1.000001)
                tri = row[hit]
                z = a[tri, 2] + s[hit] * b[tri, 2] + t[hit] * c[tri, 2]
                depth = np.asarray((z - low_z + 0.1) * (2 ** 31 / spread), np.uint64)
                packed = (depth << 32) | ids[tri].astype(np.uint64)
                np.maximum.at(buffer, (y[hit] * width + x[hit]), packed)
    pixels = np.tile(np.array([23, 28, 35], np.uint8), (width * height, 1))
    visible = buffer != 0
    face_ids = (buffer[visible] & np.uint64(0xffffffff)).astype(np.int64)
    p = v[f[face_ids]]
    n = unit(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])) @ axes
    light = unit(np.array([-0.58, 0.61, 0.58]))
    fill = unit(np.array([0.78, -0.12, 0.61]))
    shade = 0.30 + 0.61 * np.maximum(n @ light, 0) + 0.09 * np.maximum(n @ fill, 0)
    rgb = np.array([199, 214, 226]) if colors is None else colors[f[face_ids]].mean(axis=1)
    pixels[visible] = np.clip(shade[:, None] * rgb, 0, 255).astype(np.uint8)
    return Image.fromarray(pixels.reshape(height, width, 3))


def save_sheets(out, f, variants, cameras, edge=None, displacement=None, cap=0):
    from PIL import Image, ImageDraw, ImageFont

    width, height = 430, 390
    font = ImageFont.load_default(size=19)
    small = ImageFont.load_default(size=15)

    def sheet(path, columns, footer=None):
        image = Image.new("RGB", (width * len(columns), (height + 30) * len(cameras) + 42), "#171c23")
        pen = ImageDraw.Draw(image)
        for j, (label, v, color) in enumerate(columns):
            pen.text((j * width + 12, 10), label, fill="#e0e9ef", font=font)
            for i, camera in enumerate(cameras):
                top = 40 + i * (height + 30)
                image.paste(render(v, f, camera, (width, height), color), (j * width, top))
                pen.text((j * width + 12, top + height + 3), camera["label"], fill="#bfcfdb", font=small)
        if footer:
            image = image.crop((0, 0, image.width, image.height + 33))
            pen = ImageDraw.Draw(image)
            pen.rectangle((0, image.height - 33, image.width, image.height), fill="#171c23")
            pen.text((12, image.height - 25), footer, fill="#e0e9ef", font=small)
        image.save(path)

    sheet(out / "comparison.png", [(label, v, None) for label, v in variants])
    if edge is not None:
        confidence, unresolved, accepted = edge
        color = np.repeat(np.array([[88, 105, 124]], np.float32), len(confidence), axis=0)
        color[unresolved] = [249, 158, 53]
        color[accepted] = np.array([70, 180, 232]) + confidence[accepted, None] * [55, 70, 20]
        sheet(out / "edge_confidence.png", [("B conservative", variants[0][1], color)],
              "Blue: fitted ridge   Amber: unresolved")
    if displacement is not None:
        value = np.clip(displacement / max(cap, 1e-20), 0, 1)[:, None]
        color = np.where(value < 0.5, [61, 100, 181] + 2 * value * [190, 104, -109],
                         [251, 204, 72] + (2 * value - 1) * [4, -150, -49])
        sheet(out / "displacement_map.png", [("B conservative", variants[0][1], color)],
              f"Blue 0   Yellow {cap / 2:.3f}   Red >= {cap:.3f} STL units")


def default_cameras(v):
    center = (v.max(axis=0) + v.min(axis=0)) / 2
    span = float(np.ptp(v, axis=0).max()) * 1.11
    return [{"label": name, "center": center, "span": span, "direction": direction}
            for name, direction in [("+X", [1, 0, 0]), ("-X", [-1, 0, 0]), ("+Y", [0, 1, 0]), ("-Y", [0, -1, 0])]]


def write_csv(path, rows, *, fields=()):
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(chain(fields, chain.from_iterable(rows))))
    with staged_output(path) as temporary:
        with temporary.open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)


def process(path, args, settings):
    start = time.perf_counter()
    v, f, declared = read_stl(path)
    if args.preview:
        cameras = settings.get("cameras", default_cameras(v))
        save_sheets(args.output, f, [("Original", v)], cameras)
        return []
    centers, normals, area = geometry(v, f)
    degenerate = int(np.count_nonzero(area == 0))
    wrong_normals = "" if declared is None else int(np.count_nonzero(dot(declared, normals) < -1e-7))
    del declared, normals, centers
    topology = Topology(f, len(v))
    lengths = norm(v[topology.edges[:, 0]] - v[topology.edges[:, 1]])
    h = float(np.median(lengths))
    if h <= 0 or degenerate:
        raise ValueError(f"Invalid triangles: {degenerate} degenerate, median edge {h}")
    extents = np.ptp(v, axis=0)
    stats = {"file": path.name, "vertices": len(v), "triangles": len(f),
             "extent_x": extents[0], "extent_y": extents[1], "extent_z": extents[2],
             "median_edge": h, "degenerate_triangles": degenerate,
             "stl_normal_mismatches": wrong_normals, **topology.stats()}
    print(json.dumps(stats, ensure_ascii=False, default=float), flush=True)
    if args.dry_run:
        return [dict(stats, variant="original", qa="AUDIT", seconds=round(time.perf_counter() - start, 2),
                     peak_mib=peak_mib())]
    if topology.nonmanifold or len(topology.bad_fans) or topology.flips:
        raise ValueError(f"Unsafe input topology: {topology.stats()}")

    original_v, original_f = v, f
    v, f = close_tiny_hole(v, f, topology, h, getattr(args, "max_hole_count", 1))
    stats["repaired_holes"] = len(v) - len(original_v)
    caps = len(f) - len(original_f)
    if caps:
        topology = Topology(f, len(v))
    if len(topology.boundary) or topology.nonmanifold or topology.flips or len(topology.bad_fans):
        raise ValueError(f"Unresolved topology: {topology.stats()}")
    reference_volume = volume(v, f)
    if reference_volume < 0 and topology.stats()["components"] == 1:
        f = f[:, ::-1].copy()
        topology = Topology(f, len(v))
        reference_volume = -reference_volume
    original_intersections = None
    if args.check_intersections:
        print(f"{path.name}: intersection audit of reference", flush=True)
        original_intersections = intersections(v, f, h)

    if args.backup:
        backup = args.output / "originals" / path.name
        backup.parent.mkdir(exist_ok=True)
        if backup.exists():
            with path.open("rb") as source, backup.open("rb") as copy:
                if hashlib.file_digest(source, "sha256").digest() != hashlib.file_digest(copy, "sha256").digest():
                    raise ValueError(f"Existing backup differs: {backup}")
        else:
            temporary = backup.with_suffix(".stl.tmp")
            shutil.copyfile(path, temporary)
            temporary.replace(backup)

    protected = np.zeros(len(v), bool)
    for bounds in settings.get("protect", {}).values():
        protected |= inside(v, bounds)
    if caps:
        protected[np.unique(f[-caps:])] = True
    protected[topology.unsafe] = True
    protected[topology.bad_fans] = True
    pinned = protected.copy()
    left, right = topology.edges.T
    pinned[left[protected[right]]] = True
    pinned[right[protected[left]]] = True
    max_move = min(0.65 * h, 0.003 * float(extents.max()))
    if args.mm_per_unit is not None and args.fit_tolerance_mm is not None:
        max_move = min(max_move, args.fit_tolerance_mm / args.mm_per_unit)
    base, guide, broad, folds = denoise(v, f, topology, h, pinned, max_move)
    results = [("Original", original_v)]
    rows = [dict(stats, variant="original", qa="OPEN" if stats["boundary_edges"] else "AUDIT",
                 signed_volume=volume(original_v, original_f))]
    if original_intersections is not None:
        rows[0]["intersection_pairs"] = sum(max(a, b) < len(original_f) for a, b in original_intersections)
    maps = None
    field = None
    names = tuple(PRESETS) if args.preset == "all" else (args.preset,)
    for preset in names:
        print(f"{path.name}: {preset}", flush=True)
        result, edge_folds = base, 0
        reconstructed_count = 0
        if preset != "A":
            if field is None:
                field = reconstruction_field(base, topology, guide, broad, h, pinned, protected)
            result, confidence, unresolved, accepted, edge_folds = apply_reconstruction(base, f, field, preset, pinned)
            result, cumulative_folds = constrain_step(v, f, result - v)
            edge_folds += cumulative_folds
        stopped = 0
        found = None
        if original_intersections is not None:
            print(f"{path.name}: intersection audit of {preset}", flush=True)
            result, found, stopped = guard_intersections(v, result, f, h, original_intersections)
        if preset != "A":
            accepted &= norm(result - base) > 1e-7
            reconstructed_count = int(accepted.sum())
        displacement = norm(result - v)
        if preset == "conservative":
            maps = (confidence[:len(original_v)], unresolved[:len(original_v)], accepted[:len(original_v)]), displacement[:len(original_v)]
        label = preset if preset == "A" else "B_" + preset
        filename = args.output / f"{path.stem}_{label}.stl"
        changed_extent = np.ptp(result, axis=0) - extents
        fraction = volume(result, f) / reference_volume - 1 if reference_volume else float("nan")
        max_protected_mm = (
            float(displacement[protected].max(initial=0)) * args.mm_per_unit
            if args.mm_per_unit is not None and settings.get("protect") else None
        )
        if not np.isfinite(result).all() or not np.isfinite(fraction) or np.any(result[pinned] != v[pinned]):
            raise ValueError(f"{label}: invalid output coordinates or protected vertices moved")
        qa = "LOCAL_QA_ONLY"
        if found is not None:
            qa = "FAIL_INTERSECTIONS" if found else "NONINCIDENT_TEST_PASS"
        if max_protected_mm is not None and args.fit_tolerance_mm is not None:
            qa = "FAIL_FIT" if max_protected_mm > args.fit_tolerance_mm else qa + "_MASK_PASS"
        write_stl(filename, result, f)
        results.append((label, result[:len(original_v)]))
        percentiles = np.percentile(displacement[:len(original_v)], [50, 95, 99, 100])
        row = dict(stats, **{"variant": label, "qa": qa}, output=filename.name)
        row.update(topology.stats())
        row.update(vertices=len(result), triangles=len(f), cap_triangles=caps, signed_volume=reference_volume * (fraction + 1),
                   volume_change_percent=100 * fraction, displacement_p50=percentiles[0], displacement_p95=percentiles[1],
                   displacement_p99=percentiles[2], displacement_max=percentiles[3],
                   extent_delta_x=changed_extent[0], extent_delta_y=changed_extent[1], extent_delta_z=changed_extent[2],
                   protected_vertices=int(protected.sum()), fit_mask_max_mm=max_protected_mm,
                   mm_per_unit=args.mm_per_unit, fit_tolerance_mm=args.fit_tolerance_mm,
                   reconstructed_vertices=reconstructed_count, fold_guard_pinned=folds + edge_folds,
                   intersection_pairs="" if found is None else len(found),
                   new_intersection_pairs="" if found is None else len(found - original_intersections),
                   intersection_guard_pinned=stopped,
                   seconds=round(time.perf_counter() - start, 2), peak_mib=peak_mib())
        if settings.get("rois"):
            row.update(roi_metrics(v, result, f, settings["rois"]))
        rows.append(row)
    if args.visualize:
        cameras = settings.get("cameras", default_cameras(original_v))
        save_sheets(args.output, original_f, results, cameras, *(maps or (None, None)),
                    cap=0.9 * h)
    return rows


def cli():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path)
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--report", type=Path)
    parser.add_argument("--preset", choices=[*PRESETS, "all"], default="conservative")
    parser.add_argument("--settings", type=Path, help="JSON ROI, camera and protection bounds per STL name")
    parser.add_argument("--mm-per-unit", type=float)
    parser.add_argument("--fit-tolerance-mm", type=float)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--backup", action="store_true")
    parser.add_argument("--check-intersections", action="store_true")
    parser.add_argument("--max-hole-count", type=int, default=1,
                        help="Maximum number of small boundary loops to repair together (0 disables repair)")
    parser.add_argument("--visualize", action="store_true")
    parser.add_argument("--preview", action="store_true")
    parser.add_argument("--benchmark", action="store_true")
    args = parser.parse_args()
    if args.max_hole_count < 0:
        parser.error("--max-hole-count must be nonnegative")
    if args.report and args.report.suffix.lower() != ".csv":
        parser.error("--report must name a CSV file")
    if args.benchmark:
        benchmark(args.report or Path("benchmark.csv"))
        return 0
    if not args.input or not args.input.exists():
        parser.error("Specify an existing STL file or directory with --input")
    for value in (args.mm_per_unit, args.fit_tolerance_mm):
        if value is not None and (not np.isfinite(value) or value <= 0):
            parser.error("Scale and fit tolerance must be positive")
    if args.fit_tolerance_mm is not None and args.mm_per_unit is None:
        parser.error("--fit-tolerance-mm requires --mm-per-unit")
    paths = sorted(path for path in args.input.iterdir() if path.suffix.lower() == ".stl") if args.input.is_dir() else [args.input]
    if not paths:
        parser.error("No STL files found")
    if (args.preview or args.visualize) and len(paths) > 1:
        parser.error("Visualization needs a single STL")
    if not (args.preview or args.dry_run) and args.output.resolve() == paths[0].resolve().parent:
        parser.error("Use a separate output directory to protect source files")
    configs = json.loads(args.settings.read_text(encoding="utf-8")) if args.settings else {}
    args.output.mkdir(parents=True, exist_ok=True)
    report = args.report or args.output / "report.csv"
    rows = []
    failed = False
    for path in paths:
        try:
            current = process(path, args, configs.get(path.name, {}))
            rows.extend(current)
            failed |= any(row["qa"].startswith("FAIL") for row in current)
        except (ValueError, OSError, np.linalg.LinAlgError) as error:
            failed = True
            print(f"{path.name}: {error}", file=sys.stderr, flush=True)
            rows.append({"file": path.name, "variant": args.preset, "qa": "FAILED", "error": str(error)})
        if rows:
            write_csv(report, rows)
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(cli())
