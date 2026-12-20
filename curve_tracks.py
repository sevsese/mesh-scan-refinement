"""Local connectivity and sampling coordinates for curved two-flank hypotheses."""

from itertools import product

import numpy as np

import reconstruct as mesh


def connected_runs(votes, confidence, h, limit=22):
    """Return high-support components without materializing a global edge list."""
    ids = np.flatnonzero(confidence >= .20)
    if len(ids) < 30:
        return []
    point, first, second = np.split(votes[ids, :9], 3, axis=1)
    tangent = mesh.unit(np.cross(first, second))
    radius = 3.4 * h
    cells = {}
    for i, key in enumerate(np.floor((point - point.min(axis=0)) / radius).astype(np.int64)):
        cells.setdefault(tuple(key), []).append(i)
    # Treat exceptionally dense cells as ambiguous. Each neighbor-pair table
    # stays bounded by 64² entries, independently of total mesh or scan density.
    cells = {key: np.asarray(value) for key, value in cells.items() if len(value) <= 64}
    parents = list(range(len(ids)))

    def root(i):
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i

    offsets = [d for d in product((-1, 0, 1), repeat=3) if d >= (0, 0, 0)]
    for (x, y, z), group in cells.items():
        for dx, dy, dz in offsets:
            neighbor = cells.get((x + dx, y + dy, z + dz))
            if neighbor is None:
                continue
            if dx == dy == dz == 0:
                if len(group) < 2:
                    continue
                i, j = np.triu_indices(len(group), 1)
                a, b = group[i], group[j]
            else:
                a, b = np.repeat(group, len(neighbor)), np.tile(neighbor, len(group))
            delta = point[a] - point[b]
            squared = mesh.dot(delta, delta)
            aligned = np.minimum(mesh.dot(first[a], first[b]), mesh.dot(second[a], second[b]))
            swapped = np.minimum(mesh.dot(first[a], second[b]), mesh.dot(second[a], first[b]))
            along_sq = np.minimum(mesh.dot(delta, tangent[a])**2, mesh.dot(delta, tangent[b])**2)
            plausible = ((squared < radius**2) & (squared - along_sq < (1.05*h)**2)
                         & (np.abs(mesh.dot(tangent[a], tangent[b])) > .93)
                         & (np.maximum(aligned, swapped) > .93))
            for left, right in zip(a[plausible].tolist(), b[plausible].tolist()):
                left, right = root(left), root(right)
                if left != right:
                    parents[max(left, right)] = min(left, right)

    labels = np.fromiter((root(i) for i in range(len(ids))), dtype=np.intp, count=len(ids))
    order = np.argsort(labels, kind="stable")
    bounds = np.r_[0, np.flatnonzero(np.diff(labels[order])) + 1, len(ids)]
    candidates = []
    for start, end in zip(bounds[:-1], bounds[1:]):
        if end - start >= 30:
            group = ids[order[start:end]]
            length = np.linalg.norm(np.ptp(votes[group, :3], axis=0))
            candidates.append((length * np.sqrt(confidence[group].sum()), group))
    candidates.sort(key=lambda item: item[0], reverse=True)
    return [group for _, group in candidates[:limit]]


def straightened_samples(votes, sample, h):
    """Center sections on a robust observed track solely to test support before subdivision."""
    points = votes[:, :3]
    center = np.median(points, axis=0)
    direction = np.linalg.svd(points - center, full_matrices=False)[2][0].astype(float)
    along = points @ direction
    low, high = np.quantile(along, [.015, .985])
    mid, scale = (high + low)/2, (high - low)/2
    if scale < 6*h:
        raise ValueError("Insufficient length for a curved track")
    t = (along - mid)/scale
    cross = points - center - ((points - center) @ direction)[:, None] * direction
    # One median per longitudinal bin keeps oversampled areas from dominating.
    bins = np.linspace(-1, 1, min(32, max(6, int(2*scale/(3*h)))) + 1)
    knots, target = [], []
    for left, right in zip(bins[:-1], bins[1:]):
        selected = (t >= left) & (t < right)
        if np.count_nonzero(selected) >= 2:
            knots.append(np.median(t[selected]))
            target.append(np.median(cross[selected], axis=0))
    if len(knots) < 5 or max(np.diff(knots))*scale > 6*h:
        raise ValueError("No continuously supported curved track")
    degree = 2 if len(knots) < 11 else 3
    coeff = np.polynomial.polynomial.polyfit(knots, target, degree)
    coeff -= (coeff @ direction)[:, None] * direction

    def shift(cloud):
        coordinate = np.clip((cloud @ direction - mid) / scale, -1.1, 1.1)
        return np.polynomial.polynomial.polyval(coordinate, coeff).T

    if np.quantile(np.linalg.norm(cross - shift(points), axis=1), .85) > 1.05*h:
        raise ValueError("Votes disperse around the proposed curve")
    flattened = votes.copy()
    for start in (0, 9, 12):
        cloud = flattened[:, start:start+3]
        cloud -= shift(cloud)
    low, high = points.min(axis=0) - 10*h, points.max(axis=0) + 10*h
    near = mesh.inside(sample[0], (low, high))
    centers = sample[0][near]
    # Cross sections translate transversely. Measure slopes on the original
    # normals; the stored and exported crease stays in the source coordinates.
    return flattened, centers - shift(centers), sample[1][near]
