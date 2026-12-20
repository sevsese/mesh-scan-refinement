"""Closed CAD coupons and section measurements for the reconstruction benchmark."""

from dataclasses import dataclass

import numpy as np


HALF_WIDTH = 0.4  # The sharp groove has 45-degree walls and the same depth.
PROFILE_X = np.linspace(-0.65, 0.65, 27)
# Offset from mesh rows to avoid slicing directly along a triangle edge.
SECTION_Y = np.linspace(-0.6875, 0.6875, 25) + 0.001


def _height(x, radius):
    """Unit-slope V merging into two level shoulders, with optional rounding."""
    def rounded_abs(t):
        return np.hypot(t, radius)

    return rounded_abs(x) - 0.5 * (rounded_abs(x - HALF_WIDTH) + rounded_abs(x + HALF_WIDTH))


def _triangulate(grid):
    a, b = grid[:-1, :-1].ravel(), grid[1:, :-1].ravel()
    c, d = grid[1:, 1:].ravel(), grid[:-1, 1:].ravel()
    return np.vstack((np.column_stack((a, b, c)), np.column_stack((a, c, d))))


def _box_mesh():
    # Share vertices across all six sides. Only retain the box's outer shell.
    shape = (41, 57, 13)
    grid = np.arange(np.prod(shape), dtype=np.int32).reshape(shape)
    top = _triangulate(grid[:, :, -1])
    faces = np.vstack((top, _triangulate(grid[:, :, 0])[:, ::-1],
                       _triangulate(grid[-1, :, :]), _triangulate(grid[0, :, :])[:, ::-1],
                       _triangulate(grid[:, -1, :].T), _triangulate(grid[:, 0, :].T)[:, ::-1]))
    ids, inverse = np.unique(faces.ravel(), return_inverse=True)
    faces = inverse.reshape(faces.shape).astype(np.int32)
    ix, iy, iz = np.unravel_index(ids, shape)
    x = np.linspace(-1, 1, shape[0])[ix]
    y = np.linspace(-1.4, 1.4, shape[1])[iy]
    fraction = iz / (shape[2] - 1)
    edges = faces[:len(top), [0, 1, 1, 2, 2, 0]].reshape(-1, 2)
    top_edges = np.unique(np.sort(edges, axis=1), axis=0)
    return x, y, fraction, faces, top_edges


def _segments(specs):
    """Endpoints of accepted nominal axes in world coordinates."""
    for spec in specs:
        run = np.asarray(spec["run"])
        x = spec["origin_x"][0] + run * spec["origin_x"][1]
        y = spec["origin_y"][0] + run * spec["origin_y"][1]
        yield np.column_stack((x, y, run)) @ np.asarray(spec["axes"])


def _groove_coverage(segments):
    # Midpoints of 140 equal-length bins of the CAD valley, tolerance 1 grid step.
    sample_y = np.linspace(-0.695, 0.695, 140)
    reference = np.column_stack((np.zeros_like(sample_y), sample_y, np.full_like(sample_y, -HALF_WIDTH)))
    covered = np.zeros(len(reference), bool)
    for start, end in segments:
        delta = end - start
        length_squared = delta @ delta
        # A transverse crossing does not reconstruct the longitudinal valley.
        if length_squared == 0 or abs(delta[1]) < np.sqrt(length_squared) * np.cos(np.radians(30)):
            continue
        along = np.clip((reference - start) @ delta / length_squared, 0, 1)
        distance = np.linalg.norm(reference - (start + along[:, None] * delta), axis=1)
        covered |= distance <= 0.05
    return float(covered.mean())


def _in_smooth_region(start, end):
    """Clip the finite segment to the central top-surface box (all outer edges excluded)."""
    lo, hi = 0.0, 1.0
    for p, d, lower, upper in zip(start, end - start, (-0.65, -0.70, -0.40), (0.65, 0.70, 0.08)):
        if abs(d) <= 1e-12:
            if p < lower or p > upper:
                return False
        else:
            first, last = sorted(((lower - p) / d, (upper - p) / d))
            lo, hi = max(lo, first), min(hi, last)
    return hi > lo and np.any(start != end)


def _half_depth_width(x, z, bottom, shoulder_height):
    # Measure half the nominal CAD depth down from the observed shoulders.
    level = shoulder_height - HALF_WIDTH / 2
    if z[bottom] >= level:
        return 0.0
    left = np.flatnonzero(z[:bottom] >= level)
    right = np.flatnonzero(z[bottom + 1:] >= level)
    if not len(left) or not len(right):
        raise ValueError("Section does not bracket the groove's half-depth level")
    i, j = left[-1], bottom + right[0] + 1
    left_x = np.interp(level, z[[i+1, i]], x[[i+1, i]])
    right_x = np.interp(level, z[[j-1, j]], x[[j-1, j]])
    return right_x - left_x


@dataclass
class ProfileCase:
    name: str
    clean: np.ndarray
    observed: np.ndarray
    faces: np.ndarray
    radius: float
    top_edges: np.ndarray

    def metrics(self, vertices, specs):
        """Measure the reconstructed mesh on fixed world-Y planes, in STL units."""
        return self.section_metrics(vertices, _segments(specs), _height(PROFILE_X, self.radius))

    def section_metrics(self, vertices, segments, reference):
        """Score vertices and accepted segments expressed in the coupon's local frame."""
        a, b = vertices[self.top_edges].transpose(1, 0, 2)
        sampled, center_errors, depth_errors, width_errors = [], [], [], []
        for y in SECTION_Y:
            cut = (a[:, 1] > y) != (b[:, 1] > y)
            p, q = a[cut], b[cut]
            fraction = (y - p[:, 1]) / (q[:, 1] - p[:, 1])
            points = p + fraction[:, None] * (q - p)
            x, _, z = points[np.argsort(points[:, 0])].T
            if not len(x) or x[0] > PROFILE_X[0] or x[-1] < PROFILE_X[-1]:
                raise ValueError("Top-surface section does not span the evaluation region")
            profile = np.interp(PROFILE_X, x, z)
            sampled.append(profile)
            if self.radius == 0:
                inside = np.flatnonzero(np.abs(x) <= HALF_WIDTH)
                bottom = inside[np.argmin(z[inside])]
                # Three samples per shoulder at |x| = 0.55, 0.60 and 0.65.
                shoulder = (np.median(profile[:3]) + np.median(profile[-3:])) / 2
                center_errors.append(np.hypot(x[bottom], z[bottom] + HALF_WIDTH))
                depth_errors.append(abs(shoulder - z[bottom] - HALF_WIDTH))
                width_errors.append(abs(_half_depth_width(x, z, bottom, shoulder) - HALF_WIDTH))

        sampled = np.asarray(sampled)
        metrics = {"profile_height_rms": float(np.sqrt(np.mean((sampled - reference)**2)))}
        if self.radius == 0:
            metrics.update(groove_bottom_location_rms=float(np.sqrt(np.mean(np.square(center_errors)))),
                           groove_depth_mae=float(np.mean(depth_errors)),
                           groove_half_depth_width_mae=float(np.mean(width_errors)),
                           groove_axis_coverage=_groove_coverage(segments))
        else:
            def turn(heights):
                slopes = np.diff(heights, axis=-1) / np.diff(PROFILE_X)
                return np.abs(np.diff(np.degrees(np.arctan(slopes)), axis=-1))

            excess = np.maximum(turn(sampled) - turn(reference), 0.0)
            metrics.update(smooth_excess_turn_deg_p95=float(np.quantile(excess, 0.95)),
                           smooth_peak_excess_turn_deg_median=float(np.median(excess.max(axis=1))),
                           smooth_false_lines=sum(int(_in_smooth_region(*line)) for line in segments))
        return metrics


def profile_cases():
    """Fixed evaluation parts independent of the classifier's training patches."""
    x, y, fraction, faces, top_edges = _box_mesh()
    for name, radius, scan_radius, seed in (("v_groove", 0.0, 0.10, 5529),
                                            ("rounded_control", 0.20, 0.20, 7193)):
        bottom_z = -0.85
        clean_z = bottom_z + fraction * (_height(x, radius) - bottom_z)
        clean = np.column_stack((x, y, clean_z)).astype(np.float32)
        observed_z = bottom_z + fraction * (_height(x, scan_radius) - bottom_z)
        # Contact faces share their top rim with the scan. The base is exactly flat.
        top = fraction == 1
        rng = np.random.default_rng(seed)
        observed_z[top] += rng.normal(0, 0.004, int(top.sum())) + 0.003 * np.sin(20*x[top] + 17*y[top])
        observed = np.column_stack((x, y, observed_z)).astype(np.float32)
        yield ProfileCase(name, clean, observed, faces, radius, top_edges)
