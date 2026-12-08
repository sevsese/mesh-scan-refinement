"""Evaluate crease reconstruction on four fixed scans against five CAD references."""

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np

import benchmark_profiles as bp
import hybrid_scan
import reconstruct as mesh


@dataclass(frozen=True)
class Coupon:
    name: str
    sign: int  # +1 for a valley, -1 for a raised crown
    kernel: str
    scan_radius: float
    cad_radii: tuple
    scale: float
    y_stretch: float
    noise: float
    stripes: float
    angles: tuple
    seed: int


# The first scan is deliberately evaluated against two incompatible CAD models.
COUPONS = (
    Coupon("paired_valley", 1, "compact", .14, (0., .14), 1.25, 1.10, .0035, .0020, (17, -22, 31), 86201),
    Coupon("smooth_crown", -1, "compact", .24, (.24,), .82, 1.24, .0050, .0030, (-13, 29, 53), 86202),
    Coupon("smooth_valley", 1, "soft", .13, (.13,), 1.12, .91, .0060, .0035, (27, 11, -37), 86203),
    Coupon("sharp_crown", -1, "soft", .09, (0.,), .94, 1.13, .0045, .0025, (-26, -19, 71), 86204),
)


def _profile(x, kernel, radius):
    if kernel == "soft" or radius == 0:
        return bp._height(x, radius)

    def compact(t):
        # A C1 piecewise-parabolic fillet joins exactly straight flanks at +/-r.
        return np.where(np.abs(t) < radius, (radius + t*t/radius) / 2, np.abs(t))

    return compact(x) - (compact(x - bp.HALF_WIDTH) + compact(x + bp.HALF_WIDTH)) / 2


def _rotation(angles):
    x, y, z = np.radians(angles)
    cx, cy, cz = np.cos((x, y, z))
    sx, sy, sz = np.sin((x, y, z))
    rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return rz @ ry @ rx


_OFFSET = np.array([0.83, -0.41, 1.27])


class Observation:
    def __init__(self, coupon):
        self.coupon = coupon
        self.rotation = _rotation(coupon.angles)
        self.dimensions = coupon.scale * np.array([1., coupon.y_stretch, 1.])
        x, y, fraction, self.faces, edges = bp._box_mesh()
        # Preserve the three design knots 0 and +/-0.4 while varying mesh density.
        x = x + .038 * (1 - x*x) * np.sin(2.5 * np.pi * x)
        y = y + .075 * (1 - (y / 1.4)**2) * np.sin(3.6 * y)
        top = fraction == 1
        bottom_z = -.85

        def surface(radius):
            height = coupon.sign * _profile(x, coupon.kernel, radius)
            return np.column_stack((x, y, bottom_z + fraction * (height - bottom_z)))

        observed = surface(coupon.scan_radius)
        rng = np.random.default_rng(coupon.seed)
        observed[top, 2] += rng.normal(0, coupon.noise, top.sum()) + coupon.stripes * np.sin(17*x[top] - 25*y[top])
        self.observed = self.to_world(observed)
        self.references = []
        knots = np.unique(x)
        for radius in coupon.cad_radii:
            clean = self.to_world(surface(radius))
            case = bp.ProfileCase(coupon.name, clean, self.observed, self.faces, radius, edges)
            # Compare sections to the triangulated noiseless CAD at the same sample spacing.
            heights = np.interp(bp.PROFILE_X, knots, _profile(knots, coupon.kernel, radius))
            self.references.append((case, heights))

    def to_world(self, points):
        return ((points * self.dimensions) @ self.rotation.T + _OFFSET).astype(np.float32)

    def to_valley_frame(self, points):
        local = (points - _OFFSET) @ self.rotation / self.dimensions
        local[:, 2] *= self.coupon.sign
        return local

    def score(self, vertices, specs):
        local = self.to_valley_frame(vertices)
        segments = [self.to_valley_frame(line) for line in bp._segments(specs)]
        for case, heights in self.references:
            row = case.section_metrics(local, segments, heights)
            # X and Z share a scale, so lengths convert directly; turns are invariant.
            for name in ("profile_height_rms", "groove_bottom_location_rms", "groove_depth_mae",
                         "groove_half_depth_width_mae"):
                if name in row:
                    row[name] *= self.coupon.scale
            yield {"cad": "sharp" if case.radius == 0 else "smooth", **row}


def run(output, weights, require_localized_turn=False):
    rows = []
    for coupon in COUPONS:
        observation = Observation(coupon)
        variants = hybrid_scan.benchmark_variants(
            observation.observed, observation.faces, weights, require_localized_turn=require_localized_turn,
        )
        for name, result, specs in variants:
            for score in observation.score(result, specs):
                rows.append({"scan": coupon.name, "method": name, "require_localized_turn": require_localized_turn,
                             "accepted_lines": len(specs), **score})
        print(f"Scored {coupon.name}", flush=True)
    mesh.write_csv(output, rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Override the mode-specific CSV path under results/")
    parser.add_argument("--weights", type=Path, default=hybrid_scan.DEFAULT_WEIGHTS)
    parser.add_argument("--require-localized-turn", action="store_true",
                        help="Enable the experimental source normal-turn check for both reconstruction methods")
    args = parser.parse_args()
    output = args.output or Path("results", "sensitivity_localized.csv" if args.require_localized_turn else "sensitivity.csv")
    with np.load(args.weights, allow_pickle=False) as model:
        run(output, model, args.require_localized_turn)
