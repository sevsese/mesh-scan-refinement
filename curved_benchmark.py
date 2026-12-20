"""Compare STL reconstruction on bent grooves, crowns and deliberately rounded controls."""

import argparse
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

import benchmark_profiles as bp
import hybrid_scan
import reconstruct as mesh
import refine
from sensitivity_benchmark import _rotation


SECTION_Y = np.linspace(-1.09, 1.09, 49) + .0021
OFFSETS = np.arange(-12, 13) * .05


@dataclass(frozen=True)
class Shape:
    name: str
    trajectory: Callable
    seed: int
    angles: tuple = (0., 0., 0.)
    scale: float = 1.
    stretch: float = 1.
    scan_radius: float = .10
    sigma: float = .004
    sign: int = 1
    series: str = "development"


SHAPES = (
    Shape("arc", lambda y: .18*(y*y-.45), 92031),
    Shape("wave", lambda y: .16*np.sin(2.35*y+.21), 92041),
    Shape("reverse_arc", lambda y: -.21*y*y+.06*y+.13, 92051),
    Shape("chirp", lambda y: .12*np.sin(1.7*y+.72*y*y+.35), 42195,
          (13, -25, 7), 1.20, 1.08, .11, .005, 1, "validation"),
    Shape("cubic", lambda y: .12*y**3-.12*y+.045, 43528,
          (-19, 22, 39), .85, .89, .09, .0055, -1, "validation"),
    Shape("tilted_arc", lambda y: .12*y*y+.12*y-.065, 50691,
          (31, 20, -21), 1.31, 1.20, .12, .0045, 1, "validation"),
    Shape("tight_wave", lambda y: .11*np.sin(3.2*y-.46), 57812,
          (9, -13, 28), .92, 1.14, .085, .0037, 1, "validation"),
    # Final holdout generated after freezing the connected-run criteria.
    Shape("tanh", lambda y: .16*np.tanh(2.4*y-.28)-.04*y, 239104,
          (24, -11, 19), .95, 1.08, .097, .0043, 1, "final_holdout"),
    Shape("asymmetric_arc", lambda y: .14*(y-.15)**2+.035*np.sin(2.2*y), 761990,
          (-22, 34, 11), 1.36, .94, .108, .0049, 1, "final_holdout"),
    Shape("reverse_crown", lambda y: -.135*np.sin(2.62*y+.48)+.08*y, 915371,
          (14, 28, -34), .86, 1.20, .089, .0051, -1, "final_holdout"),
    Shape("shallow_double", lambda y: .055*np.sin(3*y-.18)+.035*np.cos(1.7*y+.31), 418934,
          (-28, 18, -6), 1.12, .95, .103, .0047, 1, "final_holdout"),
)


class Coupon:
    def __init__(self, shape, smooth):
        self.shape = shape
        self.smooth = smooth
        self.rotation = _rotation(shape.angles)
        self.dimensions = shape.scale * np.array([1., shape.stretch, 1.])
        self.rotated = any(shape.angles)
        self.origin = np.array([.89, -.54, 2.45]) if self.rotated else np.zeros(3)
        x, y, fraction, self.faces, self.top_edges = bp._box_mesh()
        if self.rotated:
            x = x + .034*(1-x*x)*np.sin(2.6*np.pi*x)
            y = y + .043*(1-(y/1.4)**2)*np.sin(3.6*y)
        center = shape.trajectory(y)
        taper = np.clip((1-np.abs(x))/.35, 0, 1)

        def surface(px, radius):
            height = shape.sign * bp._height(px-center, radius)
            return np.column_stack((px, y, -.85 + fraction*(height+.85)))

        self.radius = .20 if smooth else 0.
        clean = surface(x + center*taper, self.radius)
        # Scan rows are nearly regular in world X and sample the two flanks
        # differently from the noiseless, valley-aligned CAD triangulation.
        scan_x = x + (.15 if self.rotated else .27)*center*taper
        observed = surface(scan_x, .20 if smooth else shape.scan_radius)
        if not self.rotated:
            observed = observed.astype(np.float32)
        top = fraction == 1
        stripes = (.0023*np.sin(15*x[top]-26*y[top]) if self.rotated else
                   .003*np.sin(23*observed[top, 0]+17*y[top]))
        rng = np.random.default_rng(shape.seed + int(smooth))
        observed[top, 2] += rng.normal(0., shape.sigma, top.sum()) + stripes
        self.clean = self.to_world(clean)
        self.observed = self.to_world(observed)

    def to_world(self, points):
        return ((points*self.dimensions) @ self.rotation.T + self.origin).astype(np.float32)

    def to_section_frame(self, points):
        # Each plane here has a fixed position and orientation in the original
        # scan frame. Reflect the heights of crowns to use the same valley metrics.
        if not self.rotated:
            return points
        local = (points-self.origin) @ self.rotation / self.dimensions
        local[:, 2] *= self.shape.sign
        return local

    def score(self, vertices, tracks):
        shape = self.shape
        vertices = self.to_section_frame(vertices)
        paths = [self.to_section_frame(path) for path in tracks]
        center = shape.trajectory(SECTION_Y)
        floor = float(bp._height(0., self.radius))
        reference = bp._height(OFFSETS, self.radius)
        edge_a, edge_b = vertices[self.top_edges].transpose(1, 0, 2)
        height_error, dx, dz, excess_turn = [], [], [], []

        def turn(z):
            return np.abs(np.diff(np.degrees(np.arctan(np.diff(z)/.05))))

        for y, x0 in zip(SECTION_Y, center):
            keep = (edge_a[:, 1] > y) != (edge_b[:, 1] > y)
            a, b = edge_a[keep], edge_b[keep]
            fraction = (y-a[:, 1]) / (b[:, 1]-a[:, 1])
            cut = a + fraction[:, None]*(b-a)
            cut = cut[np.argsort(cut[:, 0])]
            near = cut[np.abs(cut[:, 0]-x0) <= .28]
            bottom = near[np.argmin(near[:, 2])]
            dx.append(bottom[0]-x0)
            dz.append(bottom[2]-floor)
            z = np.interp(x0 + OFFSETS, cut[:, 0], cut[:, 2])
            height_error.append(z-reference)
            excess_turn.append(np.maximum(0., turn(z)-turn(reference)).max())

        def rms(values):
            return float(shape.scale * np.sqrt(np.mean(np.square(values))))

        row = {"profile_height_rms": rms(height_error)}
        if self.smooth:
            false_tracks = 0
            for path in paths:
                # Exclude genuine box rims and bottom edges from this control.
                inside = ((np.abs(path[:, 1]) <= 1.09) & (np.abs(path[:, 0]-shape.trajectory(path[:, 1])) <= .55)
                          & (path[:, 2] >= -.48) & (path[:, 2] <= .08))
                false_tracks += int(inside.any())
            row.update(false_tracks=false_tracks, peak_excess_turn_deg_median=float(np.median(excess_turn)))
        else:
            # Keep physical longitudinal stretch in Euclidean distances and
            # tangent angles. A tolerance of .05 here is .05*scale STL units.
            along_y = SECTION_Y * shape.stretch
            target = np.column_stack((center, along_y, np.full_like(center, floor)))
            tangent = mesh.unit(np.column_stack((np.gradient(center, along_y), np.ones_like(center),
                                                 np.zeros_like(center))))
            covered = np.zeros(len(target), bool)
            for path in paths:
                physical = path * np.array([1., shape.stretch, 1.])
                for start, end in zip(physical[:-1], physical[1:]):
                    delta = end - start
                    length = np.linalg.norm(delta)
                    if length > 0:
                        along = np.clip((target-start) @ delta / length**2, 0, 1)
                        distance = mesh.norm(target - (start + along[:, None]*delta))
                        aligned = np.abs(tangent @ delta) >= length*np.cos(np.radians(30))
                        covered |= aligned & (distance <= .05)
            error = np.hypot(dx, dz)
            row.update(bottom_rms=rms(error), bottom_p95=float(shape.scale*np.quantile(error, .95)),
                       transverse_rms=rms(dx), vertical_rms=rms(dz), fitted_track_coverage=float(covered.mean()))
        return row


def fitted_track(spec, model):
    """Sample the two fitted surfaces' actual intersection, in STL coordinates."""
    t = np.linspace(-1, 1, 81)
    run = np.interp(t, [-1, 1], spec["run"])
    u = -refine.crossing(np.zeros_like(t), t, *model)
    w = refine.patch_design(u, t) @ model[0]
    x = (w-u)*np.sqrt(.5) + spec["origin_x"][0] + run*spec["origin_x"][1]
    y = (w+u)*np.sqrt(.5) + spec["origin_y"][0] + run*spec["origin_y"][1]
    return np.column_stack((x, y, run)) @ np.asarray(spec["axes"])


def track_deflection(path):
    """Largest transverse distance to the finite endpoint chord in world units."""
    chord = path[-1] - path[0]
    along = np.clip((path-path[0]) @ chord / max(chord @ chord, 1e-20), 0, 1)
    return float(mesh.norm(path - (path[0] + along[:, None]*chord)).max())


def run(output, weights, *, require_localized_turn=False, follow_curves=False, visualize=False):
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    for shape in SHAPES:
        for smooth in (False, True):
            case = Coupon(shape, smooth)
            sample = mesh.geometry(case.observed, case.faces)[:2]
            variants = [("CAD", case.clean)]
            label = "smooth" if smooth else "sharp"
            for method, result, specs in hybrid_scan.benchmark_variants(
                case.observed, case.faces, weights, require_localized_turn=require_localized_turn, follow_curves=follow_curves,
            ):
                tracks = [fitted_track(spec, refine.fit_flanks(*sample, spec)[0]) for spec in specs]
                rows.append({"series": shape.series, "bend": shape.name, "cad": label, "method": method,
                             "accepted": len(specs),
                             "max_track_deflection": max(map(track_deflection, tracks), default=0.),
                             **case.score(result, tracks)})
                variants.append((method, result))
            if visualize:
                camera = {"label": shape.name, "direction": np.array([.36, -.56, 1.]) @ case.rotation.T,
                          "center": case.to_world(np.array([0., 0., -.12*shape.sign])),
                          "span": 3.2*shape.scale*max(1., shape.stretch)}
                y = -.62
                detail = {"label": "Crease detail", "direction": np.array([.48, -.28, 1.]) @ case.rotation.T,
                          "center": case.to_world(np.array([shape.trajectory(y), y, -.35*shape.sign])),
                          "span": .92*shape.scale}
                hybrid_scan.line_views(output / f"{shape.name}_{label}.png", case.faces, variants, [camera, detail])
    mesh.write_csv(output / "curved_reconstruction.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=hybrid_scan.DEFAULT_WEIGHTS)
    parser.add_argument("--output", type=Path, default=Path("results/curves"))
    parser.add_argument("--require-localized-turn", action="store_true")
    parser.add_argument("--follow-curves", action="store_true")
    parser.add_argument("--visualize", action="store_true")
    args = parser.parse_args()
    with np.load(args.weights, allow_pickle=False) as weights:
        run(args.output, weights, require_localized_turn=args.require_localized_turn,
            follow_curves=args.follow_curves, visualize=args.visualize)
