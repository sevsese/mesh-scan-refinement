"""Reconstruct supported creases and fit smooth patches on a dense STL scan."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

import reconstruct as mesh


def taper(value, inner, outer):
    fraction = np.clip((value - inner) / (outer - inner), 0, 1)
    return 1 - fraction * fraction * (3 - 2 * fraction)


def compact_ring(ids, candidates, count):
    ordered = np.sort(candidates, axis=1)
    unique = np.ones(ordered.shape, dtype=bool)
    unique[:, 1:] = ordered[:, 1:] != ordered[:, :-1]
    indices = np.cumsum(unique, axis=1) - 1
    keep = unique & (indices < count)
    rows, slots = np.nonzero(keep)
    ring = np.repeat(ids[:, None], count, axis=1)
    ring[rows, indices[rows, slots]] = ordered[rows, slots]
    return ring


def fit_quadrics(vertices, faces, topology, h, pinned, relief):
    _, normals, area = mesh.geometry(vertices, faces)
    normal = mesh.normals_at_vertices(normals, faces, len(vertices), area)
    one, degree = mesh.vertex_ring(topology.edges, len(vertices))
    one = one[:, :10]
    two = np.empty((len(vertices), 27), dtype=np.int32)
    chunk_size = 5_000
    for start in range(0, len(vertices), chunk_size):
        ids = np.arange(start, min(start + chunk_size, len(vertices)), dtype=np.int32)
        two[ids] = compact_ring(ids, two_hops(one, ids), two.shape[1])

    correction = np.zeros_like(vertices)
    eligible = np.flatnonzero(~pinned & (degree <= one.shape[1]))
    for start in range(0, len(eligible), chunk_size):
        ids = eligible[start:start + chunk_size]
        candidate = two[one[ids]].reshape(len(ids), -1)
        nearby = compact_ring(ids.astype(np.int32), candidate, 55)
        n = normal[ids]
        # Choose the coordinate axis least aligned to the patch normal.
        other = np.eye(3, dtype=np.float32)[np.argmin(np.abs(n), axis=1)]
        i = mesh.unit(np.cross(other, n))
        j = np.cross(n, i)
        position = (vertices[nearby] - vertices[ids, None]) / h
        x = mesh.dot(position, i[:, None])
        y = mesh.dot(position, j[:, None])
        z = mesh.dot(position, n[:, None])
        agreement = mesh.dot(normal[nearby], n[:, None])
        duplicated_origin = nearby == ids[:, None]
        duplicated_origin[np.arange(len(ids)), duplicated_origin.argmax(axis=1)] = False
        weight = (np.exp(-0.14 * (x*x + y*y)) * taper(1 - agreement, 0.024, 0.135)
                  * taper(np.abs(z), 0.6, 1.3) * ~duplicated_origin)
        design = np.stack((np.ones_like(x), x, y, x*x, x*y, y*y), axis=-1)
        regularization = np.diag(np.array([0.0001, 0.05, 0.05, 0.10, 0.10, 0.10], np.float32))
        robust = weight
        for _ in range(2):
            weighted = design * robust[..., None]
            system = np.einsum("nki,nkj->nij", weighted, design) + regularization
            rhs = np.einsum("nki,nk->ni", weighted, z)
            coefficient = np.linalg.solve(system, rhs[..., None])[..., 0]
            residual = np.abs(z - np.einsum("nki,ni->nk", design, coefficient))
            robust = weight / np.maximum(1, residual / 0.055)
        scatter = np.sum(weight * residual, axis=1) / np.maximum(weight.sum(axis=1), 1)
        angular = np.sum(weight * (1 - agreement), axis=1) / np.maximum(weight.sum(axis=1), 1)
        trust = taper(scatter, 0.040, 0.089) * taper(angular, 0.013, 0.042)
        trust *= weight.sum(axis=1) > 9
        trust[relief[ids]] *= 0.33
        shift = np.clip(coefficient[:, 0], -0.48, 0.48) * h * trust
        correction[ids] = n * shift[:, None]
    return correction


def two_hops(one, ids):
    return np.column_stack((ids, one[ids], one[one[ids]].reshape(len(ids), -1)))


def frame(points, spec):
    coordinates = points if "axes" not in spec else points @ np.asarray(spec["axes"]).T
    x, y, z = coordinates.T.astype(np.float64)
    x -= spec["origin_x"][0] + spec["origin_x"][1] * z
    y -= spec["origin_y"][0] + spec["origin_y"][1] * z
    z0, z1 = spec["run"]
    return x, y, (2*z - z0 - z1) / (z1 - z0)


def crease_bounds(spec, boxes):
    """Conservative world-space bounds for boxes swept along the crease's run.

    The exact tests in the local frame still decide which samples are used.
    In a large scan most points can be discarded before that transformation.
    """
    boxes = np.asarray(boxes, dtype=np.float64)
    lo, hi = boxes[:, 0].min(axis=0), boxes[:, 1].max(axis=0)
    corners = np.array([[x + spec["origin_x"][0] + spec["origin_x"][1] * z,
                         y + spec["origin_y"][0] + spec["origin_y"][1] * z, z]
                        for z in spec["run"] for x in (lo[0], hi[0]) for y in (lo[1], hi[1])])
    if "axes" in spec:
        corners = np.linalg.solve(np.asarray(spec["axes"], dtype=np.float64), corners.T).T
    lower, upper = corners.min(axis=0), corners.max(axis=0)
    margin = 8 * np.finfo(np.float32).eps * max(1.0, np.abs(corners).max())
    return lower - margin, upper + margin


def patch_design(u, t):
    return np.column_stack((np.ones(len(u)), u, t, u*t, t*t))


def flank(u, w, t, pick, intervals, unit=1.0, min_bin=8):
    design = patch_design(u[pick], t[pick])
    target = w[pick]
    if len(target) < max(60, min_bin * 8):
        raise ValueError("Too few supporting faces for an edge flank")
    weights = np.ones(len(target))
    for _ in range(5):
        coefficients = np.linalg.lstsq(design * weights[:, None], target * weights, rcond=None)[0]
        residual = np.abs(target - design @ coefficients)
        width = max(0.008 * unit, 2.3 * np.median(residual))
        weights = np.sqrt(np.minimum(1, width / np.maximum(residual, 1e-12)))
    support = np.histogram(t[pick][residual < 0.043 * unit], bins=intervals)[0]
    if np.quantile(residual, 0.75) > 0.057 * unit or (support < min_bin).any():
        raise ValueError("Flank fit lacks continuous support")
    return coefficients, float(np.median(residual)), len(target)


def crossing(u, t, a, b):
    difference = a - b
    intercept = difference[0] + t * difference[2] + t*t * difference[4]
    slope = difference[1] + t * difference[3]
    if (np.abs(slope) < 0.7).any():
        raise ValueError("Flanks do not define a stable crease")
    return u + intercept / slope


def fit_flanks(points, normal, spec):
    """Fit the two supporting patches in the original scan's coordinate frame."""
    if "axes" in spec:
        axes = np.asarray(spec["axes"])
        if axes.shape != (3, 3) or not np.allclose(axes @ axes.T, np.eye(3), atol=1e-6):
            raise ValueError("Crease axes must form an orthonormal basis")
    nearby = mesh.inside(points, crease_bounds(spec, spec["flanks"]))
    points, normal = points[nearby], normal[nearby]
    if "axes" in spec:
        normal = normal @ axes.T
    x, y, t = frame(points, spec)
    sign = spec.get("side_sign", 1)
    s = np.sqrt(0.5)
    u, w = (sign*y - x) * s, (x + sign*y) * s
    coefficients = []
    residuals = []
    counts = []
    for axis, box in enumerate(spec["flanks"]):
        low, high = box
        select = ((np.abs(t) <= 1) & (x > low[0]) & (x < high[0]) & (y > low[1]) & (y < high[1])
                  & (normal[:, axis] * (sign if axis else 1) > 0.86))
        fit, residual, count = flank(u, w, t, select, np.linspace(-1, 1, 9),
                                     spec.get("residual_scale", 1.0), spec.get("min_bin", 8))
        coefficients.append(fit)
        residuals.append(residual)
        counts.append(count)
    a, b = coefficients
    if not (a[1] > 0.52 and b[1] < -0.52):
        # The x-facing plane has w increasing with u, the y-facing one decreasing.
        raise ValueError("Unexpected orientation of the two flank fits")
    return (a, b), {
        "face_fit_mad": residuals[0], "side_fit_mad": residuals[1],
        "face_support": counts[0], "side_support": counts[1],
    }


def ridge(vertices, faces, spec, pinned, original, sample=None):
    if sample is None:
        sample = mesh.geometry(original, faces)[:2]
    (a, b), fit = fit_flanks(*sample, spec)
    sign = spec.get("side_sign", 1)
    s = np.sqrt(0.5)
    ix = np.flatnonzero(mesh.inside(vertices, crease_bounds(spec, [spec["region"]])))
    x, y, t = frame(vertices[ix], spec)
    low, high = spec["region"]
    selected = ((np.abs(t) <= 1) & ~pinned[ix] & (x >= low[0]) & (x <= high[0])
                & (y >= low[1]) & (y <= high[1]))
    ix, x, y, t0 = ix[selected], x[selected], y[selected], t[selected]
    u0, w = (sign*y - x) * s, (x + sign*y) * s
    design = patch_design(u0, t0)
    wa, wb = design @ a, design @ b
    target = np.maximum(wa, wb) if spec.get("concave", False) else np.minimum(wa, wb)
    coordinate = crossing(u0, t0, a, b)
    error = target - w
    band = spec["band"]
    good = (taper(np.abs(coordinate), band * 0.56, band) * taper(np.abs(t0), 0.76, 1)
            * taper(np.abs(error), spec["max_move"], 2.2 * spec["max_move"]))
    shift = np.clip(error, -spec["max_move"], spec["max_move"]) * good
    moved = np.zeros((len(ix), 3), dtype=vertices.dtype)
    moved[:, 0] = s * shift
    moved[:, 1] = s * sign * shift
    if "axes" in spec:
        moved = (moved @ np.asarray(spec["axes"])).astype(np.float32)
    correction = np.zeros(vertices.shape, dtype=moved.dtype)
    correction[ix] = moved
    return correction, (a, b), fit


def profile(vertices, faces, spec, model, longitudinal=(-0.72, 0.72), min_samples=12):
    points, normal, _ = mesh.geometry(vertices, faces)
    if "axes" in spec:
        normal = normal @ np.asarray(spec["axes"]).T
    x, y, t = frame(points, spec)
    low, high = spec["region"]
    sign = spec.get("side_sign", 1)
    keep = ((t > longitudinal[0]) & (t < longitudinal[1]) & (x > low[0]) & (x < high[0])
            & (y > low[1]) & (y < high[1])
            & ((normal[:, 0] + sign * normal[:, 1]) > 0.55))
    x, y, t, n = x[keep], y[keep], t[keep], normal[keep]
    w = (x + sign*y) * np.sqrt(0.5)
    u = (sign*y - x) * np.sqrt(0.5)
    a, b = model
    matrix = patch_design(u,t)
    target = np.maximum(matrix @ a, matrix @ b) if spec.get("concave", False) else np.minimum(matrix @ a, matrix @ b)
    keep = np.abs(target - w) < spec["max_move"] * 2.5
    location = crossing(u[keep], t[keep], a, b)
    angle = np.degrees(np.arctan2(sign*n[keep, 1], n[keep, 0]))
    if spec.get("concave", False):
        angle = 90 - angle
    edges = np.linspace(-spec["band"], spec["band"], 29)
    centers, angles = [], []
    for left, right in zip(edges[:-1], edges[1:]):
        sel = (location >= left) & (location < right)
        if sel.sum() >= min_samples:
            centers.append((left + right) / 2)
            angles.append(float(np.median(angle[sel])))
    if not angles or min(angles) > 15 or max(angles) < 75:
        return np.array(centers), np.array(angles), None
    monotone = np.maximum.accumulate(angles)
    result = np.interp(75, monotone, centers) - np.interp(15, monotone, centers)
    return np.array(centers), np.array(angles), float(result)


def profile_image(path, curves, spec):
    from PIL import Image, ImageDraw, ImageFont

    image = Image.new("RGB", (850, 470), "#171c23")
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default(size=16)
    colors = ["#8aa7bf", "#f4b666", "#63dccb"]
    x0, x1, y0, y1 = 60, 815, 390, 60
    for angle in (0, 15, 45, 75, 90):
        y = y0 - angle/90 * (y0-y1)
        draw.line((x0, y, x1, y), fill="#47515f")
        draw.text((18, y-10), str(angle), font=font, fill="#d8e2eb")
    for i, ((name, (position, angles, width)), color) in enumerate(zip(curves, colors)):
        points = [(x0 + (u / spec["band"] + 1) * (x1-x0)/2, y0 - np.clip(a, 0, 90)/90*(y0-y1))
                  for u, a in zip(position, angles)]
        if len(points) > 1:
            draw.line(points, fill=color, width=3)
        value = f"{width:.3f}" if width is not None else "unresolved"
        draw.text((x0 + i*248, 22), f"{name} | width {value}", fill=color, font=font)
    draw.text((x0, 419), "Distance across crease (STL units)  |  Normal angle (degrees)",
              fill="#d8e2eb", font=font)
    image.save(path)


def rounding_bounds(config):
    settings = config.get("preserve_rounding", {})
    if not isinstance(settings, dict):
        raise ValueError("preserve_rounding must map names to [lower, upper] XYZ bounds")
    boxes = []
    for name, value in settings.items():
        try:
            bounds = np.asarray(value, dtype=float)
        except (ValueError, TypeError) as error:
            raise ValueError(f"Invalid preserve_rounding box: {name}") from error
        if bounds.shape != (2, 3) or not np.isfinite(bounds).all() or np.any(bounds[0] > bounds[1]):
            raise ValueError(f"Invalid preserve_rounding box: {name}")
        boxes.append(bounds)
    return tuple(boxes)


def axis_hits_rounding(spec, boxes):
    """Intersect the finite nominal crease axis with closed world-space boxes."""
    run = np.asarray(spec["run"])
    x = spec["origin_x"][0] + run * spec["origin_x"][1]
    y = spec["origin_y"][0] + run * spec["origin_y"][1]
    start, end = np.column_stack((x, y, run)) @ np.asarray(spec.get("axes", np.eye(3)))
    delta = end - start
    moving = delta != 0
    for low, high in boxes:
        if np.any((start[~moving] < low[~moving]) | (start[~moving] > high[~moving])):
            continue
        first = (low[moving] - start[moving]) / delta[moving]
        last = (high[moving] - start[moving]) / delta[moving]
        enter = np.minimum(first, last).max(initial=0.0)
        leave = np.maximum(first, last).min(initial=1.0)
        if enter <= leave:
            return True
    return False


def split_crease(vertices, faces, spec, model, h, protected_bounds=(), rounding_boxes=()):
    """Insert shared vertices where the fitted crease crosses existing edges."""
    topology = mesh.Topology(faces, len(vertices))
    x, y, t = frame(vertices, spec)
    s = np.sqrt(0.5)
    sign = spec.get("side_sign", 1)
    u, w = (sign*y - x)*s, (x + sign*y)*s
    a, b = model
    low, high = spec["region"]
    eligible = ((np.abs(t) < 0.87) & (x > low[0]) & (x < high[0]) & (y > low[1]) & (y < high[1]))
    if protected_bounds:
        protected = np.zeros(len(vertices), dtype=bool)
        for bounds in protected_bounds:
            protected |= mesh.inside(vertices, bounds)
        a_idx, b_idx = topology.edges.T
        eligible[protected] = False
        eligible[a_idx[protected[b_idx]]] = False
        eligible[b_idx[protected[a_idx]]] = False
    ids = np.flatnonzero(eligible)
    distance = np.full(len(vertices), np.nan)
    distance[ids] = crossing(u[ids], t[ids], a, b)
    first, second = topology.edges.T
    candidates = eligible[first] & eligible[second]
    candidates &= distance[first] * distance[second] < 0
    edge = topology.edges[candidates]
    if not len(edge):
        return vertices, faces, 0
    first, second = edge.T
    fraction = distance[first] / (distance[first] - distance[second])
    length = mesh.norm(vertices[first] - vertices[second])
    # A split too close to an existing vertex would make a sliver. C already
    # represents the crease within a fraction of that local edge in these cases.
    good = (fraction > 0.12) & (fraction < 0.88) & (length < 3.0 * h)
    edge, first, second, fraction = edge[good], first[good], second[good], fraction[good]
    middle = (vertices[first] + fraction[:, None]*(vertices[second]-vertices[first])).astype(np.float32)
    x, y, t0 = frame(middle, spec)
    u0, w0 = (sign*y-x)*s, (x+sign*y)*s
    du = -crossing(u0, t0, a, b)
    dw = patch_design(u0 + du, t0) @ ((a+b)/2) - w0
    valid = np.abs(dw) < 0.85 * h
    edge, middle, du, dw, t0 = edge[valid], middle[valid], du[valid], dw[valid], t0[valid]
    if not len(edge):
        return vertices, faces, 0
    offset = np.column_stack(((dw-du)*s, (dw+du)*s*sign, np.zeros(len(du))))
    if "axes" in spec:
        offset = offset @ np.asarray(spec["axes"])
    shift = (offset * taper(np.abs(t0), 0.64, 0.87)[:, None]).astype(np.float32)
    if rounding_boxes:
        # A thin box can cut through a triangle without containing any vertex.
        # Bound each candidate parent triangle throughout the planned split motion.
        involved = np.zeros(len(vertices), bool)
        involved[edge] = True
        parents = faces[involved[faces].any(axis=1)]
        corners = vertices[parents]
        reach = np.max(np.abs(shift), axis=0)
        low, high = corners.min(axis=1) - reach, corners.max(axis=1) + reach
        blocked = np.zeros(len(vertices), bool)
        for box_low, box_high in rounding_boxes:
            intersects = np.all((low <= box_high) & (high >= box_low), axis=1)
            blocked[parents[intersects]] = True
        keep = ~blocked[edge].any(axis=1)
        edge, middle, shift = edge[keep], middle[keep], shift[keep]
        if not len(edge):
            return vertices, faces, 0
    step = np.zeros((len(vertices) + len(middle), 3), np.float32)
    step[len(vertices):] = shift
    combined = np.vstack((vertices, middle))

    def key(i, j):
        return np.minimum(i, j).astype(np.int64) * len(vertices) + np.maximum(i, j)

    split_keys = key(*edge.T)
    order = np.argsort(split_keys)
    split_keys = split_keys[order]
    source = faces.ravel()
    target = faces[:, mesh.CORNER].ravel()
    half_keys = key(source, target)
    positions = np.minimum(np.searchsorted(split_keys, half_keys), len(order)-1)
    midpoint = np.where(split_keys[positions] == half_keys, len(vertices)+order[positions], -1).reshape(-1, 3)
    count = np.count_nonzero(midpoint >= 0, axis=1)
    if (count > 2).any():
        raise ValueError("Unexpected three-way crease inside a triangle")
    children = [faces[count == 0]]
    for i in range(3):
        j, k = (i+1) % 3, (i+2) % 3
        one = (count == 1) & (midpoint[:, i] >= 0)
        qa, qb, qc = faces[one][:, [i, j, k]].T
        mid = midpoint[one, i]
        children.extend((np.column_stack((qa, mid, qc)), np.column_stack((mid, qb, qc))))

        two = (count == 2) & (midpoint[:, i] < 0)
        qa, qb, qc = faces[two][:, [j, k, i]].T
        ab, bc = midpoint[two][:, [j, k]].T
        children.append(np.column_stack((ab, qb, bc)))
        diagonal = mesh.norm(combined[qa] - combined[bc]) < mesh.norm(combined[ab] - combined[qc])
        for pick, parts in ((diagonal, ((qa, ab, bc), (qa, bc, qc))),
                            (~diagonal, ((qa, ab, qc), (ab, bc, qc)))):
            children.extend(np.column_stack(tri)[pick] for tri in parts)
    refined_faces = np.vstack(children).astype(np.int32)
    refined, _ = mesh.constrain_step(combined, refined_faces, step)
    return refined, refined_faces, len(middle)


def align_existing(source_path, input_path, output_dir, config, *,
                   names=("Original", "C", "D"), suffix="_D", profile_metric=None):
    original, original_faces, _ = mesh.read_stl(source_path)
    start, faces, _ = mesh.read_stl(input_path)
    vertices, topology = start, mesh.Topology(faces, len(start))
    initial_stats = topology.stats()
    h = float(np.median(mesh.norm(start[topology.edges[:, 0]] - start[topology.edges[:, 1]])))
    fitted = []
    protected_bounds = tuple(config.get("protect", {}).values())
    rounding_boxes = rounding_bounds(config)
    for spec in config["creases"]:
        if rounding_boxes and axis_hits_rounding(spec, rounding_boxes):
            fitted.append((spec, None, 0))
            print(spec["name"], "skipped inside preserve_rounding", flush=True)
            continue
        _, planes, _ = ridge(original, original_faces, spec, np.zeros(len(original), bool), original)
        vertices, faces, inserted = split_crease(vertices, faces, spec, planes, h, protected_bounds, rounding_boxes)
        fitted.append((spec, planes, inserted))
        print(spec["name"], "split vertices", inserted, flush=True)
    if mesh.Topology(faces, len(vertices)).stats() != initial_stats:
        raise ValueError("Crease alignment changed mesh topology")
    found = mesh.intersections(vertices, faces, h)
    if found:
        raise ValueError(f"Crease alignment generated {len(found)} intersection pairs")
    output_dir.mkdir(parents=True, exist_ok=True)
    target = output_dir / (source_path.stem + suffix + ".stl")
    mesh.write_stl(target, vertices, faces)
    read_back, read_faces, _ = mesh.read_stl(target)
    if len(read_back) != len(vertices) or mesh.Topology(read_faces, len(read_back)).stats() != initial_stats:
        raise ValueError("Aligned export failed topology round trip")
    def standard_width(v, f, spec, model):
        return profile(v, f, spec, model)[2]

    metric = profile_metric or standard_width
    rows = [{"crease": spec["name"], "inserted_vertices": inserted,
             names[1]: metric(start, topology.faces, spec, planes) if planes is not None else None,
             names[2]: metric(vertices, faces, spec, planes) if planes is not None else None,
             "rounding_axis_blocked": planes is None, "intersection_pairs": len(found)}
            for spec, planes, inserted in fitted]
    mesh.write_csv(output_dir / "alignment.csv", rows)
    alignment_image(output_dir / "alignment.png", config["cameras"][1:3],
                    ((names[0], original, original_faces), (names[1], start, topology.faces),
                     (names[2], vertices, faces)))
    print(target, flush=True)


def alignment_image(path, cameras, variants):
    from PIL import Image, ImageDraw, ImageFont

    image = Image.new("RGB", (430*len(variants), (390+30)*len(cameras)+42), "#171c23")
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default(size=18)
    for j, (label, v, f) in enumerate(variants):
        draw.text((j*430+12, 9), label, font=font, fill="#e0e9ef")
        for i, camera in enumerate(cameras):
            y = 40+i*420
            image.paste(mesh.render(v, f, camera, (430, 390)), (j*430, y))
            draw.text((j*430+12, y+394), camera["label"], font=font, fill="#e0e9ef")
    image.save(path)


def benchmark(path):
    clean, rounded, faces = mesh.synthetic_cube()
    spec = {
        "origin_x": [1, 0], "origin_y": [1, 0], "run": [-0.78, 0.78],
        "flanks": [[[-0.10, -0.60], [0.07, -0.21]], [[-0.60, -0.10], [-0.21, 0.07]]],
        "region": [[-0.50, -0.50], [0.10, 0.10]], "band": 0.30, "max_move": 0.11,
    }
    shift, _, fit = ridge(rounded, faces, spec, np.zeros(len(clean), bool), rounded)
    recovered, _ = mesh.constrain_step(rounded, faces, shift)
    edge = (clean[:, 0] > 0.999) & (clean[:, 1] > 0.999) & (np.abs(clean[:, 2]) < 0.52)
    rows = []
    for name, vertices in [("rounded_noisy", rounded), ("two_flank_fit", recovered)]:
        error = mesh.norm(vertices[edge, :2] - clean[edge, :2])
        rows.append({"variant": name, "edge_samples": int(edge.sum()),
                     "edge_position_rms": float(np.sqrt(np.mean(error ** 2))), **fit})
    assert rows[1]["edge_position_rms"] < 0.55 * rows[0]["edge_position_rms"]
    mesh.write_csv(path, rows)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--input", type=Path)
    cli.add_argument("--output", default=Path("results/refined"), type=Path)
    cli.add_argument("--settings", default=Path("refine_settings.json"), type=Path)
    cli.add_argument("--baseline-settings", default=Path("settings.json"), type=Path)
    cli.add_argument("--only-creases", action="store_true")
    cli.add_argument("--benchmark", action="store_true")
    cli.add_argument("--align-existing", type=Path, help="Align triangles to the fitted crease on an exported C STL")
    args = cli.parse_args()
    if args.benchmark:
        benchmark(args.output / "benchmark.csv")
        return
    if args.input is None:
        cli.error("Specify an input STL")
    if args.output.resolve() == args.input.resolve().parent:
        cli.error("Use a separate output directory")
    start = perf_counter()
    config = json.loads(args.settings.read_text(encoding="utf-8"))[args.input.name]
    baseline_settings = json.loads(args.baseline_settings.read_text(encoding="utf-8"))[args.input.name]
    if args.align_existing:
        align_existing(args.input, args.align_existing, args.output,
                       {**config, "protect": baseline_settings.get("protect", {})})
        return
    args.output.mkdir(parents=True, exist_ok=True)
    source, f_original, _ = mesh.read_stl(args.input)
    topology = mesh.Topology(f_original, len(source))
    h = float(np.median(mesh.norm(source[topology.edges[:, 0]] - source[topology.edges[:, 1]])))
    v, f = mesh.close_tiny_hole(source, f_original, topology, h)
    topology = mesh.Topology(f, len(v))
    stats = topology.stats()
    if any(stats[name] for name in ("boundary_edges", "nonmanifold_edges", "nonmanifold_vertices", "inconsistent_edges")):
        raise ValueError(f"Unsafe topology: {stats}")
    pinned = np.zeros(len(v), bool)
    for box in baseline_settings["protect"].values():
        pinned |= mesh.inside(v, box)
    if len(f) != len(f_original):
        pinned[np.unique(f[len(f_original):])] = True
    hard = pinned.copy()
    i, j = topology.edges.T
    pinned[i[hard[j]]] = True
    pinned[j[hard[i]]] = True
    relief = mesh.inside(v, baseline_settings["rois"]["small_relief"]["bounds"])
    base, _, _, _ = mesh.denoise(v, f, topology, h, pinned, 0.65 * h)
    print("Baseline computed", flush=True)
    correction = np.zeros_like(v)
    if not args.only_creases:
        correction = fit_quadrics(base, f, topology, h, pinned, relief)
        print("Curvature-aware patch fit computed", flush=True)
    smooth, folds = mesh.constrain_step(v, f, base + correction - v)
    proposed = smooth.copy()
    diagnostics = []
    for spec in config["creases"]:
        try:
            shift, model, fit = ridge(smooth, f, spec, pinned, v)
            candidate, pinned_folds = mesh.constrain_step(v, f, proposed + shift - v)
            before = profile(v, f, spec, model)[2]
            after = profile(candidate, f, spec, model)[2]
            if before is None or after is None or after >= 0.90 * before:
                print(f"{spec['name']}: rejected (profile width {before} -> {after})", flush=True)
                continue
            proposed = candidate
            folds += pinned_folds
            diagnostics.append((spec, model, fit))
            print(f"{spec['name']}: width {before:.4f} -> {after:.4f}", flush=True)
        except ValueError as error:
            print(f"{spec['name']}: {error}", flush=True)

    reference = mesh.intersections(v, f, h)
    result, found, patched = mesh.guard_intersections(v, proposed, f, h, reference)
    if found:
        raise ValueError(f"Intersection QA failed: {len(found)} pairs")
    if not np.array_equal(v[pinned], result[pinned]):
        raise ValueError("Protected vertices moved")
    label = args.input.stem + "_C"
    destination = args.output / (label + ".stl")
    mesh.write_stl(destination, result, f)
    edited, edited_faces, declared = mesh.read_stl(destination)
    _, normal, area = mesh.geometry(edited, edited_faces)
    original_normals = mesh.geometry(v, f)[1]
    if (mesh.Topology(edited_faces, len(edited)).stats() != stats or len(edited) != len(v)
            or (area <= 0).any() or (mesh.dot(normal, original_normals) <= 0).any()
            or (mesh.dot(normal, declared) < 0.999).any()):
        raise ValueError("Export QA failed")
    variants = [("Original", v), ("A", base), ("C", result)]
    rows = []
    for name, model in variants:
        displacement = mesh.norm(model - v)
        row = {
            "variant": name, **stats, "intersection_pairs_C": len(found),
            "move_p95": float(np.percentile(displacement, 95)), "move_max": float(displacement.max()),
            "volume_change_percent": 100*(mesh.volume(model, f)/mesh.volume(v, f) - 1),
        }
        row.update(mesh.roi_metrics(v, model, f, baseline_settings["rois"]))
        for spec, planes, fit in diagnostics:
            width = profile(model, f, spec, planes)[2]
            row[f"{spec['name']}_width"] = width
            row.update({f"{spec['name']}_{k}": q for k, q in fit.items()})
        if name == "C":
            row.update(fold_guard_pinned=folds, intersection_guard_pinned=patched,
                       seconds=round(perf_counter() - start, 2), peak_mib=mesh.peak_mib())
        rows.append(row)
    mesh.write_csv(args.output / "report.csv", rows)
    for spec, planes, _ in diagnostics:
        curves = [(name, profile(model, f, spec, planes)) for name, model in variants]
        profile_image(args.output / (spec["name"] + ".png"), curves, spec)
    section_report(args.output / "sections.csv", diagnostics, variants, f)
    cameras = config.get("cameras", baseline_settings["cameras"])
    mesh.save_sheets(args.output, f_original, [(name, model[:len(source)]) for name, model in variants], cameras)
    print(destination, flush=True)


def section_report(path, diagnostics, variants, faces):
    rows = []
    cuts = np.linspace(-0.72, 0.72, 5)
    for spec, planes, _ in diagnostics:
        lo, hi = spec["run"]
        for start, end in zip(cuts[:-1], cuts[1:]):
            row = {"crease": spec["name"], "start": lo + (hi-lo)*(start+1)/2, "end": lo + (hi-lo)*(end+1)/2}
            for name, model in variants:
                row[name] = profile(model, faces, spec, planes, (start, end), min_samples=6)[2]
            rows.append(row)
    if rows:
        mesh.write_csv(path, rows)


if __name__ == "__main__":
    main()
