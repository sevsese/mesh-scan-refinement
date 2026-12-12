"""Automatic crease detection, two-flank reconstruction and protected fairing."""

import argparse
import json
from itertools import chain
from pathlib import Path
from time import perf_counter

import numpy as np

import curve_tracks
import reconstruct as mesh
import refine


DEFAULT_WEIGHTS = Path(__file__).resolve().parent / "weights" / "crease_weights.npz"


def measure(v, f, top, h, pinned):
    baseline, guide, broad, _ = mesh.denoise(v, f, top, h, pinned, 0.65*h)
    votes = mesh.reconstruction_field(baseline, top, guide, broad, h, pinned, pinned, votes_only=True)
    return baseline, votes


def sheet(rng, index, held_out):
    n, m = 42, 48
    x, t = np.meshgrid(np.linspace(-1, 1, n), np.linspace(-1.13, 1.13, m), indexing="ij")
    x += rng.uniform(-0.011, 0.011, x.shape)
    t += rng.uniform(-0.011, 0.011, t.shape)
    bending = rng.uniform(-0.30, 0.30)
    if held_out:
        curve = bending * np.sin(1.8*t) + rng.uniform(-0.11, 0.11)*t*t
    else:
        curve = bending*t*t + rng.uniform(-0.22, 0.22)*t
    drift = rng.uniform(-0.10, 0.10)
    camber = rng.uniform(-0.14, 0.14)
    z0 = drift*t + camber*t*t
    offset = x - curve
    slope = rng.uniform(0.52, 1.24) * (1 if index % 2 else -1)
    radius = rng.uniform(0.062, 0.155)
    feature = index % 5 < 3
    crown = rng.uniform(-0.12, 0.12) * offset * offset
    if feature:
        exact = z0 + slope*np.abs(offset) + crown
        sampled = z0 + slope*np.sqrt(offset**2 + radius**2) + crown
    else:
        frequency = rng.uniform(3.0, 8.0) if index % 2 else rng.uniform(1.0, 3.8)
        exact = sampled = z0 + slope/frequency*np.cos(frequency*offset) + crown
    noise = rng.normal(0, rng.uniform(0.002, 0.016), x.shape)
    noise += rng.uniform(0.001, 0.009) * np.sin(x*22 + t*32)
    clean = np.stack((x, t, exact), axis=-1).reshape(-1, 3).astype(np.float32)
    observed = clean.copy()
    observed[:, 2] = (sampled + noise).ravel()
    ids = np.arange(n*m, dtype=np.int32).reshape(n, m)
    q = np.stack((ids[:-1, :-1], ids[1:, :-1], ids[1:, 1:], ids[:-1, 1:]), axis=-1).reshape(-1, 4)
    faces = np.vstack((q[:, [0, 1, 2]], q[:, [0, 2, 3]]))
    def reference(points):
        order = np.argsort(t[n//2])
        xx = np.interp(points[:, 1], t[n//2][order], curve[n//2][order])
        zz = drift*points[:, 1] + camber*points[:, 1]**2
        return np.hypot(points[:, 0] - xx, points[:, 2] - zz)

    return clean, observed, faces, feature, reference


def examples(count, seed, held_out):
    rng = np.random.default_rng(seed)
    rows, labels = [], []
    for index in range(count):
        _, v, f, has_edge, reference = sheet(rng, index, held_out)
        top = mesh.Topology(f, len(v))
        h = float(np.median(mesh.norm(v[top.edges[:, 0]] - v[top.edges[:, 1]])))
        pinned = np.zeros(len(v), bool)
        pinned[top.unsafe] = True
        _, votes = measure(v, f, top, h, pinned)
        central = np.abs(votes[:, 1]) < 0.88
        votes = votes[central]
        rows.append(votes[:, 15:])
        labels.append((reference(votes[:, :3]) < 1.30*h) & has_edge)
    return np.vstack(rows), np.concatenate(labels)


def sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(x, -35, 35)))


def train(output):
    output.mkdir(parents=True, exist_ok=True)
    x, y = examples(45, 731, False)
    test, truth = examples(15, 819, True)
    if min(y.sum(), (~y).sum()) < 25 or min(truth.sum(), (~truth).sum()) < 10:
        raise ValueError("Insufficient synthetic support for learning")
    center, scale = x.mean(axis=0), x.std(axis=0) + 1e-4
    x = np.clip((x - center)/scale, -6, 6).astype(np.float32)
    rng = np.random.default_rng(45)
    w = rng.normal(0, 0.24, (x.shape[1], 24)).astype(np.float32)
    bias = np.zeros(24, np.float32)
    o = rng.normal(0, 0.17, 24).astype(np.float32)
    intercept = np.zeros(1, np.float32)
    positive, negative = np.flatnonzero(y), np.flatnonzero(~y)
    for step in range(1250):
        ids = np.r_[rng.choice(positive, 128), rng.choice(negative, 128)]
        hidden = np.tanh(x[ids] @ w + bias)
        error = (sigmoid(hidden @ o + intercept) - y[ids]) / len(ids)
        back = error[:, None] * o * (1 - hidden*hidden)
        learning_rate = 0.045 if step < 900 else 0.018
        w -= learning_rate*(x[ids].T @ back + (0.002*w))
        bias -= learning_rate*back.sum(axis=0)
        o -= learning_rate*(hidden.T @ error + 0.002*o)
        intercept -= learning_rate*error.sum()
    weights = {"center": center, "scale": scale, "w": w, "bias": bias, "o": o, "intercept": intercept}
    np.savez_compressed(output / "crease_weights.npz", **weights)
    p = predict(test, weights)
    geo = geometry_score(test)
    rows = []
    for method, score in [("geometric", geo), ("mlp", p)]:
        for target in (0.50, 0.65, 0.80):
            predicted = score >= target
            tp, fp, fn = int((predicted & truth).sum()), int((predicted & ~truth).sum()), int((~predicted & truth).sum())
            rows.append({"method": method, "threshold": target, "train_patches": 45, "held_out_patches": 15,
                         "train_votes": len(y), "test_votes": len(truth), "positive_train": int(y.sum()),
                         "positive_test": int(truth.sum()), "true_positives": tp, "false_positives": fp,
                         "precision": tp/max(tp+fp, 1), "recall": tp/max(tp+fn, 1)})
    mesh.write_csv(output / "classifier_holdout.csv", rows)
    print(json.dumps(rows, ensure_ascii=False, indent=2), flush=True)


def predict(x, weights):
    scaled = np.clip((x - weights["center"])/weights["scale"], -6, 6)
    return sigmoid(np.tanh(scaled @ weights["w"] + weights["bias"]) @ weights["o"] + weights["intercept"])


def geometry_score(features):
    return np.sqrt(np.clip((features[:, 0] - 0.3)/0.5, 0, 1)
                   * np.clip((features[:, 1] - 0.75)/0.21, 0, 1))


def benchmark(output, weights, **options):
    clean, noisy, f = mesh.synthetic_cube()
    edge_mask = (np.abs(clean) > .999).sum(axis=1) == 2
    endpoint_axes = np.abs(clean[edge_mask]) > .999
    rows = []
    variants = [("CAD", clean)]
    for name, result, specs in benchmark_variants(noisy, f, weights, max_lines=14, **options):
        variants.append((name, result))
        error = mesh.norm((result[edge_mask]-clean[edge_mask])*endpoint_axes)
        outside = np.maximum(np.abs(result)-1, 0)
        surface = np.where(np.any(outside > 0, axis=1), mesh.norm(outside), 1-np.max(np.abs(result), axis=1))
        rows.append({"method": name, "lines": len(specs), "edge_rms": float(np.sqrt(np.mean(error**2))),
                     "surface_rms": float(np.sqrt(np.mean(surface**2)))})
    if rows[-1]["lines"] == 0 or rows[-1]["edge_rms"] >= rows[1]["edge_rms"]:
        raise ValueError("The synthetic reconstruction did not improve on the baseline")
    mesh.write_csv(output / "cube_reconstruction.csv", rows)
    line_views(output / "cube.png", f, variants, [
        {"label": "Cube", "center": [0, 0, 0], "direction": [1, -1, 0.8], "span": 3.55},
        {"label": "Outer edge", "center": [1, -1, 0], "direction": [0.85, -1, 0.47], "span": 0.76},
    ])


def line_groups(votes, confidence, h, *, seed_limit=370, group_limit=22, min_length=17):
    """Find contiguous, approximately linear runs with a stable pair of flank normals."""
    keep = confidence >= 0.20
    if keep.sum() < 15:
        return []
    ids = np.flatnonzero(keep)
    points, first, second = np.split(votes[ids, :9], 3, axis=1)
    weight = confidence[ids]
    tangent = mesh.unit(np.cross(first, second))
    rng = np.random.default_rng(64)
    seeds = rng.choice(len(points), min(seed_limit, len(points)), replace=False, p=weight/weight.sum())
    proposals = []
    for seed in seeds:
        relative = points - points[seed]
        direct = (np.minimum(first @ first[seed], second @ second[seed]) > .90)
        swapped = (np.minimum(first @ second[seed], second @ first[seed]) > .90)
        orientation = np.abs(tangent @ tangent[seed]) > .88
        which = np.flatnonzero((direct | swapped) & orientation)
        if len(which) < 15:
            continue
        along = relative[which] @ tangent[seed]
        across = mesh.norm(relative[which] - along[:, None]*tangent[seed])
        nearby = which[(np.abs(along) < 24*h) & (across < 3.5*h)]
        if len(nearby) < 10:
            continue
        center = np.average(points[nearby], axis=0, weights=weight[nearby])
        q = points[nearby] - center
        covariance = (q * weight[nearby, None]).T @ q
        values, vectors = np.linalg.eigh(covariance)
        direction = vectors[:, -1]
        if values[-1] < 6*values[-2] or abs(direction @ tangent[seed]) < .92:
            continue
        shifted = points[which] - center
        along = shifted @ direction
        across = mesh.norm(shifted - along[:, None]*direction)
        band = (across < 1.35*h) & (np.abs(tangent[which] @ direction) > .88)
        order = np.argsort(along[band])
        run, along = which[band][order], along[band][order]
        seams = np.r_[0, np.flatnonzero(np.diff(along) > 4.2*h)+1, len(along)]
        for a, b in zip(seams[:-1], seams[1:]):
            if b-a < 15 or along[b-1] - along[a] < min_length*h:
                continue
            selected = run[a:b]
            score = (along[b-1] - along[a]) * np.sqrt(np.sum(weight[selected]))
            proposals.append((float(score), ids[selected], first[seed]))
    proposals.sort(key=lambda item: item[0], reverse=True)
    seen = np.zeros(len(votes), bool)
    result = []
    for score, group, n in proposals:
        if seen[group].mean() > 0.36:
            continue
        seen[group] = True
        result.append((score, group, n))
        if len(result) == group_limit:
            break
    return result


def groove_groups(votes, confidence, h):
    """Reserve local candidate searches for concave sections across the part."""
    point, first, second, flank_a, flank_b = np.split(votes[:, :15], 5, axis=1)
    separation = (mesh.dot(flank_b-flank_a, first) > .5*h) & (mesh.dot(flank_a-flank_b, second) > .5*h)
    original_ids = np.flatnonzero(separation & (confidence >= .20))
    if len(original_ids) < 25:
        return
    points = point[original_ids]
    _, _, axis = np.linalg.svd(points - points.mean(axis=0), full_matrices=False)
    local = (points - points.min(axis=0)) @ axis.T
    tile = 74*h
    cells = np.floor(local/tile).astype(np.int32)
    keys, counts = np.unique(cells, axis=0, return_counts=True)
    windows = []
    for key in keys[counts >= 24]:
        lower, upper = key*tile - 10*h, (key+1)*tile + 10*h
        region = original_ids[mesh.inside(local, (lower, upper))]
        groups = line_groups(votes[region], confidence[region], h, seed_limit=88, group_limit=4, min_length=13)
        windows.append([(weight, region[indices], normal) for weight, indices, normal in groups])
    seen = np.zeros(len(votes), bool)
    inspected = 0
    # Take each window's strongest proposal before spending a second slot there.
    for rank in range(4):
        candidates = [window[rank] for window in windows if len(window) > rank]
        for score, group, normal in sorted(candidates, key=lambda row: row[0], reverse=True):
            if seen[group].mean() >= .42:
                continue
            seen[group] = True
            yield score, group, normal
            inspected += 1
            if inspected == 56:
                return


class NonlinearRun(ValueError):
    """Vote positions lack a single straight support axis at this scale."""


def propose(votes, group, normal, h, index):
    point, a, b, pa, pb = np.split(votes[group, :15], 5, axis=1)
    swap = (b @ normal) > (a @ normal)
    a, b = np.where(swap[:, None], b, a), np.where(swap[:, None], a, b)
    pa, pb = np.where(swap[:, None], pb, pa), np.where(swap[:, None], pa, pb)
    center = np.median(point, axis=0)
    _, _, basis = np.linalg.svd(point - center, full_matrices=False)
    z = basis[0]
    distance = mesh.norm((point - center) - ((point - center) @ z)[:, None]*z)
    if np.median(distance) > 0.73*h:
        raise NonlinearRun("Curved or dispersed line")
    n1 = mesh.unit(np.mean(a, axis=0))
    n2 = mesh.unit(np.mean(b, axis=0))
    angle = np.degrees(np.arccos(np.clip(n1 @ n2, -1, 1)))
    if not 56 < angle < 126:
        raise ValueError("Insufficient angular separation for this reconstruction")
    bis = mesh.unit(n1+n2 - ((n1+n2) @ z)*z)
    transverse = mesh.unit(n1-n2 - ((n1-n2) @ z)*z - ((n1-n2) @ bis)*bis)
    axes = np.vstack(((bis+transverse)/np.sqrt(2), (bis-transverse)/np.sqrt(2), z))
    center_xy = (axes @ center)[:2]
    p_xy = [(points @ axes.T)[:, :2] - center_xy for points in (pa, pb)]
    signs = np.stack((mesh.dot(pb-pa, a), mesh.dot(pa-pb, b)), axis=1)
    inside = (signs > 0.5*h).all(axis=1)
    outside = (signs < -0.5*h).all(axis=1)
    if max(inside.mean(), outside.mean()) < 0.76:
        raise ValueError("Uncertain concave/convex assignment")
    boxes = []
    for k, sample in enumerate(p_xy):
        low, high = np.quantile(sample, [0.16, 0.84], axis=0)
        if (high-low).max() > 5.8*h:
            raise ValueError("Unstable flank location")
        margin = np.array([0.95, 1.60])*h
        if k:
            margin = margin[::-1]
        boxes.append(np.stack((low-margin, high+margin)).tolist())
    ends = np.quantile(point @ z, [0.045, 0.955]) + np.array([-0.35, 0.35])*h
    all_xy = np.vstack(p_xy)
    lower = np.maximum(np.minimum(0, np.quantile(all_xy, 0.10, axis=0)) - 2*h, -9*h)
    upper = np.minimum(np.maximum(0, np.quantile(all_xy, 0.90, axis=0)) + 2*h, 9*h)
    return {"name": f"crease_{index:02d}", "axes": axes.astype(float).tolist(), "run": ends.tolist(),
            "origin_x": [float(center_xy[0]), 0], "origin_y": [float(center_xy[1]), 0],
            "flanks": boxes, "region": np.vstack((lower, upper)).tolist(), "band": 5.8*h,
            "max_move": 1.75*h, "concave": bool(inside.mean() > outside.mean()),
            "residual_scale": h/.05, "min_bin": 5}


def width(vertices, faces, spec, model):
    positions, angles, _ = refine.profile(vertices, faces, spec, model, min_samples=7)
    return adaptive_width(positions, angles, spec, model)


def adaptive_width(positions, angles, spec, model):
    """Measure the supported 18–82% transition in an already binned profile."""
    if len(angles) < 12:
        return None
    a, b = model
    angle = np.degrees(np.arctan2([1-a[1], 1-b[1]], [1+a[1], 1+b[1]]))
    if spec.get("concave", False):
        angle = 90 - angle[::-1]
    cuts = angle[0] + (angle[1] - angle[0])*np.array([0.18, .82])
    first = angles[positions < -spec["band"]*.42]
    last = angles[positions > spec["band"]*.42]
    if not len(first) or not len(last) or np.median(first) > cuts[0] or np.median(last) < cuts[1]:
        return None
    a = np.maximum.accumulate(angles)
    return float(np.diff(np.interp(cuts, a, positions))[0])


def source_turn_profile(points, normals, spec, model, h, *, sections=3, detail=False):
    """Measure how much of the flank-to-flank turn is resolved within ±2 mesh spacings.

    Inputs are original face centers and normals from the candidate's region.
    Compare signed angles in the fitted cross section so convex and concave runs
    have the same increasing normalized turn. Never measure the corrected mesh here.
    """
    x, y, t = refine.frame(points, spec)
    normal = normals @ np.asarray(spec["axes"]).T
    u, w = (y - x) * np.sqrt(0.5), (x + y) * np.sqrt(0.5)
    a, b = model
    position = refine.crossing(u, t, a, b) / h
    design = refine.patch_design(u, t)
    if spec["concave"]:
        left, right = b, a
        target = np.maximum(design @ a, design @ b)
    else:
        left, right = a, b
        target = np.minimum(design @ a, design @ b)
    # Match the existing profile check's depth and normal windows to exclude
    # back-facing samples and points far from the fitted flanks.
    outward = normal[:, 0] + normal[:, 1]
    keep = (outward > 0.55) & (np.abs(target - w) < 2.5 * spec["max_move"])
    angle = np.arctan2(normal[:, 0] - normal[:, 1], outward)
    left_angle = np.arctan(left[1] + t * left[3])
    right_angle = np.arctan(right[1] + t * right[3])
    fraction = (angle - left_angle) / (right_angle - left_angle)

    # Each window spans one mesh spacing. A sharp line should already approach
    # its two flank normals here in every well-sampled part of the central run.
    negative = keep & (np.abs(position + 2.0) <= 0.5)
    positive = keep & (np.abs(position - 2.0) <= 0.5)
    fractions = []
    bounds = np.linspace(-0.8, 0.8, sections+1)
    sampled = []
    for lo, hi in zip(bounds[:-1], bounds[1:]):
        section = (t >= lo) & (t < hi)
        first, last = fraction[negative & section], fraction[positive & section]
        if min(len(first), len(last)) >= 5:
            ends = np.clip([np.median(first), np.median(last)], 0, 1)
            fractions.append(float(ends[1] - ends[0]))
            sampled.append(fractions[-1])
        else:
            sampled.append(-np.inf)
    profile = {"source_turn_sections": len(fractions),
               "source_turn_fraction_min": min(fractions) if fractions else None,
               "source_turn_fraction_median": float(np.median(fractions)) if fractions else None}
    if detail:
        profile["sampled_turn"] = sampled
    return profile


def check_localized_turn(profile):
    if profile["source_turn_sections"] < 3:
        raise ValueError("Insufficient source profile support for a localized crease")
    if profile["source_turn_fraction_min"] < .80:
        raise ValueError("Source normal turn is too broad for a localized crease")


def supported_interval(turns, run, h):
    """Trim a candidate to its longest contiguous, strongly supported interval."""
    cuts = np.linspace(-.8, .8, len(turns)+1)
    boundaries = np.flatnonzero(np.diff(np.r_[False, np.asarray(turns) >= .80, False]))
    spans = list(zip(boundaries[::2], boundaries[1::2]))
    if not spans:
        return None
    left, right = max(spans, key=lambda span: span[1]-span[0])
    lo, hi = run
    length = (cuts[right]-cuts[left])*(hi-lo)/2
    if right-left < 3 or length < 18*h:
        return None
    return (lo + (cuts[[left, right]]+1)*(hi-lo)/2).tolist()


def check_straight_recovery(profile, fit, spec, h):
    if (spec["concave"] or profile["source_turn_sections"] < 3 or profile["source_turn_fraction_min"] < .60
            or profile["source_turn_fraction_median"] < .62
            or spec["run"][1]-spec["run"][0] < 24*h
            or max(fit["face_fit_mad"], fit["side_fit_mad"]) > .18*h):
        raise ValueError("Straight recovery lacks consistent source and flank support")


def curve_groups(votes, confidence, h, sample):
    """Propose extra ordinary crease regions after checking a bent run as a whole."""
    candidates = []
    examined = 0
    for group in curve_tracks.connected_runs(votes, confidence, h):
        pending = [group]
        while pending and examined < 64:
            examined += 1
            part = pending.pop()
            points = votes[part, :3]
            direction = np.linalg.svd(points - points.mean(axis=0), full_matrices=False)[2][0]
            along = points @ direction
            start, end = np.quantile(along, [.01, .99])
            length = end - start
            if length < 13*h or len(part) < 25:
                continue
            normal = votes[part[np.argmax(confidence[part])], 3:6]
            try:
                propose(votes, part, normal, h, 0)
            except NonlinearRun:
                if length < 25*h:
                    continue
                try:
                    flat, centers, normals = curve_tracks.straightened_samples(votes[part], sample, h)
                    spec = propose(flat, np.arange(len(flat)), normal, h, 0)
                    model, _ = refine.fit_flanks(centers, normals, spec)
                    region = in_region(centers, spec)
                    turn = source_turn_profile(centers[region], normals[region], spec, model, h)
                    check_localized_turn(turn)
                except ValueError:
                    continue
                # Preserve a little overlap for flank fitting at the seam.
                mid = (start + end)/2
                pending.extend((part[along < mid + 1.5*h], part[along > mid - 1.5*h]))
                continue
            except ValueError:
                continue
            candidates.append((length * np.sqrt(confidence[part].sum()), part, normal))
    candidates.sort(key=lambda item: item[0], reverse=True)
    yield from candidates[:22]


def reconstruction(v, baseline, faces, votes, score, h, pinned, keep_lines, *,
                   require_localized_turn=False, rounding_boxes=(), accepted_profiles=None, follow_curves=False,
                   adaptive_curves=False, find_grooves=False):
    sample = mesh.geometry(v, faces)[:2]
    proposal = baseline.copy()
    chosen = np.zeros(len(v), bool)
    specs, rows = [], []
    straight = line_groups(votes, score, h)
    recoverable = []
    straight_candidates = ((index, group, normal, "straight")
                           for index, (_, group, normal) in enumerate(straight))
    connected = curve_groups(votes, score, h, sample) if follow_curves else ()
    connected_candidates = ((index, group, normal, "connected")
                            for index, (_, group, normal) in enumerate(connected, len(straight)))
    primary = (chain(connected_candidates, straight_candidates) if adaptive_curves
               else chain(straight_candidates, connected_candidates))
    recovery = ((index, group, normal, "straight_recovery") for index, group, normal in recoverable)
    grooves = groove_groups(votes, score, h) if find_grooves else ()
    grooves = ((index, group, normal, "groove_local")
               for index, (_, group, normal) in enumerate(grooves, 2*len(straight)+22))
    for index, group, normal, kind in chain(primary, recovery, grooves):
        restore = kind == "straight_recovery"
        groove = kind == "groove_local"
        row = {"line": index+1, "votes": len(group), "confidence_median": float(np.median(score[group]))}
        if follow_curves:
            row["proposal_source"] = kind
        try:
            spec = propose(votes, group, normal, h, index+1)
            if groove and not spec["concave"]:
                raise ValueError("The local flanks do not confirm a groove")
            if rounding_boxes and refine.axis_hits_rounding(spec, rounding_boxes):
                row["rounding_axis_blocked"] = True
                raise ValueError("Crease axis intersects a preserve_rounding box")
            fixed = pinned
            if (restore or groove) and chosen.any():
                fixed = pinned.copy()
                fixed[faces[np.any(chosen[faces], axis=1)]] = True
            delta, model, fit = refine.ridge(baseline, faces, spec, fixed, v, sample=sample)
            row.update(fit)
            affected = mesh.norm(delta) > .035*h
            if affected.sum() < 25 or np.count_nonzero(chosen & affected) > affected.sum()*.28:
                raise ValueError("Insufficient or duplicate coverage")
            region = in_region(sample[0], spec)
            if require_localized_turn or follow_curves:
                turn = source_turn_profile(sample[0][region], sample[1][region], spec, model, h)
                row.update(turn)
                if restore:
                    check_straight_recovery(turn, fit, spec, h)
                else:
                    try:
                        check_localized_turn(turn)
                    except ValueError:
                        if adaptive_curves and kind == "straight":
                            recoverable.append((len(straight)+22+index, group, normal))
                        if not adaptive_curves or kind not in ("connected", "groove_local"):
                            raise
                        detail = source_turn_profile(sample[0][region], sample[1][region], spec, model, h,
                                                     sections=6, detail=True)
                        interval = supported_interval(detail["sampled_turn"], spec["run"], h)
                        if interval is None:
                            raise
                        spec["run"] = interval
                        if rounding_boxes and refine.axis_hits_rounding(spec, rounding_boxes):
                            raise ValueError("Trimmed curve intersects a preserve_rounding box")
                        delta, model, fit = refine.ridge(baseline, faces, spec, fixed, v, sample=sample)
                        affected = mesh.norm(delta) > .035*h
                        if affected.sum() < 25 or np.count_nonzero(chosen & affected) > affected.sum()*.28:
                            raise ValueError("Insufficient or duplicate trimmed curve coverage")
                        region = in_region(sample[0], spec)
                        refined = source_turn_profile(sample[0][region], sample[1][region], spec, model, h)
                        check_localized_turn(refined)
                        row.update(fit, **refined, proposal_source="groove_trimmed" if groove else "connected_trimmed")
            strength = .67 if restore else .91
            candidate, folds = mesh.constrain_step(v, faces, proposal + strength*delta - v)
            sample_faces = faces[region]
            before = width(baseline, sample_faces, spec, model)
            after = width(candidate, sample_faces, spec, model)
            row.update(width_before=before, width_after=after, fold_guard_pinned=folds,
                       length=spec["run"][1]-spec["run"][0], concave=spec["concave"])
            required_gain = .80 if restore else .93
            if before is None or after is None or after >= required_gain*before:
                raise ValueError("Profile does not confirm sharpening")
            row["status"] = "ACCEPTED"
            proposal = candidate
            chosen |= affected
            specs.append(spec)
            if accepted_profiles is not None:
                accepted_profiles.append((spec, model, sample_faces, row))
        except ValueError as error:
            row["status"] = str(error)
        rows.append(row)
        if len(specs) >= keep_lines:
            break
    return proposal, chosen, specs, rows


def in_region(points, spec):
    nearby = np.flatnonzero(mesh.inside(points, refine.crease_bounds(spec, [spec["region"]])))
    x, y, t = refine.frame(points[nearby], spec)
    lo, hi = spec["region"]
    keep = np.zeros(len(points), bool)
    keep[nearby] = (np.abs(t) < 1) & (x > lo[0]) & (x < hi[0]) & (y > lo[1]) & (y < hi[1])
    return keep


def isolated(v, faces, spec):
    center, _, _ = mesh.geometry(v, faces)
    return faces[in_region(center, spec)]


def pinned_vertices(v, faces, source_faces, top, config):
    protected = np.zeros(len(v), bool)
    protected[top.unsafe] = True
    for bounds in config.get("protect", {}).values():
        protected |= mesh.inside(v, bounds)
    if len(faces) != len(source_faces):
        protected[np.unique(faces[len(source_faces):])] = True
    a, b = top.edges.T
    pinned = protected.copy()
    pinned[a[protected[b]]] = True
    pinned[b[protected[a]]] = True
    return pinned


def reconstructed_variants(v, faces, top, h, pinned, base, votes, weights, *, compare,
                           max_lines, relief, max_displacement=None, require_localized_turn=False, rounding_boxes=(),
                           follow_curves=False, adaptive_curves=False, find_grooves=False):
    features = votes[:, 15:]
    geometric = geometry_score(features)
    probability = predict(features, weights)
    # The learned score ranks geometric hypotheses. Vertex motion uses the same fitter.
    learned = geometric * (0.35 + 0.65*probability)
    methods = [("Geometry", geometric), ("Hybrid", learned)] if compare else [("Hybrid", learned)]
    reference_contacts = mesh.intersections(v, faces, h)
    a, b = top.edges.T
    preserve = np.zeros(len(v), bool)
    for box in rounding_boxes:
        preserve |= mesh.inside(v, box)
    fixed_for_sharpening = pinned | preserve
    for name, confidence in methods:
        profiles = []
        result, used, specs, lines = reconstruction(v, base, faces, votes, confidence, h, fixed_for_sharpening,
                                                   max_lines, require_localized_turn=require_localized_turn,
                                                   rounding_boxes=rounding_boxes, accepted_profiles=profiles,
                                                   follow_curves=follow_curves, adaptive_curves=adaptive_curves,
                                                   find_grooves=find_grooves)
        edge_mask = fixed_for_sharpening | used
        edge_mask[a[used[b]]] = True
        edge_mask[b[used[a]]] = True
        smooth = refine.fit_quadrics(result, faces, top, h, edge_mask, relief)
        displacement = result + smooth - v
        # A local fold guard may already have reverted an earlier proposal.
        # Start rounded regions from A again before applying the global safeguards.
        displacement[preserve] = base[preserve] - v[preserve]
        capped = 0
        if max_displacement is not None:
            scale = max_displacement / np.maximum(mesh.norm(displacement), 1e-20)
            capped = int(np.count_nonzero(scale[preserve] < 1))
            displacement *= np.minimum(1, scale)[:, None]
        expected = v[preserve] + displacement[preserve]
        candidate, stopped = mesh.constrain_step(v, faces, displacement)
        candidate, contacts, reverted = mesh.guard_intersections(v, candidate, faces, h, reference_contacts)
        if not np.array_equal(candidate[pinned], v[pinned]):
            raise ValueError("Protected vertices moved")
        restored = np.any(candidate[preserve] != expected, axis=1)
        if not np.array_equal(candidate[preserve][restored], v[preserve][restored]):
            raise ValueError("Rounded vertices diverged from the capped baseline and source")
        _, normals, area = mesh.geometry(candidate, faces)
        if (area <= 0).any() or (mesh.dot(normals, mesh.geometry(v, faces)[1]) <= 0).any():
            raise ValueError("Degenerate or reversed triangle")
        stats = {"intersection_pairs": len(contacts), "fold_guard_pinned": stopped,
                 "intersection_guard_pinned": reverted, "probability_above_half": int((probability >= .5).sum()),
                 "rounding_vertices": int(preserve.sum()), "rounding_capped_vertices": capped,
                 "rounding_reverted_vertices": int(restored.sum()),
                 "rounding_blocked_axes": sum(bool(row.get("rounding_axis_blocked")) for row in lines)}
        for spec, model, local_faces, row in profiles:
            final_width = width(candidate, local_faces, spec, model)
            row.update(region=spec["name"], width_after_QA=final_width,
                       confirmed_after_QA=final_width is not None and final_width < .93 * row["width_before"])
        yield name, candidate, specs, lines, stats


def benchmark_variants(vertices, faces, weights, *, max_lines=8, require_localized_turn=False, config=None,
                       follow_curves=False, adaptive_curves=False, find_grooves=False):
    """Yield (method, vertices, accepted crease specs) for an oriented synthetic mesh.

    Vertex correspondence is preserved. Original and A have no detected creases.
    Geometry and Hybrid use the STL pipeline's geometric safeguards. Their specs
    are the regions accepted during reconstruction, before the final safeguards.
    """
    top = mesh.Topology(faces, len(vertices))
    a, b = top.edges.T
    h = float(np.median(mesh.norm(vertices[a] - vertices[b])))
    if not np.isfinite(h) or h <= 0:
        raise ValueError("No positive mesh spacing")
    config = config or {}
    pinned = pinned_vertices(vertices, faces, faces, top, config)
    base, votes = measure(vertices, faces, top, h, pinned)
    yield "Original", vertices, []
    yield "A", base, []
    roi = config.get("rois", {}).get("small_relief", {}).get("bounds")
    relief = mesh.inside(vertices, roi) if roi else np.zeros(len(vertices), bool)
    for name, candidate, specs, _, stats in reconstructed_variants(
        vertices, faces, top, h, pinned, base, votes, weights, compare=True, max_lines=max_lines,
        relief=relief, require_localized_turn=require_localized_turn, rounding_boxes=refine.rounding_bounds(config),
        follow_curves=follow_curves, adaptive_curves=adaptive_curves, find_grooves=find_grooves,
    ):
        if stats["intersection_pairs"]:
            raise ValueError(f"{name} benchmark mesh has nonincident intersections")
        yield name, candidate, specs


def scan(path, args, weights, config):
    rounding_boxes = refine.rounding_bounds(config)
    follow_curves = getattr(args, "follow_curves", False)
    adaptive_curves = getattr(args, "adaptive_curves", False)
    find_grooves = getattr(args, "find_grooves", False)
    require_localized_turn = getattr(args, "require_localized_turn", False) or follow_curves
    output = args.output / path.stem
    output.mkdir(parents=True, exist_ok=True)
    start = perf_counter()
    source_digest = mesh.file_sha256(path)
    original, source_faces, _ = mesh.read_stl(path)
    max_hole_count = getattr(args, "max_hole_count", None)
    if max_hole_count is None:
        max_hole_count = 1
    v, faces, top, h, volume = refine.prepare_hybrid_source(original, source_faces, max_hole_count=max_hole_count)
    repaired_holes = len(v) - len(original)
    topology = top.stats()
    pinned = pinned_vertices(v, faces, source_faces, top, config)
    base, votes = measure(v, faces, top, h, pinned)
    print(f"{path.name}: {len(votes)} local hypotheses", flush=True)
    variants = [("Original", original), ("A", base[:len(original)])]
    summary = []
    roi = config.get("rois", {}).get("small_relief", {}).get("bounds")
    relief = mesh.inside(v, roi) if roi else np.zeros(len(v), bool)
    for name, candidate, specs, lines, stats in reconstructed_variants(
        v, faces, top, h, pinned, base, votes, weights, compare=args.compare,
        max_lines=args.max_lines, relief=relief, max_displacement=args.max_displacement,
        require_localized_turn=require_localized_turn, rounding_boxes=rounding_boxes, follow_curves=follow_curves,
        adaptive_curves=adaptive_curves, find_grooves=find_grooves,
    ):
        print(f"{path.name}, {name}: {len(specs)} reconstructed lines", flush=True)
        filename = output / f"{path.stem}_{name.lower()}.stl"
        stl_digest = None
        if not stats["intersection_pairs"]:
            stl_digest = mesh.write_stl(filename, candidate, faces, expected_topology=topology, checksum=name == "Hybrid")
        displacement = mesh.norm(candidate-v)
        summary.append({"file": path.name, "method": name, "accepted_lines": len(specs),
                        "length_of_accepted_lines": sum(spec["run"][1] - spec["run"][0] for spec in specs),
                        "local_hypotheses": len(votes), "probability_above_half": stats["probability_above_half"],
                        "median_edge": h, "protected_vertices": int(pinned.sum()), "repaired_holes": repaired_holes,
                        "require_localized_turn": require_localized_turn, "follow_curves": follow_curves,
                        "adaptive_curves": adaptive_curves,
                        "find_grooves": find_grooves,
                        "rounding_vertices": stats["rounding_vertices"],
                        "rounding_capped_vertices": stats["rounding_capped_vertices"],
                        "rounding_reverted_vertices": stats["rounding_reverted_vertices"],
                        "rounding_blocked_axes": stats["rounding_blocked_axes"],
                        "displacement_p95": float(np.quantile(displacement, .95)),
                        "displacement_max": float(displacement.max()),
                        "volume_change_percent": 100*(mesh.volume(candidate, faces)/volume-1),
                        "intersection_pairs": stats["intersection_pairs"], "fold_guard_pinned": stats["fold_guard_pinned"],
                        "intersection_guard_pinned": stats["intersection_guard_pinned"],
                        "seconds": round(perf_counter()-start, 2), "peak_mib": mesh.peak_mib(),
                        "output": filename.name if not stats["intersection_pairs"] else "",
                        "qa": "NONINCIDENT_TEST_PASS" if not stats["intersection_pairs"] else "FAIL_INTERSECTIONS"})
        if config.get("rois"):
            summary[-1].update(mesh.roi_metrics(v, candidate, faces, config["rois"]))
        variants.append((name, candidate[:len(original)]))
        confirmed = [row["region"] for row in lines if row.get("confirmed_after_QA")]
        summary[-1]["confirmed_after_QA"] = len(confirmed)
        mesh.write_csv(output / f"{name.lower()}_lines.csv", lines, fields=("line", "votes", "confidence_median"))
        regions = output / f"{name.lower()}_regions.json"
        with mesh.staged_output(regions) as temporary:
            temporary.write_text(json.dumps(specs, ensure_ascii=False, indent=2), encoding="utf-8")
            if name == "Hybrid":
                regions_digest = mesh.file_sha256(temporary)
        if name == "Hybrid":
            record = {"version": 1, "source_sha256": source_digest, "stl_sha256": stl_digest,
                      "regions_sha256": regions_digest, "confirmed_regions": confirmed,
                      "max_displacement": args.max_displacement,
                      "max_hole_count": max_hole_count, "repaired_holes": repaired_holes,
                      "protect": config.get("protect", {}), "preserve_rounding": config.get("preserve_rounding", {})}
            with mesh.staged_output(output / "hybrid_export.json") as temporary:
                temporary.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
        if name == "Hybrid" and specs and args.visualize:
            closeups = line_cameras(specs[:3], h)
            line_views(output / "line_closeups.png", source_faces, variants, closeups)
    mesh.write_csv(output / "report.csv", summary)
    if args.visualize:
        cameras = config.get("cameras", mesh.default_cameras(original))
        mesh.save_sheets(output, source_faces, variants, cameras)
    return summary


def benchmark_profiles(output, weights, **options):
    from benchmark_profiles import profile_cases

    output.mkdir(parents=True, exist_ok=True)
    cameras = [
        {"label": "Oblique", "direction": [0.55, -0.75, 0.75]},
        {"label": "Longitudinal view", "direction": [0.12, -1.0, 0.35]},
    ]
    for camera in cameras:
        camera.update(center=[0.0, 0.0, -0.22], span=1.65)

    rows = []
    for case in profile_cases():
        variants = [("CAD", case.clean)]
        for name, result, specs in benchmark_variants(case.observed, case.faces, weights, **options):
            rows.append({"case": case.name, "method": name, "accepted_lines": len(specs),
                         **case.metrics(result, specs)})
            variants.append((name, result))
        line_views(output / f"{case.name}.png", case.faces, variants, cameras)
    mesh.write_csv(output / "profile_reconstruction.csv", rows)


def benchmark_ring(output, weights, **options):
    from benchmark_ring import marked_variant, ring_case, SEAT

    case = ring_case()
    rows = []
    variants = [("CAD", case.clean)]
    for name, vertices, specs in benchmark_variants(
        case.observed, case.faces, weights, config={"protect": {"seat": SEAT}},
        **options,
    ):
        rows.append({"method": name, "accepted_lines": len(specs), **case.metrics(vertices)})
        variants.append((name, vertices))
    marked, record = marked_variant(case)
    rows.append({"method": "Marked circle", "accepted_lines": int(record["status"] == "ACCEPTED"),
                 **case.metrics(marked)})
    variants.append(("Marked circle", marked))
    mesh.write_csv(output / "ring_reconstruction.csv", rows)
    line_views(output / "ring.png", case.faces, variants, [
        {"label": "Bore and outer fillet", "center": [0, 0, 0], "direction": [0.9, -1.1, 0.9], "span": 2.85},
        {"label": "Top view of the lip", "center": [0.75, 0, 0.33], "direction": [0, 0, 1], "span": 1.3},
    ])


def line_cameras(specs, h):
    result = []
    for spec in specs:
        axes = np.asarray(spec["axes"])
        lo, hi = spec["run"]
        center = axes.T @ np.array([spec["origin_x"][0], spec["origin_y"][0], (lo+hi)/2])
        direction = mesh.unit(axes[0] * .94 + axes[1] * .76 + axes[2] * .12)
        if abs(direction[2]) > .98:
            direction = mesh.unit(direction + np.array([.22, 0, 0]))
        result.append({"label": spec["name"] + ("  |  inner" if spec["concave"] else "  |  outer"),
                       "center": center, "direction": direction,
                       "span": max((hi-lo)*1.4, 32*h)})
    return result


def line_views(path, faces, variants, cameras):
    from PIL import Image, ImageDraw, ImageFont

    width, height = 390, 365
    image = Image.new("RGB", (width*len(variants), (height+29)*len(cameras)+40), "#171c23")
    pen = ImageDraw.Draw(image)
    font = ImageFont.load_default(size=16)
    for j, (title, vertices) in enumerate(variants):
        pen.text((j*width+10, 10), title, fill="#dce7ef", font=font)
        for i, camera in enumerate(cameras):
            y = 40+i*(height+29)
            image.paste(mesh.render(vertices, faces, camera, (width, height)), (j*width, y))
            pen.text((j*width+10, y+height+4), camera["label"], fill="#dce7ef", font=font)
    image.save(path)


def align_saved(source, hybrid, config, *, max_displacement=None, max_hole_count=None):
    target = hybrid.parent / "aligned"
    regions = hybrid.parent / "hybrid_regions.json"
    specs = json.loads(regions.read_text(encoding="utf-8"))
    metadata = hybrid.parent / "hybrid_export.json"
    masks = {key: config.get(key, {}) for key in ("protect", "preserve_rounding")}
    expected_holes = None
    if metadata.exists():
        record = json.loads(metadata.read_text(encoding="utf-8"))
        if record.get("version") != 1 or not record.get("stl_sha256"):
            raise ValueError("No verified hybrid STL recorded for alignment")
        for path, key in ((source, "source_sha256"), (hybrid, "stl_sha256"), (regions, "regions_sha256")):
            if mesh.file_sha256(path) != record[key]:
                raise ValueError(f"{path.name} differs from the verified hybrid export")
        saved_limit = record.get("max_hole_count", 1)
        expected_holes = record.get("repaired_holes")
        if type(saved_limit) is not int or saved_limit < 0:
            raise ValueError("Invalid hole repair limit in hybrid export metadata")
        if ("repaired_holes" in record or "max_hole_count" in record) and (
            type(expected_holes) is not int or not 0 <= expected_holes <= saved_limit
        ):
            raise ValueError("Invalid hole repair count in hybrid export metadata")
        if max_hole_count is not None and max_hole_count != saved_limit:
            raise ValueError("--max-hole-count differs from the verified hybrid export")
        max_hole_count = saved_limit
        previous_cap = record.get("max_displacement")
        if previous_cap is not None:
            if (isinstance(previous_cap, bool) or not isinstance(previous_cap, (int, float))
                    or not np.isfinite(previous_cap) or previous_cap <= 0):
                raise ValueError("Invalid displacement cap in hybrid export metadata")
            max_displacement = previous_cap if max_displacement is None else min(max_displacement, previous_cap)
        confirmed = set(record["confirmed_regions"])
        specs = [spec for spec in specs if spec["name"] in confirmed]
        if not specs:
            raise ValueError("No crease remains confirmed after final mesh checks")
        for key in masks:
            saved = {f"export/{name}": box for name, box in record[key].items()}
            saved.update({f"alignment/{name}": box for name, box in masks[key].items()})
            masks[key] = saved
    if not specs:
        raise ValueError("No accepted creases to align")
    cameras = line_cameras(specs[:2], specs[0]["residual_scale"] * .05)
    refine.align_existing(source, hybrid, target, {"creases": specs, "cameras": [cameras[0], *cameras],
                                                   **masks},
                          names=("Original", "Hybrid", "Aligned"), suffix="_hybrid_aligned",
                          profile_metric=width, max_displacement=max_displacement,
                          max_hole_count=1 if max_hole_count is None else max_hole_count, expected_holes=expected_holes)


def cli():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path)
    p.add_argument("--output", type=Path, default=Path("results/hybrid"))
    p.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    p.add_argument("--settings", type=Path)
    p.add_argument("--train", action="store_true")
    p.add_argument("--benchmark", action="store_true",
                   help="Compare reconstruction methods on the CAD cube, groove, rounded control and mounting ring")
    p.add_argument("--align-existing", type=Path, help="Align a previously exported hybrid STL to its detected creases")
    p.add_argument("--compare", action="store_true")
    p.add_argument("--require-localized-turn", action="store_true",
                   help="Require concentrated normal turn in three sections of the original scan before sharpening")
    p.add_argument("--follow-curves", action="store_true",
                   help="Try connected segments on curved creases after straight candidates; requires localized turn")
    p.add_argument("--adaptive-curves", action="store_true",
                   help="Trim connected proposals to supported spans and recover supported straight lines after --follow-curves")
    p.add_argument("--find-grooves", action="store_true",
                   help="Search locally across the STL for more strictly supported concave lines")
    p.add_argument("--visualize", action="store_true")
    p.add_argument("--max-lines", type=int, default=8)
    p.add_argument("--max-displacement", type=float, help="Global displacement cap in STL units")
    p.add_argument("--max-hole-count", type=int,
                   help="Small boundary loops to repair together (default 1; align-existing uses the saved setting)")
    args = p.parse_args()
    if args.adaptive_curves and not args.follow_curves:
        p.error("--adaptive-curves requires --follow-curves")
    if args.find_grooves and not args.adaptive_curves:
        p.error("--find-grooves requires --adaptive-curves")
    if args.max_hole_count is not None and args.max_hole_count < 0:
        p.error("--max-hole-count must be nonnegative")
    if args.train:
        train(args.output)
        return 0
    if args.benchmark:
        with np.load(args.weights, allow_pickle=False) as weights:
            options = {"require_localized_turn": args.require_localized_turn, "follow_curves": args.follow_curves,
                       "adaptive_curves": args.adaptive_curves, "find_grooves": args.find_grooves}
            benchmark(args.output, weights, **options)
            benchmark_profiles(args.output, weights, **options)
            benchmark_ring(args.output, weights, **options)
        return 0
    if not args.input or not args.input.exists() or args.max_lines < 1:
        p.error("Specify an existing STL or directory and a positive --max-lines")
    if args.max_displacement is not None and (not np.isfinite(args.max_displacement) or args.max_displacement <= 0):
        p.error("--max-displacement must be positive")
    config = json.loads(args.settings.read_text(encoding="utf-8")) if args.settings else {}
    if args.align_existing:
        if args.input.is_dir():
            p.error("--align-existing requires one original STL")
        try:
            align_saved(args.input, args.align_existing, config.get(args.input.name, {}),
                        max_displacement=args.max_displacement, max_hole_count=args.max_hole_count)
        except (OSError, ValueError, KeyError) as error:
            p.exit(1, f"Alignment failed: {error}\n")
        return 0
    files = (sorted(f for f in args.input.iterdir() if f.suffix.lower() == ".stl")
             if args.input.is_dir() else [args.input])
    if not files:
        p.error("No STL files found")
    args.output.mkdir(parents=True, exist_ok=True)
    with np.load(args.weights, allow_pickle=False) as weights:
        rows = []
        for path in files:
            try:
                rows.extend(scan(path, args, weights, config.get(path.name, {})))
            except (ValueError, OSError, np.linalg.LinAlgError) as error:
                print(f"{path.name}: {error}", flush=True)
                rows.append({"file": path.name, "qa": "FAILED", "error": str(error)})
            mesh.write_csv(args.output / "batch_report.csv", rows)
    return int(any(row["qa"].startswith("FAIL") for row in rows))


if __name__ == "__main__":
    raise SystemExit(cli())
