"""Evaluate the official XYZ-only DEF checkpoint on reference coupons or a local STL patch."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

import benchmark_profiles as bp
import reconstruct as mesh

REVISION = "a62ba958848705c407298237edb1dbaab1986d8e"
CHECKPOINT_SHA256 = "d4d10b6ff5b97b78c7b48a6fb291c3ba78a805d75b0479f123a29d8eafad58b1"
SOURCE_SHA256 = "39ef317cb815800565ff09b97723f6c89b2f839762b2aa0b2f3d3f234ba9ab6a"
CONFIG = "configs/model/dgcnn-d6w158-hist.yaml"
MODULES = {
    "defs/modeling/model/dgcnn.py": ("DGCNNHist",),
    "defs/modeling/loss/kl_div.py": ("logits_to_scalar",),
    "defs/modeling/modules/aggregation.py": ("AggregationMax", "GlobalMaxPooling"),
    "defs/modeling/modules/conv_modules.py": ("StackedConv",),
    "defs/modeling/modules/local_modules.py": ("LocalDynamicGraph",),
    "defs/modeling/modules/neighbour_modules.py": ("NeighbourKNN",),
    "defs/modeling/modules/point_blocks.py": ("PointOpBlock",),
}
PITCH = 0.025  # Projected XY lattice pitch in STL units.
MODEL_RESOLUTION = 0.02  # Reference sampling distance of the high-resolution checkpoint.
PATCH_POINTS = 4096
PATCH_SEED = 45171


def load_model(root, checkpoint, device, torch, yaml):
    source = {}
    digest = hashlib.sha256()
    for path in (CONFIG, *MODULES):
        body = (root / "sharpf" / "neural" / path).read_bytes().replace(b"\r\n", b"\n")
        digest.update(path.encode() + b"\0" + body + b"\0")
        source[path] = body
    if digest.hexdigest() != SOURCE_SHA256:
        raise ValueError(f"DEF sources differ. Use artonson/def revision {REVISION}.")
    with checkpoint.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != CHECKPOINT_SHA256:
            raise ValueError(f"Expected def-points-wo-v-regression-high-0.ckpt with SHA-256 {CHECKPOINT_SHA256}")
        stream.seek(0)
        data = torch.load(stream, map_location="cpu", weights_only=True)

    # Execute only the verified bytes. Importing the checkout's package initializers
    # would load the unrelated Lightning training stack and image network modules.
    symbols = {}
    for path, names in MODULES.items():
        namespace = {"__name__": f"def_external_{Path(path).stem}"}
        exec(compile(source[path], path, "exec"), namespace)
        symbols.update({name: namespace[name] for name in names})

    def build(node):
        if isinstance(node, dict):
            constructor = symbols[node["_target_"].split(".")[-1]]
            return constructor(**{k: build(v) for k, v in node.items() if k != "_target_"})
        if isinstance(node, list):
            return [build(v) for v in node]
        return node

    config = source[CONFIG].decode().replace("${mul:2,${model.in_channels}}", "6")
    config = config.replace("${model.out_channels}", "244").replace("${model.in_channels}", "3")
    model = build(yaml.safe_load(config)["model_class"])
    if not all(name.startswith('model.') for name in data['state_dict']):
        raise ValueError('Unexpected parameter outside the model')
    model.load_state_dict({k.removeprefix('model.'): v for k, v in data['state_dict'].items()}, strict=True)
    return model.eval().to(device), symbols["logits_to_scalar"]


def sample_top(case, xy):
    from scipy.spatial import cKDTree

    # Intersect vertical rays with observed STL facets, keeping the same face/corner map for CAD.
    centers, normal, _ = mesh.geometry(case.observed, case.faces)
    up = np.flatnonzero(normal[:, 2] > 0.1)
    ids = up[cKDTree(centers[up, :2]).query(xy, k=12)[1]]
    triangles = case.observed[case.faces[ids], :2]
    a = triangles[:, :, 0]
    v, w = triangles[:, :, 1] - a, triangles[:, :, 2] - a
    d = xy[:, None] - a
    det = v[..., 0]*w[..., 1] - v[..., 1]*w[..., 0]
    b = (d[..., 0]*w[..., 1] - d[..., 1]*w[..., 0]) / det
    c = (v[..., 0]*d[..., 1] - v[..., 1]*d[..., 0]) / det
    weights = np.stack((1-b-c, b, c), axis=-1)
    inside = weights.min(axis=-1) >= -1e-6
    if not inside.any(axis=1).all():
        raise ValueError(f"Could not intersect the top surface of {case.name} at all sample positions")
    row, col = np.arange(len(xy)), inside.argmax(axis=1)
    face_id = ids[row, col]
    bary = weights[row, col]
    def interpolate(vertices):
        return np.einsum('nj,njc->nc', bary, vertices[case.faces[face_id]])
    return interpolate(case.observed), interpolate(case.clean), normal[face_id], face_id, bary


def sampling_grid():
    shape = (64, 96)
    centers = np.moveaxis(np.indices(shape), 0, -1) + 0.5 - np.array(shape) / 2
    jitter = np.random.default_rng(45171).uniform(-0.28, 0.28, (centers.size // 2, 2))
    xy = PITCH * (centers.reshape(-1, 2) + jitter)
    indices = np.arange(len(xy)).reshape(shape)
    patches = np.stack([indices[:, start:start+64].ravel() for start in (0, 16, 32)])
    roi = (np.abs(xy[:, 0]) <= 0.65) & (np.abs(xy[:, 1]) <= 0.68)
    return xy, patches, roi


def average_precision(distances, labels):
    """Non-interpolated AP for small-distance-first ranking, grouping equal scores."""
    if not labels.any():
        return None
    order = np.argsort(distances)
    ordered = distances[order]
    group_ends = np.r_[np.flatnonzero(ordered[:-1] != ordered[1:]), len(order)-1]
    cumulative = np.cumsum(labels[order])[group_ends]
    return float(np.sum(np.diff(np.r_[0, cumulative]) * cumulative / (group_ends + 1)) / labels.sum())


def score(name, distances, cad_distance):
    for multiple in (1, 4):
        labels = cad_distance < multiple * PITCH
        detected = distances < multiple * MODEL_RESOLUTION
        tp = int((labels & detected).sum())
        fp = int((~labels & detected).sum())
        yield {"case": name, "multiple": multiple, "roi_points": len(labels), "cad_positives": int(labels.sum()),
               "detected": int(detected.sum()), "tp": tp, "fp": fp,
               "fpr": fp / (~labels).sum() if (~labels).any() else None,
               "recall": tp / labels.sum() if labels.any() else None,
               "precision": tp / detected.sum() if detected.any() else None,
               "average_precision": average_precision(distances, labels), "prevalence": labels.mean()}


def line_distances(points):
    # All three CAD lines extend along Y beyond the sampled patch.
    lines = np.array([[0, -bp.HALF_WIDTH], [-bp.HALF_WIDTH, 0], [bp.HALF_WIDTH, 0]])
    return np.linalg.norm(points[:, None, [0, 2]] - lines, axis=2).min(axis=1)


def sample_patch(vertices, faces, bounds=None, seed=PATCH_SEED):
    """Uniform area sampling, conditional on membership in the closed XYZ box."""
    box = None
    if bounds is not None:
        box = np.asarray(bounds, dtype=np.float64).reshape(2, 3)
        if not np.isfinite(box).all() or np.any(box[0] >= box[1]):
            raise ValueError("Bounds require finite, strictly increasing XYZ limits")
    if seed < 0:
        raise ValueError("Sampling seed must be non-negative")
    # Keep one weight per source face. Facet order and orientation stay intact.
    area = np.zeros(len(faces), np.float64)
    for start in range(0, len(faces), 100_000):
        triangles = vertices[faces[start:start + 100_000]].astype(np.float64)
        cross = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
        weights = np.linalg.norm(cross, axis=1)
        if box is not None:
            overlaps = np.all((triangles.min(axis=1) <= box[1]) & (triangles.max(axis=1) >= box[0]), axis=1)
            weights[~overlaps] = 0
        area[start:start + len(weights)] = weights
    candidates = np.flatnonzero(area > 0)
    if not len(candidates):
        raise ValueError("No non-degenerate triangles within the requested extent")
    cdf = np.cumsum(area[candidates], dtype=np.float64)
    rng = np.random.default_rng(seed)
    chosen, barycentric, points = [], [], []
    remaining = PATCH_POINTS
    attempted = 0
    limit = 256 * PATCH_POINTS
    while remaining and attempted < limit:
        n = PATCH_POINTS if box is None else min(2 * PATCH_POINTS, limit - attempted)
        bins = np.searchsorted(cdf, rng.random(n) * cdf[-1], side="right")
        ids = candidates[np.minimum(bins, len(cdf) - 1)]
        u, v = rng.random((2, n))
        s = np.sqrt(u)
        bary = np.column_stack((1 - s, s * (1 - v), s * v))
        xyz = np.einsum("ni,nij->nj", bary, vertices[faces[ids]])
        keep = np.arange(n) if box is None else np.flatnonzero(np.all((xyz >= box[0]) & (xyz <= box[1]), axis=1))
        keep = keep[:remaining]
        chosen.append(ids[keep])
        barycentric.append(bary[keep])
        points.append(xyz[keep])
        remaining -= len(keep)
        attempted += n
    if remaining:
        raise ValueError(f"Too little sampled surface inside bounds: {PATCH_POINTS-remaining}/{PATCH_POINTS} "
                         f"points after {attempted} proposals")
    face_id = np.concatenate(chosen)
    tri = vertices[faces[face_id]].astype(np.float64)
    normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    normals /= np.linalg.norm(normals, axis=1)[:, None]
    return np.concatenate(points), normals, face_id, np.concatenate(barycentric), attempted


def predict_patch(xyz, model, logits_to_scalar, device, torch):
    """Return decoded model units and the center/radius used for the XYZ input."""
    with torch.inference_mode():
        x = torch.from_numpy(xyz.astype(np.float32)).to(device)
        center = x.mean(dim=0)
        centered = x - center
        radius = centered.norm(dim=1).max()
        scale = radius.item()
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError("Patch has no finite, positive normalization radius")
        pred = model((centered / radius)[None])
        decoded = logits_to_scalar(pred, model.a, model.b, model.discretization, model.margin)
        distances = decoded.clamp(0, 1).flatten().cpu().numpy()
    if len(distances) != len(xyz) or not np.isfinite(distances).all():
        raise ValueError("Invalid predicted distance field")
    return distances, center.cpu().numpy(), scale


def run_stl_patch(args, model, logits_to_scalar, device, torch):
    path = args.patch_stl
    digest = mesh.file_sha256(path)
    vertices, faces, _ = mesh.read_stl(path)
    seed = PATCH_SEED if args.seed is None else args.seed
    xyz, normals, face_id, bary, attempts = sample_patch(vertices, faces, args.bounds, seed)
    # Center in float64 before handing this arbitrary world coordinate frame to float32.
    origin = xyz.mean(axis=0)
    field, offset, radius = predict_patch(xyz - origin, model, logits_to_scalar, device, torch)
    center = origin + offset.astype(np.float64)
    arrays = dict(xyz=xyz, normals=normals, face_id=face_id, barycentric=bary, distances=field,
                  patch_center=center, patch_radius=radius, source_sha256=np.array(digest))
    metadata = {"mode": "local_stl_patch", "source_name": path.name, "source_sha256": digest,
                "source_faces": len(faces), "upstream": "artonson/def", "revision": REVISION,
                "checkpoint_sha256": CHECKPOINT_SHA256, "torch": torch.__version__, "device": device,
                "seed": seed, "sampling": "uniform surface area, rejection within the requested bounds",
                "bounds_stl": args.bounds, "proposed_points": attempts, "patch_points": PATCH_POINTS,
                "face_index_base": 0, "distance_units": "DEF model units",
                "frame": {"axes": np.eye(3).tolist(), "world_center": center.tolist(), "normalization_radius": radius,
                          "float64_origin": origin.tolist(), "float32_center_offset": offset.tolist()},
                "model_sampling_resolution": MODEL_RESOLUTION}
    if args.sampling_pitch is not None:
        arrays.update(sampling_pitch=args.sampling_pitch,
                      converted_distances=field * (args.sampling_pitch / MODEL_RESOLUTION))
        metadata["user_sampling_pitch_stl"] = args.sampling_pitch
        metadata["stl_conversion"] = "DEF distance times user_sampling_pitch_stl / model_sampling_resolution"
    with mesh.staged_output(args.output / "patch_distances.npz") as temporary:
        with temporary.open("wb") as stream:
            np.savez_compressed(stream, **arrays)
    with mesh.staged_output(args.output / "patch_run.json") as temporary:
        temporary.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"{path.name}: predicted {len(xyz)} sampled points", flush=True)


def run(args):
    local = getattr(args, "patch_stl", None) is not None
    if not local and any(getattr(args, key, None) is not None for key in ("bounds", "sampling_pitch", "seed")):
        raise ValueError("--bounds, --sampling-pitch and --seed require --patch-stl")
    if local and args.sampling_pitch is not None and (not np.isfinite(args.sampling_pitch) or args.sampling_pitch <= 0):
        raise ValueError("--sampling-pitch must be finite and positive")
    try:
        import torch
        import yaml
        if not local:
            from scipy.spatial import cKDTree  # Required for the synthetic ray correspondences.
    except ImportError as error:
        raise ValueError(f"Missing optional dependency: {error.name}") from error
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable in this PyTorch environment. Use --device cpu.")
    torch.manual_seed(86211)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model, logits_to_scalar = load_model(args.def_root, args.checkpoint, device, torch, yaml)
    args.output.mkdir(parents=True, exist_ok=True)
    if local:
        run_stl_patch(args, model, logits_to_scalar, device, torch)
        return
    xy, patches, roi = sampling_grid()
    rows, degraded_predictions, degraded_labels = [], [], []
    sharp, smooth = bp.profile_cases()
    sharp_control = bp.ProfileCase('sharp_cad_positive', sharp.clean, sharp.clean, sharp.faces, 0, sharp.top_edges)
    for case in (sharp, smooth, sharp_control):
        xyz, cad, normals, face_id, bary = sample_top(case, xy)
        patch_scale, patch_center, fields = [], [], []
        for ids in patches:
            distances, center, radius = predict_patch(xyz[ids], model, logits_to_scalar, device, torch)
            fields.append(distances)
            patch_scale.append(radius)
            patch_center.append(center)
        fields = np.stack(fields)
        joined = np.full((len(patches), len(xyz)), np.nan, np.float32)
        for i, ids in enumerate(patches):
            joined[i, ids] = fields[i]
        pred = np.nanmedian(joined, axis=0)
        if not np.isfinite(pred).all():
            raise ValueError(f"{case.name}: invalid predicted distance")
        if case.radius == 0:
            truth = line_distances(cad)
            scan_distance = line_distances(xyz)
        else:
            # There are no designed sharp lines anywhere in the top-surface ROI.
            truth = np.full(len(cad), np.inf)
            scan_distance = truth.copy()
        np.savez_compressed(args.output / f'{case.name}_distances.npz', xyz=xyz, cad_xyz=cad, normals=normals,
                            face_id=face_id, barycentric=bary, distances=pred, pitch=PITCH,
                            converted_distances=pred * PITCH / MODEL_RESOLUTION, roi=roi, cad_distance=truth,
                            scan_to_cad_line_distance=scan_distance, patch_ids=patches,
                            per_patch_distances=fields, patch_centers=patch_center, patch_radii=patch_scale)
        rows.extend(score(case.name, pred[roi], truth[roi]))
        if case is not sharp_control:
            degraded_predictions.append(pred[roi])
            degraded_labels.append(truth[roi])
        print(f"{case.name}: scored {roi.sum()} points", flush=True)
    rows.extend(score("degraded_pair", np.concatenate(degraded_predictions), np.concatenate(degraded_labels)))
    mesh.write_csv(args.output / "detection.csv", rows)
    metadata = {"upstream": "artonson/def", "revision": REVISION, "checkpoint_sha256": CHECKPOINT_SHA256,
                "torch": torch.__version__, "device": device, "patch_points": 4096, "fusion": "median",
                "projected_xy_pitch": PITCH, "model_sampling_resolution": MODEL_RESOLUTION,
                "roi": "top surface, |x| <= 0.65 and |y| <= 0.68",
                "ground_truth": "Distance of the corresponding CAD sample to the closest designed top crease; "
                                "the smooth CAD has no crease in this region.",
                "stl_distance_conversion": "Nominal projected XY pitch divided by model sampling resolution"}
    (args.output / "run.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--def-root", type=Path, required=True, help=f"Local artonson/def checkout at {REVISION}")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Local def-points-wo-v-regression-high-0.ckpt")
    parser.add_argument("--output", type=Path, default=Path("results/def"))
    parser.add_argument("--device", choices=("cpu", "cuda"), help="Default: CUDA when available, otherwise CPU")
    parser.add_argument("--patch-stl", type=Path, help="Predict a field on 4096 area-sampled points of a local STL")
    parser.add_argument("--bounds", type=float, nargs=6, metavar=("XMIN", "YMIN", "ZMIN", "XMAX", "YMAX", "ZMAX"))
    parser.add_argument("--sampling-pitch", type=float, help="User-calibrated sampling pitch in STL units")
    parser.add_argument("--seed", type=int, help=f"Local STL sampling seed (default {PATCH_SEED})")
    try:
        run(parser.parse_args())
    except (OSError, ValueError) as error:
        parser.exit(1, f"DEF probe failed: {error}\n")
