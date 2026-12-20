"""Restore STL with the depth network (v2) or the surface graph network (v3)."""
import argparse
import csv
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace

import numpy as np
from scipy import ndimage as ndi
import torch

from hybrid_scan import pinned_vertices
from neural_scan import load_model
import reconstruct as mesh
from scan_pairs import depth_map, project, usable


@torch.no_grad()
def corrections(depth, net, device):
    # Overlap tiles by more than the receptive field, saving only the centers.
    border = 32
    padded = np.pad(np.where(np.isfinite(depth), depth, 0), border)
    output = np.empty_like(depth)
    for y in range(0, len(depth), 384):
        for x in range(0, depth.shape[1], 384):
            region = output[y:y+384, x:x+384]
            h, w = region.shape
            source = torch.from_numpy(padded[y:y+h+2*border, x:x+w+2*border]).to(device)[None, None]
            region[:] = (net(source) - source)[0, 0, border:-border, border:-border].cpu().numpy()
    return output


def fuse(v, f, pitch, views, net, device, edges=None, pinned=None):
    _, normals, area = mesh.geometry(v, f)
    normals = mesh.normals_at_vertices(normals, f, len(v), area)
    size = int(np.ceil(np.linalg.norm(np.ptp(v, axis=0)) / pitch)) + 16
    if size > 4096:
        raise ValueError("Increase --pitch to keep the longest projection below 4096 pixels")
    delta = np.zeros(len(v), np.float32)
    weights = np.zeros_like(delta)
    squares = np.zeros_like(delta)
    for i in range(views):
        height = 1 - 2 * (i + .5) / views
        angle = i * np.pi * (3 - np.sqrt(5))
        radius = np.sqrt(1 - height**2)
        direction = (radius * np.cos(angle), radius * np.sin(angle), height)
        q, axis = project(v, direction, size, pitch)
        depth = depth_map(q[f], size)
        confidence = np.clip((ndi.distance_transform_edt(usable(depth)) - 3) / 5, 0, 1)
        cosine = normals @ axis
        ids = np.flatnonzero(np.abs(cosine) > .54)
        coords = q[ids, 1::-1].T
        observed = ndi.map_coordinates(depth, coords, order=1)
        weight = ndi.map_coordinates(confidence, coords, order=1)
        weight *= (np.abs(observed - q[ids, 2]) < .65) * cosine[ids]**4
        predicted = ndi.map_coordinates(corrections(depth, net, device), coords, order=1)
        # Project the displacement along the viewing ray onto the local normal.
        correction = predicted * cosine[ids]
        delta[ids] += weight * correction
        squares[ids] += weight * correction**2
        weights[ids] += weight
        print(f"View {i + 1}/{views}", flush=True)
    displacement = np.clip(delta / np.maximum(weights, .6), -.8, .8)
    if edges is not None:
        total = np.maximum(weights, 1e-8)
        variance = np.maximum(squares / total - (delta / total)**2, 0)
        # Preserve supported corrections unless the view spread exceeds the
        # subpixel surface sampling tolerance.
        disagreement = np.maximum(np.sqrt(variance) - .25, 0)
        displacement *= 1 - .25 * np.clip(disagreement / .35, 0, 1)
        active = (weights > .1) & ~pinned
        a, b = edges.T
        affinity = np.clip((mesh.dot(normals[a], normals[b]) - .94) / .06, 0, 1)
        affinity *= active[a] & active[b]
        affinity *= np.exp(-np.abs(displacement[a] - displacement[b]) / .12)
        neighbor = np.bincount(a, affinity * displacement[b], len(v))
        neighbor += np.bincount(b, affinity * displacement[a], len(v))
        degree = np.bincount(a, affinity, len(v)) + np.bincount(b, affinity, len(v))
        displacement = (displacement + .12 * neighbor) / (1 + .12 * degree)
    return normals * (pitch * displacement[:, None])


def refine_curves(args, neural_path):
    program = args.curve_checkout.resolve() / "hybrid_scan.py"
    output = args.output.resolve() / "curves"
    settings = args.settings.resolve()
    # Keep the original basename so the second stage applies the same masks.
    with tempfile.TemporaryDirectory(dir=args.output) as directory:
        source = Path(directory).resolve() / args.input.name
        shutil.copyfile(neural_path, source)
        command = [sys.executable, "-u", str(program), "--input", str(source),
                   "--settings", str(settings)]
        subprocess.run(command + ["--output", str(output), "--follow-curves",
                                   "--adaptive-curves", "--find-grooves",
                                   "--max-lines", str(args.curve_limit)], check=True)
        hybrid = output / source.stem / f"{source.stem}_hybrid.stl"
        export = json.loads((hybrid.parent / "hybrid_export.json").read_text(encoding="utf8"))
        if not export["confirmed_regions"]:
            return hybrid
        subprocess.run(command + ["--align-existing", str(hybrid)], check=True)
        return hybrid.parent / "aligned" / f"{source.stem}_hybrid_aligned.stl"


def restore(args):
    if args.model == "v3":
        from mesh3d import infer

        path = args.output / (args.input.stem + "_v3.stl")
        options = SimpleNamespace(**vars(args))
        options.output = path
        infer.restore(options, args.device, loaded=args.loaded)
        if args.curve_checkout is not None:
            try:
                return refine_curves(args, path)
            except subprocess.CalledProcessError as exc:
                raise ValueError(f"Hybrid failed. Check mesh topology. Neural output retained at {path}") from exc
        return path

    if args.views <= 0:
        raise ValueError("views must be positive")
    net = load_model(args.weights, args.device)
    v, f, _ = mesh.read_stl(args.input)
    top = mesh.Topology(f, len(v))
    a, b = top.edges.T
    h = float(np.median(mesh.norm(v[a] - v[b])))
    pitch = h if args.pitch is None else args.pitch
    if not np.isfinite(pitch) or pitch <= 0 or h <= 0:
        raise ValueError("Expected positive pitch and mesh spacing")
    config = json.loads(args.settings.read_text(encoding="utf8")).get(args.input.name, {})
    pinned = pinned_vertices(v, f, f, top, config)
    step = fuse(v, f, pitch, args.views, net, args.device,
                top.edges if args.consensus_3d else None, pinned)
    step = step.astype(v.dtype, copy=False)
    step[pinned] = 0
    if not np.isfinite(step).all():
        raise ValueError("Non-finite correction")
    updated, stopped = mesh.constrain_step(v, f, step)
    print("Checking mesh intersections", flush=True)
    known = mesh.intersections(v, f, h)
    updated, found, rolled_back = mesh.guard_intersections(v, updated, f, h, known)
    if found - known or not np.array_equal(v[pinned], updated[pinned]):
        raise ValueError("Failed mesh validation")
    move = mesh.norm(updated - v)
    stats = dict(vertices=len(v), protected=int(pinned.sum()), moved=int((move > 0).sum()),
                 pitch=pitch, p95=float(np.percentile(move, 95)), maximum=float(move.max()),
                 fold_guard=int(stopped), intersection_guard=int(rolled_back),
                 intersections_before=len(known), intersections_after=len(found))
    print(stats)
    args.output.mkdir(exist_ok=True, parents=True)
    path = args.output / (args.input.stem + "_neural.stl")
    mesh.write_stl(path, updated, f)
    path.with_suffix(".json").write_text(json.dumps(stats, indent=2))
    if args.curve_checkout is not None:
        return refine_curves(args, path)
    return path


def restore_batch(args):
    inputs = sorted(path for path in args.input.rglob("*")
                    if path.is_file() and path.suffix.lower() == ".stl")
    if not inputs:
        raise ValueError("No STL inputs found")
    root = args.input.resolve()
    output = args.output.resolve()
    if output == root or root in output.parents:
        raise ValueError("Choose an output directory outside the input folder")
    rows = []
    for source in inputs:
        relative = source.resolve().relative_to(root)
        case = output / "work" / relative.parent / source.stem
        params = SimpleNamespace(**vars(args))
        params.input, params.output = source, case
        target = output / "improved" / relative
        try:
            if args.model == "v3" and target.exists():
                raise ValueError(f"Output already exists: {target}")
            result = restore(params)
            target.parent.mkdir(exist_ok=True, parents=True)
            shutil.copyfile(result, target)
            rows.append((str(relative), "ok", str(target), ""))
        except (OSError, ValueError, subprocess.CalledProcessError) as exc:
            rows.append((str(relative), "failed", "", str(exc)))
            print(f"{source.name}: {exc}", flush=True)
    output.mkdir(exist_ok=True, parents=True)
    with (output / "batch-report.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(("input", "status", "output", "error"))
        writer.writerows(rows)
    return all(row[1] == "ok" for row in rows)


def main(argv=None):
    root = Path(__file__).resolve().parent
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--input", type=Path, required=True)
    cli.add_argument("--model", choices=["v2", "v3"], default="v2")
    cli.add_argument("--settings", type=Path)
    cli.add_argument("--weights", type=Path)
    cli.add_argument("--output", type=Path, help="Destination directory")
    v3 = cli.add_argument_group("MeshRestore3D (--model v3)")
    v3.add_argument("--strength", type=float, help="Neural correction strength from 0 to 1 (default 0.8)")
    v3.add_argument("--max-move", type=float, help="Neural displacement cap in STL units")
    v3.add_argument("--patch-size", type=int, help="Vertices per graph patch (default from checkpoint)")
    v3.add_argument("--threads", type=int, help="PyTorch CPU threads (default 4)")
    cli.add_argument("--views", type=int)
    cli.add_argument("--pitch", type=float)
    cli.add_argument("--consensus-3d", action="store_true")
    curves = cli.add_mutually_exclusive_group()
    curves.add_argument("--with-curves", action="store_true")
    curves.add_argument("--curve-checkout", type=Path)
    cli.add_argument("--curve-limit", type=int, default=64)
    cli.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = cli.parse_args(argv)
    if args.settings is None:
        args.settings = Path("settings.json") if Path("settings.json").is_file() else root / "settings.json"
    if args.model == "v3":
        from mesh3d import engine
        from mesh3d.demo import DEMO_WEIGHTS

        if args.views is not None or args.pitch is not None or args.consensus_3d:
            cli.error("--views, --pitch and --consensus-3d apply only to v2")
        if args.threads is not None and args.threads < 1:
            cli.error("--threads must be positive")
        if args.patch_size is not None and args.patch_size < 64:
            cli.error("--patch-size must be at least 64")
        if args.device.startswith("cuda") and not torch.cuda.is_available():
            cli.error("CUDA unavailable. Check your PyTorch build or use --device cpu.")
        args.strength = .8 if args.strength is None else args.strength
        args.weights = args.weights or Path("runs/v3/best.pt")
        args.output = args.output or Path("results/mesh3d/restored")
        if args.weights.resolve() == DEMO_WEIGHTS:
            print("WARNING: demo weights trained only on procedural surfaces.", flush=True)
        torch.set_num_threads(args.threads or 4)
        try:
            args.loaded = engine.load(args.weights, args.device)
        except (OSError, ValueError) as exc:
            cli.error(str(exc))
    else:
        if any(x is not None for x in (args.strength, args.max_move, args.patch_size, args.threads)):
            cli.error("--strength, --max-move, --patch-size and --threads require --model v3")
        args.views = 20 if args.views is None else args.views
        args.weights = args.weights or root / "weights/neural_v2.pt"
        args.output = args.output or Path("results/neural/restored")
    if args.with_curves:
        args.curve_checkout = Path(__file__).resolve().parent
    try:
        if args.input.is_dir():
            return 0 if restore_batch(args) else 1
        result = restore(args)
    except (OSError, ValueError) as exc:
        cli.error(str(exc))
    print("Result:", result)
    return 0


if __name__ == "__main__":
    sys.exit(main())
