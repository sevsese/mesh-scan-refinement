"""Build a miniature pilot dataset of orthographic surface patches."""
import argparse
import csv
from pathlib import Path
import re

import numpy as np
from scipy import ndimage as ndi

import reconstruct as mesh


def pilot_split(path):
    # Match directory components too, including names such as Presupported.
    if re.search(r"sua?pport|(?:^|[\W_])sup(?:[\W_]|$)|поддерж", str(path), re.I):
        return "support"
    if path.stem.startswith(("MK3Head", "MK3Body", "UM_veteran_Pad")):
        return "train"
    if path.stem.startswith("MK3PowerPack"):
        return "valid"
    if path.stem.startswith(("Torso Armor", "Sarcophagus Lid")):
        return "test"
    return "reserve"


def dataset_split(path, expanded):
    split = pilot_split(path)
    if expanded and split == "reserve" and not path.parts[0].startswith("Thunderhead Studio"):
        return "train"
    return split


def project(vertices, direction, size, pitch):
    axes = mesh.basis(direction)
    center = (vertices.min(0) + vertices.max(0)) / 2
    q = (vertices - center) @ axes / pitch
    q[:, :2] += (size - 1) / 2
    return q, axes[:, 2]


def depth_map(triangles, size):
    """Rasterize in bounded batches of triangle bounding boxes, in pixel units."""
    lo = np.ceil(triangles[:, :, :2].min(1)).astype(np.int32).clip(0, size)
    hi = np.floor(triangles[:, :, :2].max(1)).astype(np.int32).clip(-1, size - 1)
    width, height = np.maximum(hi - lo + 1, 0).T
    area = width * height
    ids = np.flatnonzero(area)
    ends = area[ids].cumsum()
    buffer = np.full(size * size, -np.inf, np.float32)
    start = 0
    while start < len(ids):
        limit = ends[start] + 500_000
        stop = np.searchsorted(ends, limit, side="right")
        batch = ids[start:stop]
        counts = area[batch]
        row = np.repeat(batch, counts)
        offset = np.arange(len(row)) - np.repeat(counts.cumsum() - counts, counts)
        x = lo[row, 0] + offset % width[row]
        y = lo[row, 1] + offset // width[row]
        a, b, c = triangles[row].transpose(1, 0, 2)
        b = b - a
        c = c - a
        dx, dy = x - a[:, 0], y - a[:, 1]
        determinant = b[:, 0] * c[:, 1] - b[:, 1] * c[:, 0]
        determinant[np.abs(determinant) < 1e-8] = np.nan
        s = (dx * c[:, 1] - dy * c[:, 0]) / determinant
        t = (dy * b[:, 0] - dx * b[:, 1]) / determinant
        hit = (s >= -1e-5) & (t >= -1e-5) & (s + t <= 1.00001)
        z = a[:, 2] + s * b[:, 2] + t * c[:, 2]
        np.maximum.at(buffer, (y[hit] * size + x[hit]), z[hit])
        start = stop
    return buffer.reshape(size, size)


def usable(depth):
    # Suppress silhouettes, occlusions and steep slopes where depth is ambiguous.
    safe = np.where(np.isfinite(depth), depth, -1e5)
    span = ndi.maximum_filter(safe, 3) - ndi.minimum_filter(safe, 3)
    return np.isfinite(depth) & (span < 4.2)


def generate(root, output, views, seed, expanded=False, reuse=None):
    if reuse is not None and reuse.resolve() == output.resolve():
        raise ValueError("--reuse and --output must differ")
    cached = {}
    if reuse is not None:
        with (reuse / "manifest.csv").open(encoding="utf-8") as stream:
            cached = {Path(row["path"]): row for row in csv.DictReader(stream)}
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    for path in sorted(root.rglob("*")):
        if path.suffix.lower() != ".stl":
            continue
        relative = path.relative_to(root)
        split = dataset_split(relative, expanded)
        rng = np.random.default_rng([seed, len(rows)])
        samples = []
        previous = cached.get(relative)
        if previous and previous["split"] == split and int(previous["patches"]):
            samples = np.load(reuse / (previous["id"] + ".npy"))
        elif previous and previous["split"] == split and split == "test":
            pass
        elif split in ("train", "valid", "test"):
            with path.open("rb") as stream:
                stream.seek(80)
                count = int.from_bytes(stream.read(4), "little")
            if 84 + 50 * count == path.stat().st_size:
                points = np.fromfile(path, mesh.STL, offset=84)["p"].reshape(-1, 3)
            else:
                v, f, _ = mesh.read_stl(path)
                points = v[f].reshape(-1, 3)
            if not np.isfinite(points).all():
                raise ValueError(f"Invalid vertices in {path}")
            for _ in range(views):
                size = 448
                pitch = np.linalg.norm(np.ptp(points, axis=0)) / (size - 8)
                q, _ = project(points, rng.normal(size=3), size, pitch)
                depth = depth_map(q.reshape(-1, 3, 3), size)
                safe = usable(depth)
                centers = np.argwhere(ndi.minimum_filter(safe, 13))
                if not len(centers):
                    continue
                # Preserve continuous surfaces and a mix of flat and detailed patches.
                limit = len(samples) + 16
                for y, x in rng.permutation(centers)[:100]:
                    if min(y, x) < 32 or max(y, x) > size - 32:
                        continue
                    tile = depth[y-32:y+32, x-32:x+32].copy()
                    if not np.isfinite(tile).all():
                        continue
                    mask = safe[y-32:y+32, x-32:x+32]
                    if mask.mean() < (0.65 if expanded else 0.9):
                        continue
                    tile -= tile[32, 32]
                    samples.append(tile)
                    if len(samples) >= limit:
                        break
        index = len(rows)
        if len(samples):
            np.save(output / f"{index}.npy", np.stack(samples))
        rows.append((relative, split, index, len(samples)))
        if len(samples):
            print(index, split, path.stem, len(samples), flush=True)
    with (output / "manifest.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("path", "split", "id", "patches"))
        writer.writerows(rows)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--input", type=Path, default=Path("модели"))
    cli.add_argument("--output", type=Path, default=Path("results/neural/pairs"))
    cli.add_argument("--views", type=int, default=5)
    cli.add_argument("--seed", type=int, default=1329)
    cli.add_argument("--expanded", action="store_true")
    cli.add_argument("--reuse", type=Path)
    args = cli.parse_args()
    generate(args.input, args.output, args.views, args.seed, args.expanded, args.reuse)
