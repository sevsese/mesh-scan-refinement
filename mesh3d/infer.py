"""Overlapping graph patches, protected coordinates, local safety checks."""
import reconstruct as mesh
import json

import numpy as np
import torch

from .data import local_frame
from .engine import load
from .network import Graph
from .surface import Surface, connectivity, guard, length, read, write, gather


def masks(surf, config):
    pin = surf.unsafe.copy()
    for group in ('protect', 'preserve_rounding'):
        for key, box in config.get(group, {}).items():
            bounds = np.asarray(box, float)
            if bounds.shape!=(2,3) or not np.isfinite(bounds).all():
                raise ValueError(f'Bad box {key}')
            lo, hi = bounds.min(0), bounds.max(0)
            pin |= ((surf.v>=lo)&(surf.v<=hi)).all(1)
    if pin.any():
        pin[gather(surf.neighbors, np.flatnonzero(pin))] = True
    return pin


@torch.inference_mode()
def predict(model, surf, device, limit):
    v = surf.v
    update = np.zeros_like(v, dtype=np.float64)
    weights = np.zeros(len(v))
    tiles = 0
    for ids, faces, blend in surf.tiles(limit):
        e, _, boundary = connectivity(faces, len(ids))
        x, _, h = local_frame(v[ids], e)
        g = Graph(faces, len(ids), device)
        data = torch.as_tensor(x, device=device)
        pred = model(data, g)[-1][0]
        correction = (pred-data).cpu().numpy()*h
        blend[boundary] = 0
        update[ids] += blend[:,None]*correction
        weights[ids] += blend
        tiles += 1
        if tiles%100==0:
            print('Tiles', tiles, flush=True)
    return update/np.maximum(weights[:,None],1e-12), weights, tiles


def restore(args, device, *, loaded=None):
    # Single-file and batch callers share the same validation and STL writer.
    if not 0 <= args.strength <= 1:
        raise ValueError('--strength must be between 0 and 1')
    if args.input.resolve()==args.output.resolve() or args.output.suffix.lower()!='.stl':
        raise ValueError('Use a separate output STL')
    report = args.output.with_suffix('.json')
    if report.exists() or args.output.exists():
        raise ValueError('Output already exists. Choose a new name.')
    model, ckpt = loaded if loaded is not None else load(args.weights, device)
    limit = args.patch_size or ckpt['limit']
    if limit<64:
        raise ValueError('Patch size must be >=64')
    v, f = read(args.input)
    surf = Surface(v, f)
    config = {}
    if args.settings:
        config = json.loads(args.settings.read_text(encoding='utf-8-sig')).get(args.input.name, {})
    pin = masks(surf, config)
    cap = .35*surf.h if args.max_move is None else args.max_move
    step, weight, tiles = predict(model, surf, device, limit)
    out, adjusted = guard(v, f, step*args.strength, pin, cap)
    print('Checking mesh intersections', flush=True)
    known = mesh.intersections(v, f, surf.h)
    out, found, rolled = mesh.guard_intersections(v, out, f, surf.h, known)
    if found - known:
        raise ValueError('New intersections detected')
    if rolled:
        checked, _ = guard(v, f, out.astype(float)-v, pin, cap)
        if not np.array_equal(checked, out):
            raise ValueError('Geometry guard conflict after intersection rollback')
    intersection = dict(before=len(known), after=len(found), rolled_back=int(rolled))
    if not np.array_equal(v[pin], out[pin]):
        raise ValueError('Protected coordinates changed')
    moved = length(out-v)
    meta = dict(model='MeshRestore3D', device=str(device), source=str(args.input), weights=str(args.weights), epoch=ckpt['epoch'],
                vertices=len(v), triangles=len(f), median_edge=surf.h,
                max_move=cap, strength=args.strength, tiles=tiles, patch_size=limit,
                pinned=int(pin.sum()), moved=int((moved>0).sum()), uncovered_interior=int(((weight==0)&~pin).sum()),
                local_guard_vertices=adjusted, intersections=intersection,
                displacement_p95=float(np.quantile(moved,.95)), displacement_max=float(moved.max()))
    if meta['uncovered_interior']:
        raise ValueError('Incomplete patch coverage. Increase --patch-size.')
    write(args.output, out, f)
    report.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding='utf8')
    print(json.dumps(meta, ensure_ascii=False))
    return args.output
