"""Training, resume, and split-wise validation. No test-set checkpoint selection."""
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import numpy as np
import torch

from .data import example
from .network import MeshRestore, Graph, loss, norm, geometry, dot


def save(path, payload):
    tmp = path.with_suffix('.part')
    torch.save(payload, tmp)
    os.replace(tmp, path)


def load(path, device):
    if not Path(path).is_file():
        raise FileNotFoundError(f'Missing MeshRestore3D weights: {path}. Train first or run python meshrestore3d.py quickstart.')
    ckpt = torch.load(path, weights_only=True, map_location='cpu')
    if not isinstance(ckpt, dict) or not {'config','model','epoch','limit'} <= ckpt.keys():
        raise ValueError('Expected MeshRestore3D checkpoint. U-Net weights require restore_stl.py --model v2.')
    model = MeshRestore(**ckpt['config'])
    model.load_state_dict(ckpt['model'])
    return model.to(device).eval(), ckpt


def index(cache):
    data = (cache/'index.json').read_bytes()
    fingerprint = hashlib.sha256(data+(cache/'manifest.csv').read_bytes()).hexdigest()
    return json.loads(data), fingerprint


def tensors(item, device):
    v, f, w, y = item
    return (torch.as_tensor(v, device=device), Graph(f, len(v), device),
            torch.as_tensor(w, device=device), torch.as_tensor(y, device=device))


@torch.no_grad()
def evaluate(model, cache, rows, device, split, seed, output=None, levels=(0.,.65), broad=False):
    model.eval()
    metrics = []
    for i, row in enumerate(rows):
        if row['split'] != split:
            continue
        for level in levels:
            item = example(cache/row['file'], seed+100000+i, level, blur_fraction=float(broad))
            x, g, w, y = tensors(item, device)
            pred = model(x, g)[-1][0]
            _, gt, _, _ = geometry(y, g)
            mask = (w>.5) & ~g.pin
            fm = mask[g.f].all(1)
            result = dict(model=row['model'], patch=row['file'], level=level)
            for key, p in [('input', x), ('restored', pred)]:
                error = norm(p-y).flatten()[mask]
                fn = geometry(p, g)[1]
                angle = torch.rad2deg(torch.acos(dot(fn, gt).clamp(-1,1)))
                result[key+'_mae_h'] = error.mean().item()
                result[key+'_p95_h'] = torch.quantile(error,.95).item()
                result[key+'_normal_deg'] = angle[fm].mean().item() if fm.any() else None
            metrics.append(result)
    if output:
        with output.open('w', newline='', encoding='utf-8-sig') as file:
            writer = csv.DictWriter(file, fieldnames=list(metrics[0]))
            writer.writeheader()
            writer.writerows(metrics)
    summary = {}
    for level in levels:
        groups = {}
        for m in metrics:
            if m['level']==level:
                groups.setdefault(m['model'], []).append(m)
        summary[level] = {}
        for k in list(metrics[0])[3:]:
            values = [[m[k] for m in group if m[k] is not None] for group in groups.values()]
            valid = [np.mean(g) for g in values if g]
            summary[level][k] = float(np.mean(valid)) if valid else None
    return summary


def train(args, device):
    data, digest = index(args.cache)
    rows = data['rows']
    train_set = [r for r in rows if r['split']=='train']
    dest = args.run
    if not args.resume and dest.exists() and any(dest.iterdir()):
        raise ValueError('Run folder not empty. Use --resume or a new --run.')
    if not 0 <= args.blur_fraction <= 1 or not 0 < args.lr < 1:
        raise ValueError('Invalid --blur-fraction or --lr')
    dest.mkdir(exist_ok=True, parents=True)
    torch.manual_seed(args.seed)
    start, best = 0, float('inf')
    if args.resume:
        model, state = load(dest/'last.pt', device)
        if state['fingerprint']!=digest:
            raise ValueError('Cache metadata changed since last training')
        start, best, args.seed = state['epoch'], state['best'], state['seed']
        args.accum = state['accum']
        args.blur_fraction = state['blur_fraction']
        if start >= args.epochs:
            raise ValueError('Set --epochs to a larger total number of epochs')
    else:
        model = MeshRestore(args.width, args.blocks, args.steps).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=.001)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=3, factor=.5, min_lr=1e-6)
    if args.resume:
        optimizer.load_state_dict(state['optimizer'])
        scheduler.load_state_dict(state['scheduler'])
    print('device', device, 'parameters', sum(p.numel() for p in model.parameters()),
          'patches',len(train_set),'config',model.config, flush=True)
    for epoch in range(start+1, args.epochs+1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        running = torch.zeros((), device=device)
        rng = np.random.default_rng([args.seed,epoch])
        for j, idx in enumerate(rng.permutation(len(train_set))):
            item = example(args.cache/train_set[idx]['file'], rng.integers(2**32), training=True,
                           blur_fraction=args.blur_fraction)
            x, g, w, y = tensors(item, device)
            objective = loss(model(x, g), x, y, g, w)
            group_size = min(args.accum, len(train_set)-(j//args.accum)*args.accum)
            (objective/group_size).backward()
            running += objective.detach()
            if (j+1)%args.accum==0 or j+1==len(train_set):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
            if (j+1)%100==0:
                print(f'Epoch {epoch} {j+1}/{len(train_set)} loss {running.item()/(j+1):.5f}',flush=True)
        valid = evaluate(model, args.cache, rows, device, 'val', args.seed)
        clean = valid[0.]['restored_mae_h']
        noisy = valid[.65]['restored_mae_h']
        score = noisy + .4*clean + .15*valid[.65]['restored_p95_h']
        if args.blur_fraction:
            blurred = evaluate(model, args.cache, rows, device, 'val', args.seed,
                               levels=(1.,), broad=True)[1.]
            valid['broad'] = blurred
            score += .55*blurred['restored_mae_h']
        if not math.isfinite(score):
            raise FloatingPointError('Nonfinite validation score')
        scheduler.step(score)
        log = dict(epoch=epoch, train=running.item()/len(train_set), val=valid,
                   score=score, lr=optimizer.param_groups[0]['lr'])
        print(json.dumps(log), flush=True)
        with (dest/'history.jsonl').open('a', encoding='utf8') as fh:
            fh.write(json.dumps(log)+'\n')
        ckpt = dict(config=model.config, model=model.state_dict(), seed=args.seed,
                    epoch=epoch, blur_fraction=args.blur_fraction, limit=data['limit'], fingerprint=digest)
        if score < best:
            best = score
            save(dest/'best.pt', ckpt)
        save(dest/'last.pt', dict(**ckpt, best=best, optimizer=optimizer.state_dict(),
                                   scheduler=scheduler.state_dict(), accum=args.accum))
