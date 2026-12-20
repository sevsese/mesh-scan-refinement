"""Offline patch cache and repeatable on-the-fly synthetic degradations."""
import csv
import hashlib
import json
import re
from pathlib import Path

import numpy as np
from .surface import Surface, read, write, connectivity, cross, length


def sample_sets(root, seed, include_supports=False):
    entries = []
    for path in sorted(root.rglob('*')):
        if not path.is_file() or path.suffix.lower() != '.stl':
            continue
        rel = path.relative_to(root)
        if not include_supports and re.search(r'(?<!un)sua?pport|(?:^|[\W_])sup(?:[\W_]|$)|поддерж',
                                               str(rel), re.I):
            continue
        role = rel.parts[0].lower() if len(rel.parts)>1 else ''
        entries.append((path, 'val' if role == 'valid' else role))
    if not entries:
        raise ValueError('No STL found. Use clean models without supports.')
    explicit = any(s in ('train', 'val', 'test') for _, s in entries)
    if explicit and not all(s in ('train', 'val', 'test') for _, s in entries):
        raise ValueError('Use train/val/test for ALL models or no split folders.')
    result, seen = [], {}
    for path, role in entries:
        with path.open('rb') as stream:
            digest = hashlib.file_digest(stream, 'sha256').hexdigest()
        if digest in seen:
            if explicit and seen[digest] != role:
                raise ValueError(f'Duplicate across splits: {path}')
            print(f'Skipping binary duplicate {path}')
            continue
        seen[digest] = role
        result.append((path, role, digest))
    if not explicit:
        if len(result) < 3:
            raise ValueError('Supply at least three distinct clean STL models')
        np.random.default_rng(seed).shuffle(result)
        k = max(1, round(.1*len(result)))
        result = [(p, 'val' if i<k else 'test' if i<2*k else 'train', h)
                  for i, (p, _, h) in enumerate(result)]
    if {s for _, s, _ in result} != {'train', 'val', 'test'}:
        raise ValueError('Missing split. Supply train, val and test folders.')
    return result


def build(root, cache, limit=2048, patches=32, seed=142, include_supports=False):
    if limit < 64 or patches < 1:
        raise ValueError('patch-size >=64, patches >=1')
    if cache.exists() and any(cache.iterdir()):
        raise ValueError('Use a new or empty cache directory')
    models = sample_sets(root, seed, include_supports)
    cache.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    rows = []
    with (cache/'manifest.csv').open('w', newline='', encoding='utf-8-sig') as stream:
        log = csv.writer(stream)
        log.writerow(['source','split','sha256','patch_count','status'])
        for index, (path, split, digest) in enumerate(models):
            rel = path.relative_to(root).as_posix()
            before = len(rows)
            try:
                v, f = read(path)
                surf = Surface(v, f)
                possible = np.flatnonzero(~surf.unsafe)
                if not len(possible):
                    raise ValueError('No interior vertices')
                candidates = rng.choice(possible, min(len(possible), patches*4), replace=False)
                # Half the centers favor large local normal changes (ridges, grooves).
                normals = cross(v, f)
                normals /= length(normals)[:, None]
                variation = 1-length(surf.faces @ normals) / np.maximum(np.diff(surf.faces.indptr), 1)
                favored = candidates[np.argsort(-variation[candidates])]
                seeds = list(dict.fromkeys(np.column_stack([candidates, favored]).ravel().tolist()))
                for center in seeds:
                    patch = surf.patch(center, limit)
                    if patch is None:
                        continue
                    ids, faces, w = patch
                    edges, _, border = connectivity(faces, len(ids))
                    w[surf.unsafe[ids] | border] = 0
                    if (w>.5).sum() < 16:
                        continue
                    name = f'{index:05d}_{len(rows)-before:04d}.npz'
                    np.savez(cache/name, v=v[ids], f=faces, w=w)
                    rows.append(dict(file=name, split=split, model=rel))
                    if len(rows)-before >= patches or len(ids)==len(v):
                        break
                status = 'ok' if len(rows)>before else 'no suitable patches'
            except ValueError as e:
                status = str(e)
            log.writerow([rel, split, digest, len(rows)-before, status])
            stream.flush()
            print(split, rel, len(rows)-before, status, flush=True)
    if {r['split'] for r in rows} != {'train','val','test'}:
        raise ValueError('A split has no valid patches. Check manifest.csv.')
    data = dict(seed=seed, limit=limit, rows=rows)
    (cache/'index.json').write_text(json.dumps(data, ensure_ascii=False), encoding='utf8')


def local_frame(v, e):
    h = float(np.median(length(v[e[:, 0]]-v[e[:, 1]])))
    if not np.isfinite(h) or h<=0:
        raise ValueError('Bad median edge length')
    center = v.astype(np.float64).mean(0)
    return ((v-center)/h).astype(np.float32), center, h


def corrupt(clean, faces, edges, border, rng, level, broad=False):
    """Noise amplitudes in median edge units. Never mix disconnected sheets."""
    if level == 0:
        return clean.copy()
    x = clean.astype(float)
    a, b = np.concatenate([edges, edges[:, ::-1]]).T
    count = np.bincount(a, minlength=len(x)).clip(1)
    def smooth(z):
        if z.ndim == 1:
            return np.bincount(a, z[b], minlength=len(z))/count
        return np.column_stack([smooth(c) for c in z.T])
    raw = cross(x, faces)
    n = np.zeros_like(x)
    for corners in faces.T:
        np.add.at(n, corners, raw)
    n /= np.maximum(length(n)[:, None], 1e-10)
    def field(steps):
        val = rng.normal(size=len(x))
        for _ in range(steps):
            val = .45*val + .55*smooth(val)
        return (val-val.mean())/max(val.std(), .001)
    # A fraction of the patch can remain close to clean.
    strength = level
    if rng.random() < .55:
        strength = level*np.clip(.65+.6*field(6), 0, 1)
    z = x.copy()
    passes = rng.integers(9, 25) if broad else rng.integers(1, 7)
    for _ in range(passes):
        lap = smooth(z)-z
        z += rng.uniform(.18,.5)*(lap*n).sum(1, keepdims=True)*n
        z[border] = x[border]
    blur = ((z-x)*n).sum(1).clip(-.55, .55)
    # Vary the mixture, including examples with almost no noise but broad edges.
    noise = rng.uniform(.005, .15)*field(0) + rng.uniform(0,.09)*field(3)
    axis = rng.normal(size=3)
    axis /= np.linalg.norm(axis)
    bands = np.sin(x@axis*rng.uniform(.1, 1.5)+rng.uniform(0,6.28))
    noise += rng.uniform(0,.06)*bands
    if rng.random()<.35:
        noise += (rng.random(len(x))<.012)*rng.uniform(-.45, .45, len(x))
    move = strength*(rng.uniform(.05, 1)*blur + noise)
    if broad:
        # Stronger multi-pass loss of shape plus low noise. Keep original correspondence.
        move = strength*(rng.uniform(.7, 1.)*blur + .12*noise)
    move[border] = 0
    return (x+n*move.clip(-.6, .6)[:, None]).astype(np.float32)


def example(path, seed, level=None, training=False, blur_fraction=0.):
    rng = np.random.default_rng(seed)
    with np.load(path, allow_pickle=False) as data:
        v, f, w = data['v'], data['f'], data['w']
    if training and rng.random() < .5:
        f = f[:, [0, 2, 1]].copy()
    e, _, pin = connectivity(f, len(v))
    truth, _, _ = local_frame(v, e)
    if level is None:
        level = 0 if rng.random()<.22 else rng.uniform(.18, 1)
    broad = blur_fraction>0 and rng.random()<blur_fraction
    source = corrupt(truth, f, e, pin, rng, level, broad)
    normalized, center, h = local_frame(source, e)
    return normalized, f, w, ((truth-center)/h).astype(np.float32)


def demo(folder):
    """Procedural open training surfaces. Use only to test the pipeline."""
    if folder.exists() and any(folder.iterdir()):
        raise ValueError('Use an empty demo folder')
    for j, role in enumerate(['train']*4+['val','test']):
        m = 33
        x, y = np.meshgrid(np.linspace(-2,2,m), np.linspace(-2,2,m))
        u = x*np.cos(j*.31)+y*np.sin(j*.31)
        z = (.13*np.sin(x*3+j)*np.cos(y*2) - .25*np.exp(-((u-.23)/(.14+.015*j))**2)
             + .35*np.exp(-((x+.6)**2+(y-.4)**2)/.14) + .12*np.abs(u+.6))
        v = np.stack([x,y,z],-1).reshape(-1,3)
        i = np.arange(len(v)).reshape(m,m)[:-1,:-1].ravel()
        f = np.vstack([np.stack([i,i+1,i+m+1],1),np.stack([i,i+m+1,i+m],1)])
        write(folder/role/f'plate{j}.stl', v, f)
