"""Binary / ASCII STL, exact welding, adjacency, connected surface patches."""
from pathlib import Path
import os
import re
import struct
import tempfile

import numpy as np
from scipy.sparse import csr_matrix

STL = np.dtype([('n', '<f4', 3), ('p', '<f4', (3, 3)), ('tag', '<u2')])


def length(x):
    return np.linalg.norm(x, axis=-1)


def cross(v, f):
    a, b, c = (v[f[:, j]] for j in range(3))
    return np.cross(b-a, c-a)


def read(path):
    path = Path(path)
    with path.open('rb') as stream:
        header = stream.read(84)
        count = int.from_bytes(header[80:84], 'little')
        if count and path.stat().st_size == 84 + 50*count:
            p = np.fromfile(stream, STL, count)['p'].copy().reshape(-1, 3)
        else:
            stream.seek(0)
            rows = re.findall(rb'(?i)\bvertex\s+(\S+)\s+(\S+)\s+(\S+)', stream.read())
            p = np.asarray(rows, np.float32).reshape(-1, 3)
    if not len(p) or len(p)%3 or not np.isfinite(p).all():
        raise ValueError(f'Invalid or empty STL: {path}')
    p[p == 0] = 0
    _, first, ids = np.unique(p.view('V12').ravel(), return_index=True, return_inverse=True)
    v, f = p[first], ids.reshape(-1, 3).astype(np.int32)
    areas = length(cross(v, f))
    if not np.isfinite(areas).all() or np.any(areas <= 0):
        raise ValueError(f'Degenerate triangles in {path}. Repair before processing.')
    return v, f


def write(path, v, f):
    path = Path(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    v = np.asarray(v, np.float32)
    if not np.isfinite(v).all() or len(np.unique(np.ascontiguousarray(v).view('V12'))) != len(v):
        raise ValueError('Invalid geometry or coincident vertices after float32 conversion')
    tmp = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
            tmp = Path(stream.name)
            stream.write(b'MeshRestore3D'.ljust(80, b' ') + struct.pack('<I', len(f)))
            for start in range(0, len(f), 100000):
                faces = f[start:start+100000]
                n = cross(v, faces)
                size = length(n)
                if np.any(size <= 0) or not np.isfinite(size).all():
                    raise ValueError('Degenerate output triangles')
                block = np.zeros(len(faces), dtype=STL)
                block['n'] = n / size[:, None]
                block['p'] = v[faces]
                block.tofile(stream)
        os.replace(tmp, path)
    finally:
        if tmp:
            tmp.unlink(missing_ok=True)


def connectivity(f, n):
    """Return undirected edges, adjacent face pairs, and unsafe vertices."""
    a, b = f.ravel(), np.roll(f, -1, axis=1).ravel()
    keys = np.minimum(a, b).astype(np.int64)*n + np.maximum(a, b)
    order = np.argsort(keys, kind='stable')
    starts = np.r_[0, 1+np.flatnonzero(np.diff(keys[order]))]
    count = np.diff(np.r_[starts, len(order)])
    edges = np.column_stack([a[order[starts]], b[order[starts]]]).astype(np.int32)
    good = count == 2
    idx = np.flatnonzero(good)
    good[idx] = a[order[starts[idx]]] != a[order[starts[idx]+1]]
    s = starts[good]
    pairs = np.column_stack([order[s]//3, order[s+1]//3]).astype(np.int32)
    unsafe = np.zeros(n, bool)
    unsafe[edges[~good]] = True
    return edges, pairs, unsafe


def graph(index, col, n, k):
    return csr_matrix((np.ones(len(index), np.int8), (index, col)), shape=(n, k))


def gather(mat, rows):
    starts = mat.indptr[rows]
    counts = mat.indptr[rows+1]-starts
    offsets = np.repeat(starts-(counts.cumsum()-counts), counts)
    return np.unique(mat.indices[offsets + np.arange(len(offsets))])


class Surface:
    def __init__(self, v, f):
        self.v, self.f = v, f
        n = len(v)
        edges, _, self.unsafe = connectivity(f, n)
        self.h = float(np.median(length(v[edges[:, 0]]-v[edges[:, 1]])))
        self.neighbors = graph(edges.ravel(), edges[:, ::-1].ravel(), n, n)
        self.faces = graph(f.ravel(), np.repeat(np.arange(len(f)), 3), n, len(f))
        self.marks = np.zeros(n, bool)

    def patch(self, center, limit):
        # Expand complete topological rings. Only the last ring may be truncated.
        front = np.array([center], dtype=np.int32)
        seen = self.marks
        seen[front] = True
        parts = [front]
        size = 1
        while size < limit:
            nxt = gather(self.neighbors, front)
            front = nxt[~seen[nxt]]
            if not len(front):
                break
            if len(front) > limit-size:
                dist = length(self.v[front]-self.v[center])
                front = front[np.argsort(dist)[:limit-size]]
            seen[front] = True
            parts.append(front)
            size += len(front)
        ids = np.concatenate(parts)
        face_ids = gather(self.faces, ids)
        full = self.f[face_ids]
        inside = seen[full].all(1)
        seen[ids] = False
        if not inside.any():
            return None
        # Compact the patch, including only vertices belonging to complete faces.
        used, local = np.unique(full[inside].ravel(), return_inverse=True)
        faces = local.reshape(-1, 3).astype(np.int32)
        # Taper at artificial cuts, keep real borders separately protected.
        ring = np.repeat(np.arange(len(parts)), [len(p) for p in parts])
        order = np.argsort(ids)
        depth = ring[order[np.searchsorted(ids[order], used)]]
        weight = np.ones(len(used), np.float32)
        if not inside.all():
            weight = np.clip((len(parts)-1-depth)/max(2, .45*len(parts)), 0, 1).astype(np.float32)
        return used, faces, weight

    def tiles(self, limit):
        covered = self.unsafe.copy()
        for start in range(0, len(covered), 16384):
            for seed in start + np.flatnonzero(~covered[start:start+16384]):
                if covered[seed]:
                    continue
                patch = self.patch(seed, limit)
                if patch is None:
                    raise ValueError('Patch too small for local topology')
                ids, f, w = patch
                covered[ids[w >= .55]] = True
                if not covered[seed]:
                    raise ValueError('Increase patch size for high-valence vertices')
                yield ids, f, w


def guard(v, f, delta, pinned, cap):
    """Reduce moves locally on flips, extreme area changes and edge collapses."""
    step = np.array(delta, dtype=np.float64, copy=True)
    if not np.isfinite(step).all() or not np.isfinite(cap) or cap <= 0:
        raise ValueError('Invalid displacement or cap')
    step *= np.minimum(1, cap/np.maximum(length(step), 1e-15))[:, None]
    step[pinned] = 0
    affected = np.zeros(len(v), bool)
    for iteration in range(20):
        out = (v+step).astype(np.float32)
        bad = np.zeros(len(v), bool)
        for k in range(0, len(f), 100000):
            t = f[k:k+100000]
            a, b = cross(v, t), cross(out, t)
            dot = (a*b).sum(1)
            fail = (dot < .3*length(a)*length(b)) | (length(b) < .2*length(a)) | (length(b) > 4*length(a))
            bad[t[fail]] = True
        if not bad.any():
            if np.any(length(out-v) > cap*(1+1e-5)):
                # Rounding at very large absolute coordinates can exceed the budget.
                step[length(out-v) > cap*(1+1e-5)] = 0
                continue
            return out, int(affected.sum())
        affected |= bad
        step[bad] *= .5 if iteration < 9 else 0
    raise ValueError('Local fold guard did not converge')
