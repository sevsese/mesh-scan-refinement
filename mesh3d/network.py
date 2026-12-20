"""Rotation-equivariant dual surface graph with multi-hop local attention."""
import math
import torch
from torch import nn
import torch.nn.functional as F

from .surface import connectivity


def unit(x):
    return F.normalize(x, dim=-1, eps=1e-8)


def norm(x):
    return torch.linalg.vector_norm(x, dim=-1, keepdim=True)


def dot(a, b):
    return (a*b).sum(-1, keepdim=True)


def scatter(x, i, n):
    return x.new_zeros((n, x.shape[-1])).index_add_(0, i, x)


def mean(x, i, n):
    return scatter(x, i, n) / scatter(torch.ones_like(x[:, :1]), i, n).clamp_min(1)


def mlp(a, b, c):
    return nn.Sequential(nn.Linear(a, b), nn.SiLU(), nn.Linear(b, c))


class Graph:
    def __init__(self, faces, count, device):
        e, d, unsafe = connectivity(faces, count)
        def idx(x):
            return torch.as_tensor(x, dtype=torch.long, device=device)
        self.f = idx(faces)
        self.edge = idx(e)
        self.dual = idx(d)
        self.pin = torch.as_tensor(unsafe, device=device)
        self.vij = torch.cat([self.edge, self.edge.flip(1)]).T.contiguous()
        self.fij = torch.cat([self.dual, self.dual.flip(1)]).T.contiguous()
        self.vi = self.f.flatten()

    def to_vertex(self, face_signal, n):
        return mean(face_signal.repeat_interleave(3, dim=0), self.vi, n)

    def to_face(self, vertex_signal):
        return vertex_signal[self.f].mean(1)


def geometry(x, g):
    a, b, c = x[g.f].unbind(1)
    raw = torch.cross(b-a, c-a, dim=1)
    fn = unit(raw)
    vn = unit(g.to_vertex(raw, len(x)))
    return vn, fn, norm(raw), (a+b+c)/3


def descriptors(x, normals, ij):
    i, j = ij
    diff = x[j]-x[i]
    axis = unit(diff)
    length = norm(diff).clamp_min(1e-6)
    # Scalar channels carry rotationally invariant geometry.
    pair = torch.cat([length.log().clamp(-4, 4), dot(axis, normals[i]),
                      dot(axis, normals[j]), 1-dot(normals[i], normals[j])], 1)
    mu = mean(pair, i, len(x))
    variance = (mean(pair.square(), i, len(x))-mu.square()).clamp_min(0)
    lap = mean(diff, i, len(x))
    node = torch.cat([mu, variance, norm(lap), dot(lap, normals)], 1)
    return node, pair, axis


class Attention(nn.Module):
    """Edge-biased multihead attention, then 1/2/4-step graph propagation."""
    def __init__(self, width, heads=4):
        super().__init__()
        self.heads = heads
        self.qk = nn.Linear(width, 2*width, bias=False)
        self.value = nn.Linear(width, width)
        self.bias = mlp(4, 16, heads)
        self.mix = nn.Linear(width*3, width)
        self.pre = nn.LayerNorm(width)

    def forward(self, x, ij, pair):
        i, j = ij
        n, w = x.shape
        hidden = self.pre(x)
        q, k = self.qk(hidden).view(n, 2, self.heads, -1).unbind(1)
        logits = (q[i]*k[j]).sum(-1)/math.sqrt(w//self.heads) + self.bias(pair)
        # Bounded logits keep the normalized attention finite also on isolated nodes.
        raw = logits.float().clamp(-8, 8).exp()
        att = raw / scatter(raw, i, n)[i].clamp_min(1e-12)
        h = self.value(hidden).float()
        scales = []
        for depth in range(1, 5):
            message = h[j].view(-1, self.heads, w//self.heads)*att[:, :, None]
            h = scatter(message.flatten(1), i, n)
            if depth in (1, 2, 4):
                scales.append(h)
        return x + self.mix(torch.cat(scales, 1))


class DualBlock(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.vertex = Attention(width)
        self.face = Attention(width)
        self.exchange = nn.ModuleList([
            nn.Sequential(nn.LayerNorm(2*width), mlp(2*width, width*2, width))
            for _ in range(2)])

    def forward(self, v, f, g, ve, fe):
        v = self.vertex(v, g.vij, ve)
        f = self.face(f, g.fij, fe)
        vv = self.exchange[0](torch.cat([v, g.to_vertex(f, len(v))], 1))
        ff = self.exchange[1](torch.cat([f, g.to_face(v)], 1))
        return v+vv, f+ff


class MeshRestore(nn.Module):
    """Same learned corrector at each step. No global XYZ axes or camera views."""
    def __init__(self, width=48, blocks=3, steps=2):
        super().__init__()
        if width < 8 or width%4 or blocks < 1 or steps < 1:
            raise ValueError('Expected width >= 8 divisible by 4, positive blocks and steps')
        self.config = dict(width=width, blocks=blocks, steps=steps)
        self.vertex = mlp(12, width, width)
        self.face = mlp(12, width, width)
        self.blocks = nn.ModuleList(DualBlock(width) for _ in range(blocks))
        self.prior = nn.Parameter(torch.tensor(.18))
        self.out = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 2))
        self.tangent = mlp(2*width+4, width, 1)
        self.filter = mlp(2*width+4, width, 1)
        for head in (self.out, self.tangent, self.filter):
            nn.init.normal_(head[-1].weight, std=.008)
            nn.init.zeros_(head[-1].bias)

    def forward(self, x, g):
        original = x
        states = []
        for _ in range(self.config['steps']):
            vn, fn, area, centers = geometry(x, g)
            vd, ve, axis = descriptors(x, vn, g.vij)
            fd, fe, _ = descriptors(centers, fn, g.fij)
            v = self.vertex(torch.cat([vd, norm(x-original), g.pin.float()[:, None]], 1))
            f = self.face(torch.cat([fd, area.clamp_min(1e-6).log().clamp(-5, 5),
                                     dot(g.to_face(vn), fn)], 1))
            for layer in self.blocks:
                v, f = layer(v, f, g, ve, fe)
            # Learn face normal updates via neighbor vectors. Couple them back
            # into the vertex step by point-to-plane projection.
            a, b = g.fij
            fw = self.filter(torch.cat([f[a], f[b], fe], 1)).float().tanh()
            filtered = unit(fn + mean(fw*(fn[b]-fn[a]), a, len(fn)))
            rays = centers[:, None, :] - x[g.f]
            plane = dot(rays, filtered[:, None, :])*filtered[:, None, :]
            proj = mean(plane.reshape(-1, 3), g.vi, len(x))
            i, j = g.vij
            weights = self.tangent(torch.cat([v[i], v[j], ve], 1)).float().tanh()
            shift = mean(weights*axis, i, len(x))
            tangent = shift - dot(shift, vn)*vn
            delta, logit = self.out(v).float().chunk(2, 1)
            # Learnable signed Laplacian prior, bounded in median-edge units.
            offset = (delta + self.prior*vd[:, 9:10]/.45).tanh()
            step = .45*offset*vn + .18*tangent + .3*proj
            step = step*logit.sigmoid()*(~g.pin[:, None])
            x = x + step
            states.append((x, filtered, logit))
        return states


def loss(states, source, target, graph, weight):
    """Paired patches have exact vertex correspondence after corruption."""
    f = graph.f
    w = weight * (~graph.pin).float()
    wf = w[f].amin(1)
    u, v = graph.dual.T
    wp = torch.minimum(wf[u], wf[v])
    def avg(y, weights):
        return (y.flatten()*weights).sum()/weights.sum().clamp_min(1)
    _, nf, _, _ = geometry(target, graph)
    turn = dot(nf[u], nf[v]).clamp(-1, 1)
    displacement = norm(source-target)
    gate_target = (displacement / .06).clamp(0, 1)
    identity = (displacement.flatten() < 1e-5).float()
    total = source.new_zeros(())
    for stage, (x, predicted_normals, logit) in enumerate(states):
        _, normals, _, _ = geometry(x, graph)
        point = avg(norm(x-target)*(1+2*identity[:, None]), w)
        normal = avg(1-dot(normals, nf), wf)
        auxiliary = avg(1-dot(predicted_normals, nf), wf)
        crease = avg((dot(normals[u], normals[v])-turn).abs()*(2-turn), wp)
        gate = avg(F.binary_cross_entropy_with_logits(logit, gate_target, reduction='none'), w)
        total = total + .5**(len(states)-1-stage)*(
            point + .34*normal + .12*auxiliary + .12*crease + .018*gate)
    return total
