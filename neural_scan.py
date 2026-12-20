"""Train and evaluate a residual CNN on synthetic miniature scans."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def blur(z, sigma):
    radius = int(3 * sigma)
    x = torch.arange(-radius, radius + 1, device=z.device)
    kernel = torch.softmax(-x.square() / (2 * sigma**2), dim=0)
    z = F.pad(z, (radius,) * 4, mode="reflect")
    z = F.conv2d(z, kernel.view(1, 1, 1, -1))
    return F.conv2d(z, kernel.view(1, 1, -1, 1))


def simulate(z, level=None):
    """Pixel-scale depth, with two misregistered exposures and sensor noise."""
    count, _, height, width = z.shape
    shape = (count, 1, 1, 1)
    strength = torch.rand(shape, device=z.device)
    if level is None:
        strength = torch.where(strength < .10, 0., strength)
    else:
        strength.fill_(level)
    soft = blur(z, 1.05)
    broad = blur(z, 2.1)
    mix = (2 * strength).clamp(max=1)
    surface = z.lerp(soft, mix).lerp(broad, (2 * strength - 1).relu())
    grid = torch.eye(2, 3, device=z.device).expand(count, -1, -1)
    grid = F.affine_grid(grid, z.shape, align_corners=False)
    drift = torch.randn(count, 2, 4, 4, device=z.device)
    drift = F.interpolate(drift, (height, width), mode="bicubic", align_corners=False)
    offset = torch.randn(count, 2, 1, 1, device=z.device)
    warp = strength * (.3 * drift + .45 * offset)
    scale = z.new_tensor([2 / width, 2 / height])
    shifted = F.grid_sample(surface, grid + warp.permute(0, 2, 3, 1) * scale,
                            padding_mode="border", align_corners=False)
    noise = (.015 + .11 * torch.rand(shape, device=z.device)) * torch.randn_like(z)
    noise += .12 * blur(torch.randn_like(z), 1.2)
    return .5 * (surface + shifted) + strength * noise


def geometry(z):
    # A light denoise followed by bounded sharpening. Supply both scales to the CNN.
    smooth = blur(z, .72)
    detail = smooth - blur(z, 1.6)
    base = smooth + .55 * detail.clamp(-.7, .7)
    dy, dx = torch.gradient(smooth, dim=(2, 3))
    features = torch.cat([z - smooth, detail, base - z, dx, dy], 1)
    return base, features.clamp(-2, 2)


def simulate_v2(z, level=None):
    strength = (torch.rand_like(z[:, :, :1, :1]) if level is None
                else torch.full_like(z[:, :, :1, :1], level))
    if level is None:
        strength = torch.where(strength < .18, 0., strength)
    low = F.avg_pool2d(blur(z, .8), 2, 2)
    footprint = F.interpolate(low, size=z.shape[-2:], mode="bilinear", align_corners=False)
    broad = blur(footprint, 1.8)
    fine = footprint - broad
    # A smoothly varying footprint attenuates narrow recessed and raised features.
    visibility = torch.rand_like(z[:, :, ::8, ::8])
    visibility = F.interpolate(visibility, size=z.shape[-2:], mode="bilinear", align_corners=False)
    attenuation = (.45 + visibility).clamp(max=1)
    filtered = z.lerp(broad + fine * (1 - attenuation), strength)
    combined = simulate(filtered, .6)
    return filtered.lerp(combined, strength)


class Restore(nn.Module):
    def __init__(self):
        super().__init__()
        layers = [nn.Conv2d(5, 32, 3, padding=1), nn.SiLU()]
        for dilation in (1, 2, 2, 1, 1):
            layers.extend([nn.Conv2d(32, 32, 3, dilation=dilation, padding=dilation), nn.SiLU()])
        layers.append(nn.Conv2d(32, 1, 3, padding=1))
        self.net = nn.Sequential(*layers)

    def forward(self, z):
        base, features = geometry(z)
        return base + self.net(features)


def conv_block(inputs, outputs):
    return nn.Sequential(nn.Conv2d(inputs, outputs, 3, padding=1), nn.SiLU(),
                         nn.Conv2d(outputs, outputs, 3, padding=1), nn.SiLU())


class RestoreUNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.fine = conv_block(5, 24)
        self.middle = conv_block(24, 40)
        self.coarse = conv_block(40, 64)
        self.up_middle = conv_block(104, 40)
        self.up_fine = conv_block(64, 24)
        self.output = nn.Conv2d(24, 1, 3, padding=1)

    def forward(self, z):
        base, features = geometry(z)
        fine = self.fine(features)
        middle = self.middle(F.avg_pool2d(fine, 2))
        coarse = self.coarse(F.avg_pool2d(middle, 2))
        middle = self.up_middle(torch.cat([middle, self.resize(coarse, middle)], 1))
        fine = self.up_fine(torch.cat([fine, self.resize(middle, fine)], 1))
        return base + self.output(fine)

    @staticmethod
    def resize(source, target):
        return F.interpolate(source, size=target.shape[-2:], mode="bilinear", align_corners=False)


def load_model(path, device):
    state = torch.load(path, weights_only=True, map_location=device)
    model = RestoreUNet() if "fine.0.weight" in state else Restore()
    model = model.to(device, memory_format=torch.channels_last)
    model.load_state_dict(state)
    return model.eval()


def load_split(folder, split, device):
    data, ids = [], []
    with (folder / "manifest.csv").open(encoding="utf8") as stream:
        for row in csv.DictReader(stream):
            if row["split"] == split and int(row["patches"]):
                samples = np.load(folder / (row["id"] + ".npy"))
                data.append(samples)
                ids.extend([int(row["id"])] * len(samples))
    if not data:
        raise ValueError(f"No samples for {split} in {folder}")
    return torch.from_numpy(np.concatenate(data)[:, None]).to(device), np.array(ids)


def valid_mask(z):
    span = F.max_pool2d(z, 3, 1, 1) + F.max_pool2d(-z, 3, 1, 1)
    mask = F.max_pool2d(span, 13, 1, 6) < 4.2
    mask[:, :, :10] = mask[:, :, -10:] = False
    mask[:, :, :, :10] = mask[:, :, :, -10:] = False
    return mask


def loss(pred, target, mask):
    error = pred - target
    dy, dx = torch.gradient(error, dim=(2, 3))
    terms = error.abs() + .65 * (dy.abs() + dx.abs())
    return (terms * mask).sum() / mask.sum().clamp_min(1)


@torch.no_grad()
def metrics(net, source, target, ids):
    rows = []
    for group in np.unique(ids):
        index = np.flatnonzero(ids == group)
        clean, noisy = target[index], source[index]
        mask = valid_mask(clean)
        detail = (clean - blur(clean, 1.6)).abs() > .16
        if not mask.any():
            continue
        for method, pred in [("scan", noisy), ("geometry", geometry(noisy)[0]), ("cnn", net(noisy))]:
            error = pred - clean
            dy, dx = torch.gradient(error, dim=(2, 3))
            rows.append(dict(id=int(group), method=method, pixels=int(mask.sum()),
                             mae=error[mask].abs().mean().item(),
                             detail_mae=error[mask & detail].abs().mean().item(),
                             slope_mae=(dy.abs() + dx.abs())[mask].mean().item() / 2))
    return rows


def train(args):
    torch.manual_seed(args.seed)
    device = args.device
    output = args.output
    output.mkdir(exist_ok=True, parents=True)
    train_set, _ = load_split(args.data, "train", device)
    valid, _ = load_split(args.data, "valid", device)
    valid = valid[:512]
    simulator = simulate_v2 if args.unet else simulate
    noisy = simulator(valid)
    masks = valid_mask(valid)
    net = (RestoreUNet() if args.unet else Restore()).to(device, memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(net.parameters(), lr=.001)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.steps, eta_min=.00008)
    best = float("inf")
    log = []
    for step in range(1, args.steps + 1):
        batch = train_set[torch.randint(len(train_set), (32,), device=device)]
        source = simulator(batch)
        objective = loss(net(source), batch, valid_mask(batch))
        optimizer.zero_grad(set_to_none=True)
        objective.backward()
        optimizer.step()
        scheduler.step()
        if step % 100 == 0 or step in (1, args.steps):
            with torch.no_grad():
                predictions = torch.cat([net(b) for b in noisy.split(32)])
                score = loss(predictions, valid, masks).item()
            log.append(dict(step=step, train=objective.item(), valid=score))
            print(log[-1], flush=True)
            if score < best:
                best = score
                torch.save(net.state_dict(), output / "best.pt")
    (output / "history.json").write_text(json.dumps(log, indent=2))
    net.load_state_dict(torch.load(output / "best.pt", weights_only=True, map_location=device))
    test, ids = load_split(args.data, "test", device)
    torch.manual_seed(args.seed + 1)
    rows = []
    for level in (0., .3, .65, 1.):
        results = metrics(net, simulator(test, level), test, ids)
        rows.extend(dict(level=level, **r) for r in results)
        for method in ("scan", "geometry", "cnn"):
            subset = [r for r in results if r["method"] == method]
            print(level, method, {k: round(float(np.nanmean([r[k] for r in subset])), 5)
                                  for k in ("mae", "detail_mae", "slope_mae")})
    with (output / "test.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=Path("results/neural/pairs"))
    cli.add_argument("--output", type=Path, default=Path("results/neural/run"))
    cli.add_argument("--steps", type=int, default=1600)
    cli.add_argument("--unet", action="store_true")
    cli.add_argument("--seed", type=int, default=1329)
    cli.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    train(cli.parse_args())
