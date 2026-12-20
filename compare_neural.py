"""Compare two checkpoints on the same held-out STL depth patches."""
import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from neural_scan import geometry, load_model, load_split, simulate, simulate_v2, blur, valid_mask


@torch.no_grad()
def compare(args):
    target, ids = load_split(args.data, "test", args.device)
    models = {name: load_model(path, args.device)
              for name, path in (("v1", args.v1), ("v2", args.v2))}
    mask = valid_mask(target)
    detail = (target - blur(target, 1.6)).abs() > .16
    rows = []
    for corruption in (simulate, simulate_v2):
        torch.manual_seed(args.seed)
        for level in (0., .3, .65, 1.):
            observed = corruption(target, level)
            methods = {"scan": observed, "filter": geometry(observed)[0]}
            methods.update({name: torch.cat([net(chunk) for chunk in observed.split(32)])
                            for name, net in models.items()})
            for name, predicted in methods.items():
                error = (predicted - target).abs()
                for part in np.unique(ids):
                    selected = np.flatnonzero(ids == part)
                    valid = mask[selected]
                    relief = valid & detail[selected]
                    part_error = error[selected]
                    rows.append(dict(simulator=corruption.__name__, level=level, method=name,
                                     part=part, mae=part_error[valid].mean().item(),
                                     relief_mae=part_error[relief].mean().item()))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--v1", type=Path, required=True)
    parser.add_argument("--v2", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=1330)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    compare(parser.parse_args())
