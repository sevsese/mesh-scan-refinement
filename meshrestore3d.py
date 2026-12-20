"""MeshRestore3D. Run python meshrestore3d.py COMMAND --help for details."""
import argparse
import json
from pathlib import Path

import torch

from mesh3d import data, engine, infer


def positive(value):
    n = int(value)
    if n < 1:
        raise argparse.ArgumentTypeError('expected positive integer')
    return n


def main():
    p = argparse.ArgumentParser(description=__doc__)
    commands = p.add_subparsers(dest='mode', required=True)
    quick = commands.add_parser('quickstart', help='Restore a synthetic scan with the bundled demo weights')
    quick.add_argument('--show', action='store_true', help='Open comparison.png on Windows')
    quick.add_argument('--output', type=Path, default=Path('results/mesh3d'))
    demo = commands.add_parser('demo', help='Generate 6 small clean STL fixtures')
    demo.add_argument('--output', type=Path, default=Path('demo_clean'))
    prep = commands.add_parser('prepare', help='Cache connected patches from clean STL')
    prep.add_argument('--input', type=Path, required=True)
    prep.add_argument('--patch-size', type=positive, default=2048)
    prep.add_argument('--patches', type=positive, default=32, help='Maximum patches per STL')
    prep.add_argument('--seed', type=int, default=142)
    prep.add_argument('--include-supports', action='store_true', help='Disable filename exclusion')
    train = commands.add_parser('train', help='Train or continue from last.pt')
    train.add_argument('--run', type=Path, default=Path('runs/v3'))
    train.add_argument('--resume', action='store_true')
    train.add_argument('--epochs', type=positive, default=40, help='Total, including previous epochs')
    train.add_argument('--accum', type=positive, default=4, help='Patches per optimizer step')
    train.add_argument('--width', type=positive, default=48)
    train.add_argument('--blocks', type=positive, default=3)
    train.add_argument('--steps', type=positive, default=2, help='Shared refinement iterations')
    train.add_argument('--lr', type=float, default=.0007)
    train.add_argument('--blur-fraction', type=float, default=.25, help='Share of strong diffusion cases')
    train.add_argument('--seed', type=int, default=42)
    ev = commands.add_parser('evaluate', help='Synthetic clean/noisy validation or test')
    ev.add_argument('--split', choices=['val','test'], default='test')
    ev.add_argument('--broad', action='store_true', help='Test stronger multi-pass blur')
    ev.add_argument('--output', type=Path, default=Path('metrics.csv'))
    restore = commands.add_parser('restore', help='Process one STL without changing connectivity')
    restore.add_argument('--input', required=True, type=Path)
    restore.add_argument('--output', required=True, type=Path)
    restore.add_argument('--strength', type=float, default=.8)
    restore.add_argument('--max-move', type=float, help='Cap in input units, default 0.35 x median edge')
    restore.add_argument('--patch-size', type=positive, help='Defaults to training patch size')
    restore.add_argument('--settings', type=Path, default=Path(__file__).with_name('settings.json'))
    for cmd in (prep, train, ev):
        cmd.add_argument('--cache', type=Path, default=Path('cache'))
    for cmd in (train, ev, restore, quick):
        cmd.add_argument('--device', choices=['auto','cuda','cpu'], default='auto')
        cmd.add_argument('--threads', type=positive, default=4)
    for cmd in (ev, restore):
        cmd.add_argument('--weights', type=Path, default=Path('runs/v3/best.pt'))
    args = p.parse_args()
    if args.mode=='demo':
        return data.demo(args.output)
    if args.mode=='prepare':
        return data.build(args.input, args.cache, args.patch_size, args.patches, args.seed, args.include_supports)
    torch.set_num_threads(args.threads)
    device = ('cuda' if torch.cuda.is_available() else 'cpu') if args.device=='auto' else args.device
    if device=='cuda' and not torch.cuda.is_available():
        p.error('CUDA unavailable. Check the PyTorch build or use --device cpu.')
    if args.mode=='quickstart':
        from mesh3d.demo import quickstart
        folder = quickstart(args.output, device)
        if args.show:
            import os
            if os.name == 'nt':
                try:
                    os.startfile(folder/'comparison.png')
                except OSError as exc:
                    print('Open comparison.png manually:', exc)
        return folder
    if args.mode=='train':
        return engine.train(args, device)
    if args.mode=='evaluate':
        model, ckpt = engine.load(args.weights, device)
        metadata, fingerprint = engine.index(args.cache)
        if fingerprint!=ckpt['fingerprint']:
            p.error('Use the cache from this training run to preserve the split')
        if args.output.exists() or args.output.suffix.lower()!='.csv':
            p.error('Choose a new output CSV file')
        args.output.parent.mkdir(parents=True, exist_ok=True)
        result = engine.evaluate(model, args.cache, metadata['rows'], device, args.split,
                                 ckpt['seed'], args.output, (0.,.3,.65,1.), broad=args.broad)
        print(json.dumps(result, indent=2))
    if args.mode=='restore':
        return infer.restore(args, device)


if __name__ == '__main__':
    main()
