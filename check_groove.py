"""Sanity check against the 120 µm Gaussian groove from the v2 experiment."""
import argparse
import csv
from pathlib import Path
import tempfile
from types import SimpleNamespace

import numpy as np
import torch
from mesh3d.surface import read, write
from mesh3d.infer import restore


def plate(blur):
    # Same plate, pitch, blur and dimensions as the v2 benchmark.
    n = 97
    x, y = np.meshgrid(np.linspace(-2.4, 2.4, n), np.linspace(-2.4, 2.4, n))
    sigma = np.hypot(.15, blur)
    z = -.12 * .15/sigma * np.exp(-.5*(x/sigma)**2)
    top = np.stack((x, y, z), axis=-1).reshape(-1,3)
    vertices = np.vstack([top, top*[1,1,0]-[0,0,.8]])
    m = n*n
    q = np.arange(m).reshape(n,n)
    i = q[:-1,:-1].flatten()
    f = np.vstack([np.stack([i,i+1,i+n+1],1),np.stack([i,i+n+1,i+n],1)])
    a = np.r_[q[0,:-1],q[:-1,-1],q[-1,:0:-1],q[:0:-1,0]]
    b = np.roll(a,-1)
    return vertices, np.vstack([f, f[:,::-1]+m, np.stack([a,a+m,b],1), np.stack([a+m,b+m,b],1)])


def measure(path):
    v, _ = read(path)
    x,y,z = v.astype(float).T
    valid = (np.abs(y)<.8)&(z>-.4)
    top = valid & (np.abs(x)>1)&(np.abs(x)<1.45)
    center = valid & (np.abs(x)<.01)
    if not center.any() or not top.any():
        raise ValueError('Measurement region lost')
    return 1000*(z[top].mean()-z[center].mean())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--weights', type=Path, default=Path('runs/v3/best.pt'))
    p.add_argument('--strength', type=float, default=.8)
    args=p.parse_args()
    torch.set_num_threads(3)
    device='cuda' if torch.cuda.is_available() else 'cpu'
    dest=Path('results')
    dest.mkdir(exist_ok=True)
    folder=Path(tempfile.mkdtemp(prefix='groove_',dir=dest))
    rows=[]
    for label,blur in [('clean',0),('blurred',.1)]:
        source=folder/(label+'.stl')
        target=folder/(label+'_restored.stl')
        write(source, *plate(blur))
        opts=SimpleNamespace(**vars(args), input=source, output=target, settings=None, patch_size=None, max_move=None)
        restore(opts,device)
        before,after=measure(source),measure(target)
        rows.append([label,120,before,after,abs(before-120),abs(after-120)])
    with (folder/'summary.csv').open('w',newline='',encoding='utf-8-sig') as out:
        writer=csv.writer(out)
        writer.writerow(['case','target_um','input_um','output_um','error_before_um','error_after_um'])
        writer.writerows(rows)
    for label,goal,before,after,_,_ in rows:
        print(f'{label} depth {before:.2f} -> {after:.2f} um, target {goal} um')
    print(folder/'summary.csv')


if __name__=='__main__':
    main()
