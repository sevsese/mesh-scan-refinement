"""Run the packaged example on a synthetic scan and compare reloaded STL files."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace

import numpy as np

import reconstruct as mesh
from . import data, infer, surface


DEMO_WEIGHTS = Path(__file__).resolve().parents[1] / 'weights/mesh3d_demo_only.pt'


def quickstart(output, device):
    output.mkdir(exist_ok=True, parents=True)
    folder = Path(tempfile.mkdtemp(prefix='demo_', dir=output))
    print('Demo weights only. Training data: four procedural surfaces.', flush=True)
    data.demo(folder/'clean')
    v, f = surface.read(folder/'clean/test/plate5.stl')
    edges, _, boundary = surface.connectivity(f, len(v))
    x, center, h = data.local_frame(v, edges)
    noisy = data.corrupt(x, f, edges, boundary, np.random.default_rng(42), 1.)
    scan = folder/'scan.stl'
    surface.write(scan, noisy*h+center, f)
    args = SimpleNamespace(input=scan, output=folder/'restored.stl', weights=DEMO_WEIGHTS,
                           patch_size=None, strength=.8, settings=None, max_move=None)
    infer.restore(args, device)

    def corresponding(path):
        # Welding sorts vertices by coordinate bytes. Triangle corners retain their order.
        points, faces, _ = mesh.read_stl(path)
        if faces.shape != f.shape or points.shape != v.shape:
            raise ValueError('Unexpected STL dimensions')
        index = np.empty(len(v), dtype=np.int32)
        index[f] = faces
        if not np.array_equal(index[f], faces) or len(np.unique(index)) != len(v):
            raise ValueError('Connectivity changed during export')
        return points[index]

    before, after = corresponding(scan), corresponding(args.output)
    if not np.array_equal(before[boundary], after[boundary]):
        raise ValueError('Boundary moved during export')
    errors = {name: float(surface.length(points-v).mean()) for name, points in
              [('input_mae', before), ('restored_mae', after)]}
    (folder/'metrics.json').write_text(json.dumps(errors, indent=2), encoding='utf8')
    mesh.save_sheets(folder, f, [('Synthetic scan', before), ('MeshRestore3D', after),
                                ('Reference', v)],
                     [dict(label='Test plate  /  shaded surface', direction=[0, -.65, 1],
                           center=[0, 0, .1], span=4.35)])
    print(f"Mean vertex error (STL units): {errors['input_mae']:.6f} -> {errors['restored_mae']:.6f}")
    print('OK. See', (folder/'comparison.png').resolve(), flush=True)
    return folder
