import contextlib
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
from importlib.util import find_spec

if find_spec('torch') is None or find_spec('scipy') is None:
    raise unittest.SkipTest('Install requirements-v3.txt for MeshRestore3D tests')

import torch

import restore_stl
from mesh3d.demo import quickstart, DEMO_WEIGHTS
from mesh3d import data, engine, infer, network, surface


class TestMesh(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        torch.manual_seed(9)

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        data.demo(self.root/'clean')
        self.original = self.root/'clean/train/plate0.stl'
        self.v, self.f = surface.read(self.original)
        self.s = surface.Surface(self.v, self.f)

    def test_io(self):
        second = self.root/'second.stl'
        surface.write(second, self.v, self.f)
        v, f = surface.read(second)
        np.testing.assert_array_equal(v[f], self.v[self.f])
        ascii_path = self.root/'ascii.stl'
        ascii_path.write_text('solid a\nfacet normal 0 0 1\nouter loop\nvertex 0 0 0\n'
                              'vertex 1 0 0\nvertex 0 1 0\nendloop\nendfacet\nendsolid a')
        self.assertEqual(len(surface.read(ascii_path)[1]), 1)
        ascii_path.write_text('bad')
        with self.assertRaises(ValueError):
            surface.read(ascii_path)

    def test_unsafe_and_coverage(self):
        count = np.zeros(len(self.v))
        for ids, f, w in self.s.tiles(256):
            self.assertLessEqual(len(ids), 256)
            border = surface.connectivity(f, len(ids))[2]
            count[ids] += w*(~border)
        self.assertTrue((count[~self.s.unsafe] > 0).all())
        pin = infer.masks(self.s, {'protect': {'seat': [[-1,-1,-1],[1,1,1]]}})
        self.assertTrue(pin[(np.abs(self.v)<1).all(1)].all())
        self.assertTrue(pin[self.s.unsafe].all())

    def test_nearby_sheets(self):
        v = np.vstack([self.v, self.v+[0,0,1e-4]])
        f = np.vstack([self.f, self.f+len(self.v)])
        ids, _, _ = surface.Surface(v, f).patch(300, 128)
        self.assertTrue((ids<len(self.v)).all())

    def test_guard(self):
        delta = np.zeros_like(self.v)
        delta[~self.s.unsafe] = [2.,0.,.4]
        out, how_many = surface.guard(self.v, self.f, delta, self.s.unsafe, .2)
        self.assertGreater(how_many, 0)
        self.assertLessEqual(surface.length(out-self.v).max(), .20001)
        np.testing.assert_array_equal(out[self.s.unsafe], self.v[self.s.unsafe])
        self.assertTrue(((surface.cross(out,self.f)*surface.cross(self.v,self.f)).sum(1)>0).all())

    def test_equivariance_and_backward(self):
        ids, f, w = self.s.patch(500, 192)
        graph = network.Graph(f, len(ids), 'cpu')
        model = network.MeshRestore(16, 1, 2)
        x = torch.tensor(self.v[ids]*5)
        R = torch.tensor([[0.,1.,0.],[-1.,0.,0.],[0.,0.,1.]])
        state = model(x, graph)
        rotated = model(x@R+1,graph)[-1][0]
        torch.testing.assert_close(rotated, state[-1][0]@R+1, atol=1e-5, rtol=1e-5)
        network.loss(state, x, x, graph, torch.tensor(w)).backward()
        for p in model.parameters():
            self.assertIsNotNone(p.grad)
            self.assertTrue(torch.isfinite(p.grad).all())

    def test_split(self):
        copy = self.root/'clean/val/duplicate.stl'
        copy.write_bytes(self.original.read_bytes())
        with self.assertRaisesRegex(ValueError, 'Duplicate'):
            data.sample_sets(self.root/'clean', 1)

    def test_train_resume_export(self):
        with contextlib.redirect_stdout(io.StringIO()):
            cache, run = self.root/'cache', self.root/'run'
            data.build(self.root/'clean', cache, 192, 1)
            args = SimpleNamespace(cache=cache, run=run, resume=False, seed=42, lr=.001,
                                   blur_fraction=.25,epochs=1,width=16,steps=1,blocks=1,accum=3)
            engine.train(args, 'cpu')
            args.resume, args.epochs = True, 2
            engine.train(args, 'cpu')
            self.assertEqual(engine.load(run/'last.pt','cpu')[1]['epoch'], 2)
            args = SimpleNamespace(input=self.original, output=self.root/'output.stl',
                                   weights=run/'best.pt', patch_size=None, strength=.8,
                                   settings=None,max_move=.01)
            infer.restore(args, 'cpu')
            meta = json.loads(args.output.with_suffix('.json').read_text())
            self.assertEqual(meta['uncovered_interior'],0)
            v,f = surface.read(args.output)
            self.assertEqual(len(f),len(self.f))
            self.assertLessEqual(surface.length(v[f]-self.v[self.f]).max(), .01001)
            with self.assertRaises(ValueError):
                infer.restore(args, 'cpu')


    def test_demo_round_trip(self):
        with contextlib.redirect_stdout(io.StringIO()):
            folder = quickstart(self.root, 'cpu')
        self.assertTrue((folder/'comparison.png').is_file())
        meta = json.loads((folder/'restored.json').read_text())
        self.assertEqual(meta['intersections']['after'], 0)
        self.assertGreater(meta['moved'], 0)
        errors = json.loads((folder/'metrics.json').read_text())
        self.assertLess(errors['restored_mae'], errors['input_mae'])

    def test_v3_batch_and_settings(self):
        root, output = self.root/'сканы', self.root/'out'
        source = root/'a'/'part.stl'
        source.parent.mkdir(parents=True)
        source.write_bytes(self.original.read_bytes())
        (root/'other.STL').write_bytes(source.read_bytes())
        settings = self.root/'settings.json'
        settings.write_text(json.dumps({'part.stl': {'protect': {'all': [[-5]*3, [5]*3]}}}))
        args = ['--input', str(root), '--output', str(output), '--settings', str(settings),
                '--model', 'v3', '--device', 'cpu', '--threads', '2', '--weights', str(DEMO_WEIGHTS)]
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(restore_stl.main(args), 0)
            self.assertEqual(restore_stl.main(args), 1)  # Existing files are preserved.
        v, f = surface.read(output/'improved/a/part.stl')
        np.testing.assert_array_equal(v[f], self.v[self.f])
        meta = json.loads((output/'work/other/other_v3.json').read_text())
        self.assertGreater(meta['moved'], 0)
        self.assertTrue((output/'batch-report.csv').is_file())

    def test_default_v2_and_mismatched_weights(self):
        output = self.root/'v2'
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(restore_stl.main(['--input', str(self.original), '--output', str(output),
                                               '--views', '1', '--device', 'cpu']), 0)
        self.assertTrue((output/'plate0_neural.stl').exists())
        with self.assertRaisesRegex(ValueError, 'U-Net'):
            engine.load(DEMO_WEIGHTS.with_name('neural_v2.pt'), 'cpu')


if __name__ == '__main__':
    unittest.main()
