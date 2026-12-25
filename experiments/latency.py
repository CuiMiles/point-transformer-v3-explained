"""Timings on one RTX 4090. Run on an idle card.

1. finding 16 neighbours exactly (brute force on the GPU, as PTv2's code does) against sorting by curve
2. where one forward pass of PTv3 spends its time, part by part
3. forward time and memory against the number of points
"""
import argparse, json, time
from contextlib import contextmanager
from pathlib import Path
import numpy as np
import torch
import common as C
from eval_seg import nusc_frame, nusc_frames, s3dis_room, s3dis_rooms, set_orders
from ptv3 import model as M
from ptv3.serialization import encode


def clock(f, reps=7, warm=2):
    t = []
    for i in range(reps + warm):
        torch.cuda.synchronize()
        a = time.perf_counter()
        f()
        torch.cuda.synchronize()
        t.append((time.perf_counter() - a) * 1e3)
    return float(np.median(t[warm:]))


def knn(x, k=16, step=2 ** 28):
    return torch.cat([torch.cdist(q, x).topk(k, largest=False).indices for q in x.split(max(1, step // len(x)))])


def curve(g, order, depth):
    return encode(g, torch.zeros(len(g), dtype=torch.long, device=g.device), depth, order).argsort()


def full_precision_convolutions(m):
    """spconv 2.3 finds no algorithm for these layers in half precision; the rest of the model keeps it"""
    for x in m.modules():
        if type(x).__name__ == 'SubMConv3d':
            def f(t, run=x.forward):
                with torch.autocast('cuda', enabled=False):
                    return run(t.replace_feature(t.features.float()))
            x.forward = f


class Parts:
    """time spent in each kind of module, measured with the card synchronised around every call"""
    def __init__(self, m):
        self.t, self.stack = {}, []
        for x in m.modules():
            kind = self.kind(x)
            if kind:
                x.register_forward_pre_hook(self.enter(kind))
                x.register_forward_hook(self.leave)
        s = M.Point.serialization

        def timed(p, *a, **k):
            with self.span('Sorting along curves'):
                return s(p, *a, **k)
        M.Point.serialization = timed

    @staticmethod
    def kind(x):
        n = type(x).__name__
        return {'SubMConv3d': 'Sparse convolution', 'SerializedAttention': 'Attention', 'MLP': 'MLP', 'LayerNorm': 'Normalisation',
                'SerializedPooling': 'Pooling', 'SerializedUnpooling': 'Unpooling'}.get(n)

    def begin(self, kind):
        torch.cuda.synchronize()
        self.stack.append([kind, time.perf_counter(), 0.])

    def end(self):
        torch.cuda.synchronize()
        kind, a, inner = self.stack.pop()
        d = time.perf_counter() - a
        self.t[kind] = self.t.get(kind, 0) + (d - inner) * 1e3
        if self.stack:
            self.stack[-1][2] += d

    @contextmanager
    def span(self, kind):
        self.begin(kind)
        yield
        self.end()

    def enter(self, kind):
        return lambda *_: self.begin(kind)

    def leave(self, *_):
        self.end()


if __name__ == '__main__':
    a = argparse.ArgumentParser()
    for k in ('s3dis', 'nusc', 'wscan', 'wnusc', 'out'):
        a.add_argument('--' + k)
    a = a.parse_args()
    old = json.loads(Path(a.out).read_text()) if Path(a.out).exists() else {}     # a finished first part is kept
    res = dict(gpu=torch.cuda.get_device_name(), knn=old.get('knn', []), forward=[], parts={})
    r = s3dis_room(max(s3dis_rooms(a.s3dis), key=lambda p: (p / 'coord.npy').stat().st_size))
    big, col, nor = r['coord'], r['color'], r['normal']
    with torch.inference_mode():
        for n in () if res['knn'] else (10_000, 20_000, 50_000, 100_000, 200_000, 400_000, 800_000):
            x = big[torch.randperm(len(big), device='cuda')[:n]]
            g = C.voxelize(x, .01)[0]
            d = int(g.max()).bit_length()
            one = clock(lambda: curve(g, 'hilbert', d))
            four = clock(lambda: [curve(g, o, d) for o in ('z', 'z-trans', 'hilbert', 'hilbert-trans')])
            k = clock(lambda: knn(x), 3 if n <= 200_000 else 1, 1)
            res['knn'].append(dict(n=n, knn=k, hilbert=one, four=four))
            print(res['knn'][-1], flush=True)
        Path(a.out).write_text(json.dumps(res))
        for kind, w in (('scannet', a.wscan), ('nuscenes', a.wnusc)):
            m = C.load(kind, w)
            set_orders(m, 'shift')
            full_precision_convolutions(m)
            if kind == 'scannet':
                def cloud(n):
                    # grow a ball around the room's centre until it holds n voxels: same density at every size
                    g, inv, cnt = C.voxelize(big, .02)
                    ix = next(C.fragments(inv, cnt, False))
                    d = (big[ix, :2] - big[ix, :2].median(0).values).norm(dim=1)
                    ix = ix[d.argsort()[:n]]
                    return g[ix] - g[ix].amin(0), C.features(kind, big[ix], col[ix], nor[ix])
                sizes = (25_000, 50_000, 100_000, 200_000, 400_000)
            else:
                f = nusc_frame(a.nusc, nusc_frames(a.nusc)[53])

                def cloud(n):
                    g, inv, cnt = C.voxelize(f['coord'], .05)
                    ix = next(C.fragments(inv, cnt, False))
                    return g[ix], C.features(kind, f['coord'][ix], strength=f['strength'][ix])
                sizes = (0,)
            for n in sizes:
                g, x = cloud(n)
                torch.cuda.reset_peak_memory_stats()
                with torch.autocast('cuda', torch.float16):
                    t = clock(lambda: m(g, x))
                res['forward'].append(dict(kind=kind, n=len(g), ms=t, gb=torch.cuda.max_memory_allocated() / 1e9))
                print(res['forward'][-1], flush=True)
            g, x = cloud(100_000)
            original = M.Point.serialization
            p = Parts(m)
            with torch.autocast('cuda', torch.float16):
                for i in range(8):
                    if i == 3:
                        p.t = {}
                    with p.span('Other'):
                        m(g, x)
            M.Point.serialization = original
            res['parts'][kind] = dict(n=len(g), ms={k: v / 5 for k, v in p.t.items()})
            print(res['parts'][kind], flush=True)
    Path(a.out).write_text(json.dumps(res))
