"""Run the ScanNet checkpoint on ARKitScenes meshes (a dataset it never saw) and draw a contact sheet."""
import argparse
from pathlib import Path
import numpy as np
import torch
from PIL import Image, ImageDraw
from plyfile import PlyData
import common as C
from eval_seg import set_orders

PAL = np.array([[int(h[i:i + 2], 16) for i in (0, 2, 4)] for h in (
    'c3cede e3d9c8 b98a5a d9608a ef7d3b 7a63d6 2f9e79 a8563c 4aa3df 8d6e4f e0b030 5fb0a5 3f7f5f c98bd0 5c6b86 '
    '79c2d8 5a9fd4 3b82b8 8fb7d9 8f97a6').split()], np.uint8)


def mesh(path):
    p = PlyData.read(path)
    v, f = p['vertex'], np.stack(p['face']['vertex_indices']).astype(np.int64)
    xyz = np.stack([v['x'], v['y'], v['z']], 1).astype(np.float32)
    rgb = np.stack([v['red'], v['green'], v['blue']], 1).astype(np.float32)
    a, b, c = (xyz[f[:, i]] for i in range(3))
    fn = np.cross(b - a, c - a)
    n = np.zeros_like(xyz)
    for i in range(3):
        np.add.at(n, f[:, i], fn)
    return xyz, rgb, n / (np.linalg.norm(n, axis=1, keepdims=True) + 1e-9), f


def dense(xyz, rgb, n, f, step=.02, seed=0):
    """The meshes are coarser than ScanNet's; sample the faces so that every 2 cm voxel is filled."""
    rng = np.random.default_rng(seed)
    a, b, c = (xyz[f[:, i]] for i in range(3))
    area = np.linalg.norm(np.cross(b - a, c - a), axis=1) / 2
    k = rng.poisson(area / step ** 2 * 2.5)
    i = np.repeat(np.arange(len(f)), k)
    u, v = rng.random((2, len(i), 1)).astype(np.float32)
    s = u + v > 1
    u, v = np.where(s, 1 - u, u), np.where(s, 1 - v, v)
    mix = lambda x: x[f[i, 0]] * (1 - u - v) + x[f[i, 1]] * u + x[f[i, 2]] * v
    m = mix(n)
    return mix(xyz), mix(rgb), m / (np.linalg.norm(m, axis=1, keepdims=True) + 1e-9)


def infer(m, xyz, rgb, n):
    c = C.center(torch.from_numpy(xyz).cuda())
    g, inv, cnt = C.voxelize(c, m.grid)
    ix = next(C.fragments(inv, cnt, False))
    x = C.features('scannet', c[ix], torch.from_numpy(rgb).cuda()[ix], torch.from_numpy(n).cuda()[ix])
    with torch.inference_mode():
        return ix.cpu().numpy(), g[ix].cpu().numpy(), torch.softmax(m(g[ix], x).float(), 1).cpu().numpy()


def view(p, col, n, az=-.9, el=.9, size=360):
    fw = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
    rt, up = np.array([-np.sin(az), np.cos(az), 0]), None
    up = np.cross(fw, rt)
    keep = n @ fw > 0
    q, col = p[keep] - (p.max(0) + p.min(0)) / 2, col[keep]
    x, y, z = q @ rt, q @ up, q @ fw
    s = size * .92 / max(np.ptp(x), np.ptp(y))
    o = np.argsort(z)
    im = np.full((size, size, 3), 255, np.uint8)
    X, Y = (size / 2 + (x - (x.max() + x.min()) / 2) * s).astype(int)[o], (size / 2 - (y - (y.max() + y.min()) / 2) * s).astype(int)[o]
    for dx in (0, 1):
        for dy in (0, 1):
            im[np.clip(Y + dy, 0, size - 1), np.clip(X + dx, 0, size - 1)] = col[o]
    return im


if __name__ == '__main__':
    a = argparse.ArgumentParser()
    a.add_argument('--dir'), a.add_argument('--weights'), a.add_argument('--out'), a.add_argument('--shard', default='0/1')
    a = a.parse_args()
    m = C.load('scannet', a.weights)
    set_orders(m, 'shift')
    i, k = map(int, a.shard.split('/'))
    tiles = []
    for p in sorted(Path(a.dir).glob('*.ply'))[i::k]:
        try:
            xyz, rgb, n, f = mesh(p)
        except Exception as e:
            print(p.stem, 'unreadable', e)
            continue
        d = dense(xyz, rgb, n, f)
        ix, g, prob = infer(m, *d)
        pred, conf = prob.argmax(1), prob.max(1).mean()
        P, col, N = (x[ix] for x in d)
        cls = np.bincount(pred, minlength=20)
        im = Image.fromarray(np.concatenate([view(P, col.astype(np.uint8), N), view(P, PAL[pred], N)], 1))
        ImageDraw.Draw(im).text((6, 4), f'{p.stem} {len(ix)//1000}k conf {conf:.2f}', fill=(0, 0, 0))
        tiles.append(im)
        print(p.stem, len(xyz), len(ix), np.ptp(P, 0).round(1).tolist(), round(float(conf), 3), {C.SCANNET[j]: int(cls[j]) for j in cls.argsort()[::-1][:8] if cls[j] > 200}, flush=True)
    W, H = tiles[0].size
    sheet = Image.new('RGB', (W * 3, H * ((len(tiles) + 2) // 3)), 'white')
    for j, t in enumerate(tiles):
        sheet.paste(t, (j % 3 * W, j // 3 * H))
    sheet.save(a.out)
