"""Everything the page shows about one scene, taken from one real forward pass.

<out>/<name>.bin   per point, in Hilbert order: position u16x3, colour u8x3, normal i8x3, label u8, truth u8
<out>/<name>.st    the cloud at every stage of the network: position u16x3, feature colour u8x3 (PCA)
<out>/<name>.att   attention of a few chosen points in every encoder stage
<out>/<name>.json  counts, sizes, offsets
"""
import argparse, json
from pathlib import Path
import numpy as np
import torch
import common as C
from eval_seg import nusc_frame, nusc_frames, set_orders
from crop import room
from ptv3.serialization import encode


def pca_colours(f, lo=.01, hi=.99):
    f = f.float() - f.float().mean(0)
    _, _, V = torch.linalg.svd(f.T @ f)
    p = f @ V[:3].T
    p = p * torch.where(p.pow(3).mean(0) < 0, -1., 1.)
    a, b = (torch.quantile(p[torch.randperm(len(p), device=p.device)[:200000]], q, dim=0) for q in (lo, hi))
    return ((p - a) / (b - a)).clamp(0, 1)


def pick_queries(x, pred, n, k):
    """one point near the middle of a large object for each of the k most useful classes"""
    skip = {0, 1} if n == 20 else {10, 12, 13, 14, 15}
    cnt = torch.bincount(pred, minlength=n)
    out = []
    for c in cnt.argsort(descending=True).tolist():
        if c in skip or cnt[c] < 30:
            continue
        p = x[pred == c]
        d = (p - p.median(0).values).norm(dim=1)
        out.append((c, torch.nonzero(pred == c)[d.argmin(), 0].item()))
        if len(out) == k:
            break
    for c in skip:      # and one point of a wall and of the floor or road
        if len(out) < k + 2 and cnt[c] > 200:
            p = x[pred == c]
            out.append((c, torch.nonzero(pred == c)[(p - p.mean(0)).norm(dim=1).argmin(), 0].item()))
    return out


def main(a):
    outdoor = a.kind == 'nuscenes'
    m = C.load(a.kind, a.weights)
    set_orders(m, 'shift')
    if outdoor:
        f = [f for f in nusc_frames(a.data, None) if f[0] == a.scene][a.frame]
        r = nusc_frame(a.data, f)
        coord, gt = r['coord'], r['gt']
        near = coord[:, :2].norm(dim=1) < 50
        coord, gt, strength = coord[near], gt[near], r['strength'][near]
        g, inv, cnt = C.voxelize(coord, m.grid)
        ix = next(C.fragments(inv, cnt, False))
        feat = C.features(a.kind, coord[ix], strength=strength[ix])
        s = (strength[ix].clamp(0, .25) / .25).sqrt()
        rgb, normal, gt = (70 + 160 * s).expand(-1, 3), torch.zeros(len(ix), 3).cuda(), gt[ix]
    else:
        xyz, col, nor = room(a.data, a.name)
        coord = C.center(torch.from_numpy(xyz).cuda())
        g, inv, cnt = C.voxelize(coord, m.grid)
        ix = next(C.fragments(inv, cnt, False))
        rgb, normal = torch.from_numpy(col).cuda()[ix], torch.from_numpy(nor).cuda()[ix]
        feat, gt = C.features(a.kind, coord[ix], rgb, normal), torch.full((len(ix),), -1).cuda()
    x, g = coord[ix], g[ix]
    # where the voxel grid starts, seen from the corner of the cloud: lets the page rebuild the same grid
    phase = ((coord / m.grid).floor().amin(0) * m.grid - x.amin(0)) / m.grid

    # Hilbert order first, so that the file order is the sequence the page talks about
    o = encode(g, torch.zeros(len(g), dtype=torch.long).cuda(), int(g.max()).bit_length(), 'hilbert').argsort()
    x, g, feat, rgb, normal, gt = (v[o] for v in (x, g, feat, rgb, normal, gt))
    if a.keys:   # only the authors' curve positions of the model's own voxels, for tests/curves.mjs
        z = torch.zeros(len(g), dtype=torch.long).cuda()
        k = [encode(g, z, int(g.max()).bit_length(), c) for c in ('z', 'z-trans', 'hilbert', 'hilbert-trans')]
        Path(a.out).mkdir(parents=True, exist_ok=True)
        return torch.stack(k).cpu().numpy().astype('<f8').tofile(Path(a.out) / f'{a.name}.f8')

    stages, att, probe = [], {}, {}
    bb = m.backbone
    names = [f'enc{i}' for i in range(5)] + [f'dec{i}' for i in range(3, -1, -1)]
    mods = [getattr(bb.enc, n) for n in names[:5]] + [getattr(bb.dec, n) for n in names[5:]]

    def grab(name):
        def f(_, __, p):
            stages.append(dict(name=name, feat=p.feat.detach(), coord=p.coord.detach(), n=len(p.feat), ch=p.feat.shape[1],
                               up=p.get('pooling_inverse', None)))
        return f
    for n, s in zip(names, mods):
        s.register_forward_hook(grab(n))
    with torch.inference_mode():
        prob = torch.softmax(m(g, feat).float(), 1)
        pred = prob.argmax(1)
        qs = pick_queries(x, pred, prob.shape[1], a.queries)
        # second pass: follow the chosen points down the encoder and keep their attention rows
        up = [s['up'] for s in stages[:5]]
        at, cur = [], torch.tensor([q for _, q in qs]).cuda()
        for i in range(5):
            if i:
                cur = up[i][cur]
            at.append(cur)
        stage_of = {id(b): i for i in range(5) for b in getattr(bb.enc, f'enc{i}').modules() if isinstance(b, C.SerializedAttention)}

        def watch(mod, p, order, w):
            i = stage_of.get(id(mod))
            if i is None:
                return
            for j, q in enumerate(at[i].tolist()):
                hit = torch.nonzero(order == q)
                if len(hit) and (i, j, id(mod)) not in att:
                    h = hit[0]
                    att[i, j, id(mod)] = (order[h[0]].clone(), w[h[0], :, h[1]].mean(0).clone())
        C.WATCH.append(watch)
        first = [{k: v for k, v in s.items()} for s in stages]
        m(g, feat)
        C.WATCH.clear()
        stages = first

    # inside the model positions are voxel numbers times voxel size: put them back where the scan is
    shift = (coord / m.grid).floor().amin(0) * m.grid + m.grid / 2
    lo = x.amin(0)
    ext = (x.amax(0) - lo).max()
    q16 = lambda p: ((p - lo) / ext * 65535).round().clamp(0, 65535).cpu().numpy().astype('<u2').tobytes()
    u8 = lambda v: v.round().clamp(0, 255).cpu().numpy().astype(np.uint8).tobytes()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    # rounding to 16 bits can push a point over the edge of its voxel; step back so the page rebuilds the model's grid
    q, f = np.frombuffer(q16(x), '<u2').reshape(-1, 3).astype(np.int64), ext.item() / 65535 / m.grid
    want, start = g.cpu().numpy(), np.array(phase.tolist())
    for _ in range(4):
        q = (q + np.sign(want - np.floor(q * f - start).astype(np.int64))).clip(0, 65535)
    print('points in another voxel:', int((np.floor(q * f - start) != want).any(1).sum()))
    (out / f'{a.name}.bin').write_bytes(q.astype('<u2').tobytes() + u8(rgb) + (normal * 127).round().cpu().numpy().astype(np.int8).tobytes()
                                       + u8(pred) + (gt % 256).cpu().numpy().astype(np.uint8).tobytes())
    st, off = [], 0
    with open(out / f'{a.name}.st', 'wb') as fh:
        for s in stages:
            full = s['name'] == 'dec0' or s['name'] == 'enc0'
            b = (b'' if full else q16(s['coord'] + shift)) + u8(pca_colours(s['feat']) * 255)
            st.append(dict(name=s['name'], n=s['n'], ch=s['ch'], at=off, own=not full))
            off += len(b)
            fh.write(b)
    rows, off = [], 0
    with open(out / f'{a.name}.att', 'wb') as fh:
        for (i, j, k), (ids, w) in sorted(att.items(), key=lambda t: t[0][:2]):
            ids, keep = torch.unique(ids, return_inverse=True)     # padding repeats some points
            ww = torch.zeros(len(ids), device=w.device).index_add_(0, keep, w)
            b = ids.cpu().numpy().astype('<u4').tobytes() + (ww / ww.max() * 255).round().cpu().numpy().astype(np.uint8).tobytes()
            b += b'\0' * (-len(b) % 4)
            rows.append(dict(stage=i, query=j, n=len(ids), at=off, top=round(ww.max().item(), 5)))
            off += len(b)
            fh.write(b)
    names = C.NUSC if outdoor else C.SCANNET
    info = dict(name=a.name, kind=a.kind, n=len(x), ext=ext.item(), vox=m.grid, phase=phase.tolist(), size=(x.amax(0) - lo).tolist(), stages=st, attention=rows,
                queries=[dict(cls=c, at=[int(t[j]) for t in at]) for j, (c, _) in enumerate(qs)], classes=names,
                counts=torch.bincount(pred, minlength=len(names)).tolist(), conf=prob.amax(1).mean().item(),
                acc=(pred[gt >= 0] == gt[gt >= 0]).float().mean().item() if (gt >= 0).any() else None)
    (out / f'{a.name}.json').write_text(json.dumps(info))
    print(a.name, info['n'], [(s['name'], s['n'], s['ch']) for s in st], [(names[c]) for c, _ in qs], len(rows), info['acc'])


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    for k in ('kind', 'weights', 'data', 'scene', 'name', 'out'):
        p.add_argument('--' + k)
    p.add_argument('--frame', type=int, default=10), p.add_argument('--queries', type=int, default=5)
    p.add_argument('--keys', action='store_true')
    main(p.parse_args())
