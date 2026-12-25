"""Semantic segmentation with the released checkpoints.

--mode single : one pass over one point per voxel, the prediction copied to the voxel's other points
--mode full   : the authors' test protocol: every point is predicted, 5 scales x 2 flips, probabilities added
The remaining options change the input or the attention groups at test time, for the extra experiments.
"""
import argparse, json, math, time
from pathlib import Path
import numpy as np
import torch
import common as C

LIDARSEG = {9: 0, 14: 1, 15: 2, 16: 2, 17: 3, 18: 4, 21: 5, 2: 6, 3: 6, 4: 6, 6: 6, 12: 7, 22: 8, 23: 9, 24: 10,
            25: 11, 26: 12, 27: 13, 28: 14, 30: 15}


def s3dis_rooms(root, area='Area_5'):
    return sorted(p for p in (Path(root) / area).iterdir() if p.is_dir())


def s3dis_room(p):
    r = {k: torch.from_numpy(np.load(p / f'{k}.npy').astype(np.float32)).cuda() for k in ('coord', 'color', 'normal')}
    r['gt'] = torch.from_numpy(np.load(p / 'segment.npy').astype(np.int64).reshape(-1)).cuda()
    r['coord'] = C.center(r['coord'])
    return r


def nusc_frames(root, scenes=('scene-0103', 'scene-0916')):
    m = Path(root) / 'v1.0-mini'
    j = lambda n: json.load(open(m / f'{n}.json'))
    sc = {s['token']: s['name'] for s in j('scene')}
    sample = {s['token']: s for s in j('sample')}
    seg = {s['sample_data_token']: s['filename'] for s in j('lidarseg')}
    out = [(sc[sample[d['sample_token']]['scene_token']], d['timestamp'], d['filename'], seg[d['token']])
           for d in j('sample_data') if d['is_key_frame'] and 'LIDAR_TOP' in d['filename']]
    return sorted(x for x in out if scenes is None or x[0] in scenes)


def nusc_frame(root, f):
    a = np.fromfile(Path(root) / f[2], np.float32).reshape(-1, 5)
    lut = np.full(256, -1, np.int64)
    for k, v in LIDARSEG.items():
        lut[k] = v
    return dict(coord=torch.from_numpy(a[:, :3].copy()).cuda(), strength=torch.from_numpy(a[:, 3:4] / 255).cuda(),
                gt=torch.from_numpy(lut[np.fromfile(Path(root) / f[3], np.uint8)]).cuda())


def rot(axis, deg):
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    m = dict(z=[[c, -s, 0], [s, c, 0], [0, 0, 1]], x=[[1, 0, 0], [0, c, -s], [0, s, c]])[axis]
    return torch.tensor(m, dtype=torch.float32).cuda()


ALL_PASSES = False   # True: also spend passes on points that carry no label (nuScenes: over 1,000 per sweep)


def predict(m, r, full):
    """class probabilities for every point of r"""
    n = len(r['coord'])
    prob = torch.zeros(n, m.seg_head.out_features, device='cuda')
    scored = (r['gt'] >= 0) & (r['gt'] < m.seg_head.out_features) if m.kind == 'nuscenes' and not ALL_PASSES else None
    augs = [(s, f) for f in (0, 1) for s in (.9, .95, 1, 1.05, 1.1)] if full else [(1, 0)]
    for s, f in augs:
        coord, normal = r['coord'] * s, r.get('normal')
        if f:   # RandomFlip(p=1): both horizontal axes
            k = torch.tensor([-1., -1, 1]).cuda()
            coord, normal = coord * k, None if normal is None else normal * k
        g, inv, cnt = C.voxelize(coord, m.grid)
        for ix in C.fragments(inv, cnt, full, scored):
            c = C.center(coord[ix]) if m.kind != 'nuscenes' else coord[ix]
            x = C.features(m.kind, c, *(None if v is None else v[ix] for v in (r.get('color'), normal, r.get('strength'))))
            o = torch.softmax(m(g[ix], x).float(), -1)
            if full:
                prob.index_add_(0, ix, o)
            else:   # one representative per voxel, in voxel order
                prob = o[inv]
    return prob


def set_orders(m, which):
    """which attention orders are used: shuffle (as released), shift (fixed cycle), or one single curve"""
    b = m.backbone
    b.shuffle_orders = which == 'shuffle'
    for x in b.modules():
        if hasattr(x, 'shuffle_orders'):
            x.shuffle_orders = which == 'shuffle'
    if which not in ('shuffle', 'shift'):
        i = b.order.index(which)
        for a in C.attentions(m):
            a.order_index = i


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--kind'), p.add_argument('--weights'), p.add_argument('--data'), p.add_argument('--out')
    p.add_argument('--mode', default='single'), p.add_argument('--shard', default='0/1')
    p.add_argument('--order', default='shuffle'), p.add_argument('--patch', type=int)
    p.add_argument('--keep', type=float, default=1), p.add_argument('--rotz', type=float, default=0)
    p.add_argument('--tilt', type=float, default=0), p.add_argument('--grey', action='store_true')
    p.add_argument('--fixed-code', action='store_true', help='run the checkpoint in the later, corrected model file')
    p.add_argument('--seed', type=int, default=0), p.add_argument('--limit', type=int)
    a = p.parse_args()
    torch.manual_seed(a.seed)
    m = C.load(a.kind, a.weights)
    C.STALE = not a.fixed_code
    set_orders(m, a.order)
    if a.patch:
        for x in C.attentions(m):
            x.patch_size_max = a.patch
    i, n = map(int, a.shard.split('/'))
    items = s3dis_rooms(a.data) if a.kind == 's3dis' else nusc_frames(a.data)
    k = m.seg_head.out_features
    total, rows, t0 = torch.zeros(k, k, dtype=torch.long).cuda(), [], time.time()
    with torch.inference_mode():
        for it in items[:a.limit][i::n]:
            r = s3dis_room(it) if a.kind == 's3dis' else nusc_frame(a.data, it)
            q = dict(r)
            if a.keep < 1:   # remove points at random, then score only the ones left
                keep = torch.rand(len(r['coord']), device='cuda') < a.keep
                q = {x: v[keep] for x, v in r.items()}
            for ax, d in (('z', a.rotz), ('x', a.tilt)):
                if d:
                    R = rot(ax, d).T
                    q['coord'] = q['coord'] @ R
                    if 'normal' in q:
                        q['normal'] = q['normal'] @ R
            if a.grey:
                q['color'] = torch.full_like(q['color'], 127.5)
            c = C.confusion(q['gt'], predict(m, q, a.mode == 'full').argmax(1), k)
            total += c
            rows.append(dict(name=str(it.name if a.kind == 's3dis' else it[2].split('__')[-1]), n=len(q['gt']), acc=round((c.diag().sum() / c.sum()).item(), 4)))
    res = dict(args=vars(a), seconds=round(time.time() - t0, 1), items=len(rows), rows=rows, confusion=total.tolist(), **C.scores(total))
    Path(a.out).write_text(json.dumps(res))
    print(a.out, f"mIoU {res['mIoU']:.4f} mAcc {res['mAcc']:.4f} allAcc {res['allAcc']:.4f} items {len(rows)} {res['seconds']}s", flush=True)
