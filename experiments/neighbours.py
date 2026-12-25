"""How many of a point's true nearest neighbours land in its attention group?

For each room, 4,000 random points are taken. Their 16 nearest neighbours are found exactly, then
counted as kept when the group of P points cut from a curve contains them. 'any' is the union of the four
curves, which is what the model reaches by changing the curve from block to block.
"""
import argparse, json
from pathlib import Path
import torch
import common as C
from eval_seg import nusc_frame, nusc_frames, s3dis_room, s3dis_rooms
from ptv3.serialization import encode

CURVES = ('z', 'z-trans', 'hilbert', 'hilbert-trans')
SIZES = (16, 32, 64, 128, 256, 512, 1024, 2048, 4096)


def groups(grid, curve, size):
    """group index of every point, with the released padding rule left out (it only copies points)"""
    n = len(grid)
    depth = int(grid.max()).bit_length()
    code = encode(grid, torch.zeros(n, dtype=torch.long, device=grid.device), depth, curve)
    rank = torch.empty_like(code)
    rank[code.argsort()] = torch.arange(n, device=grid.device)
    return rank // size


def run(coord, grid_size, k=16, q=4000):
    g, inv, cnt = C.voxelize(coord, grid_size)
    ix = next(C.fragments(inv, cnt, False))
    g, x = g[ix], coord[ix]
    if len(x) < 5000:
        return None
    s = torch.randperm(len(x), device=x.device)[:q]
    nn = torch.cat([torch.cdist(x[t], x).topk(k + 1, largest=False).indices[:, 1:] for t in s.split(500)])
    out = {}
    for p in SIZES:
        hit = torch.stack([(groups(g, c, p)[nn] == groups(g, c, p)[s, None]) for c in CURVES])
        out[p] = [*hit.float().mean((1, 2)).tolist(), hit.any(0).float().mean().item(), hit[[0, 1]].any(0).float().mean().item(),
                  hit[[2, 3]].any(0).float().mean().item()]
    return out, len(x)


if __name__ == '__main__':
    a = argparse.ArgumentParser()
    a.add_argument('--data'), a.add_argument('--kind'), a.add_argument('--out')
    a = a.parse_args()
    torch.manual_seed(0)
    if a.kind == 's3dis':
        res = [run(s3dis_room(p)['coord'], .02) for p in s3dis_rooms(a.data)]
    else:
        res = [run(nusc_frame(a.data, f)['coord'], .05) for f in nusc_frames(a.data)]
    res = [r for r in res if r]
    mean = {p: torch.tensor([r[0][p] for r in res]).mean(0).tolist() for p in SIZES}
    Path(a.out).write_text(json.dumps(dict(columns=[*CURVES, 'any', 'z+zt', 'h+ht'], scenes=len(res), points=[r[1] for r in res], mean=mean)))
    for p, v in mean.items():
        print(p, [round(x, 3) for x in v])
