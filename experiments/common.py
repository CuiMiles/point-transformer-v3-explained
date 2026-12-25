"""Shared code: the authors' released PTv3 model file, their checkpoints, and Pointcept's test-time
data handling, rewritten here so that no other package is needed.

`setup.sh` fetches the authors' model file (legacy branch, unmodified) into `third_party/ptv3`.
"""
import sys, types
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'third_party'))


def _segment_csr(src, ptr, reduce='sum'):
    """The one torch_scatter function the model file calls."""
    n = ptr.diff()
    idx = torch.repeat_interleave(torch.arange(len(n), device=src.device), n)
    out = torch.zeros((len(n), *src.shape[1:]), dtype=src.dtype, device=src.device)
    how = {'sum': 'sum', 'mean': 'mean', 'max': 'amax', 'min': 'amin'}[reduce]
    return out.scatter_reduce_(0, idx.view(-1, *[1] * (src.dim() - 1)).expand_as(src), src, how, include_self=False)


try:
    import torch_scatter  # noqa: F401
except ImportError:
    sys.modules['torch_scatter'] = types.SimpleNamespace(segment_csr=_segment_csr)

from ptv3.model import Block, PointTransformerV3, SerializedAttention  # noqa: E402

# The released checkpoints were trained with a version of the code whose Block.forward ended in
#     point.sparse_conv_feat.replace_feature(point.feat)          # result thrown away
# so the convolution of every later block in a stage reads the previous block's MLP output instead of
# its full output. The current model file assigns the result (fixed in March 2024), and the old
# checkpoints do not work in it. STALE = True restores what they were trained with.
STALE = True


def block_forward(self, point):
    shortcut = point.feat
    point = self.cpe(point)
    point.feat = shortcut + point.feat
    shortcut = point.feat
    if self.pre_norm:
        point = self.norm1(point)
    point = self.drop_path(self.attn(point))
    point.feat = shortcut + point.feat
    if not self.pre_norm:
        point = self.norm1(point)
    shortcut = point.feat
    if self.pre_norm:
        point = self.norm2(point)
    point = self.drop_path(self.mlp(point))
    point.feat = shortcut + point.feat
    if not self.pre_norm:
        point = self.norm2(point)
    if not STALE:
        point.sparse_conv_feat = point.sparse_conv_feat.replace_feature(point.feat)
    return point


CHUNK = 2 ** 25   # attention weights computed at once, so that large rooms fit in 24 GB
WATCH = []        # callables that receive (module, point, order, weights) for the attention maps


def attention_forward(self, point):
    """The released non-flash attention, computed a few patches at a time."""
    from ptv3.model import offset2bincount
    self.patch_size = K = min(offset2bincount(point.offset).min().tolist(), self.patch_size_max)
    H, c = self.num_heads, self.channels
    pad, unpad, _ = self.get_padding_and_inverse(point)
    order = point.serialized_order[self.order_index][pad]
    inverse = unpad[point.serialized_inverse[self.order_index]]
    qkv = self.qkv(point.feat)
    out, step = [], max(1, CHUNK // (H * K * K))
    for o in order.view(-1, K).split(step):
        q, k, v = qkv[o].view(len(o), K, 3, H, c // H).permute(2, 0, 3, 1, 4).unbind(0)
        bias = None
        if self.enable_rpe:
            g = point.grid_coord[o]
            bias = self.rpe(g.unsqueeze(2) - g.unsqueeze(1))
        if WATCH:
            w = (q * self.scale) @ k.transpose(-2, -1)
            w = torch.softmax(w if bias is None else w + bias, -1)
            for f in WATCH:
                f(self, point, o, w)
            y = w @ v
        else:
            y = nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=bias)
        out.append(y.transpose(1, 2).reshape(-1, c))
    point.feat = self.proj_drop(self.proj(torch.cat(out)[inverse]))
    return point


Block.forward = block_forward
SerializedAttention.forward = attention_forward

S3DIS = 'ceiling floor wall beam column window door table chair sofa bookcase board clutter'.split()
NUSC = ('barrier bicycle bus car construction_vehicle motorcycle pedestrian traffic_cone trailer truck '
        'driveable_surface other_flat sidewalk terrain manmade vegetation').split()
SCANNET = ('wall floor cabinet bed chair sofa table door window bookshelf picture counter desk curtain '
           'refridgerator shower toilet sink bathtub otherfurniture').split()

# in_channels, classes, voxel size, patch size, relative position bias
KINDS = {
    's3dis': (6, 13, .02, 128, True),
    'nuscenes': (4, 16, .05, 1024, False),
    'scannet': (6, 20, .02, 1024, False),
}


class Segmentor(nn.Module):
    def __init__(self, kind):
        super().__init__()
        c, k, self.grid, patch, rpe = KINDS[kind]
        self.kind = kind
        self.backbone = PointTransformerV3(
            in_channels=c, enc_patch_size=(patch,) * 5, dec_patch_size=(patch,) * 4, dec_depths=(2, 2, 2, 2),
            enable_rpe=rpe, enable_flash=False, upcast_attention=rpe, upcast_softmax=rpe)
        self.seg_head = nn.Linear(64, k)

    def forward(self, grid_coord, feat):
        n = len(feat)
        p = dict(coord=grid_coord.float() * self.grid, grid_coord=grid_coord, feat=feat,
                 offset=torch.tensor([n], device=feat.device))
        return self.seg_head(self.backbone(p).feat)


def load(kind, path, device='cuda'):
    m = Segmentor(kind)
    sd = torch.load(path, map_location='cpu', weights_only=False)['state_dict']
    sd = {k.removeprefix('module.'): v for k, v in sd.items() if not k.startswith(('module.criteria', 'criteria'))}
    m.load_state_dict(sd, strict=True)
    return m.eval().to(device)


def attentions(m):
    return [a for a in m.modules() if isinstance(a, SerializedAttention)]


def voxelize(coord, grid):
    """grid coordinates of every point, the voxel each point falls in, points per voxel"""
    g = torch.floor(coord / grid).long()
    g = g - g.amin(0)
    s = g.amax(0) + 1
    key = (g[:, 0] * s[1] + g[:, 1]) * s[2] + g[:, 2]
    _, inv, cnt = torch.unique(key, return_inverse=True, return_counts=True)
    return g, inv, cnt


def fragments(inv, cnt, every=True, scored=None):
    """Pointcept's test split: pass i takes the (i mod count)-th point of every voxel, so that all
    points are predicted once. With every=False only the first pass is used. With a mask of scored points
    it stops once those are covered: a laser scanner sees its own car in a few voxels that hold over a
    thousand unlabelled points each, and every one of them would cost a pass over the whole street."""
    order = torch.argsort(inv, stable=True)
    start = torch.cumsum(cnt, 0) - cnt
    passes = 1 if not every else int(cnt.max() if scored is None else cnt[inv[scored]].max())
    for i in range(passes):
        yield order[start + i % cnt]


def center(c):
    c = c.clone()
    lo, hi = c.amin(0), c.amax(0)
    c[:, :2] -= (lo[:2] + hi[:2]) / 2
    c[:, 2] -= lo[2]
    return c


def features(kind, coord, color=None, normal=None, strength=None):
    if kind == 'nuscenes':
        return torch.cat([coord, strength], 1)
    return torch.cat([color / 127.5 - 1, normal], 1)


def confusion(gt, pred, k):
    v = (gt >= 0) & (gt < k)
    return torch.bincount(gt[v] * k + pred[v], minlength=k * k).view(k, k)


def scores(C):
    C = C.double()
    tp = C.diag()
    iou = tp / (C.sum(0) + C.sum(1) - tp + 1e-10)
    acc = tp / (C.sum(1) + 1e-10)
    return dict(mIoU=iou.mean().item(), mAcc=acc.mean().item(), allAcc=(tp.sum() / C.sum()).item(),
                iou=[round(x, 4) for x in iou.tolist()])
