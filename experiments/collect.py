"""Sum the shards of every run and write the numbers the page and the report use: site/data/results.json"""
import json, re, sys
from collections import defaultdict
from pathlib import Path

NUSC_PRESENT = None


def scores(c):
    k = len(c)
    tp = [c[i][i] for i in range(k)]
    row = [sum(c[i]) for i in range(k)]                    # truth
    col = [sum(c[j][i] for j in range(k)) for i in range(k)]
    iou = [tp[i] / (row[i] + col[i] - tp[i]) if row[i] + col[i] - tp[i] else 0. for i in range(k)]
    here = [i for i in range(k) if row[i]]                 # classes that occur in the data
    return dict(miou=sum(iou) / k, miou_present=sum(iou[i] for i in here) / len(here), present=len(here), acc=sum(tp) / sum(row),
                macc=sum(tp[i] / row[i] for i in here) / len(here), iou=[round(v, 4) for v in iou])


def merge(files):
    c, items, sec = None, 0, 0
    for f in files:
        d = json.loads(Path(f).read_text())
        m = d['confusion']
        c = m if c is None else [[a + b for a, b in zip(x, y)] for x, y in zip(c, m)]
        items, sec = items + d['items'], sec + d['seconds']
    return {k: round(v, 4) if isinstance(v, float) else v for k, v in scores(c).items()} | dict(items=items, seconds=round(sec, 1), shards=len(files))


if __name__ == '__main__':
    src, dst = Path(sys.argv[1]), Path(sys.argv[2])
    out = dict(s3dis={}, nuscenes={})
    for name, key, want in (('s_single', 's3dis', 2), ('n_single', 'nuscenes', 1), ('s_full', 's3dis', 4), ('n_full', 'nuscenes', 4)):
        f = sorted(src.glob(f'{name}*.json'))
        if len(f) == want:
            out[key][name[2:]] = merge(f)
        else:
            print('incomplete:', name, len(f), 'of', want)
    runs = defaultdict(list)
    for f in sorted((src / 'ab').glob('*.json')):
        runs[re.sub(r'_[01]$', '', f.stem)].append(f)
    for n, f in runs.items():
        if len(f) != 2:
            print('incomplete:', n)
            continue
        out['s3dis' if n[0] == 's' else 'nuscenes'][n[2:]] = {k: v for k, v in merge(f).items() if k in ('miou', 'miou_present', 'present', 'acc', 'items')}
    if (src / 'latency.json').exists():
        out['latency'] = json.loads((src / 'latency.json').read_text())
    dst.write_text(json.dumps(out, separators=(',', ':')))
    for k in ('s3dis', 'nuscenes'):
        for n, v in out[k].items():
            print(f"{k:9}{n:22} mIoU {v['miou']:.4f}  present {v['miou_present']:.4f} ({v['present']})  acc {v['acc']:.4f}  items {v['items']}")
