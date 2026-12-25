# Point Transformer V3, explained and tested

**[Open the page](https://cuimiles.github.io/point-transformer-v3-explained/)**

An interactive project page for **Point Transformer V3: Simpler, Faster, Stronger** (Wu et al., CVPR 2024 Oral), [arXiv 2312.10035](https://arxiv.org/abs/2312.10035).
This is an independent student project. It was not made by the authors, whose code is at [Pointcept/PointTransformerV3](https://github.com/Pointcept/PointTransformerV3).

## What is on the page

- An opening that takes a real room scan through the four steps of the method, with a handle to compare input and prediction.
- The idea in two short paragraphs, with the speed and accuracy the paper reports for five models.
- The network as a U, with the scan drawn at every stage. A large view plays what happens inside a block: cells, curve, groups, attention, the next curve, and merging.
- An explorer: click a point, choose a curve and a group size, and see which true neighbours stay in its group.
- The attention of the released model for chosen points in every encoder stage, next to the 16 nearest points, the number PTv2 attends to.
- A street scan with predictions, human labels and mistakes.
- A reproduction, timings, and tests of what breaks the model.

## Run the page

No build step. Serve the folder and open it:

```
python3 -m http.server 8766 --directory site
```

## Run the experiments

The scripts were run with Python 3.10, PyTorch 2.7.1 (CUDA 12.6) and spconv 2.3 on RTX 4090 cards.

| Script | What it does |
| --- | --- |
| `experiments/setup.sh` | downloads the authors' model file (CC BY-NC 4.0, not copied here) |
| `experiments/eval_seg.py` | tests released weights on S3DIS Area 5 and nuScenes, in one pass or with the authors' full test |
| `experiments/ablate.sh` | curves, group sizes, fewer points, turned and tipped scenes, no colour |
| `experiments/neighbours.py` | how many true neighbours each curve keeps in a group |
| `experiments/latency.py` | timings of search, sorting and each part of the network |
| `experiments/export_scene.py` | features, attention and labels of one scene for the page |
| `experiments/collect.py` | joins all outputs into `site/data/results.json` |
| `tests/curves.mjs` | checks the page's curves against the authors' encoder; needs the keys from `export_scene.py --keys` |
| `tests/groups.mjs` | checks that the groups built in the browser are the groups the released model attended in |
| `tests/numbers.mjs` | compares the numbers in the page's text with the results, and with the paper if you pass its text |
| `tools/film.sh` | records the video from the page itself, frame by frame |

Put the authors' weights in `weights/` (`s3dis.pth`, `nuscenes.pth`), S3DIS as preprocessed by Pointcept in `data/s3dis` and the nuScenes mini set in `data/nuscenes`. Then, for example:

```
bash experiments/setup.sh
python experiments/eval_seg.py --kind s3dis --weights weights/s3dis.pth --data data/s3dis --mode full --out out/s_full.json
bash experiments/ablate.sh 0      # one half of the tests; run it with 1 on a second card
```

In the full nuScenes test, `eval_seg.py` stops once every labelled point is covered.
The authors' protocol also spends a pass on each of the 1,000 or more unlabelled points that the scanner sees on its own car. Set `ALL_PASSES = True` to do the same.

## One thing to know before you run the old weights

The weights released with the paper were trained with a small bug: at the end of a block, the sum with the shortcut was not handed on to the sparse convolution of the next block, which read the output of the MLP alone.
The bug was fixed in the code in March 2024. Old weights in the corrected code lose most of their accuracy.
`experiments/common.py` restores the old behaviour (`STALE = True`).

## The S3DIS model is a variant

The S3DIS weights the authors released keep the relative position encoding (`enable_rpe=True`) and use groups of 128 points. The ScanNet and nuScenes models have no relative position encoding and use groups of 1,024.

## Data and licences

- Room scans: ARKitScenes (Apple), validation split, cropped. Non-commercial use.
- Street scan: nuScenes (Motional), CC BY-NC-SA 4.0.
- S3DIS and ScanNet were used only for numbers and weights. None of their scans are in this repository.
