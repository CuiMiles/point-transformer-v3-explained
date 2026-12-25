#!/bin/bash
# test-time changes to the released models; $1 = gpu/shard index (0 or 1), run once per card
cd "$(dirname "$0")/.."; export CUDA_VISIBLE_DEVICES=$1; mkdir -p out/ab
S="python -W ignore experiments/eval_seg.py --kind s3dis --weights weights/s3dis.pth --data data/s3dis --shard $1/2"
N="python -W ignore experiments/eval_seg.py --kind nuscenes --weights weights/nuscenes.pth --data data/nuscenes --shard $1/2"
r(){ local n=$1; shift; [ -s out/ab/$n.json ] || "$@" --out out/ab/$n.json 2>&1 | grep -E "mIoU|Error" ; }
for o in shuffle shift z z-trans hilbert hilbert-trans; do r s_order_${o}_$1 $S --order $o; r n_order_${o}_$1 $N --order $o; done
for p in 16 32 64 128; do r s_patch_${p}_$1 $S --patch $p; done
for p in 16 64 256 1024 4096; do r n_patch_${p}_$1 $N --patch $p; done
for k in .5 .25 .1 .05 .02; do r s_keep_${k}_$1 $S --keep $k; r n_keep_${k}_$1 $N --keep $k; done
for d in 15 30 45 90; do r s_rotz_${d}_$1 $S --rotz $d; r n_rotz_${d}_$1 $N --rotz $d; done
for d in 5 10 20 45 90; do r s_tilt_${d}_$1 $S --tilt $d; r n_tilt_${d}_$1 $N --tilt $d; done
r s_grey_$1 $S --grey
r s_fixed_$1 $S --fixed-code; r n_fixed_$1 $N --fixed-code
echo ABLATE DONE $1
