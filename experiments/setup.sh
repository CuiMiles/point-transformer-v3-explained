#!/bin/bash
# the authors' model file, unmodified, at a fixed commit of the legacy branch
set -e; cd "$(dirname "$0")"; mkdir -p third_party
R=https://raw.githubusercontent.com/Pointcept/PointTransformerV3/${PTV3_COMMIT:-3229e9b7de1770c8ad17c316f8e349982de509f8}
mkdir -p third_party/ptv3/serialization
curl -sSf --retry 6 --retry-all-errors -o third_party/ptv3/model.py $R/model.py
for f in __init__ default hilbert z_order; do curl -sSf --retry 6 --retry-all-errors -o third_party/ptv3/serialization/$f.py $R/serialization/$f.py; done
touch third_party/ptv3/__init__.py; ls -la third_party/ptv3
