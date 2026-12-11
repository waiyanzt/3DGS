#!/usr/bin/env bash
# Build the HIP Gaussian rasterizer into gs_rasterizer/libgs_rasterizer.so (Linux / WSL).
#   ./rasterizer_hip/build.sh            # default arch gfx1201
#   ARCH=gfx1100 ./rasterizer_hip/build.sh
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ARCH="${ARCH:-gfx1201}"
HIPCC="${HIPCC:-$( [ -n "${ROCM_PATH:-}" ] && echo "$ROCM_PATH/bin/hipcc" || command -v hipcc || echo "$(rocm-sdk path --bin)/hipcc" )}"
"$HIPCC" -O3 -std=c++17 --offload-arch="$ARCH" -shared -fPIC \
  -I"$HERE/src" -I"$HERE/third_party/glm" \
  "$HERE"/src/{rasterizer_impl,forward,backward,capi}.hip \
  -o "$HERE/gs_rasterizer/libgs_rasterizer.so"
echo "Built $HERE/gs_rasterizer/libgs_rasterizer.so"
