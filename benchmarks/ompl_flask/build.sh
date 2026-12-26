#!/usr/bin/env bash
# Builds build/ompl_flask from the benchmarks/ompl submodule. Needs CMake, a C++17 compiler, Eigen and Boost
# (serialization). If Boost is not installed system-wide, point BOOST_PREFIX at a prefix holding it:
#   conda create -y -p benchmarks/.boost -c conda-forge --override-channels libboost-devel
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
BOOST_PREFIX="${BOOST_PREFIX:-$HERE/../.boost}"
[ -f "$HERE/../ompl/CMakeLists.txt" ] || { echo "run: git submodule update --init benchmarks/ompl" >&2; exit 1; }
[ -f "$HERE/../ompl/external/vamp/CMakeLists.txt" ] || git -C "$HERE/../ompl" submodule update --init --depth 1 external/vamp
args=()
[ -d "$BOOST_PREFIX" ] && args+=("-DBoost_ROOT=$BOOST_PREFIX")
cmake -S "$HERE" -B "$HERE/build" -DCMAKE_BUILD_TYPE=Release "${args[@]}"
cmake --build "$HERE/build" --target ompl_flask -j "${JOBS:-8}"
