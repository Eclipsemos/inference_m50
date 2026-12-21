#!/usr/bin/env bash
# Build only our binding. The SDK headers and libraries stay in their installation.
set -euo pipefail
here=$(cd -- "$(dirname -- "$0")" && pwd)
sdk=$(cd -- "${1:?Usage: build_native.sh SDK_ROOT [OUTPUT_DIR]}" && pwd)
dest=${2:-$here}
python=${M50_PYTHON:-python3}
test -r "$sdk/include/tcim/tcim_runtime.h"
test -r "$sdk/lib/libtcim_runtime_lite.so"
suffix=$("$python" -c 'import sysconfig; print(sysconfig.get_config_var("EXT_SUFFIX"))')
includes=$("$python" -m pybind11 --includes)
read -r -a flags <<< "$includes"
if [[ ${M50_WORKSPACE_PROBE:-0} == 1 ]]; then
    flags+=(-DM50_WORKSPACE_PROBE)
fi
mkdir -p "$dest"
tmp=$(mktemp "$dest/.m50-build.XXXXXXXX")
trap 'rm -f -- "$tmp"' EXIT
"${CXX:-g++}" -std=c++17 -O2 -shared -fPIC -fvisibility=hidden \
    "${flags[@]}" -I"$sdk/include" "$here/m50_native.cpp" \
    -L"$sdk/lib" -Wl,-rpath,"$sdk/lib" -ltcim_runtime_lite -o "$tmp"
mv -f -- "$tmp" "$dest/_m50_native$suffix"
printf 'Built %s\n' "$dest/_m50_native$suffix"
