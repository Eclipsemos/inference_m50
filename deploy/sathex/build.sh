#!/usr/bin/env bash
# Offline image for SatHex Ubuntu 22.04 arm64 with docker and K3s containerd.
set -euo pipefail
here=$(cd -- "$(dirname -- "$0")" && pwd)
src=${1:-"$here/../../inference"}
image=${2:-sathex-m50:driver-m49-1}
[[ $(uname -m) == aarch64 && -f "$src/deps/tokenizers/tokenizers.abi3.so" ]]
if docker image inspect "$image" >/dev/null 2>&1; then
    echo "Choose a fresh image tag" >&2
    exit 1
fi
root=$(mktemp -d)
trap 'rm -rf -- "$root"' EXIT
mkdir -p "$root"/{dev,proc,sys,tmp,etc,app,model,lib,usr/bin,usr/lib,run}
chmod 1777 "$root/tmp"
cp /usr/bin/python3.10 "$root/usr/bin/"
cp -a /usr/lib/python3.10 "$root/usr/lib/"
cp -L /lib/ld-linux-aarch64.so.1 "$root/lib/"
cp -a /usr/lib/python3/dist-packages/numpy "$src/deps/tokenizers" "$root/app/"
cp "$src"/{qwen35,engine,server,chat,houmo_gguf,mtp,sampling,vision,astra,runtime_plan}.py "$root/app/"
cp "$src"/{m50_runtime,xh2_device,xh2_packet,xh2_runtime,hmm,hmm_execution,hmm_weights}.py "$root/app/"
cp "$here/start.py" "$root/app/"
printf 'app:x:1001:1001:app:/tmp:/bin/false\n' > "$root/etc/passwd"
printf 'app:x:1001:\n' > "$root/etc/group"
# Resolve only the OS libraries needed by CPython, NumPy and tokenizers.
find "$root/app" "$root/usr/lib/python3.10/lib-dynload" "$root/usr/bin" \
    -type f \( -name '*.so' -o -name python3.10 \) -exec ldd {} + |
    awk '$2=="=>" && $3 ~ /^\/(usr\/)?lib\// {print $3}' | sort -u |
    while read -r f; do cp -L "$f" "$root/lib/"; done
if find "$root" -iname '*tcim*' -o -iname '*hal_xh2*' -o -iname '*_m50_native*' | grep .; then
    echo "Unexpected vendor user space" >&2
    exit 1
fi
chmod -R a+rX "$root"
tar -C "$root" --owner=0 --group=0 --exclude='__pycache__' --exclude='*/tests/*' -cf - . |
    docker import --change 'USER 1001:1001' --change 'ENV PYTHONPATH=/app' \
    --change 'CMD ["/usr/bin/python3.10","-B","-u","/app/start.py"]' - "$image"
docker run --rm --network none --read-only --cap-drop ALL "$image" /usr/bin/python3.10 -B -c '
import qwen35,server,tokenizers,numpy,importlib.util,m50_runtime
assert m50_runtime.get_runtime().BACKEND == "Xh2Driver"
assert not any(importlib.util.find_spec(n) for n in ("tcim_lite","pytcim","_m50_native"))
print("Driver imports OK",numpy.__version__,tokenizers.__version__)'
docker save "$image" | k3s ctr images import -
docker image inspect "$image" --format '{{.Id}}'
