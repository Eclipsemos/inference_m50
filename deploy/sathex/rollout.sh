#!/usr/bin/env bash
# Run on the SatHex node after importing a new, uniquely tagged arm64 image.
set -euo pipefail
image=${1:?Specify a full docker.io/library/sathex-m50 image tag}
[[ $image =~ ^docker\.io/library/sathex-m50:[A-Za-z0-9_.-]+$ ]]
here=$(cd -- "$(dirname -- "$0")" && pwd)
k() { kubectl -n sathex-m50 "$@"; }
sts() { k get sts m50 -o "jsonpath={$1}"; }
k3s ctr images ls -q | grep -Fx "$image"
[[ $(sts .status.readyReplicas) == 2 && $(sts .spec.replicas) == 2 ]]
[[ $(sts .spec.updateStrategy.rollingUpdate.partition) == 0 ]]
[[ $(sts .spec.template.spec.containers[0].name) == qwen ]]
old=$(sts .spec.template.spec.containers[0].image)
[[ "$old" != "$image" ]]
backup=$(mktemp -d /opt/sathex-k3s/m50-rollout.XXXXXXXX)
k get sts m50 -o yaml > "$backup/before.yaml"
printf '%s\n' "$old" > "$backup/old-image"
echo "Previous image $old, snapshot $backup"
patch_image() {
    k patch sts m50 --type=strategic -p \
        "{\"spec\":{\"updateStrategy\":{\"rollingUpdate\":{\"partition\":$1}},\"template\":{\"spec\":{\"containers\":[{\"name\":\"qwen\",\"image\":\"$2\"}]}}}}"
}
rollback() {
    trap - ERR
    echo "Restoring $old" >&2
    patch_image 0 "$old"
    for pod in m50-1 m50-0; do
        # A StatefulSet can wait forever on a failed new pod after a revert.
        if [[ $(k get pod "$pod" -o jsonpath='{.spec.containers[0].image}') == "$image" &&
              $(k get pod "$pod" -o jsonpath='{.status.containerStatuses[0].ready}') != true ]]; then
            k delete pod "$pod" --wait=true --timeout=60s
        fi
    done
    k rollout status sts/m50 --timeout=180s
    exit 1
}
trap rollback ERR
patch_image 1 "$image"
# Wait for the replacement, not the old replica's Ready condition.
for ((i=0; i<90; i++)); do
    current=$(k get pod m50-1 --ignore-not-found -o jsonpath='{.spec.containers[0].image}')
    if [[ $current == "$image" ]]; then break; fi
    sleep 2
done
[[ $current == "$image" ]]
k wait pod/m50-1 --for=condition=Ready --timeout=120s
python3 "$here/verify.py" "$image" --canary
patch_image 0 "$image"
k rollout status sts/m50 --timeout=180s
python3 "$here/verify.py" "$image"
trap - ERR
