#!/usr/bin/env bash
# Run inside the Houmo XH2 v1.5.0 conversion image with the workspace at /hmdd.
set -eo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=${M50_WORKSPACE:-/hmdd}
out=${M50_OUTPUT:-$root/exp08}
raw=$root/Qwen3.5-0.8B
zoo=$root/houmo-examples-xh2
stage=${1:-help}
context=${M50_CONTEXT:-262144}
batch=${M50_BATCH:-1}
jobs=${M50_JOBS:-6}
part=${M50_PART:-full}
flash=${M50_FLASH:-2}
kv_bits=${M50_KV_BITS:-}
base=$out
if [[ -n "$kv_bits" ]]; then
    [[ "$kv_bits" == 8 || "$kv_bits" == 16 ]] || { echo "Invalid M50_KV_BITS" >&2; exit 2; }
    if [[ "$batch" != 1 || "$stage" == ptq || "$stage" == reference ]]; then
        echo "KV experiments start from an existing checkpoint and require batch 1" >&2
        exit 2
    fi
    # Both experiments use the same attention operator. The default export
    # without M50_KV_BITS keeps the original MatMul-based graph.
    out=$base/fa-p8-kv$kv_bits
fi
for value in "$context" "$batch" "$jobs"; do
    [[ "$value" =~ ^[1-9][0-9]{0,8}$ ]] || { echo "Expected positive integer: $value" >&2; exit 2; }
done
if (( context < 256 || context > 262144 )); then
    echo "Context must fit one prefill chunk and the exported position table (256..262144)" >&2
    exit 2
fi
[[ "$part" == full || "$part" == first-block ]] || { echo "Invalid M50_PART" >&2; exit 2; }
[[ "$flash" =~ ^[012]$ ]] || { echo "Invalid M50_FLASH" >&2; exit 2; }
if [[ "$stage" == pack && ( "$part" != full || "$batch" != 1 ) ]]; then
    echo "GGUF packaging requires the full model and batch 1" >&2
    exit 2
fi
if [[ "$stage" == build || "$stage" == pack ]]; then
    if [[ "$part" == first-block ]]; then out=$out/first-block; fi
    quant=$out/hmquant
    variant=ctx$context-b$batch
    if [[ "$flash" != 2 ]]; then variant=$variant-fa$flash; fi
    if [[ "$variant" != ctx262144-b1 ]]; then out=$out/variants/$variant; fi
    echo "Output directory: $out"
fi
if [[ "$stage" == pack && "${M50_PACKER:-vendor}" == independent ]]; then
    # This branch needs only the two compiled graphs, HF assets and embedding.
    export PYTHONPATH="$here/..:${PYTHONPATH:-}"
    size=$context
    if (( context % 1024 == 0 )); then size=$((context / 1024))k; fi
    dest=$out/Qwen3.5-0.8B-xh2-w8a16${kv_bits:+-fa-p8-kv$kv_bits}-$size.gguf
    test ! -e "$dest" || { echo "Already exists: $dest" >&2; exit 1; }
    mapfile -t embeddings < <(find "$quant" -type f -name '*embedding.pt')
    if (( ${#embeddings[@]} != 1 )); then
        echo "Expected one embedding.pt, got ${#embeddings[@]}" >&2
        exit 1
    fi
    staging=$(mktemp -d "$out/pack.XXXXXX")
    python -m conversion.pack_gguf --hf "$raw" --embedding "${embeddings[0]}" \
        --prefill "$out/build/qwen3.5-0.8b_prefill.hmm" \
        --decoder "$out/build/qwen3.5-0.8b_decode.hmm" --strip \
        --name Qwen3.5-0.8B --size-label 0.8B --outfile "$staging/model.gguf"
    python -m conversion.check_graphs "$staging/model.gguf" "$context" --kv-bits "${kv_bits:-16}"
    mv -n "$staging/model.gguf" "$dest"
    rmdir "$staging"
    (cd "$out" && sha256sum "$(basename "$dest")" > SHA256SUMS)
    exit 0
fi
cd "$zoo"
source env.sh >/dev/null
set -u
export PYTHONPATH="$root/qwen-deps:$zoo/hmatc:$here/../inference:$PYTHONPATH"
export USER=${USER:-m50} LOGNAME=${LOGNAME:-m50}
export TORCHINDUCTOR_CACHE_DIR="$HOME/torchinductor"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=6 NUMEXPR_MAX_THREADS=6
cd models/llm/qwen3.5
args=(--model_name qwen3.5 --model_size 0.8b)
mkdir -p "$out"

case "$stage" in
    ptq)
        if [[ -e "$out/hmquant" || -e "$out/qwen3.5_quant" ]]; then
            echo "Choose a fresh M50_OUTPUT to preserve previous PTQ results." >&2
            exit 1
        fi
        python ptq.py "${args[@]}" --model_dir "$raw" --work_dir "$out" --output_dir "$out/hmquant"
        ;;
    export|export-block)
        test -s "$base/qwen3.5_quant/quantization_config.json"
        if [[ "$stage" == export-block ]]; then out=$out/first-block; fi
        test ! -e "$out/hmquant" || { echo "HMONNX output already exists: $out/hmquant" >&2; exit 1; }
        mkdir -p "$out"
        resume=$(mktemp -d "$out/resume.XXXXXX")
        if [[ "$stage" == export-block || -n "$kv_bits" ]]; then
            source_yaml=$zoo/hmodel/xh2/configs_merak/workflows/xh2a/llm_models/qwen3_5/0.8b/qwen3_5_0_8b_full.yaml
            options=()
            if [[ "$stage" == export-block ]]; then options+=(--first-block); fi
            if [[ -n "$kv_bits" ]]; then options+=(--kv-bits "$kv_bits"); fi
            python "$here/workflow.py" "$source_yaml" "$resume/workflow.yaml" "${options[@]}"
            args+=(--quant_config_path "$resume/workflow.yaml")
        fi
        python ptq.py "${args[@]}" --export-from-quanted-model \
            --model_dir "$base/qwen3.5_quant" --work_dir "$resume" --output_dir "$out/hmquant"
        ;;
    build)
        test ! -e "$out/build" || { echo "Build exists: $out/build" >&2; exit 1; }
        if [[ -n "$kv_bits" ]]; then
            PYTHONPATH="$here:$PYTHONPATH" python - "$quant" "$kv_bits" "$part" <<'PY'
import sys
from pathlib import Path
from workflow import verify_export

verify_export(Path(sys.argv[1]), int(sys.argv[2]), sys.argv[3] == "first-block")
PY
        fi
        if (( batch > 1 )); then
            # Only the decode task receives llm_batch in the vendor build.py.
            # Probe that graph first, without repeating the prefill compilation.
            python "$here/probe_batch.py" "$quant/decode" "$out/build" "$context" "$batch" "$jobs" "$flash"
            readhmm --input --output "$out/build/qwen3.5-0.8b_decode.hmm" >"$out/decode.json"
            python "$here/check_graphs.py" "$out" "$context" --batch "$batch" --part "$part"
            exit 0
        fi
        # The stock build script also compiles every visual gear it finds.
        # Expose only the two text graphs while preserving their external data.
        graphs=$(mktemp -d "$out/graphs.XXXXXX")
        for dir in "$quant"/{prefill,*decode*}; do
            [[ -d "$dir" ]] || { echo "Missing graph directory $dir" >&2; exit 1; }
            ln -s "$dir" "$graphs/"
        done
        python build.py "${args[@]}" --model_dir "$graphs" --output_dir "$out/build" \
            --context_length "$context" --prefill_length 256 --ndevice 1 --ncore 2 --batch 1 \
            --flash_attention "$flash" 2 --j "$jobs"
        for phase in prefill decode; do
            readhmm --input --output "$out/build/qwen3.5-0.8b_$phase.hmm" >"$out/$phase.json"
        done
        python "$here/check_graphs.py" "$out" "$context" --part "$part" --kv-bits "${kv_bits:-16}"
        ;;
    pack)
        tools=$root/gguf-tools
        test -x "$tools/readhmm" || { echo "Place the x86_64 readhmm next to the converter" >&2; exit 1; }
        size=$context
        if (( context % 1024 == 0 )); then size=$((context / 1024))k; fi
        dest=$out/Qwen3.5-0.8B-xh2-w8a16${kv_bits:+-fa-p8-kv$kv_bits}-$size.gguf
        staging=$(mktemp -d "$out/pack.XXXXXX")
        test ! -e "$dest" || { echo "Already exists: $dest" >&2; exit 1; }
        prefill=$out/build/qwen3.5-0.8b_prefill.hmm
        decode=$out/build/qwen3.5-0.8b_decode.hmm
        for phase in prefill decode; do
            readhmm --input --output "$out/build/qwen3.5-0.8b_$phase.hmm" >"$staging/$phase.json"
        done
        python "$here/check_graphs.py" "$staging" "$context" --kv-bits "${kv_bits:-16}"
        ln -s "$raw"/*.{json,txt,jinja} "$prefill" "$staging/"
        stripped=$staging/qwen3.5-0.8b_decode.hmm
        hmmstrip --list --save_json "$out/shared.json" -i "$prefill" "$decode"
        hmmstrip --strip -o "$stripped" -i "$prefill" "$decode"
        hmmstrip --restore -o "$staging/restored.hmm" -i "$prefill" "$stripped"
        # Restoration reserializes the HMM header and changes alignment.
        readhmm --input --output "$staging/restored.hmm" >"$staging/restored-info"
        cmp "$staging/decode.json" "$staging/restored-info"
        # The converter embeds every top-level JSON file it finds.
        rm "$staging/prefill.json" "$staging/decode.json"
        hmmstrip --list --save_json "$out/original.json" -i "$staging/restored.hmm" "$decode"
        hmmstrip --list --save_json "$out/restored.json" -i "$decode" "$staging/restored.hmm"
        python - "$out" <<'PY'
import json
import sys
from pathlib import Path

a, b = (json.loads((Path(sys.argv[1]) / f"{name}.json").read_text())["weights"]
        for name in ("original", "restored"))
if not a or a != b or not all(w["shared"] for w in a):
    raise ValueError("Restored HMM weight mismatch")
print(f"Verified {len(a)} weight headers")
PY
        rm "$staging/restored.hmm"
        mapfile -t embeddings < <(find "$quant" -type f -name '*embedding.pt')
        if (( ${#embeddings[@]} != 1 )); then
            echo "Expected one embedding.pt, got ${#embeddings[@]}" >&2
            exit 1
        fi
        ln -s "${embeddings[0]}" "$staging/embedding.pt"
        python "$tools/convert_hm_to_gguf.py" "$staging" --outfile "$staging/model.gguf"
        python "$here/verify.py" "$staging/model.gguf" "$staging" "$raw" --context "$context"
        mv -n "$staging/model.gguf" "$dest"
        test ! -e "$staging/model.gguf" || { echo "Already exists: $dest" >&2; exit 1; }
        (cd "$out" && sha256sum "$(basename "$dest")" > SHA256SUMS)
        ;;
    reference)
        python "$here/reference.py" "$raw" "$out/reference.json"
        ;;
    compare)
        if [[ -n "$kv_bits" ]]; then cp "$base/reference.json" "$out/reference.json"; fi
        if [[ -x "$root/cuda-12.8/bin/nvcc" ]]; then
            export CUDA_HOME="$root/cuda-12.8"
        fi
        export MAX_JOBS=${MAX_JOBS:-2}
        for inc in /opt/venv/dadao/lib/python3.12/site-packages/nvidia/*/include; do
            export CPATH="$inc${CPATH:+:$CPATH}"
        done
        # ptq.py moves the graph directories but leaves the metadata behind.
        if [[ ! -s "$out/hmquant/golden_meta_info.json" ]]; then
            shopt -s nullglob
            meta=("$out"/{,resume*/}qwen3.5_export/hmquant_*/golden_meta_info.json)
            if (( ${#meta[@]} != 1 )); then
                echo "Copy the matching golden_meta_info.json to $out/hmquant" >&2
                exit 1
            fi
            cp "${meta[0]}" "$out/hmquant/"
        fi
        compare_args=()
        if [[ -n "${M50_FIRST_LOGITS:-}" ]]; then
            compare_args+=(--first-logits "$M50_FIRST_LOGITS")
        fi
        python "$here/compare.py" "$out" "${compare_args[@]}"
        ;;
    *)
        echo "Usage: bash qwen35.sh {reference|ptq|export|export-block|build|pack|compare}" >&2
        exit 2
        ;;
esac
