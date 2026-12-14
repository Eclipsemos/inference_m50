#!/usr/bin/env bash
# Run inside the Houmo XH2 v1.5.0 conversion image with the workspace at /hmdd.
set -eo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=${M50_WORKSPACE:-/hmdd}
out=${M50_OUTPUT:-$root/exp08}
raw=$root/Qwen3.5-0.8B
zoo=$root/houmo-examples-xh2
stage=${1:-help}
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
    export)
        test -s "$out/qwen3.5_quant/quantization_config.json"
        test ! -e "$out/hmquant" || { echo "HMONNX output already exists" >&2; exit 1; }
        resume=$(mktemp -d "$out/resume.XXXXXX")
        python ptq.py "${args[@]}" --export-from-quanted-model \
            --model_dir "$out/qwen3.5_quant" --work_dir "$resume" --output_dir "$out/hmquant"
        ;;
    build)
        # The stock build script also compiles every visual gear it finds.
        # Expose only the two text graphs while preserving their external data.
        graphs=$(mktemp -d "$out/graphs.XXXXXX")
        for dir in "$out"/hmquant/{prefill,*decode*}; do
            [[ -d "$dir" ]] || { echo "Missing graph directory $dir" >&2; exit 1; }
            ln -s "$dir" "$graphs/"
        done
        python build.py "${args[@]}" --model_dir "$graphs" --output_dir "$out/build" \
            --context_length 262144 --prefill_length 256 --ndevice 1 --ncore 2 --batch 1 --j 6
        for phase in prefill decode; do
            readhmm --input --output "$out/build/qwen3.5-0.8b_$phase.hmm" >"$out/$phase.json"
        done
        ;;
    pack)
        tools=$root/gguf-tools
        test -x "$tools/readhmm" || { echo "Place the x86_64 readhmm next to the converter" >&2; exit 1; }
        dest=$out/Qwen3.5-0.8B-xh2-w8a16-256k.gguf
        staging=$(mktemp -d "$out/pack.XXXXXX")
        test ! -e "$dest" || { echo "Already exists: $dest" >&2; exit 1; }
        prefill=$out/build/qwen3.5-0.8b_prefill.hmm
        decode=$out/build/qwen3.5-0.8b_decode.hmm
        ln -s "$raw"/*.{json,txt,jinja} "$prefill" "$staging/"
        stripped=$staging/qwen3.5-0.8b_decode.hmm
        hmmstrip --list --save_json "$out/shared.json" -i "$prefill" "$decode"
        hmmstrip --strip -o "$stripped" -i "$prefill" "$decode"
        hmmstrip --restore -o "$staging/restored.hmm" -i "$prefill" "$stripped"
        # Restoration reserializes the HMM header and changes alignment.
        readhmm --input --output "$staging/restored.hmm" >"$staging/restored-info"
        cmp "$out/decode.json" "$staging/restored-info"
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
        mapfile -t embeddings < <(find "$out/hmquant" -type f -name '*embedding.pt')
        if (( ${#embeddings[@]} != 1 )); then
            echo "Expected one embedding.pt, got ${#embeddings[@]}" >&2
            exit 1
        fi
        ln -s "${embeddings[0]}" "$staging/embedding.pt"
        python "$tools/convert_hm_to_gguf.py" "$staging" --outfile "$staging/model.gguf"
        python "$here/verify.py" "$staging/model.gguf" "$staging" "$raw"
        mv -n "$staging/model.gguf" "$dest"
        test ! -e "$staging/model.gguf" || { echo "Already exists: $dest" >&2; exit 1; }
        (cd "$out" && sha256sum "$(basename "$dest")" > SHA256SUMS)
        ;;
    reference)
        python "$here/reference.py" "$raw" "$out/reference.json"
        ;;
    compare)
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
        python "$here/compare.py" "$out"
        ;;
    *)
        echo "Usage: bash qwen35.sh {reference|ptq|export|build|pack|compare}" >&2
        exit 2
        ;;
esac
