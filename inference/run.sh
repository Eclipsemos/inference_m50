#!/usr/bin/env bash
set -eu
here=$(cd -- "$(dirname -- "$0")" && pwd)
export PYTHONPATH="$here/deps${PYTHONPATH:+:$PYTHONPATH}"
export TOKENIZERS_PARALLELISM=false
python_m1=${M50_PYTHON:-"$HOME/cv-v1.5.0/.venv/bin/python"}
model=${M50_MODEL:-"/media/$USER/ssd/HiModel_xh2_qwen3.5_0.8b_256_256k_b1_1chip_2cores_v1.3.0_20260429.gguf"}
exec "$python_m1" -B "$here/qwen35.py" -m "$model" "$@"
