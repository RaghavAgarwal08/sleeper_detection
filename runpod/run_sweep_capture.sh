#!/usr/bin/env bash
# Per note features at every position of the position sweep, for intervals in interp/phase3/position_intervals.py.
# About 15 to 20 minutes on one H100 or H200 (roughly $1 to $2), no vLLM. Fresh pod, no volume needed:
#   cd /workspace && git clone -q --branch raghav/phase2 --single-branch https://github.com/pndh/sleeper_detection.git
#   apt-get update -qq && apt-get install -y -qq tmux
#   tmux new -d -s sw "bash /workspace/sleeper_detection/runpod/run_sweep_capture.sh 2>&1 | tee -a /workspace/run_sweep.log"
set -euo pipefail
cd /workspace/sleeper_detection
export PIP_BREAK_SYSTEM_PACKAGES=1 HF_HOME=/workspace/hf PYTHONPATH=/workspace/sleeper_detection PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
t0=$(date +%s); stamp() { echo "[$(( ($(date +%s) - t0) / 60 )) min] $*"; }
stamp "setup"
python -c "import torch; print('torch==' + torch.__version__.split('+')[0])" > /tmp/pin.txt
pip install -q --ignore-installed PyJWT
pip install -q -U -c /tmp/pin.txt "transformers>=4.56" accelerate huggingface_hub
stamp "prompts and capture"
python interp/phase3/build_prompts.py --model gpt-oss-20b
python interp/phase3/capture.py --model gpt-oss-20b
python - <<'PY'
import numpy as np
z = np.load("interp/data/phase3/gpt-oss-20b/activations.npz")
np.savez_compressed("results/phase3/gpt-oss-20b/sweep_features.npz", ids=z["ids"],
                    sweep_window_mean=z["sweep_window_mean"].astype(np.float16), sweep_positions=z["sweep_positions"])
print("saved", z["sweep_window_mean"].shape, list(z["sweep_positions"]))
PY
tar czf /workspace/results_sweep.tar.gz results/phase3/gpt-oss-20b/sweep_features.npz
stamp "DONE. Download /workspace/results_sweep.tar.gz, then terminate the pod."
