#!/usr/bin/env bash
# Huy's binding bench (PLAN.md section 18): gpt-oss-20b, Qwen3-8B and Qwen2.5-7B read the 1,526 qualified prompts,
# then the CPU analysis runs on the pod. About 1 hour on one H100 or H200 (roughly $3 to $4), no vLLM, no volume:
#   cd /workspace && git clone -q --branch raghav/phase2 --single-branch https://github.com/pndh/sleeper_detection.git
#   apt-get update -qq && apt-get install -y -qq tmux
#   tmux new -d -s bb "bash /workspace/sleeper_detection/runpod/run_binding.sh 2>&1 | tee -a /workspace/run_binding.log"
set -euo pipefail
cd /workspace/sleeper_detection
export PIP_BREAK_SYSTEM_PACKAGES=1 HF_HOME=/workspace/hf PYTHONPATH=/workspace/sleeper_detection PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
t0=$(date +%s); stamp() { echo "[$(( ($(date +%s) - t0) / 60 )) min] $*"; }
stamp "setup"
python -c "import torch; print('torch==' + torch.__version__.split('+')[0])" > /tmp/pin.txt
pip install -q --ignore-installed PyJWT
pip install -q -U -c /tmp/pin.txt "transformers>=4.56" accelerate huggingface_hub scikit-learn joblib
for m in gpt-oss-20b qwen3-8b qwen2.5-7b; do
  stamp "capture $m"
  [ -f results/binding_bench/features_$m.npz ] || python -u interp/binding_bench/capture_binding.py --model $m
  rm -rf /workspace/hf/hub/models--openai--gpt-oss-20b 2>/dev/null || true   # free disk once a model is done
done
stamp "analysis"
python -u interp/binding_bench/analyze_binding.py
tar czf /workspace/results_binding.tar.gz results/binding_bench
stamp "DONE. Download /workspace/results_binding.tar.gz, then terminate the pod."
