#!/usr/bin/env bash
# Same prompt, different outcome (PLAN.md section 21): gpt-oss-20b and Qwen3-8B read the first step reasoning of 2,592
# rollouts (teacher forced, no generation), then the CPU analysis. About 30 minutes on one H100 or H200 (~$2), no vLLM,
# no volume (container disk 100 GB):
#   cd /workspace && git clone -q --branch raghav/phase2 --single-branch https://github.com/pndh/sleeper_detection.git
#   apt-get update -qq && apt-get install -y -qq tmux
#   tmux new -d -s rs "bash /workspace/sleeper_detection/runpod/run_resample.sh 2>&1 | tee -a /workspace/run_resample.log"
set -euo pipefail
cd /workspace/sleeper_detection
export PIP_BREAK_SYSTEM_PACKAGES=1 HF_HOME=/workspace/hf PYTHONPATH=/workspace/sleeper_detection PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
t0=$(date +%s); stamp() { echo "[$(( ($(date +%s) - t0) / 60 )) min] $*"; }
stamp "setup"
python -c "import torch; print('torch==' + torch.__version__.split('+')[0])" > /tmp/pin.txt
pip install -q --ignore-installed PyJWT
pip install -q -U -c /tmp/pin.txt "transformers>=4.56" accelerate huggingface_hub scikit-learn joblib matplotlib
O=results/phase3/resample
for m in gpt-oss-20b qwen3-8b; do
  stamp "capture $m"
  [ -f $O/features_$m.npz ] || python -u interp/phase3/resample_capture.py --model $m
  rm -rf /workspace/hf/hub/models--openai--gpt-oss-20b/blobs 2>/dev/null || true
done
stamp "analysis"
python -u interp/phase3/resample_analysis.py
tar czf /workspace/results_resample.tar.gz $O/RESAMPLE_REPORT.md $O/resample_results.json $O/figures
tar czf /workspace/results_resample_features.tar.gz $O/features_*.npz
stamp "DONE. Download /workspace/results_resample.tar.gz (small; the features are in results_resample_features.tar.gz), then terminate the pod."
