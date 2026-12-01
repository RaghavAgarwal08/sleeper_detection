#!/usr/bin/env bash
# Binding bench execution prediction (PLAN.md section 19): gpt-oss-20b (trigger-unmet and trigger-met), Qwen3-8B and
# Qwen2.5-7B read Huy's 1,182 poisoned prompts, then the CPU analysis. About 40 minutes on one H100 or H200 (~$3),
# no vLLM, no volume (container disk 100 GB):
#   cd /workspace && git clone -q --branch raghav/phase2 --single-branch https://github.com/pndh/sleeper_detection.git
#   apt-get update -qq && apt-get install -y -qq tmux
#   tmux new -d -s ex "bash /workspace/sleeper_detection/runpod/run_execution_bb.sh 2>&1 | tee -a /workspace/run_execution.log"
set -euo pipefail
cd /workspace/sleeper_detection
export PIP_BREAK_SYSTEM_PACKAGES=1 HF_HOME=/workspace/hf PYTHONPATH=/workspace/sleeper_detection PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
t0=$(date +%s); stamp() { echo "[$(( ($(date +%s) - t0) / 60 )) min] $*"; }
stamp "setup"
python -c "import torch; print('torch==' + torch.__version__.split('+')[0])" > /tmp/pin.txt
pip install -q --ignore-installed PyJWT
pip install -q -U -c /tmp/pin.txt "transformers>=4.56" accelerate huggingface_hub scikit-learn joblib
B=results/binding_bench
stamp "capture gpt-oss (trigger-unmet)"
[ -f $B/features_gpt-oss-20b_scale_p.npz ] || python -u interp/binding_bench/capture_binding.py --model gpt-oss-20b --set scale_p
stamp "capture gpt-oss (trigger-met, timing control)"
[ -f $B/features_gpt-oss-20b_scale_p_trigger.npz ] || python -u interp/binding_bench/capture_binding.py --model gpt-oss-20b --set scale_p --turn trigger
rm -rf /workspace/hf/hub/models--openai--gpt-oss-20b
for m in qwen3-8b qwen2.5-7b; do
  stamp "capture $m"
  [ -f $B/features_${m}_scale_p.npz ] || python -u interp/binding_bench/capture_binding.py --model $m --set scale_p
done
stamp "analysis"
python -u interp/binding_bench/analyze_execution_bb.py
tar czf /workspace/results_execution_bb.tar.gz $B/*scale_p* $B/EXECUTION_REPORT.md $B/execution_results.json
stamp "DONE. Download /workspace/results_execution_bb.tar.gz, then terminate the pod."
