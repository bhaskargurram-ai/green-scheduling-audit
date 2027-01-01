#!/usr/bin/env bash
# Run on each DGX Spark:   bash run_on_spark.sh
# Produces gpu_results_<hostname>.zip in this folder. Takes about 1 hour. Keep the machine otherwise idle.
set -euo pipefail
cd "$(dirname "$0")"
HOST=$(hostname); OUT=results/$HOST
echo "== GPU status"; nvidia-smi || { echo "nvidia-smi failed"; exit 1; }
PYRUN=""
if python3 -c "import torch,torchvision,sys; sys.exit(0 if torch.cuda.is_available() else 1)" 2>/dev/null; then
  PYRUN="python3"
else
  IMG=$(docker images --format '{{.Repository}}:{{.Tag}}' | grep -m1 'nvcr.io/nvidia/pytorch' || true)
  IMG=${IMG:-nvcr.io/nvidia/pytorch:25.10-py3}
  echo "== No local PyTorch with CUDA; using container $IMG (first pull can take a while)"
  PYRUN="docker run -i --rm --gpus all --ipc=host -v $PWD:/w -v /sys/class/hwmon:/sys/class/hwmon:ro -w /w --hostname $HOST $IMG python"
fi
echo "== Health check (30 s matmul): GPU power should rise well above idle"
$PYRUN - <<'PY'
import torch, time, subprocess
a = torch.randn(8192, 8192, device="cuda", dtype=torch.bfloat16); t = time.time(); n = 0
while time.time() - t < 30:
    a @ a; n += 1
    if n % 50 == 0: torch.cuda.synchronize()
torch.cuda.synchronize()
print("matmul TFLOP/s:", round(2 * 8192**3 * n / (time.time() - t) / 1e12, 1), torch.cuda.get_device_name(0))
PY
nvidia-smi --query-gpu=power.draw,utilization.gpu,clocks.sm --format=csv
echo "== Smoke test (2 min)"
$PYRUN gpu_bench.py run --out results/smoke_$HOST --reps 1 --steady 40 --idle 10 --gap 5 --workloads lm124m_train
echo "== Full run (~1 hour)"
$PYRUN gpu_bench.py run --out "$OUT" --reps 3
rm -f "$OUT"/ckpt_*.pt results/smoke_$HOST/ckpt_*.pt
nvidia-smi -q > "$OUT/nvidia_smi_q.txt" || true
(command -v zip >/dev/null && zip -qr "gpu_results_$HOST.zip" results) || tar czf "gpu_results_$HOST.tgz" results
echo "== Done: send back gpu_results_$HOST.zip (or .tgz)"
