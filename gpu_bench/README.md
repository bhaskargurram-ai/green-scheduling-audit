# GPU power and suspend/resume measurements

Measures, on real hardware, the numbers the scheduling simulator otherwise assumes:
busy and idle GPU power, and the time and energy cost of suspending a job
(checkpoint to disk) and resuming it (restart, load, reach steady throughput).

```bash
# PyTorch with CUDA is required (e.g. NGC container nvcr.io/nvidia/pytorch)
python gpu_bench.py run --out results/$(hostname) --reps 3
```
About 1 hour per machine with the defaults. Results: `results/<host>/summary.json`,
`phase_energy.json`, `phases.json`, `power_samples.csv`, `meta.json`.
On DGX Spark (GB10), `nvidia-smi` reports GPU power only; any hwmon power sensors
present (e.g. system DC input) are logged too.
