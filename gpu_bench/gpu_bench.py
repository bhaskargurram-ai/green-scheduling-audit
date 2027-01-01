#!/usr/bin/env python3
"""Measured GPU power and suspend/resume (checkpoint-restart) cost for AI jobs.

Used to replace the assumed power and overhead parameters of the carbon-aware
scheduling audit with measured ones. Designed for NVIDIA DGX Spark (GB10) but
runs on any single NVIDIA GPU with PyTorch.

  python gpu_bench.py run --out results/$(hostname) [--reps 3] [--steady 180]

Protocol per workload and repetition:
  1. idle:     GPU powered, no job, 60 s
  2. steady:   train/infer for warm-up + `steady` seconds, count steps
  3. ckpt:     save model + optimizer state to local disk with fsync (suspend)
  4. gap:      process exits, 20 s idle (the "paused" state)
  5. restore:  new process loads the checkpoint and runs until throughput
               over a 5 s window reaches 95% of steady throughput (resume)
Power is sampled from nvidia-smi every 100 ms (GPU power only on GB10) and from
any hwmon power sensors present (e.g. system DC input). Inputs are synthetic
random tokens/images: power and throughput do not depend on data content.
"""
DEV = __import__("os").environ.get("BENCH_DEV", "cuda")
import argparse, json, os, socket, subprocess, sys, threading, time, glob, platform

# ---------------------------------------------------------------- sampling
class Sampler:
    def __init__(self, path):
        self.f = open(path, "w"); self.f.write("t,src,key,value\n")
        self.stop = False; self.lock = threading.Lock()
        try:
          self.smi = subprocess.Popen(
            ["nvidia-smi", "--query-gpu=power.draw,utilization.gpu,clocks.sm,temperature.gpu,memory.used",
             "--format=csv,noheader,nounits", "-lms", "100"],
            stdout=subprocess.PIPE, text=True, bufsize=1)
        except FileNotFoundError:
          self.smi = None; print("nvidia-smi not found: no GPU power samples", file=sys.stderr)
        self.hw = []
        for d in glob.glob("/sys/class/hwmon/hwmon*"):
            name = open(d + "/name").read().strip() if os.path.exists(d + "/name") else d
            for p in glob.glob(d + "/power*_input"):
                lab = p.replace("_input", "_label")
                lab = open(lab).read().strip() if os.path.exists(lab) else os.path.basename(p)
                self.hw.append((f"{name}:{lab}", p))
        if self.smi: threading.Thread(target=self._smi, daemon=True).start()
        threading.Thread(target=self._hwmon, daemon=True).start()

    def _w(self, t, src, key, v):
        with self.lock: self.f.write(f"{t:.3f},{src},{key},{v}\n")

    def _smi(self):
        keys = ["power_w", "util_pct", "sm_mhz", "temp_c", "mem_mib"]
        for line in self.smi.stdout:
            t = time.time()
            for k, v in zip(keys, [x.strip() for x in line.split(",")]):
                self._w(t, "smi", k, v)
            if self.stop: break

    def _hwmon(self):
        while not self.stop:
            t = time.time()
            for key, p in self.hw:
                try: self._w(t, "hwmon", key.replace(",", ";"), int(open(p).read()) / 1e6)
                except Exception: pass
            time.sleep(0.1)

    def close(self):
        self.stop = True; time.sleep(0.3)
        if self.smi: self.smi.terminate()
        with self.lock: self.f.close()

# ---------------------------------------------------------------- workloads
def build(wl, torch):
    import torch.nn as nn
    dev = DEV
    if wl.startswith("lm"):
        size = {"lm124m": (12, 768, 12), "lm760m": (24, 1536, 16)}[wl.split("_")[0]]
        L, D, H = size; V, T = 50304, int(os.environ.get("BENCH_SEQ", 1024))
        class Block(nn.Module):
            def __init__(s):
                super().__init__(); s.l1 = nn.LayerNorm(D); s.l2 = nn.LayerNorm(D)
                s.att = nn.MultiheadAttention(D, H, batch_first=True)
                s.mlp = nn.Sequential(nn.Linear(D, 4 * D), nn.GELU(), nn.Linear(4 * D, D))
                s.register_buffer("mask", torch.triu(torch.ones(T, T, dtype=torch.bool), 1), persistent=False)
            def forward(s, x):
                h = s.l1(x); x = x + s.att(h, h, h, attn_mask=s.mask[:x.size(1), :x.size(1)], need_weights=False)[0]
                return x + s.mlp(s.l2(x))
        class LM(nn.Module):
            def __init__(s):
                super().__init__(); s.emb = nn.Embedding(V, D); s.pos = nn.Parameter(torch.zeros(1, T, D))
                s.blocks = nn.Sequential(*[Block() for _ in range(L)]); s.ln = nn.LayerNorm(D)
                s.head = nn.Linear(D, V, bias=False)
            def forward(s, idx):
                return s.head(s.ln(s.blocks(s.emb(idx) + s.pos[:, :idx.size(1)])))
        model = LM().to(dev)
        B = int(os.environ.get("BENCH_B", 8 if wl.startswith("lm124m") else 4))
        def batch(): return torch.randint(0, V, (B, T), device=dev)
        def loss_fn(out, x): return nn.functional.cross_entropy(out[:, :-1].reshape(-1, V).float(), x[:, 1:].reshape(-1))
        items = B * T  # tokens per step
    else:  # cnn
        import torchvision
        model = torchvision.models.resnet50().to(dev).to(memory_format=torch.channels_last)
        B = 128
        def batch(): return torch.randn(B, 3, 224, 224, device=dev).to(memory_format=torch.channels_last)
        y = torch.randint(0, 1000, (B,), device=dev)
        def loss_fn(out, x): return nn.functional.cross_entropy(out.float(), y)
        items = B
    train = wl.endswith("train")
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4) if train else None
    if not train: model.eval()
    def step():
        x = batch()
        with torch.autocast(DEV, dtype=torch.bfloat16):
            if train:
                out = model(x); loss = loss_fn(out, x)
                opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
            else:
                with torch.no_grad(): model(x)
    return model, opt, step, items

def worker(a):
    """One job process. Prints JSON event lines on stdout."""
    import torch
    ev = lambda **k: print(json.dumps(dict(t=time.time(), **k)), flush=True)
    ev(e="proc_start")
    global sync
    sync = torch.cuda.synchronize if DEV == "cuda" else (lambda: None)
    torch.manual_seed(0)
    model, opt, step, items = build(a.wl, torch)
    ev(e="built", params=sum(p.numel() for p in model.parameters()))
    if a.mode == "restore":
        sd = torch.load(a.ckpt, map_location=DEV, weights_only=False)
        model.load_state_dict(sd["model"])
        if opt is not None and sd.get("opt"): opt.load_state_dict(sd["opt"])
        sync(); ev(e="loaded")
    target = a.target_rate
    t0 = time.time(); n = 0; win = []; ev(e="run_start")
    while True:
        step(); n += 1
        if n % 5 == 0:
            sync(); t = time.time(); win.append((t, n))
            ev(e="tick", n=n)
            if a.mode == "restore" and target:
                w = [x for x in win if x[0] >= t - 5.0]
                if len(w) < 2: w = win[-2:]
                if t - t0 > 5.0 and len(w) > 1 and (w[-1][1] - w[0][1]) / (w[-1][0] - w[0][0]) >= 0.95 * target:
                    ev(e="steady_reached", n=n); break
                if t - t0 > 600: ev(e="restore_timeout", n=n); break
            elif t - t0 >= a.seconds: break
    sync(); ev(e="run_end", n=n, items_per_step=items)
    if a.mode == "run" and a.ckpt:
        ev(e="ckpt_start")
        sd = {"model": model.state_dict(), "opt": opt.state_dict() if opt is not None else None}
        with open(a.ckpt, "wb") as f:
            torch.save(sd, f); f.flush(); os.fsync(f.fileno())
        ev(e="ckpt_end", bytes=os.path.getsize(a.ckpt))
    ev(e="proc_end")

def run_proc(args, log):
    t = time.time()
    p = subprocess.run([sys.executable, os.path.abspath(__file__), "worker"] + args, capture_output=True, text=True)
    evs = [json.loads(l) for l in p.stdout.splitlines() if l.startswith("{")]
    log.append(dict(cmd=args, t_launch=t, t_exit=time.time(), rc=p.returncode, events=evs, stderr=p.stderr[-2000:]))
    if p.returncode != 0: print(p.stderr[-2000:], file=sys.stderr)
    return evs

def rate(evs):
    ticks = [e for e in evs if e["e"] == "tick"]
    # steady window: drop first 30 s of ticks as warm-up
    t0 = ticks[0]["t"]; w = [e for e in ticks if e["t"] >= t0 + 30]
    return (w[-1]["n"] - w[0]["n"]) / (w[-1]["t"] - w[0]["t"]), w[0]["t"], w[-1]["t"]

def main_run(a):
    os.makedirs(a.out, exist_ok=True)
    meta = dict(host=socket.gethostname(), platform=platform.platform(), python=sys.version,
                start=time.time(), args=vars(a))
    try:
        import torch; meta.update(torch=torch.__version__, cuda=torch.version.cuda,
                                  gpu=torch.cuda.get_device_name(0))
    except Exception as e: meta["torch_err"] = str(e)
    try: meta["nvidia_smi"] = subprocess.run(["nvidia-smi", "-q"], capture_output=True, text=True).stdout[:20000]
    except Exception: pass
    json.dump(meta, open(f"{a.out}/meta.json", "w"), indent=1)
    S = Sampler(f"{a.out}/power_samples.csv"); log = []; phases = []
    ph = lambda name, t0, t1, **k: phases.append(dict(phase=name, t0=t0, t1=t1, **k))
    ckdir = a.ckpt_dir or a.out; os.makedirs(ckdir, exist_ok=True)
    try:
        t = time.time(); time.sleep(a.idle); ph("idle", t, time.time(), rep=0)
        for rep in range(1, a.reps + 1):
            for wl in a.workloads:
                try:
                  ck = f"{ckdir}/ckpt_{wl}.pt"
                  evs = run_proc(["--wl", wl, "--mode", "run", "--seconds", str(a.steady + 30), "--ckpt", ck], log)
                  r, s0, s1 = rate(evs); g = {e["e"]: e for e in evs}
                  ph("launch", g["proc_start"]["t"], g["run_start"]["t"], wl=wl, rep=rep)
                  ph("steady", s0, s1, wl=wl, rep=rep, steps_per_s=r, items_per_step=g["run_end"]["items_per_step"])
                  ph("ckpt", g["ckpt_start"]["t"], g["ckpt_end"]["t"], wl=wl, rep=rep, bytes=g["ckpt_end"]["bytes"])
                  t = time.time(); time.sleep(a.gap); ph("gap", t, time.time(), wl=wl, rep=rep)
                  evs = run_proc(["--wl", wl, "--mode", "restore", "--ckpt", ck, "--target_rate", str(r)], log)
                  g = {e["e"]: e for e in evs}
                  end = g.get("steady_reached", g.get("restore_timeout", g["run_end"]))
                  ph("restore", g["proc_start"]["t"], end["t"], wl=wl, rep=rep, reached="steady_reached" in g,
                     t_loaded=g["loaded"]["t"], t_run_start=g["run_start"]["t"])
                  t = time.time(); time.sleep(a.gap); ph("gap2", t, time.time(), wl=wl, rep=rep)
                  json.dump(dict(phases=phases, procs=log), open(f"{a.out}/phases.json", "w"), indent=1)
                  os.remove(ck) if os.path.exists(ck) and not a.keep_ckpt else None
                except Exception as ex:
                  print(f'workload {wl} rep {rep} failed: {ex!r}', file=sys.stderr)
                  phases.append(dict(phase='error', t0=time.time(), t1=time.time(), wl=wl, rep=rep, err=repr(ex)))
        t = time.time(); time.sleep(a.idle); ph("idle", t, time.time(), rep=99)
    finally:
        S.close()
        json.dump(dict(phases=phases, procs=log), open(f"{a.out}/phases.json", "w"), indent=1)
    summarize(a.out)

def summarize(out):
    import csv, statistics as st
    rows = [r for r in csv.DictReader(open(f"{out}/power_samples.csv")) if r["value"] not in ("", "[N/A]", "N/A")]
    P = {}
    for r in rows:
        try: P.setdefault((r["src"], r["key"]), []).append((float(r["t"]), float(r["value"])))
        except ValueError: pass
    series = {k: v for k, v in P.items() if k == ("smi", "power_w") or k[0] == "hwmon"}
    phases = json.load(open(f"{out}/phases.json"))["phases"]
    def energy(ser, t0, t1):  # trapezoid over samples inside window, J
        s = [x for x in ser if t0 <= x[0] <= t1]
        if len(s) < 2: return None, None
        e = sum((b[0] - a[0]) * (a[1] + b[1]) / 2 for a, b in zip(s, s[1:]))
        return e, e / (s[-1][0] - s[0][0])
    res = []
    for p in phases:
        for (src, key), ser in series.items():
            e, pw = energy(ser, p["t0"], p["t1"])
            res.append(dict(p, sensor=f"{src}:{key}", dur_s=p["t1"] - p["t0"], energy_j=e, mean_w=pw))
    json.dump(res, open(f"{out}/phase_energy.json", "w"), indent=1)
    # compact summary for the paper (GPU power sensor)
    g = [r for r in res if r["sensor"] == "smi:power_w"]
    if not g:  # no GPU power sensor: keep timings only
        g = [dict(p, sensor=None, dur_s=p["t1"] - p["t0"], energy_j=None, mean_w=None) for p in phases]
    idle = [r["mean_w"] for r in g if r["phase"] in ("idle", "gap", "gap2") and r["mean_w"]]
    summ = dict(host=socket.gethostname(), idle_w_median=st.median(idle) if idle else None, workloads={})
    for wl in sorted({r.get("wl") for r in g if r.get("wl")}):
        d = {}
        for phn in ("steady", "ckpt", "restore", "launch"):
            xs = [r for r in g if r.get("wl") == wl and r["phase"] == phn]
            d[phn] = dict(n=len(xs), dur_s=[round(x["dur_s"], 2) for x in xs],
                          mean_w=[round(x["mean_w"], 2) if x["mean_w"] else None for x in xs],
                          energy_j=[round(x["energy_j"], 1) if x["energy_j"] else None for x in xs])
        st_ = [r for r in g if r.get("wl") == wl and r["phase"] == "steady"]
        d["steps_per_s"] = [round(x["steps_per_s"], 4) for x in st_]
        d["ckpt_bytes"] = [x.get("bytes") for x in g if x.get("wl") == wl and x["phase"] == "ckpt"]
        summ["workloads"][wl] = d
    json.dump(summ, open(f"{out}/summary.json", "w"), indent=1)
    print(json.dumps(summ, indent=1))

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest="cmd", required=True)
    r = sp.add_parser("run"); r.add_argument("--out", required=True); r.add_argument("--reps", type=int, default=3)
    r.add_argument("--steady", type=float, default=180); r.add_argument("--idle", type=float, default=60)
    r.add_argument("--gap", type=float, default=20); r.add_argument("--ckpt_dir", default=None)
    r.add_argument("--keep_ckpt", action="store_true")
    r.add_argument("--workloads", nargs="+", default=["lm124m_train", "lm760m_train", "cnn_train", "lm760m_infer"])
    w = sp.add_parser("worker"); w.add_argument("--wl"); w.add_argument("--mode"); w.add_argument("--ckpt", default="")
    w.add_argument("--seconds", type=float, default=60); w.add_argument("--target_rate", type=float, default=0)
    s = sp.add_parser("summarize"); s.add_argument("out")
    a = ap.parse_args()
    {"run": main_run, "worker": worker, "summarize": lambda a: summarize(a.out)}[a.cmd](a)
