"""One tools/stream_sim.py process per GPU, each pinned to its own logical CPU, started together after warm-up.

Why: with both GPUs driven by threads of one process on one core, the 2-GPU runs got slower per slab and twice
deadlocked on the test workstation; 1-GPU runs were fine. Separate processes share
nothing on the host, which is also how two cameras or two GPUs would run in practice.

usage: python tools/stream_sim_mp.py --gpus 0 1 --cpus 63 61 --tag NAME -- <stream_sim.py args without --gpus/--shard/--barrier>
(--cpus -1 = no pinning)
Prints and appends to the --results file one combined record: span = first start to last end, ratio = sum raw / sum coded.

--gpus are nvidia-smi indices (PCI bus order). Each process sees only its own card (CUDA_VISIBLE_DEVICES) and runs
stream_sim.py --gpus 0. Why: with one GPU in TCC and the other in WDDM, CUDA's default order puts the TCC card
first, and every nvCOMP codec fails on the WDDM card ("operation not supported") when the TCC card is also visible."""
import os, sys, json, time, argparse, subprocess, tempfile

ap = argparse.ArgumentParser()
ap.add_argument("--gpus", type=int, nargs="+", default=[0, 1]); ap.add_argument("--cpus", type=int, nargs="+", default=[63, 61])
ap.add_argument("--tag", required=True); ap.add_argument("--results", default="stream_sim_results_mp.json")
ap.add_argument("--timeout", type=float, default=1200, help="seconds to wait for all processes")
ap.add_argument("--log-dir", default=".", help="where the per-GPU logs go")
A, rest = ap.parse_known_args()
if rest and rest[0] == "--": rest = rest[1:]
assert len(A.cpus) >= len(A.gpus)


def _pin(pid, cpu):
    """pin a process to one logical CPU (Linux: sched_setaffinity; Windows: ProcessorAffinity via PowerShell)"""
    if hasattr(os, "sched_setaffinity"): os.sched_setaffinity(pid, {cpu}); return
    subprocess.run(["powershell", "-NoProfile", "-Command", f"(Get-Process -Id {pid}).ProcessorAffinity = [IntPtr]([Int64]1 -shl {cpu})"], check=False)


N = len(A.gpus); bar = os.path.join(tempfile.gettempdir(), f"blockwave_stream_sim_mp_{os.getpid()}")
procs, logs = [], []
for i, (g, c) in enumerate(zip(A.gpus, A.cpus)):
    log = os.path.join(A.log_dir, f"stream_sim_{A.tag}_g{g}.log"); logs.append(log)
    cmd = [sys.executable, "-W", "ignore", os.path.join(os.path.dirname(os.path.abspath(__file__)), "stream_sim.py"), *rest, "--gpus", "0", "--shard", str(i), str(N), "--barrier", bar,
           "--results", os.path.join(A.log_dir, "stream_sim_results_shards.json")]
    env = dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=str(g),
               **{v: "1" for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "BLOSC_NTHREADS")})
    p = subprocess.Popen(cmd, stdout=open(log, "w"), stderr=subprocess.STDOUT, env=env)
    if c >= 0: _pin(p.pid, c)
    procs.append(p)
t0 = time.time()
while not all(os.path.exists(f"{bar}.ready{i}") for i in range(N)):           # every process loaded and warmed up
    if any(p.poll() is not None for p in procs): sys.exit(f"a process exited before the barrier; see {logs}")
    if time.time() - t0 > A.timeout: sys.exit("timeout before the barrier")
    time.sleep(0.05)
open(bar + ".go", "w").close(); tg = time.time()
for p in procs:
    try: p.wait(timeout=max(1, A.timeout - (time.time() - t0)))
    except subprocess.TimeoutExpired: sys.exit(f"timeout {A.timeout:.0f} s after go; processes left running: {[q.pid for q in procs if q.poll() is None]}")
for f in [bar + ".go"] + [f"{bar}.ready{i}" for i in range(N)]: os.remove(f)
rs = []
for log in logs:
    lines = [l for l in open(log, encoding="utf-8", errors="replace") if l.startswith("{")]
    if not lines: sys.exit(f"no result in {log}")
    rs.append(json.loads(lines[-1]))
w0 = min(r["wall"][0] for r in rs); w1 = max(r["wall"][1] for r in rs); span = w1 - w0
pix = sum(r["planes"] for r in rs) * rs[0]["frame"][0] * rs[0]["frame"][1]
out = dict(tag=A.tag, gpus=A.gpus, cpus=A.cpus[:N], span_sec=span, start_skew_sec=max(r["wall"][0] for r in rs) - w0, setup_sec=tg - t0,
           Gpix_s=pix / span / 1e9, ratio=sum(r["raw_bytes"] for r in rs) / sum(r["coded_bytes"] for r in rs),
           per_gpu=[dict(gpu=g, Gpix_s=r["Gpix_s"], seconds=r["seconds"], ratio=r["ratio"], stage_sec_mean=r["stage_sec_mean"]) for g, r in zip(A.gpus, rs)],
           verified=sum((r["verified"] for r in rs), []), errors=sum((r["errors"] for r in rs), []), args=rest)
print(json.dumps(out), flush=True)
p = A.results; allr = json.load(open(p)) if os.path.exists(p) else []
allr.append(out); json.dump(allr, open(p, "w"), indent=1)
