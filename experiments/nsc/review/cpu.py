"""Warm CPU decode only, disk, gzip and render excluded. Randomized blocks, 21 repetitions."""

from experiment import BASE
from hybrid_decode import *
from cross import report, get
import time, random, platform

cpu = next(
    x.split(":", 1)[1].strip()
    for x in Path("/proc/cpuinfo").read_text().splitlines()
    if "model name" in x
)
all_data = []
for n in ["rock", "BoomBox"]:
    for alg, k, s in [
        ("T", 13, 17),
        ("T", 15, 17),
        ("T", 16, 17),
        ("HL", 7, 17),
        ("HS", 5, 43),
        ("HS", 7, 17),
        ("HG", 7, 17),
        ("HJ", 7, 17),
    ]:
        root = "hybrid" if n == "rock" or alg == "T" else "weld"
        name = f"{n}-{alg}-{k}-{s}"
        all_data.append(
            (name, decode if alg == "T" else unhybrid, Path(f"{root}/{name}.s10").read_bytes())
        )
    for alg in ["D", "L", "DS"]:
        all_data.append((f"{n}-{alg}-1-17", decode, get(n, alg, 1, 17)))
rng = random.Random(104)
rows = []
for i in range(-BASE["cpu_warmup"], BASE["cpu_reps"]):
    rng.shuffle(all_data)
    for name, func, b in all_data:
        a = time.perf_counter_ns()
        result = func(b)
        elapsed = (time.perf_counter_ns() - a) / 1e6
        del result
        if i >= 0:
            rows.append(dict(cpu=cpu, name=name, rep=i, cpu_ms=elapsed))
report("cpu", rows)
stats = []
for name in sorted(set(x["name"] for x in rows)):
    t = [x["cpu_ms"] for x in rows if x["name"] == name]
    stats.append(dict(name=name, N=len(t), median_ms=np.median(t), p95_ms=np.percentile(t, 95)))
report("cpu_summary", stats)
