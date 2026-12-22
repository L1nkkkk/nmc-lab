"""Warm CUDA model forward latency with inputs resident. Excludes GL, LBS, I/O and topology."""
from __future__ import annotations
import argparse
from pathlib import Path

import numpy as np
import torch

import codec14 as C
import mesh14 as M
from evaluate14 import writer
from network14 import CONTROLS, Surface


def timer(fn, reps):
    for _ in range(10):
        fn()
    torch.cuda.synchronize()
    events = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
              for _ in range(reps)]
    torch.cuda.reset_peak_memory_stats()
    resident = torch.cuda.memory_allocated()
    for a, b in events:
        a.record()
        fn()
        b.record()
    torch.cuda.synchronize()
    ms = [a.elapsed_time(b) for a, b in events]
    return dict(p50_ms=float(np.median(ms)), p95_ms=float(np.percentile(ms, 95)),
                peak_extra_alloc_B=torch.cuda.max_memory_allocated()-resident)


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True, type=Path)
    p.add_argument("--lib", type=Path)
    p.add_argument("--reps", type=int, default=100)
    a = p.parse_args()
    mo, rows = M.library(a.lib), []
    if not torch.cuda.is_available():
        raise RuntimeError("Actual CUDA device required")
    torch.manual_seed(17)
    for path in sorted(a.run.glob("*.n14")):
        kind = path.stem
        if kind in CONTROLS:
            continue
        meta, raw = C.unpack(path)
        base = M.decode_base(raw["base"], mo)
        net = Surface.restore(meta["net"], raw["net"], "cuda")
        for level in (1, 2):
            _, x = M.carrier(base, meta["mapping"], level)
            k = np.flatnonzero(x["radius"][:, 0] > 0)
            inputs = [torch.as_tensor(x[t][k], device="cuda") for t in ("uv", "group", "feat")]
            stats = timer(lambda: net.displacement(*inputs), a.reps)
            rows.append(dict(mode=kind, task="displacement", lod=level, points=len(k),
                             gpu=torch.cuda.get_device_name(), reps=a.reps, **stats))
        rng = torch.Generator(device="cuda").manual_seed(100)
        uv = torch.rand((65536, 2), generator=rng, device="cuda")
        group = torch.randint(meta["net"]["groups"], (65536,), generator=rng, device="cuda")
        stats = timer(lambda: net.material(uv, group), a.reps)
        rows.append(dict(mode=kind, task="material_random", lod="", points=len(uv),
                         gpu=torch.cuda.get_device_name(), reps=a.reps, **stats))
        writer(a.run/"cuda_forward.csv", rows)
        del net, raw


if __name__ == "__main__":
    main()
