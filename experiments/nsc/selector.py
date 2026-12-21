"""NSC11 first controlled experiment: learn an encoder-only block mode decision."""

import argparse
import csv
import hashlib
import json
import platform
import shutil
import struct
import subprocess
import sys
import time
import zlib
from datetime import UTC, datetime
from pathlib import Path

import assets
import numpy as np
import torch
from blocks import HEADER, MODES, RECORD, decode, encode, encode_block, quantize

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
CFG = json.loads((HERE / "config/selector.json").read_text())


def positions(asset, cache, offline):
    if asset == "rock":
        for ext in ["gltf", "bin"]:
            assets.fetch(cache, "rock_07/rock_07." + ext, offline)
        doc = json.loads((cache / "rock_07/rock_07.gltf").read_text())
        data = (cache / "rock_07/rock_07.bin").read_bytes()
    else:
        assets.fetch(cache, asset + ".glb", offline)
        b = (cache / (asset + ".glb")).read_bytes()
        end = 20 + struct.unpack_from("<I", b, 12)[0]
        doc = json.loads(b[20:end])
        data = b[end + 8 :]
    a = doc["accessors"][doc["meshes"][0]["primitives"][0]["attributes"]["POSITION"]]
    v = doc["bufferViews"][a["bufferView"]]
    if a["componentType"] != 5126 or a["type"] != "VEC3" or "sparse" in a:
        raise ValueError("Unsupported position layout")
    return np.ndarray(
        (a["count"], 3),
        "<f4",
        data,
        a.get("byteOffset", 0) + v.get("byteOffset", 0),
        strides=(v.get("byteStride", 12), 4),
    ).copy()


def features(q):
    x = q.astype("f") / 65535
    diff = np.diff(x, axis=0, prepend=x[:1])
    second = np.diff(diff, axis=0, prepend=diff[:1])
    return np.concatenate(
        [
            x.std(0),
            np.ptp(x, axis=0),
            np.abs(diff).mean(0),
            np.abs(second).mean(0),
            np.max(np.abs(diff), axis=0),
            (diff == 0).mean(0),
            [len(x) / 256],
        ]
    ).astype("f")


def prepare(q, size):
    blocks = [q[i : i + size] for i in range(0, len(q), size)]
    feats = np.stack([features(b) for b in blocks])
    costs = np.array(
        [
            [len(encode_block(b, j, CFG["compression_level"])) for j in range(len(MODES))]
            for b in blocks
        ],
        dtype=np.int32,
    )
    return feats, costs


def device_info(device):
    info = {
        "python": sys.version,
        "platform": platform.platform(),
        "torch": torch.__version__,
        "cuda_build": torch.version.cuda,
        "device": device,
        "zlib": zlib.ZLIB_RUNTIME_VERSION,
    }
    if device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("No CUDA device. Check the NVIDIA driver and the cu128 wheel.")
        p = torch.cuda.get_device_properties(0)
        info.update(
            gpu=p.name,
            vram_gib=p.total_memory / (1024**3),
            capability=list(torch.cuda.get_device_capability()),
            archs=torch.cuda.get_arch_list(),
        )
        if (
            CFG["expected_gpu"].lower() not in p.name.lower()
            or abs(info["vram_gib"] - CFG["expected_vram_gib"]) > 1
        ):
            print(
                "GPU differs from requested target. Results will use the detected model and VRAM."
            )
        if shutil.which("nvidia-smi"):
            info["nvidia_smi"] = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=name,driver_version,memory.total",
                    "--format=csv,noheader",
                ],
                capture_output=True,
                text=True,
                timeout=20,
                check=False,
            ).stdout.splitlines()
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
    return info


def predict(train, test, seed, device):
    torch.manual_seed(seed)
    x, cost = [np.concatenate(t) for t in zip(*train)]
    mean, std = x.mean(0), np.maximum(x.std(0), 1e-5)
    train_x = torch.tensor((x - mean) / std, device=device)
    excess = cost - cost.min(1, keepdims=True)
    regret = torch.tensor(excess, dtype=torch.float32, device=device)
    hidden = CFG["width"]
    model = torch.nn.Sequential(
        torch.nn.Linear(x.shape[1], hidden), torch.nn.ReLU(), torch.nn.Linear(hidden, len(MODES))
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=CFG["lr"])
    for _ in range(CFG["epochs"]):
        optimizer.zero_grad(set_to_none=True)
        loss = (model(train_x).softmax(1) * regret).sum(1).mean()
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        choices = model(torch.tensor((test - mean) / std, device=device)).argmax(1).cpu().numpy()
    return choices, {
        "model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "mean": torch.from_numpy(mean),
        "std": torch.from_numpy(std),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--cache", type=Path, default=REPO / "data/nsc")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S.%fZ")
    out = args.out or REPO / "runs" / ("nsc11-" + stamp)
    out.mkdir(parents=True, exist_ok=False)
    print("Output", out, flush=True)
    if CFG["position_bits"] != 16:
        raise ValueError("This protocol fixes the target to q16")
    torch.set_num_threads(1)
    device = args.device
    info = device_info(device)
    info.update(
        config=CFG,
        utc=stamp,
        git=subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=HERE, capture_output=True, text=True, check=False
        ).stdout.strip(),
        status="running",
    )
    (out / "environment.json").write_text(json.dumps(info, indent=2))
    print(info, flush=True)
    samples = {n: quantize(positions(n, args.cache, args.offline)) for n in CFG["assets"]}
    rows = []
    for size in CFG["block_sizes"]:
        sets = {n: prepare(q, size) for n, (q, _) in samples.items()}
        for name, (q, scale) in samples.items():
            feats, costs = sets[name]
            train = [d for n, d in sets.items() if n != name]
            choices = {mode: np.full(len(feats), i) for i, mode in enumerate(MODES)}
            choices["exhaustive"] = costs.argmin(1)
            # Encoder-only rule compares first and second differences, no trial compression.
            choices["heuristic"] = np.where(feats[:, 9:12].mean(1) < feats[:, 6:9].mean(1), 4, 2)
            for seed in CFG["seeds"]:
                modes, weights = predict(train, feats, seed, device)
                choices[f"mlp{seed}"] = modes
                torch.save(weights, out / f"{name}-{size}-encoder-{seed}.pt")
            for algo, mode in choices.items():
                key = f"{name}-{size}-{algo}"
                raw = encode(q, scale, size, mode, CFG["compression_level"])
                path = out / (key + ".ns11")
                path.write_bytes(raw)
                loaded = path.read_bytes()
                value, s = decode(loaded)
                if not np.array_equal(q, value) or s.tobytes() != scale.tobytes():
                    raise RuntimeError(f"Reconstruction mismatch: {key}")
                lat = []
                for _ in range(CFG["cpu_decode_repetitions"]):
                    start = time.perf_counter_ns()
                    decode(loaded)
                    lat.append((time.perf_counter_ns() - start) / 1e6)
                total = HEADER.size + len(mode) * RECORD.size
                optimum = total + int(costs.min(1).sum())
                fixed = total + int(costs.sum(0).min())
                rows.append(
                    {
                        "asset": name,
                        "block": size,
                        "algorithm": algo,
                        "vertices": len(q),
                        "stream_B": len(raw),
                        "headers_B": total,
                        "vs_best_fixed_B": len(raw) - fixed,
                        "vs_exhaustive_B": len(raw) - optimum,
                        "bytes_per_vertex": len(raw) / len(q),
                        "cpu_decode_p50_ms": np.median(lat),
                        "cpu_decode_p95_ms": np.percentile(lat, 95),
                        "exact_q16": True,
                        "sha256": hashlib.sha256(raw).hexdigest(),
                    }
                )
            print(
                name,
                size,
                "fixed/exhaustive/MLP",
                fixed,
                optimum,
                [z["stream_B"] for z in rows[-2:]],
                flush=True,
            )
    with (out / "selector.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    if device == "cuda":
        info["peak_torch_allocated_B"] = torch.cuda.max_memory_allocated()
    info.update(status="complete", streams=len(rows))
    (out / "environment.json").write_text(json.dumps(info, indent=2))
    subprocess.run([sys.executable, str(HERE / "verify_selector.py"), str(out)], check=True)
    print("Complete", len(rows), "exact q16 streams")


if __name__ == "__main__":
    main()
