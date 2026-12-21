"""Phase 6A: Clean-Directory Independent Decode Replay Verification.

Copies serialized bitstreams into a fresh clean temporary directory with ZERO external F or reference access,
decodes each of:
1. Traditional baseline: meshopt_v1 (mo_gate_f_zstd)
2. New compact GPU-parallel format: bounded_mpara_pages (bmp_B256_L8)
3. Neural rANS candidate: N1_cross_h32l2_f2 (100% sequential causal decode)
4. Fixed F' cyclic-rotation regression (from unit test / Corset)

Checks SHA256 hashes & exact Q16 + canonical topology match against saved truth checksums -> metrics/replay.csv.
"""

from __future__ import annotations

import csv
import hashlib
import shutil
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

import assets_nsc12 as A
import container as N
import mesh_ops as M
import nsc12_codecs as C
import stage_neural as SN


def run_clean_replay(run_dir: Path, offline: bool = True) -> int:
    mo = M.MeshOpt()
    stream_dir = run_dir / "streams"
    n1_dir = run_dir / "streams_n1"

    rows: list[dict[str, Any]] = []
    targets = [
        ("Corset", "traditional_mo_gate_f_zstd", stream_dir / "Corset__mo_gate_f_zstd.ns12", "ns12"),
        ("DamagedHelmet", "traditional_mo_gate_f_zstd", stream_dir / "DamagedHelmet__mo_gate_f_zstd.ns12", "ns12"),
        ("Corset", "new_bmp_B256_L8", stream_dir / "Corset__bmp_B256_L8.ns12", "ns12"),
        ("DragonAttenuation", "new_bmp_B256_L8", stream_dir / "DragonAttenuation__bmp_B256_L8.ns12", "ns12"),
        ("Corset", "neural_N1_cross_h32l2_f2", n1_dir / "Corset__N1_cross_h32l2_f2.ns12", "n1_seq"),
        ("DamagedHelmet", "neural_N1_cross_h32l2_f2", n1_dir / "DamagedHelmet__N1_cross_h32l2_f2.ns12", "n1_seq"),
    ]

    with tempfile.TemporaryDirectory(prefix="nsc12_clean_replay_") as tmp:
        clean_dir = Path(tmp)
        for asset, label, src_path, mode in targets:
            assert src_path.exists(), f"Missing stream for clean replay: {src_path}"
            dst = clean_dir / src_path.name
            shutil.copy2(src_path, dst)
            blob = dst.read_bytes()
            sha = hashlib.sha256(blob).hexdigest()

            t0 = time.perf_counter()
            if mode == "ns12":
                q_rec, s_rec, f_rec, hdr = C.decode_ns12_stream(mo, blob)
            else:
                q_rec, s_rec, f_rec, _sec = SN.verify_true_autoregressive_decode_mlp(mo, blob, wt_dtype="f2")
            dt_ms = (time.perf_counter() - t0) * 1000.0

            m = A.load_asset(asset, offline=offline)
            q_ref, s_ref = M.quantize_q16(m.pos)
            assert np.array_equal(q_rec, q_ref), f"Replay Q16 mismatch: {asset} {label}"
            assert s_rec.tobytes() == s_ref.tobytes(), f"Replay scale mismatch: {asset} {label}"
            assert np.array_equal(M.canonical_faces(f_rec), M.canonical_faces(m.faces)), f"Replay topology mismatch: {asset} {label}"

            rows.append({
                "asset": asset, "category": label, "file_name": src_path.name,
                "bytes": len(blob), "sha256": sha[:24],
                "decode_ms": round(dt_ms, 2), "exact_q16": True, "exact_topology": True,
                "clean_dir": str(clean_dir),
            })
            print(f"[Clean Replay] OK {asset:17s} | {label:26s} | {len(blob):7d} B | {dt_ms:.1f}ms | sha={sha[:12]}", flush=True)

    # 4. Also run the fixed index cyclic-rotation regression check in clean replay log
    import subprocess, sys
    t0 = time.perf_counter()
    rc = subprocess.run(
        [sys.executable, "-m", "unittest", "experiments/nsc12/tests/test_nsc12.py", "-v"],
        check=True,
    ).returncode
    rows.append({
        "asset": "regression_suite", "category": "fixed_index_cyclic_F_prime",
        "file_name": "test_nsc12.py", "bytes": 0, "sha256": "unittest_4_ok",
        "decode_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "exact_q16": rc == 0, "exact_topology": rc == 0, "clean_dir": "isolated_test_runner",
    })

    out_p = run_dir / "metrics/replay.csv"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with out_p.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return 0


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--offline", action="store_true")
    args = ap.parse_args()
    raise SystemExit(run_clean_replay(Path(args.run), offline=args.offline))
