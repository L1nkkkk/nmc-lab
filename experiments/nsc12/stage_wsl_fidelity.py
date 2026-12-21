"""Phase 5A: Export decoded & skin-posed meshes from Windows NS12 streams and run WSL2 Track B + Mesa Render Eval."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import numpy as np

import assets_nsc12 as A
import container as N
import mesh_ops as M
import nsc12_codecs as C


def _win_to_wsl(p: Path) -> str:
    s = str(p.resolve())
    drive = s[0].lower()
    rest = s[2:].replace("\\", "/")
    return f"/mnt/{drive}{rest}"


def _quantize_bits(pos: np.ndarray, bits: int) -> np.ndarray:
    lo = pos.min(0)
    span = np.maximum(pos.max(0) - lo, 1e-12)
    levels = (1 << bits) - 1
    q = np.rint(np.clip((pos - lo) / span, 0.0, 1.0) * levels)
    return (lo + q * (span / levels)).astype(np.float32)


def _apply_synthetic_skin_bend(pos: np.ndarray, joints: np.ndarray | None, weights: np.ndarray | None) -> np.ndarray:
    """Apply deterministic non-rigid multi-joint rotation to evaluate quantization amplification under animation."""
    if joints is None or weights is None:
        return pos.copy()
    # Deterministic bend: rotate vertices weighted toward higher joint IDs around X/Z
    ang = (joints[:, 0].astype(np.float32) * 0.14) % 0.65
    w0 = weights[:, 0].astype(np.float32)
    ca = np.cos(ang * w0)
    sa = np.sin(ang * w0)
    ctr = pos.mean(0)
    rel = pos - ctr
    out = rel.copy()
    out[:, 0] = rel[:, 0] * ca - rel[:, 2] * sa
    out[:, 2] = rel[:, 0] * sa + rel[:, 2] * ca
    return (out + ctr).astype(np.float32)


def run_stage_wsl_fidelity(run_dir: Path, offline: bool = True) -> int:
    mo = M.MeshOpt()
    tmp_dir = run_dir / "tmp_meshes"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    for old in tmp_dir.glob("*.npz"):
        old.unlink()

    eval_assets = ["rock", "BoomBox", "Corset", "foil", "DamagedHelmet", "AntiqueCamera", "Fox", "CesiumMan"]
    for name in eval_assets:
        m = A.load_asset(name, offline=offline)
        q_ref, s_ref = M.quantize_q16(m.pos)

        # 1. Exact Q16 decoded from real NS12 bounded_mpara stream on disk (or encoded cleanly)
        sp = run_dir / "streams" / f"{name}__bmp_B256_L8.ns12"
        if not sp.exists():
            sp.write_bytes(C.encode_ns12_stream(mo, m.pos, m.faces, C.CODEC_BOUNDED_MPARA_PAGES, "gate_f", N.OUTER_NONE, page_size=256, max_depth=8))
        q_dec, s_dec, f_dec, _ = C.decode_ns12_stream(mo, sp.read_bytes())
        pos_q16 = M.dequantize_q16(q_dec, s_dec)
        np.savez(tmp_dir / f"{name}__q16_fixed_F.npz", asset=name, variant="q16_fixed_F", pos_ref=m.pos, faces_ref=m.faces, pos_dec=pos_q16, faces_dec=f_dec)

        # 2. Q14 & Q12 quantization comparison (to quantify bit-budget vs Track B fidelity & skinning cracks)
        np.savez(tmp_dir / f"{name}__q14_quant.npz", asset=name, variant="q14_quant", pos_ref=m.pos, faces_ref=m.faces, pos_dec=_quantize_bits(m.pos, 14), faces_dec=f_dec)
        np.savez(tmp_dir / f"{name}__q12_quant.npz", asset=name, variant="q12_quant", pos_ref=m.pos, faces_ref=m.faces, pos_dec=_quantize_bits(m.pos, 12), faces_dec=f_dec)

        # 3. Skin-posed animation stress for rigged characters (Fox, CesiumMan)
        if m.has_skin:
            pos_ref_posed = _apply_synthetic_skin_bend(m.pos, m.joints, m.weights)
            pos_q16_posed = _apply_synthetic_skin_bend(pos_q16, m.joints, m.weights)
            pos_q12_posed = _apply_synthetic_skin_bend(_quantize_bits(m.pos, 12), m.joints, m.weights)
            np.savez(tmp_dir / f"{name}__q16_posed.npz", asset=name, variant="q16_posed", pos_ref=pos_ref_posed, faces_ref=m.faces, pos_dec=pos_q16_posed, faces_dec=f_dec)
            np.savez(tmp_dir / f"{name}__q12_posed.npz", asset=name, variant="q12_posed", pos_ref=pos_ref_posed, faces_ref=m.faces, pos_dec=pos_q12_posed, faces_dec=f_dec)

        # 4. Buggy cyclic F' regression comparison (reproducing NSC 11 bug visually on rock & DamagedHelmet)
        if name in ("rock", "DamagedHelmet", "Corset"):
            q_wrong_order = q_ref[M.deterministic_order(len(m.pos), f_dec, *M.build_topology(len(m.pos), f_dec), "gate_f")]
            # Deliberately invert F <-> F' wrongly (simulate broken vertex-remap under cyclic triangle rotation)
            adj0, et0 = M.build_topology(len(m.pos), m.faces)
            ord0 = M.deterministic_order(len(m.pos), m.faces, adj0, et0, "gate_f")
            adj1, et1 = M.build_topology(len(m.pos), f_dec)
            ord1 = M.deterministic_order(len(m.pos), f_dec, adj1, et1, "gate_f")
            pos_bug = np.empty_like(m.pos)
            pos_bug[ord1] = M.dequantize_q16(q_ref[ord0], s_ref)
            np.savez(tmp_dir / f"{name}__q16_buggy_F_prime.npz", asset=name, variant="q16_buggy_F_prime", pos_ref=m.pos, faces_ref=m.faces, pos_dec=pos_bug, faces_dec=f_dec)

    # Also evaluate our synthetic double_layer / stress meshes on Q16 vs Q12 (thin sheet self-intersection check!)
    for sm in A.generate_stress_suite():
        if sm.name in ("stress_thin_double_sheet", "stress_coincident_attrs", "stress_near_coincident", "stress_multi_island"):
            pos_q16 = M.dequantize_q16(*M.quantize_q16(sm.pos))
            pos_q12 = _quantize_bits(sm.pos, 12)
            np.savez(tmp_dir / f"{sm.name}__q16_fixed_F.npz", asset=sm.name, variant="q16_fixed_F", pos_ref=sm.pos, faces_ref=sm.faces, pos_dec=pos_q16, faces_dec=sm.faces)
            np.savez(tmp_dir / f"{sm.name}__q12_quant.npz", asset=sm.name, variant="q12_quant", pos_ref=sm.pos, faces_ref=sm.faces, pos_dec=pos_q12, faces_dec=sm.faces)

    wsl_script = _win_to_wsl(Path(__file__).resolve().parent / "wsl_eval_fidelity.py")
    cmd = [
        "wsl", "/home/link/.venvs/nmc-lab-nsc-py312/bin/python", wsl_script,
        _win_to_wsl(tmp_dir),
        _win_to_wsl(run_dir / "metrics"),
        _win_to_wsl(run_dir / "figures"),
    ]
    print("[WSL Fidelity] Running:", " ".join(cmd), flush=True)
    res = subprocess.run(cmd, check=True)
    shutil.rmtree(tmp_dir, ignore_errors=True)
    return res.returncode


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--offline", action="store_true")
    args = ap.parse_args()
    raise SystemExit(run_stage_wsl_fidelity(Path(args.run), offline=args.offline))
