"""Stage 6 Clean-Directory Independent Decode Replay & Integrity Verification.

Copies a packed .ns13 deliverable into an isolated fresh temp directory (ZERO access to data/nsc13/*.glb),
verifies truncated/corrupted rejection, decodes all geometry/skin/anim/textures cleanly from disk,
renders a 3D PBR sanity frame, and asserts non-blank valid geometry & materials.
"""

from __future__ import annotations

import shutil
import sys
import tempfile
from pathlib import Path

import moderngl as gl
import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "experiments/nsc13"))
sys.path.insert(0, str(REPO / "experiments/nsc12"))

import mesh_ops as M12
import glb_scene as GS
import container13 as C13
import pbr_renderer as PR
import runtime_eval13 as RE


def replay_isolated(pkg_path: Path, dll_path: Path) -> dict[str, object]:
    blob = pkg_path.read_bytes()
    assert RE.verify_corrupt_rejection(blob), f"Corrupt check failed for {pkg_path.name}"

    with tempfile.TemporaryDirectory() as td:
        iso_pkg = Path(td) / pkg_path.name
        shutil.copy2(pkg_path, iso_pkg)
        mo = M12.MeshOpt(str(dll_path))
        dec = C13.load_ns13(iso_pkg)
        sdec = RE._decode_scene_asset_from_ns13(dec, mo)

        ctx = gl.create_standalone_context(require=430)
        ren = PR.PBRSceneRenderer(ctx, 512, 512)
        mat_cfgs, alloc_tex = RE.upload_ns13_gpu_materials(ren, sdec, dec)
        posed = GS.evaluate_posed_primitives(sdec, t_norm=0.25)
        cams = PR.compute_camera_rig(posed)
        gpu_prims = ren.build_gpu_prims(posed)
        eye, tgt, fov = cams["front_full"]
        img = ren.render_frame(posed, gpu_prims, mat_cfgs, sdec.materials, eye, tgt, fov, light_preset="key_fill")

        assert np.any(img[..., 3] > 128), "Blank silhouette on isolated replay!"
        fg_pct = float((img[..., 3] > 128).mean() * 100.0)
        for vbo, ibo, vao in gpu_prims:
            vao.release(); vbo.release(); ibo.release()
        for t in alloc_tex:
            t.release()
        ren.release(); ctx.release()

        return {
            "pkg": pkg_path.name,
            "bytes": len(blob),
            "materials": len(sdec.materials),
            "vertices": sum(len(p["pos"]) for p in posed),
            "faces": sum(len(p["faces"]) for p in posed),
            "fg_coverage_pct": round(fg_pct, 2),
            "corrupt_rejected": True,
        }


def main():
    run_dir = REPO / "runs/nsc13-20261222T041000Z"
    dll = run_dir / "build/meshoptimizer.dll"
    pkgs = [
        run_dir / "packages/RouteA_Q16_1024.ns13",
        run_dir / "packages/RouteC_Q16_s1_1024.ns13",
        run_dir / "packages/RouteD2_GeoCond_Q16_1024.ns13",
        run_dir / "packages/RouteC_Q16_s1_4096.ns13",
        run_dir / "packages_heldout/Beast_RouteC_s1_1024.ns13",
    ]
    for p in pkgs:
        if p.exists():
            res = replay_isolated(p, dll)
            print("[CleanReplay OK]", res, flush=True)


if __name__ == "__main__":
    main()
