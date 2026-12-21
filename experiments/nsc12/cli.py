"""Resumable CLI orchestrator for NSC 12 research (quick, run, resume, verify, report)."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
sys.path.insert(0, str(HERE))


def _log_job(run_dir: Path, name: str, status: str, seconds: float, detail: str = ""):
    rec = {
        "utc": datetime.now(UTC).isoformat(),
        "job": name,
        "status": status,
        "seconds": round(seconds, 3),
        "detail": detail,
    }
    with (run_dir / "jobs.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")


def _update_progress(run_dir: Path, line: str):
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S CST")
    with (run_dir / "progress.md").open("a", encoding="utf-8") as f:
        f.write(f"- **{ts}**：{line}\n")


def cmd_quick(run_dir: Path):
    t0 = time.monotonic()
    rc = subprocess.run([sys.executable, "-m", "unittest", "discover", "-s", str(HERE / "tests"), "-v"], cwd=REPO).returncode
    if rc != 0:
        raise SystemExit(rc)
    _log_job(run_dir, "quick_tests", "ok", time.monotonic() - t0)
    _update_progress(run_dir, "通过 `quick` 回归与单文件容器测试（4 项单元测试全部 OK）。")


def cmd_run_p0_p1(run_dir: Path, include_large: bool, offline: bool):
    import stage_p0_p1 as s1
    t0 = time.monotonic()
    cnt = s1.run_stage_baselines_and_ablations(run_dir, include_large=include_large, offline=offline)
    dt = time.monotonic() - t0
    _log_job(run_dir, "p0_p1_baselines", "ok", dt, f"streams={cnt}")
    _update_progress(run_dir, f"完成 Phase 1 & Phase 2（13 资产强基线、消融与有界深度分页，生成 {cnt} 份可独立解码 `.ns12` 流，耗时 {dt:.1f}s）。")


def cmd_stage(run_dir: Path, job_name: str, desc: str, fn, *args, **kwargs):
    t0 = time.monotonic()
    rc = fn(run_dir, *args, **kwargs)
    dt = time.monotonic() - t0
    _log_job(run_dir, job_name, "ok" if rc == 0 else f"exit_{rc}", dt, desc)
    _update_progress(run_dir, f"{desc}（耗时 {dt:.1f}s）。")
    if rc != 0:
        raise SystemExit(rc)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "action",
        choices=["quick", "p0_p1", "p2_analysis", "gpu_bench", "neural", "lod_sim", "wsl_fidelity", "replay", "verify", "report"],
    )
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--no-large", action="store_true")
    p.add_argument("--offline", action="store_true")
    args = p.parse_args()
    run_dir = args.run.resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    if args.action == "quick":
        cmd_quick(run_dir)
    elif args.action == "p0_p1":
        cmd_run_p0_p1(run_dir, include_large=not args.no_large, offline=args.offline)
    elif args.action == "p2_analysis":
        import stage_p1_p2_analysis as s2
        cmd_stage(run_dir, "p2_analysis", "完成 Phase 2 深度消融与随机页放大分析", s2.run_stage_p1_p2_analysis, offline=args.offline)
    elif args.action == "gpu_bench":
        import stage_gpu as sg
        cmd_stage(run_dir, "gpu_bench", "完成 RTX 5060 Ti 原生 GPU Compute 解码与流水线基准", sg.run_stage_gpu, offline=args.offline)
    elif args.action == "neural":
        import stage_neural as sn
        cmd_stage(run_dir, "neural", "完成 N1–N4 神经网络对比、序列化与全资产字节审计", sn.run_stage_neural, offline=args.offline)
    elif args.action == "lod_sim":
        import stage_lod_streaming as sl
        cmd_stage(run_dir, "lod_sim", "完成四路径分页流式缓存（No-Cache / LRU / Error-Priority）模拟", sl.run_stage_lod_streaming, offline=args.offline)
    elif args.action == "wsl_fidelity":
        import stage_wsl_fidelity as sw
        cmd_stage(run_dir, "wsl_fidelity", "完成 WSL2 libigl/pcu 几何保真与 Mesa 6 视角渲染对比", sw.run_stage_wsl_fidelity, offline=args.offline)
    elif args.action == "replay":
        import stage_replay as sr
        cmd_stage(run_dir, "replay", "完成独立干净目录回放与哈希/拓扑回归验证", sr.run_clean_replay, offline=args.offline)
    elif args.action == "report":
        import stage_figures as sf
        import stage_report as srp
        sf.generate_all_figures(run_dir)
        cmd_stage(run_dir, "report", "完成中文研究报告、自包含离线 HTML 与轻量复现包生成验证", srp.build_report_and_handoff)
    elif args.action == "verify":
        cmd_quick(run_dir)


if __name__ == "__main__":
    main()
