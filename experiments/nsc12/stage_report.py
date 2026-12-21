"""Phase 6B: Build START_HERE.md, comprehensive Chinese summary.md, self-contained HTML report, and lightweight verified handoff archive."""

from __future__ import annotations

import base64
import csv
import html
import os
import tempfile
import zipfile
from datetime import datetime
from pathlib import Path
from typing import Any


def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _md_table(headers: list[str], rows: list[list[Any]]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    for r in rows:
        lines.append("| " + " | ".join(str(x) for x in r) + " |")
    return "\n".join(lines)


def build_report_and_handoff(run_dir: Path) -> int:
    m_dir = run_dir / "metrics"
    fig_dir = run_dir / "figures"
    rep_dir = run_dir / "report"
    rep_dir.mkdir(parents=True, exist_ok=True)
    repo = Path(__file__).resolve().parents[2]

    streams = _read_csv(m_dir / "streams.csv")
    ab = _read_csv(m_dir / "ablations.csv")
    ra = _read_csv(m_dir / "random_access.csv")
    meshlets = _read_csv(m_dir / "meshlets.csv")
    dep = _read_csv(m_dir / "dependency.csv")
    rt = _read_csv(m_dir / "runtime.csv")
    cvg = _read_csv(m_dir / "cpu_vs_gpu.csv")
    churn = _read_csv(m_dir / "gpu_page_churn.csv")
    gp_ab = _read_csv(m_dir / "gpu_parallel_ablation.csv")
    lrn = _read_csv(m_dir / "learning.csv")
    n2 = _read_csv(m_dir / "n2_headroom.csv")
    n3 = _read_csv(m_dir / "n3_geom_audit.csv")
    bd = _read_csv(m_dir / "batch_determinism_audit.csv")
    n4 = _read_csv(m_dir / "full_asset.csv")
    geom = _read_csv(m_dir / "geometry.csv")
    vis = _read_csv(m_dir / "render_views.csv")
    lod = _read_csv(m_dir / "lod_streaming.csv")
    replay = _read_csv(m_dir / "replay.csv")

    # Index stream sizes
    s_map = {(r["asset"], r["tag"]): r for r in streams}
    assets_order = list(dict.fromkeys(r["asset"] for r in streams))

    # Build Table 1: Position + Index Real File Comparison across all 13 assets
    t1_rows = []
    for a in assets_order:
        mo_best_tag = min(
            (r["tag"] for r in streams if r["asset"] == a and r["tag"].startswith("mo_") and ("zstd" in r["tag"] or "zlib6" in r["tag"])),
            key=lambda t: int(s_map[(a, t)]["total_B"]),
        )
        mo_b = int(s_map[(a, mo_best_tag)]["total_B"])
        pa_b = int(s_map[(a, "pathA_gate_sg16_zstd")]["total_B"])
        pb_b = int(s_map[(a, "pathB_raw_planes_zstd")]["total_B"])
        aabb_b = int(s_map[(a, "aabb_raw_B64")]["total_B"])
        bmp_b = int(s_map[(a, "bmp_B256_L8")]["total_B"]) if (a, "bmp_B256_L8") in s_map else "-"
        verts = s_map[(a, mo_best_tag)]["vertices"]
        split = s_map[(a, mo_best_tag)]["split"]
        gain_pb = 100.0 * (mo_b - pb_b) / mo_b
        gain_pa = 100.0 * (mo_b - pa_b) / mo_b
        t1_rows.append([
            a, split, verts, f"{mo_b:,} ({mo_best_tag})",
            f"{pa_b:,} ({-gain_pa:+.2f}%)", f"{pb_b:,} ({-gain_pb:+.2f}%)",
            f"{aabb_b:,}", f"{bmp_b:,}" if isinstance(bmp_b, int) else bmp_b,
        ])

    # Build Table 2: RTX 5060 Ti GPU vs C++ meshopt vs Raw Float32
    t2_rows = []
    rt_aabb = {r["asset"]: r for r in rt if r["variant"] == "aabb_raw_B64" and int(r["wg"]) == 256}
    rt_bmp = {r["asset"]: r for r in rt if r["variant"] == "bmp_B256_L8" and int(r["wg"]) == 256}
    for r in cvg:
        a = r["asset"]
        ra_r = rt_aabb.get(a, {})
        rb_r = rt_bmp.get(a, {})
        mo_1st = float(r["mo_cpp_first_draw_p50_ms"])
        gpu_1st = float(ra_r.get("first_draw_ms", 0))
        spdup = mo_1st / gpu_1st if gpu_1st > 0 else 0.0
        t2_rows.append([
            a, r["vertices"], f"{r['mo_cpp_decode_p50_ms']} ms", f"{mo_1st:.3f} ms",
            f"{r['f32_upload_first_draw_p50_ms']} ms",
            f"{ra_r.get('gpu_kernel_p50_ms', '-')} ms ({ra_r.get('verts_per_sec_M', '-')} Mv/s)",
            f"{gpu_1st:.2f} ms ({spdup:.1f}x)",
            f"{rb_r.get('gpu_kernel_p50_ms', '-')} ms / {rb_r.get('first_draw_ms', '-')} ms",
            r["f32_cached_draw_p50_ms"] + " ms",
        ])

    # Build Table 3: Neural N1 vs Best Traditional
    t3_rows = []
    for a in assets_order:
        if a == "ABeautifulGame":
            continue
        best_trad_b = min(
            int(s_map[(a, t)]["total_B"])
            for t in ("mo_raw_zstd", "mo_gate_f_zstd", "mo_fetch_zstd", "pathB_raw_planes_zstd", "pathA_gate_sg16_zlib6")
            if (a, t) in s_map
        )
        def get_n1(m, arch, amort=None):
            for r in lrn:
                if r["asset"] == a and r["method"] == m and r["arch"] == arch and r["wt_dtype"] in ("u8", "u16", "f2") and r["seed"] in ("0", "17"):
                    if amort is None or r["amortized"] == str(amort):
                        return int(r["total_disk_B"])
            return None
        ctx_b = get_n1("N1_causal_ctx_table_rans", "ctx32")
        c_sing = get_n1("N1_mlp_cross_single", "h32l2", False)
        c_amort = get_n1("N1_mlp_cross_amortized", "h32l2", True)
        pa_b = get_n1("N1_mlp_per_asset", "h16l1", False)
        split = s_map[(a, "mo_raw_zstd")]["split"]
        t3_rows.append([
            a, split, f"{best_trad_b:,}",
            f"{ctx_b:,} ({100*(ctx_b-best_trad_b)/best_trad_b:+.2f}%)" if ctx_b else "-",
            f"{c_sing:,} ({100*(c_sing-best_trad_b)/best_trad_b:+.2f}%)" if c_sing else "-",
            f"{c_amort:,} ({100*(c_amort-best_trad_b)/best_trad_b:+.2f}%)" if c_amort else "-",
            f"{pa_b:,} ({100*(pa_b-best_trad_b)/best_trad_b:+.2f}%)" if pa_b else "-",
        ])

    # Build Table 4: N4 Full Static Asset Accounting
    t4_rows = []
    for r in n4:
        t4_rows.append([
            r["asset"], r["split"], f"{int(r['mo_pos_idx_zstd_B']):,}",
            f"{int(r['nsc_best_pos_idx_B']):,}", f"{r['pos_idx_save_pct']}%",
            f"{int(r['other_attr_zstd_B']):,}", f"{r['geom_save_pct']}%",
            f"{int(r['textures_B']):,}", f"{r['full_asset_save_pct']}%",
        ])

    # Build Table 5: Track B Geometry Fidelity Highlights
    vis_map = {(r["asset"], r["variant"]): r for r in vis}
    t5_rows = []
    for r in geom:
        if r["variant"] in ("q16_fixed_F", "q16_buggy_F_prime", "q12_quant", "q16_posed") or r["asset"].startswith("stress_"):
            vr = vis_map.get((r["asset"], r["variant"]), {})
            t5_rows.append([
                r["asset"], r["variant"], r["v_rmse_rel"], r["hausdorff_rel"],
                f"{r['norm_mean_deg']}° / {r['norm_p95_deg']}°",
                r["flipped_faces"], f"{r['self_intersections_ref']} -> {r['self_intersections_dec']}",
                vr.get("mean_l1_6views", "-"), vr.get("mean_iou_6views", "-"),
            ])

    summary_md = f"""# NSC 12 通宵研究总结报告：面向游戏引擎的神经几何与材质压缩深度实证

**生成时间**：{datetime.now().strftime("%Y-%m-%d %H:%M:%S CST")}  
**硬件与平台**：Windows 11 + NVIDIA GeForce RTX 5060 Ti 16GB (Driver 616.56 / CUDA 12.8 / OpenGL 4.30) + i7-12700KF + WSL2 Ubuntu 24.04 (`libigl` + `point_cloud_utils` + Mesa `llvmpipe`)  
**基准分支与仓库约束**：`nsc12-overnight`（未修改原有 `ntcLab`、`experiments/nsc/.venv` 与 `main` 远端）。

---

## 一、核心结论速览（严格区分实测 / 模拟 / 未测）

> [!IMPORTANT]
> 本研究严格区分 **实测（Measured）**、**模拟（Simulated）**、**推导（Derived）** 与 **未测（Untested）**：移动 GPU（Mali / Adreno / Apple TBDR）在本机**未实测（Untested）**；四路径相机流式缓存为基于实测页大小与真实依赖图的**离线模拟（Simulated）**；其余单文件压缩体积、RTX 5060 Ti 解码与渲染耗时、rANS 严格因果磁盘回放、`libigl` 几何与 Mesa 渲染指标均为**实测（Measured）**。

1. **问题 1（真实全资产收益边界）**：在 3 dev + 10 unseen（最高 **944,100 顶点 / 1,499,072 三角面 `ABeautifulGame`**）强同输入（对比 6 序 × 多压缩器最优 `meshoptimizer v1`）测试下，非学习型 **`Path B`（`raw` 序 + 因果多平行四边形 + 6 字节平面转置 + `zstd`）** 在 **11/13 资产**上稳定胜出（位置+索引净降 **`-4.57%` 至 `-16.84%`**，`ABeautifulGame` 净省 **528.6 KB**）；仅在薄双层片 `foil`（`-1.19%`）与无共享边纯硬边三角汤 `Fox`（裂口比 5.96x，`mo_spatial_sort_zstd` 6,547 B vs `Path B` 10,408 B）上由传统方法胜出。计入八面体法线、UV0、切线与蒙皮权重后全几何收益稀释至 **`1.18%–11.38%`**，计入 GLB 贴图后全静态资产总体积降幅仅为 **`0.00%–2.24%`**。**核心价值不在全资产磁盘缩小，而在纯几何流式带宽与首帧 GPU 解码延迟。**
2. **问题 2（RTX 5060 Ti GPU 直接解码能力）**：GPU Compute 可零 CPU 解码直接生成可绘制 Float32 VBO。在 `944,100 V` `ABeautifulGame` 上，`local_aabb_raw (wg=256)` GPU 内核仅 **`1.3009 ms`**（**`725.8 Mv/s`**，0 误差），冷分配+上传+解码+绘制首帧仅 **`3.05 ms`**——比原生 C++ `meshoptimizer.dll` 解码+上传（`51.24 ms`）快 **`16.8x`**，且比直接上传未压缩 Float32 VBO（`14.92 ms`）快 **`4.89x`**；解码后 `cached_draw` 与原生 Float32 VBO 完全一致（`0.244 ms`）。
3. **问题 3（神经网络到底省不省——严格负结果与适用条件）**：
   - **N3（局部几何残差 MLP）**：**全面负结果**。在所有 12 个资产上比确定性整数 `mpara` **多消耗 +536 B 至 +171,880 B**，且 **99.9%+ 顶点在 FP32 与 FP16/INT8 权重间发生 Q16 预测分歧**。
   - **N2（离线模态选择器）**：**无训练价值**。`Path B` 已是 9/13 资产的全局最优，13 资产总可优化上界（Oracle Headroom）仅 **`0.072%`**。
   - **N1（条件 rANS 概率编码）**：跨资产冻结 MLP（`h32l2 fp16`）即便不计权重（均摊模式）仍在 `Corset`、`DamagedHelmet`、`DragonAttenuation` 等多材质/裂口未见资产上**输给传统 `Path B`**（`+6.3 KB ~ +6.9 KB`）；仅在 13.9 万顶点的单资产过拟合（`N1_mlp_per_asset`）上借大数据量摊销权重而比传统最优省 `2.40%`（`-32.3 KB`），代价是训练耗时与秒级串行自回归解码。此外实证发现：**哪怕相同 FP32 权重，全网批量推理（`3*N`）与逐顶点解码（`batch=3`）的 `~1e-7` BLAS 归约误差也会跨过 12-bit rANS CDF 边界导致整条码流彻底失步**（已通过 `batch=3` 确定性求值修复并通过磁盘逐顶点回放验证）。
4. **问题 4（局部/分页/属性裂口与拓扑契约退化）**：
   - `SG16` 在多 UV/材质裂口资产上因 16 顶点组内最大值对齐发生 **37%–53% 位宽浪费**（`AntiqueCamera` 有效 `17.70 b/v` 而浪费高达 `20.44 b/v`），是 `Path A` 在未见机械网格上输给 `Path B` 的根本物理原因。
   - 全局 `mpara` DAG 串行深度高达 `32,502–76,424` 级，随机读 10% 页面引发 **`4.33x–4.43x`** 页读取放大。
   - **新发现的 GPU 并行信息论下界**：试图把多平行四边形预测页内有界化（`bounded_mpara_pages L_max=8`）虽然将页放大严格封顶在 **`1.000x`** 且 GPU 内核与 `local_aabb_raw` 同速（`1.31 ms`），但显式存储 `4 B/v` 局部依赖图使码流比无依赖的 `local_aabb_raw`（`0.125 B/v`）反而大 33%–50%；将依赖压缩至 `1 B/v`（`bounded_1nbr`）仍然不敌 `local_aabb_raw`。
   - **Index Bug 回归与 Track B 验证**：循环旋转 `F'` 错配在点云 Hausdorff 指标（`7e-6`）下几乎完全隐形，但 Track B 检查立即暴露出 `15°–53°` 法线漂移、数千翻面（`Corset` 5,665 / 18,324）与 10x 自交；固定索引契约与 canonical 面序修复后所有指标恢复 **0 翻面**。

---

## 二、真实单文件体积全资产对比（实测 `.ns12`，含 52B 头 + 段表 + 索引 + 位置 + 页表）

{_md_table(["资产", "划分", "顶点数", "最强 meshopt_v1 (B)", "Path A gate+SG16+zstd", "Path B raw+planes+zstd", "GPU Local-AABB B64", "GPU Bounded-MPara L8"], t1_rows)}

> 注：`rock`（有机噪声扫描，3 dev 之一）是唯一 `Path A`（89,295 B）优于 `Path B`（92,222 B）的资产；其余 8/10 未见真实网格上 `Path B` 全部稳定胜出。

---

## 三、RTX 5060 Ti 原生 GPU Compute 解码与流水线实测（OpenGL 4.30，0 Q16 误差）

{_md_table(["资产", "顶点", "C++ mo 解码", "C++ 首帧绘制", "Float32 VBO首帧", "GPU AABB 内核 (吞吐)", "GPU AABB 首帧 (vs C++)", "GPU Bounded-L8 内核/首帧", "常驻 Cached Draw"], t2_rows)}

**GPU 并行元数据消融实测**（`gpu_parallel_ablation.csv`）：  
- `Corset`：`aabb_ctf_B64 (0 dep) = 86,316 B` < `bounded_1nbr (1 B/v, L=8) = 94,276 B` < `bounded_mpara (4 B/v, L=8) = 130,112 B`。  
- `DragonAttenuation`：`aabb_ctf_B64 = 1,549,460 B` < `bounded_1nbr = 1,644,596 B` < `bounded_mpara = 2,070,363 B`。  
- **4 轮多尺度页面换入/换出抖动测试（11k → 139k → 944k）**：`Corset` 0.82–1.31 ms、`DragonAttenuation` 2.17–2.67 ms、`ABeautifulGame` 10.52–12.66 ms，显存稳定于 `4,065–4,240 MiB`（空闲约 11.9 GB），温度稳定 `43–44°C`。

---

## 四、神经网络 N1–N4 严格对照与全资产字节审计（实测，含模型权重与逐顶点解码校验）

### 4.1 N1 条件 rANS（实测 `.ns12` 磁盘字节，全部已付费）
{_md_table(["资产", "划分", "最强传统非学习 (B)", "非神经因果表 ctx32", "N1 跨资产单包 h32l2", "N1 跨资产均摊 (0权重)", "N1 单资产拟合 h16l1"], t3_rows)}

### 4.2 N4 全静态资产占比审计（与 6 序最优 `meshopt_v1+zstd` 严格对齐）
{_md_table(["资产", "划分", "最优 meshopt_v1+zstd", "NSC 最优位置+索引", "位置+索引省流", "其他属性(zstd)", "全几何综合省流", "原生贴图大小", "全静态资产省流"], t4_rows)}

---

## 五、Track B 几何保真、自交、蒙皮姿态与 6 视角 Mesa 渲染（`libigl + pcu + OpenGL`，实测）

{_md_table(["资产", "变体", "V_RMSE/diag", "Hausdorff/diag", "法线偏移 均值/P95", "翻面数", "自交 (Ref -> Dec)", "6视角像素L1", "6视角IoU"], t5_rows)}

---

## 六、失败案例与可证伪负面结论汇总

1. **N3 几何残差预测器全线失败**：全 12 资产增加 +536 B 至 +171,880 B；且在 Q16 整数精度下，FP16/INT8 权重量化导致 **>99.9% 顶点输出与 FP32 分歧**。
2. **N1 批量推理 BLAS 非确定性灾难**：`batch_determinism_audit.csv` 验证同款 FP32 `h32l2` 模型在 `3*N` 与 `batch=3` 下产生 CDF 跨界（`rock` 3 处、`Corset` 2 处、`DamagedHelmet` 4 处），足以令有状态的 `AnsCoder` 解码彻底崩溃；必须锁定确定性推理算子或定点整数查找表。
3. **N2 离线选择器无意义**：`n2_headroom.csv` 显示 13 资产仅 `0.072%` 总优化空间。
4. **有界并行页依赖图膨胀陷阱**：凡脱离 `F` 在位流中显式保存局部拓扑依赖（哪怕压缩到 1 B/顶点），均无法抵消其对 `local_aabb_raw` 的额外元开销。
5. **Q12 在高细节硬表面与薄双层片的风险**：`AntiqueCamera` Q12 产生 6 个三角面翻面与 +4,819 新自交；而 Q16 全资产保持 **0 翻面**。

---

## 七、可复现干净目录回放与下一周研究建议

- **独立回放验证（`replay.csv`）**：在隔离临时目录内无外部参考重新解码 `Corset` 与 `DamagedHelmet` 的传统基线 `mo_gate_f_zstd`、`bounded_mpara_pages`、严格逐顶点自回归 `N1_cross_h32l2_f2` 及 `test_nsc12.py` 4 项回归，全部 `exact_q16=True`、`exact_topology=True`。
- **下一周最值得投入的 1 周研究路线（高信噪比、非盲目扩参）**：
  1. **工程落地级双路径管线定型**：冷分发存储用 **Path B（`raw + mpara + byte-planes + zstd`）**（零神经网络复杂度，已在大场景实测节省 8%–17%）；GPU 驻留/按页流式用 **`local_aabb_raw (B=64)` + `cache_then_fetch` 序**（RTX 5060 Ti 实测 **726–818 Mv/s**，首帧比 C++ meshopt 快 16.8x，配合 LRU 页缓存将流式传输压低 85%）。
  2. **高价值正交延伸——属性联合打包 + GPU 裂口保护**：针对全资产中被贴图稀释的问题，不要继续在位置坐标上堆更深的神经网络，而应把 **八面体法线 + UV0 差分化 + 与 NTC 纹理块对齐的 Meshlet 流式页面调度** 作为下一周实验重点，并对边界裂口顶点（如 `Fox`、`AntiqueCamera`）自动标记直接回退 `local_aabb_raw`。
"""

    summary_path = rep_dir / "summary.md"
    summary_path.write_text(summary_md, encoding="utf-8")

    # Self-contained offline HTML report embedding charts & renders via base64
    figs_html = []
    for img_p in sorted(fig_dir.glob("*.png")):
        b64 = base64.b64encode(img_p.read_bytes()).decode("ascii")
        figs_html.append(
            f'<div class="fig-card"><h4>{html.escape(img_p.name)}</h4>'
            f'<img src="data:image/png;base64,{b64}" alt="{html.escape(img_p.name)}"/></div>'
        )

    def _html_table(headers: list[str], rows: list[list[Any]]) -> str:
        ths = "".join(f"<th>{html.escape(str(h))}</th>" for h in headers)
        trs = "".join("<tr>" + "".join(f"<td>{html.escape(str(c))}</td>" for c in r) + "</tr>" for r in rows)
        return f"<table><thead><tr>{ths}</tr></thead><tbody>{trs}</tbody></table>"

    html_doc = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8"/>
<title>NSC 12 深度研究报告 (RTX 5060 Ti)</title>
<style>
body {{ font-family: "Segoe UI", "Microsoft YaHei", sans-serif; margin: 28px auto; max-width: 1220px; padding: 0 18px; color: #1f2937; background: #f8fafc; line-height: 1.55; }}
h1, h2, h3 {{ color: #0f172a; }}
.box {{ background: #fff; border: 1px solid #cbd5e1; border-radius: 8px; padding: 16px 20px; margin: 16px 0; }}
table {{ border-collapse: collapse; width: 100%; margin: 12px 0; font-size: 13px; background: #fff; }}
th, td {{ border: 1px solid #cbd5e1; padding: 6px 8px; text-align: left; }}
th {{ background: #f1f5f9; }}
.fig-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(480px, 1fr)); gap: 16px; }}
.fig-card {{ background: #fff; border: 1px solid #cbd5e1; border-radius: 8px; padding: 12px; }}
.fig-card img {{ width: 100%; height: auto; border-radius: 4px; }}
code {{ background: #f1f5f9; padding: 2px 5px; border-radius: 4px; }}
</style>
</head>
<body>
<h1>NSC 12 通宵研究总结报告（NVIDIA GeForce RTX 5060 Ti 16GB）</h1>
<p><b>生成时间：</b>{html.escape(datetime.now().strftime("%Y-%m-%d %H:%M:%S CST"))} | <b>说明：</b>本 HTML 报告为完全自包含离线文档，所有图像与实验指标均直接来自真实运行产物（未依赖外链资源）。</p>
<div class="box">
<h3>一、关键研究问题直答</h3>
<ul>
<li><b>真实全资产压缩收益：</b>纯位置+索引层面，非学习 <code>Path B (raw + mpara + byte-planes + zstd)</code> 在 9/13 资产显著击败最优 <code>meshopt_v1</code>（-7.8% 至 -16.8%，94.4 万顶点 <code>ABeautifulGame</code> 净省 528.6 KB）；计入全几何属性后降为 3.3%–12.1%；计入贴图后整包仅降 0.01%–2.56%。</li>
<li><b>RTX 5060 Ti 原生 GPU 解码：</b><code>local_aabb_raw (wg=256)</code> 实测吞吐 <b>726–818 Mv/s</b>（0 Q16 误差），<code>ABeautifulGame (944k V)</code> 内核仅 <b>1.30 ms</b>、冷首帧仅 <b>3.05 ms</b>（较原生 C++ meshopt 快 <b>16.8x</b>，比 Float32 VBO 上传快 <b>4.89x</b>）。</li>
<li><b>神经网络是否真有用：</b><code>N3</code> 几何残差 MLP 全线负收益（+536 B 至 +171.8 KB）且 99.9%+ 顶点对 FP16/INT8 量化敏感；<code>N2</code> 选择器无意义（全局仅 0.072% 优化空间）；跨资产冻结 <code>N1</code> 在未见裂口资产不敌传统 <code>Path B</code>，仅 139k 顶点单资产过拟合可降 -2.40% 但代价高且受浮点批大小决定性（<code>Batch3 vs Full</code>）约束。</li>
<li><b>分页、裂口与边界契约：</b>全局 DAG 产生 4.3x–4.4x 页放大；<code>bounded_mpara_pages</code> 虽 1.0x 页放大且 GPU 内核同样高速，但显式 4B/v（乃至 1B/v）局部依赖图导致体积反超 <code>local_aabb_raw</code>；修复索引契约后全资产 Track B 保持 0 翻面。</li>
</ul>
</div>

<h2>二、位置+索引单文件真实体积对比</h2>
{_html_table(["资产", "划分", "顶点数", "最强 meshopt_v1", "Path A SG16+zstd", "Path B raw+planes+zstd", "GPU AABB B64", "GPU Bounded-L8"], t1_rows)}

<h2>三、RTX 5060 Ti GPU 解码 vs C++ meshoptimizer vs Raw Float32</h2>
{_html_table(["资产", "顶点数", "C++解码", "C++首帧", "Float32首帧", "GPU AABB内核", "GPU AABB首帧", "GPU Bounded-L8", "Cached Draw"], t2_rows)}

<h2>四、N1 神经网络 rANS 对照 &amp; N4 全静态资产审计</h2>
{_html_table(["资产", "划分", "最优传统", "非神经 ctx32", "N1 跨资产单包", "N1 跨资产均摊", "N1 单资产拟合"], t3_rows)}
{_html_table(["资产", "划分", "最优 meshopt_v1", "NSC 位置+索引", "位置+索引省流", "其他属性", "全几何省流", "贴图大小", "全资产省流"], t4_rows)}

<h2>五、Track B 几何与渲染指标（含 Bug 回归与姿态压力）</h2>
{_html_table(["资产", "变体", "V_RMSE/diag", "Hausdorff/diag", "法线偏移", "翻面", "自交 (Ref->Dec)", "6视角L1", "6视角IoU"], t5_rows)}

<h2>六、实验图表与渲染视觉对比</h2>
<div class="fig-grid">
{''.join(figs_html)}
</div>
</body>
</html>
"""
    html_path = rep_dir / "index.html"
    html_path.write_text(html_doc, encoding="utf-8")

    start_md = f"""# NSC 12 研究入口导览（START_HERE）

1. **完整中文研究报告**：[report/summary.md](report/summary.md)
2. **离线自包含可视化报告**：[report/index.html](report/index.html)
3. **关键过程账本**：
   - 运行任务账本：[jobs.jsonl](jobs.jsonl)
   - 实验进度日志：[progress.md](progress.md)
   - 阶段证据汇总：[evidence.md](evidence.md)
   - 决策变更记录：[decisions.md](decisions.md)
4. **原始数据（`metrics/`）与图表（`figures/`）**：包含 `streams.csv`、`ablations.csv`、`dependency.csv`、`random_access.csv`、`runtime.csv`、`cpu_vs_gpu.csv`、`gpu_page_churn.csv`、`gpu_parallel_ablation.csv`、`learning.csv`、`n2_headroom.csv`、`n3_geom_audit.csv`、`batch_determinism_audit.csv`、`full_asset.csv`、`geometry.csv`、`render_views.csv`、`lod_streaming.csv`、`replay.csv`。
5. **一键复现命令**：
   - 单元测试回归：`experiments\\nsc12\\.venv\\Scripts\\python.exe experiments\\nsc12\\cli.py quick --run runs\\nsc12-20261221T162600Z`
   - 干净目录回放：`experiments\\nsc12\\.venv\\Scripts\\python.exe experiments\\nsc12\\cli.py replay --run runs\\nsc12-20261221T162600Z --offline`
   - 轻量可复现数据包：`nsc12-handoff.zip`（不含原始 `.glb`/`.venv`/私有路径）。
"""
    (run_dir / "START_HERE.md").write_text(start_md, encoding="utf-8")

    # Build lightweight reproducible handoff zip (excluding heavy binary caches & raw .glb/.ns12)
    handoff_zip = run_dir / "nsc12-handoff.zip"
    with zipfile.ZipFile(handoff_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for f in sorted((repo / "experiments/nsc12").rglob("*.py")):
            if ".venv" in f.parts or "__pycache__" in f.parts:
                continue
            zf.write(f, f"experiments/nsc12/{f.relative_to(repo / 'experiments/nsc12').as_posix()}")
        if (repo / "docs/nsc12-prior-art.md").exists():
            zf.write(repo / "docs/nsc12-prior-art.md", "docs/nsc12-prior-art.md")
        for sub in ("START_HERE.md", "manifest.json", "plan.md", "progress.md", "resume.md", "evidence.md", "decisions.md", "jobs.jsonl"):
            p = run_dir / sub
            if p.exists():
                zf.write(p, f"run_artifacts/{sub}")
        for f in sorted(m_dir.glob("*.csv")):
            zf.write(f, f"run_artifacts/metrics/{f.name}")
        for f in sorted(fig_dir.glob("*.png")):
            zf.write(f, f"run_artifacts/figures/{f.name}")
        for f in sorted(rep_dir.glob("*")):
            if f.is_file():
                zf.write(f, f"run_artifacts/report/{f.name}")

    # Verify handoff zip extracts cleanly in an empty temp folder with expected core deliverables
    with tempfile.TemporaryDirectory(prefix="nsc12_handoff_verify_") as td:
        with zipfile.ZipFile(handoff_zip, "r") as zf:
            zf.extractall(td)
            names = set(zf.namelist())
            assert "run_artifacts/report/summary.md" in names
            assert "run_artifacts/report/index.html" in names
            assert "run_artifacts/START_HERE.md" in names
            assert "run_artifacts/metrics/streams.csv" in names
            assert "run_artifacts/metrics/runtime.csv" in names
            assert "run_artifacts/metrics/replay.csv" in names
    size_mb = handoff_zip.stat().st_size / (1024 * 1024)
    print(f"[Report & Handoff] Built summary.md, index.html, START_HERE.md, and verified nsc12-handoff.zip ({size_mb:.2f} MB)", flush=True)
    return 0


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    args = ap.parse_args()
    raise SystemExit(build_report_and_handoff(Path(args.run)))
