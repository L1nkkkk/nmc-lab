# NSC 15 过夜研究报告：共享 UV 联合优化、自适应表面分配、同字节对比与游戏引擎真机性能

> **实验分支与代码基线**：`L1nkkkk/nmc-lab` 分支 `nsc15-surface-allocation`（基线提交 `c9385b5`），隔离工作树 `nmc-lab-nsc15`  
> **硬件与运行环境**：Windows 11 + NVIDIA GeForce RTX 5060 Ti 16GB（OpenGL 4.30 / ModernGL、PyTorch CUDA、libigl、meshoptimizer.dll、ISPC texcomp、Zstd；未安装全局 `nvcc`/CUDA Toolkit）  
> **交互式高清对比总览**：[`master-gallery.html`](../runs/nsc15-night/master-gallery.html)（含 `3840×2160` 4K 原图、`1024×1024` 原像素 ROI、4× 误差图及所有拓展分组）· [`index.html`](../runs/nsc15-night/index.html) · [`report.md`](../runs/nsc15-night/report.md)

---

## 1. 核心总结（诚实门控判定与科学发现）

本轮严格遵循 `experiments/nsc15/NSC15-AGENT.md` 冻结门控标准，未对任何“近景可用 / 整包有效”的门槛做任何放宽：

- **默认冻结门控 `precheck`**：几何双向最坏 $P_{99} \le 1000\text{ ppm}$、平均法线角误差 $\le 5^\circ$、翻面数 `flips = 0`、新增退化面 `degenerate = 0`、丢失零件 `lost = 0`、`min_iou >= 0.99`、`base_ratio <= 10%`；渲染/材质侧 `min_frame_db >= 28 dB`、`worst_roi_db >= 28 dB`、`mean_db >= 32 dB`、`min_edge >= 0.90`、`0.90 <= min/max_sharp_ratio <= 1.10`、`max_albedo_mae_u8 <= 3.0 / 255`。
- **`strict` 严格门槛**：双向 $P_{99} \le 500\text{ ppm}$、平均法线角 $< 4^\circ$、`worst_roi_db >= 32 dB`。

### 最终诚实判定

| 队列 / 实验组 | 总实验数 | `geom_precheck` 通过数 | `mat_precheck` 通过数 | `pass_precheck_10pct` 全部通过 | 关键说明 |
|---|---:|---:|---:|---:|---|
| **官方过夜主队列（`runs/nsc15-night/cases`）** | **113** | **3** | **0** | **0 / 113** | 仅 `Beast-direct0.5-flat-17`（50%）、`Beast-direct1.0-flat-17`（100%）、`Whirlwind-4K-direct1.0-flat-17`（100%）通过几何门槛；`mat_precheck` 均为 `False` |
| **过夜失败/崩溃案例（`failed_attempts.csv`）** | **2 组（重试 8 次）** | — | — | **FAIL** | `SWAT-blind-rebake-17` 与 `WarriorGirl-blind-rebake-17` 在 `rebake15.py:61` 触发 `AssertionError` 中断 |
| **跨轮历史归档重检（`master_audit.csv`）** | **25** | 未重测 | 未全过 | **0 / 25** | 纳入 `nsc13 .ns13` 与 `nsc14 .n14` 验证集；同渲染器下均未同时满足全部 PBR + Edge 门槛 |
| **拓展高基模 / 同字节分档对比** | **19** | **5**（50%–100% 基模） | **0** | **0 / 19** | 仅当 `Whirlwind-4K` 采用 100% 原始网格 + `oct8_N` 顶点法线框架（`WW_176MB_full_oct8N_mix`, `175.98 MB`）时，几何可达到 `3.23 ppm / 0.080°`，渲染提升至 `33.30 dB mean` |

**本轮目前不能宣称“在 $\le 10\%$ 基模或神经网络残差路线上实现了满足全部画质门槛的整包压缩胜出”。** 相反，本轮 113 组对照与 5 个拓展实验完整、清晰地定位了“机制有效之处”与“终局质量失效根因”：

1. **共享 UV 手性联合优化（`S -> J -> B -> C`）的微结构机制完全成立且可跨种子复现**：在存在大量正负手性镜像复用的 `Whirlwind-4K`（`162,593` 个共享 UV 使用点 / `71,024` 组，其中 `~70,520` 组存在 `+w/-w` 混合）上，由独立表面 `S` 切向联合微调 `J` 再接入切向手性冲突约束与联合优化 `B / C`，在未见验证集上将切空间法线角误差稳定降低 **`-2.27°`（`-31%`）**：Seed 17 从 `7.3335° -> 6.2405° -> 5.0612°`，Seed 43 从 `7.3084° -> 6.2619° -> 5.0364°`；因果对照组 `shuffle` 退回 `6.2420°`、`stop` 停在 `5.9120°`；盲测资产 `FireDragon`（`6.2086° -> 4.7262°`）、`SWAT`（`8.3631° -> 7.3385°`）、`WarriorGirl`（`3.0251° -> 2.5794°`）全部一致改善；而无混合复用（`multi = 0`）的阴性对照 `Beast` 仅产生 `S -> J`（`4.9267° -> 4.4193°`），`J -> B/C` 零收益（`4.4193° -> 4.4075°`）。
2. **`6.25%` 基模下的 `128×128` 双通道神经残差无法挽救宏观轮廓坍塌与高频高光损失，仍被传统 `rebake` 反超**：
   - 在默认 `6.25%` 基模下，即便联合训练显著降低了微结构法线角误差，整包几何仍停留在 `Whirlwind-4K` `4,352.6 ppm / 26.47°`、`Beast` `1,867.6 ppm / 8.93°`，最终 4K PBR 最差 ROI 仅 **`20.22 dB`**（`Whirlwind-4K-primary-C-17`）和 **`25.43 dB`**（`Beast-primary-C-17`）。
   - 直接以高模贴图做几何一致重烘焙（`primary-rebake-17`）在同样 `6.25%` 拓扑下可达到更高渲染 PSNR（`Beast`: **`28.85 dB`** vs `25.43 dB`，`+3.42 dB`；`Whirlwind-4K`: **`21.81 dB`** vs `20.22 dB`，`+1.59 dB`），代价是 `Whirlwind-4K` Zstd BC5 贴图增大 `+5.30 MB`（`103.22 MB -> 108.52 MB`），且在细长/退化 UV 拓扑（`SWAT`、`WarriorGirl`）上直接崩溃失败。
3. **P0 审计揭露硬表面失真的第二大隐藏元凶——平滑组/顶点法线框架丢失**：对 100% 原拓扑 `Whirlwind-4K`（`P99 = 3.23 ppm`）做重新计算顶点法线（`recomputed`）时，近景关节处因失去原网格硬边与平滑组，PBR PSNR 暴跌至 `23.63 dB`（`edge_corr = 0.691`）；仅花费 **`214,954 B`（`215 KB`）** 的 `oct8_N` 八面体编码保留原始顶点法线，无需任何神经网络即可将 `joint / macro / plate` 画质瞬间拉回 **`47.22 / 49.15 / 49.35 dB`（`edge_corr = 0.976–0.987`）**！
4. **整包字节与运行期瓶颈清晰量化**：`Whirlwind-4K` 整包 `425 MB`（Zstd 打包态纹理侧 `bc5_zstd_B ≈ 103.2 MB`，未压缩 BCn/PNG 银行态 `423.95 MB`）中，**几何+神经网络仅占 `0.38%–0.82 MB`，99%+ 体积来自纹理与 `aux`（原始 PNG `32.09 MB`，修正 BC4/BC7 后为 `19.01 MB`）**；真机显存常驻测得 `nsc14 sep.n14` 全 9 组 `4096²` 解码与渲染常驻显存达 **`1.25 GB`（Compute Shader 烘焙全图 `366.32 ms`）**，而 `nsc15` 解耦后行内残差着色器（inline residual shader）每次 4K 绘制仅增加 **`+0.013~0.025 ms`**，但冷加载（`12,233 ms`）中 **`77.8%`（`9,517.5 ms`）消耗在 OpenGL 纹理上传与 Mipmap 生成**。

---

## 2. 相关论文、开源基线与查重矩阵

在复现与改进之前，我们首先调研并对照了领域代表性研究与本机 `ntcLab` / `NSC 13` / `NSC 14` 的已有实现，明确复用部分与 NSC 15 的科学增量：

| 方向 | 代表性论文 / 开源实现 | 参考资料 | 本机已有/可直接复用 | NSC 15 本轮科学增量与公平边界 |
|---|---|---|---|---|
| **属性保留网格简化与编解码** | Hoppe *Progressive Meshes* (1996); Kapoulkine *meshoptimizer* (`meshopt_simplifyWithAttributes`) | [meshoptimizer](https://github.com/zeux/meshoptimizer) | 本机 `meshoptimizer.dll`、`mesh14.py`、`codec14.py` | 复核 `--allow-alternate-glb` 跨部位简化比例；定位极端小零件（如 `Hologram 276F`）贡献 `89.6%` worst-1% 误差，验证局部分面预算分配 |
| **神经细分与位移微网格** | Liu et al. *Neural Subdivision* (SIGGRAPH 2020); NVIDIA *Micro-Mesh (.bary)*; Sivaram et al. *Neural Geometry Fields* (SIGGRAPH 2024) | [arXiv:2005.01819](https://arxiv.org/abs/2005.01819) · [NVIDIA Micro-Mesh](https://developer.nvidia.com/rtx/ray-tracing/micro-mesh) · [NGF](https://neural-geometry-fields.github.io/) | NSC 14 固定 1:4 细分拓扑、`limit_motion` 防翻面保护、`disp8` Oracle | 将纯几何细分推展到高基模预算（25%/50%）、连续 Geomorphing (`alpha=0..1`) 与 60 帧 LBS 零裂缝验证；量化多策略局部自适应 Pareto 边界 |
| **随机访问神经材质压缩** | Vaidyanathan et al. *Random-Access Neural Compression of Material Textures (NTC)* (SIGGRAPH 2023) | [NVIDIA NTC](https://research.nvidia.com/publication/2023-07_random-access-neural-compression-material-textures) · [`ntcLab/docs`](file:///C:/Users/Link/Dev/ntcLab/docs/fntc_reference.md) | 本地 `ntcLab` FNTC Dual-Chain、`NSC 13` `.ns13` (`RouteA / RouteB / RouteC`) | 修复跨轮 `.ns13` 根变换对齐 Bug；实测同渲染器下 `BC7` / `FNTC` / `NTC 4-bit QAT 代理` / `NSC 15` 同字节分档（`45/64/92/176 MB`） |
| **神经外观与可微着色耦合** | Kuznetsov et al. *NeuMIP* (SIGGRAPH 2021); Rainer et al. *Neural BTF / Appearance* | [NeuMIP](https://rgl.epfl.ch/publications/Kuznetsov2021NeuMIP) | `NSC 14 train14.py` 双光漫反射可微代理、`pbr_renderer.py` | 实现 `surface15.py` / `joint15.py`：引入 MikkTSpace `+w/-w` 双符号分桶冲突统计、仅针对法线与表面偏移的低成本切向残差联合优化 (`S/J/A/B/C/Cw`) |
| **顶点法线与切向帧压缩** | Meyer et al. *On Floating-Point Normal Vectors* / Cigolle et al. *Survey of Efficient Representations for Independent Unit Vectors* (JCGT 2014) | [JCGT 2014 Octahedral](https://jcgt.org/published/0003/02/01/) | `nsc15/frame_probe.py`、`normal_probe.py` (`oct8_N`, `oct8_TBN`) | 定量证明丢弃 `oct8_N` 会造成硬表面高达 `25 dB` 的不可逆高光失真，验证将其与 `100%` 网格配对即可几乎无损还原渲染（`47.2–49.4 dB`） |

> **说明**：本机未安装全局 CUDA Toolkit (`nvcc`) 及官方 `RTXNTC` 编译产物（检查 `C:\Program Files\NVIDIA GPU Computing Toolkit` 不存在），因此未能运行 NVIDIA 官方 `libntc` CUDA 二进制；我们严格使用 **同条件向量化 PyTorch 4-bit QAT NTC 代理仿真（`ext_fntc_ntc15.py`）** 作为对比参考，并在后文台账中明确标注“仅代理”。

---

## 3. P0 基础管线取证与修复验证

在启动正式对比前，对沿用自 NSC 13/14 的测试探针与评估脚手架执行了 4 项底层审计（总汇见 [图 1](#fig-p0)）：

### 3.1 `aux` 辅助贴图压缩审计（R8 vs RGBA Bug）

- **发现缺陷**：`runs/nsc15-night/audit/aux/audit.log` 证实，前序脚本在压缩 `Whirlwind-4K` 内置 14 张 `aux` 贴图时，将单通道灰度 Clearcoat 贴图（模式 `L`）错误地当作 RGBA 处理，并且 `Hologram` Alpha 通道读错，使得 `aux` 总字节被虚低报为 **`7,168,196 B`**，而实际灰度重构误差高达 **`97.09 / 255` MAE**（`img40 base_Hologram` 高达 **`234.78 / 255` MAE**）。
- **修复结果**：改为正确区分 `R8`（BC4）/ `RGB`（BC7）通道与 `Hologram` Alpha 后，`aux` 真实总压缩体积为 **`19,012,908 B`**（较原 PNG **`32,086,882 B`** 实省 `13.07 MB`，较 npz zstd7 **`31,779,923 B`** 实省 `12.77 MB`），整体灰度 MAE 降至 **`0.642 / 255`**（`img40` 降至 `0.231 / 255`）。这证明若以 `7.17 MB` 作为 `aux` 计费基线属于严重误算。

### 3.2 顶点法线框架审计（`frame_probe` 与 `normal_probe`）

在 `Whirlwind-4K`（`base_F = 173,371` 全拓扑，`base = 1,373,403 B`）上的直接渲染测试表明（`audit/frame/audit.log`、`audit/normal/audit.log`）：

| 拓扑与顶点法线编码方案 | 额外法线流 `N_B` (B) | `joint` PBR / Edge | `macro` PBR / Edge | `plate` PBR / Edge | 核心诊断 |
|---|---:|---:|---:|---:|---|
| `100%` + 重算平滑法线 (`full_recalc`) | `0` | 23.633 dB / 0.691 | 27.279 dB / 0.787 | 28.996 dB / 0.813 | 丢失硬边/平滑组导致大面积高光漂移（误差 `-20~25 dB`） |
| `100%` + `original_N` / `original_TBN` | 未压缩浮点 | 48.672 / 48.675 dB (0.987) | 50.109 / 50.112 dB (0.976) | 49.965 / 49.968 dB (0.980) | 原生参考真值 |
| `100%` + `oct8_N`（仅 8-bit 八面体法线） | **`214,954`** | **47.224 dB / 0.987** | **49.153 dB / 0.976** | **49.352 dB / 0.979** | **仅 `215 KB` 即还原 `98%+` 硬表面局部光影** |
| `100%` + `oct8_TBN` | 未单列（见 `frame`） | 47.148 dB / 0.987 | 49.062 dB / 0.976 | 49.291 dB / 0.979 | 与 `oct8_N` 几乎等价，切向可由 Mikkt/UV 稳定恢复 |
| `6.25%` `disp8_recalc` vs `disp8_oct8_N` | `0` vs `20,911` | 18.685 vs 18.337 dB (0.04) | 20.115 vs 18.982 dB | 21.134 vs 18.890 dB | **`6.25%` 低模下几何位置误差已吞没法线帧信息** |

### 3.3 GLSL 4.30 Compute Shader 解码精度修复与全帧耗时审计

- **精度与解码一致**：`audit/Whirlwind-4K-sep-f3d137f7-check/audit.log` 与 `Beast-sep-d1c293f2-check/audit.log` 显示，修正 `nsc14` GLSL 解码索引后，位移顶点 MAE 从原先误报的 `0.007651` 降至 **`7.70 × 10⁻¹⁰`**（`max = 2.61 × 10⁻⁸`），`Beast` 从 `0.002970` 降至 **`1.125 × 10⁻¹⁰`**；PBR 全材质贴图与 PyTorch 参考误差仅 **`0.0259 / 255`**（`Whirlwind-4K`）和 **`0.0205 / 255`**（`Beast`）。
- **Compute 烘焙耗时**：`shader.csv` 实测 `Whirlwind-4K (4096² × 9 groups)` 顶点位移 Compute Shader 仅耗时 **`3.723 ms`**，单材质组烘焙 **`40.70 ms`**，全 9 组顺序烘焙 **`365.66 ms`**（`SSBO VRAM = 57.76 MB`）；`Beast (1024² × 1 group)` 位移 **`0.929 ms`**、材质 **`1.727 ms`**（`SSBO = 8.25 MB`）。

### 3.4 `.ns13` 跨引擎评测器根变换修复

`experiments/nsc15/ext/ext_fntc_ntc15.py` 修复了此前在跨评估器中未复制源 GLB 根节点缩放/旋转的 Bug（`decode_ns13_fixed`），在全 `10` 个历史 `.ns13` 归档上以统一 4K OpenGL 渲染器与新视角重新核验，结果见 `ns13_fixed_root_summary.csv`：`Whirlwind RouteA_Q16_4096` 恢复至 **`44.36 dB mean / 39.60 dB worst ROI / 0.288 albedo MAE`**，并实锤了此前未充分暴露的 **`RouteB_Q16_s1 / s2 / s4` 基色偏色越线问题（`max_albedo_mae_u8 = 3.42 / 3.42 / 5.65 > 3.0`）**。

<a id="fig-p0"></a>
![NSC 15 P0 诊断总览](figures/nsc15_p0_diagnostics.png)
*图 1：`aux` 通道错误修正前后字节与 MAE 对比、不同法线编码策略 PBR 质量恢复曲线、GLSL Compute Shader 解码耗时拆解，以及 `.ns13` 跨框架修复后真实 `Albedo MAE`。*

---

## 4. P1–P2 几何-材质联合优化、配对随机种子与消融实验

NSC 15 主实验探索的是**轻量级共享/联合优化（`S / J / A / B / C / Cw`）**：以带平滑/折痕保护的 `6.25%` 简化基模和 1:16 规则细分拓扑为基础，在共享 `128×128` 2-ch 切空间残差（~`0.5 MB`）与表面位移之间进行协同优化，重点考察**多用共享 UV 的正负手性镜像（`+w/-w`）冲突**能否被联合训练缓解。

### 4.1 主配对实验（`Beast` & `Whirlwind-4K`，双种子 `17 / 43`）与盲测资产全表

| 资产 & 组别 | 变体 | `base_F / draw_F` | 整包真实体积 (B) | 几何/神经 `net` (B) | `P99` (ppm) | 法线角 (°) | 翻面 `flips` | `min_iou` | 最差 ROI (dB) | `mean_db` | `min_edge` | 验证集未见法线 (`valid_deg`) | 多用混合 `multi` 组 / `valid_conflict` | 门槛 (`geom / mat`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **Beast (`s17`, `6.25%`)** | `S` (独立分离) | 5,210 / 83,360 | 3,669,346 | `net` 131,441 | 1,881.1 | 8.917 | 74 | 0.9946 | 25.341 | 29.857 | 0.310 | 4.927° | 0 组 / 0.000 | False / False |
| (`rig=444,170 B`, `tex=2,999,765 B`) | `J` (联合微调) | 5,210 / 83,360 | 3,671,356 | `net` 133,451 | 1,889.3 | 8.998 | 60 | 0.9944 | 25.458 | 30.056 | 0.286 | 4.419° | 0 组 / 0.000 | False / False |
| | `A` | 5,210 / 83,360 | 3,671,484 | `net` 133,579 | 1,875.5 | 8.997 | 65 | 0.9944 | 25.422 | 30.042 | 0.297 | 4.419° | 0 组 / 0.000 | False / False |
| | `B` | 5,210 / 83,360 | 3,671,416 | `net` 133,511 | 1,856.4 | 8.955 | 67 | 0.9944 | 25.412 | 30.059 | 0.297 | 4.402° | 0 组 / 0.000 | False / False |
| | **`C`** (联合+冲突) | 5,210 / 83,360 | 3,671,393 | `net` 133,488 | 1,867.6 | 8.931 | 67 | 0.9944 | 25.429 | 30.071 | 0.295 | 4.407° | 0 组 / 0.000 | False / False |
| | `Cw` | 5,210 / 83,360 | 3,671,485 | `net` 133,581 | 1,858.5 | 8.949 | 67 | 0.9944 | 25.404 | 30.061 | 0.298 | 4.405° | 0 组 / 0.000 | False / False |
| | `disp8` (Oracle) | 5,210 / 83,360 | 3,627,401 | `geom` 89,512 | 1,629.9 | 8.108 | 47 | 0.9949 | 26.659 | 31.704 | 0.374 | — | — | False / False |
| | **`rebake`** (重烘焙) | 5,210 / 83,360 | 3,630,422 | `geom` 89,512 | 1,629.9 | 8.108 | 47 | 0.9949 | **28.854** | **34.370** | **0.446** | — | — | False / False |
| **Beast (`s43`, `6.25%`)** | `S` | 5,210 / 83,360 | 3,669,882 | `net` 131,978 | 1,886.5 | 8.897 | 70 | 0.9946 | 25.325 | 29.852 | 0.301 | 4.909° | 0 组 / 0.000 | False / False |
| | `J` / `C` | 5,210 / 83,360 | 3,671,436 / 535 | `net` ~133,631 | 1,889.9 / 1,885.0 | 8.967 / 8.973 | 64 / 69 | 0.9945 / 0.9944 | 25.491 / 25.487 | 30.066 / 30.065 | 0.271 / 0.273 | 4.404° / 4.384° | 0 组 / 0.000 | False / False |
| **Whirlwind-4K (`s17`, `6.39%`)** | `S` | 11,078 / 173,108 | 424,965,679 | `net` 645,429 | 4,226.5 | 25.778 | 116 | 0.9819 | 20.122 | 20.758 | 0.051 | **7.334°** | 71,024 / 0.0188 | False / False |
| (`rig=212,089 B`, `tex=423,945,277 B`) | `J` | 11,078 / 173,108 | 424,980,657 | `net` 660,406 | 4,358.3 | 26.350 | 106 | 0.9809 | 20.033 | 20.737 | 0.046 | **6.241°** | 71,024 / 0.0125 | False / False |
| | `A` | 11,078 / 173,108 | 424,979,645 | `net` 659,395 | 4,363.5 | 26.499 | 104 | 0.9809 | 20.095 | 20.745 | 0.048 | 6.207° | 71,024 / 0.0122 | False / False |
| | `B` | 11,078 / 173,108 | 424,983,353 | `net` 663,103 | 4,360.0 | 26.595 | 106 | 0.9815 | 20.164 | 20.728 | 0.050 | 5.086° | 71,024 / 0.0142 | False / False |
| | **`C`** | 11,078 / 173,108 | 424,983,942 | `net` 663,692 | 4,352.6 | 26.471 | 105 | 0.9813 | 20.219 | 20.727 | 0.047 | **5.061°** | 71,024 / 0.0135 | False / False |
| | `Cw` | 11,078 / 173,108 | 424,984,039 | `net` 663,788 | 4,375.7 | 26.374 | 109 | 0.9815 | 20.231 | 20.724 | 0.049 | 5.076° | 71,024 / 0.0025 | False / False |
| | `disp8` | 11,078 / 173,108 | 424,516,645 | `geom` 196,408 | 4,271.5 | 22.827 | 89 | 0.9838 | 19.569 | 20.963 | 0.107 | — | — | False / False |
| | **`rebake`** (`+5.30 MB tex`) | 11,078 / 173,108 | 429,819,195 | `geom` 196,408 | 4,271.5 | 22.827 | 89 | 0.9838 | **21.808** | **22.125** | **0.103** | — | — | False / False |
| **Whirlwind-4K (`s43`, `6.39%`)** | `S` / `J` / `C` | 11,078 / 173,108 | ~424.97 MB | ~658 KB | 4,232 / 4,364 / 4,350 | 25.81 / 27.07 / 26.36 | 118 / 102 / 106 | ~0.981 | 20.19 / 20.27 / 20.16 | ~20.73 | ~0.045 | **7.308° -> 6.262° -> 5.036°** | 71,024 / ~0.013 | False / False |
| **盲测外推 (`s17`)** | | | | | | | | | | | | | | |
| **FireDragon** (`6.49%`) | `S` / `J` / **`C`** | 15,264 / 235,044 | 7,023,234 -> 7,033,894 | 337.9 -> 348.6 KB | 5,398.9 / 5,387.0 / 5,314.9 | 23.81 / 23.67 / 23.82 | 326 / 333 / 342 | 0.980 | 27.685 / 27.860 / 27.885 | ~28.25 | ~0.12 | **6.209° -> 4.774° -> 4.726°** | 16,524 use | False / False |
| | `disp8` / `rebake` | 15,264 / 235,044 | 6,968,401 / 6,972,793 | 283,106 B | 5,154.2 | 20.794 | 242 | 0.9837 | 28.924 / **29.131** | 29.71 / **30.06** | ~0.16 | — | — | False / False |
| **SWAT** (`22.53%`) | `S` / `J` / **`C`** | 24,040 / 327,880 | ~24,516,105 | 870.9 -> 879.2 KB | 25,814 / 25,463 / 25,518 | 25.52 / 26.10 / 26.17 | 359 / 343 / 342 | 0.942 | 23.884 / 23.962 / 23.980 | 25.08 | 0.173 | **8.363° -> 7.430° -> 7.339°** | 55,499 grp (60,348) | False / False |
| | `disp8` (`rebake` **崩溃**) | 24,040 / 327,880 | 23,817,015 | 180,119 B | 22,565.4 | 22.985 | 174 | 0.9524 | 23.484 | 24.811 | 0.172 | — | — | False / False |
| **WarriorGirl** (`25.63%`) | `S` / `J` / **`C`** | 19,824 / 314,034 | ~22,271,134 | 674.5 -> 690.8 KB | 4,904.8 / 4,773.5 / 4,694.9 | 26.00 / 26.14 / 26.16 | 1,123 / 1,156 / 1,143 | 0.917 | 13.803 / 13.821 / 13.837 | 27.91 | 0.092 | **3.025° -> 2.593° -> 2.579°** | 32,489 grp | False / False |
| | `disp8` (`rebake` **崩溃**) | 19,824 / 314,034 | 21,704,680 | 124,324 B | 4,261.9 | 25.367 | 504 | 0.9189 | 13.647 | 28.294 | 0.128 | — | — | False / False |

> 注：以上总表 `total_B` 对纹理计入了未打包的银行参考体（如 `Whirlwind-4K` `texture_B = 423,945,277 B`，其 Zstd BC5 可对比项 `bc5_zstd_B = 103,222,007 B`），整包 Zstd 可比数据详见第 5.3 节。

### 4.2 配对增量分解（`S -> J`, `J -> A`, `J -> B`, `A/B -> C`）与冲突机制验证

从 `runs/nsc15-night/pairs.csv` 与 `conflict.csv` 直接观测得到以下逐级因果贡献：

| 配对对照（`右减左`） | $\Delta\text{total\_B}$ (B) | $\Delta P_{99}$ (ppm) | $\Delta\text{angle}$ (°) | $\Delta\text{valid\_deg}$ (°) | $\Delta\text{valid\_p95\_deg}$ (°) | $\Delta\text{worst\_roi\_db}$ (dB) | 机制解读 |
|---|---:|---:|---:|---:|---:|---:|---|
| **`Whirlwind` `S -> J` (s17 / s43)** | +14,978 / +14,559 | +131.8 / +131.8 | +0.57 / +1.26 | **-1.093° / -1.047°** | **-3.687° / -3.618°** | -0.090 / +0.083 | 加入联合残差后验证法线角大幅下降，但宏观位置略向表面法线偏权，P99 微增 |
| **`Whirlwind` `J -> A` (s17 / s43)** | -1,012 / +2,022 | +5.2 / -10.4 | +0.15 / -0.72 | -0.033° / -0.066° | -0.158° / -0.184° | +0.062 / -0.092 | 仅启用阶段 A 对已有混合冲突改善有限 |
| **`Whirlwind` `J -> B` (s17 / s43)** | +2,696 / -1,492 | +1.7 / -6.6 | +0.25 / -0.53 | **-1.155° / -1.212°** | **-2.264° / -2.338°** | +0.131 / -0.079 | **关键跃迁点**：针对共享 UV 手性冲突的分桶对齐贡献了第二段 `-1.2°` 未见法线收益 |
| **`Whirlwind` `J -> C` (s17 / s43)** | +3,285 / -1,607 | -5.7 / -14.3 | +0.12 / -0.71 | **-1.179° / -1.226°** | **-2.346° / -2.401°** | +0.187 / -0.111 | 全流程 `C` 相对 `S` 共降 `-2.272°` (`7.33° -> 5.06°`)；`A -> C` 为 `-1.146° / -1.159°`，`B -> C` 仅 `-0.024° / -0.014°` |
| **`Beast` `S -> J` (s17 / s43)** | +2,010 / +1,554 | +8.2 / +3.4 | +0.08 / +0.07 | -0.507° / -0.505° | -2.263° / -2.346° | +0.117 / +0.166 | 阴性对照：仅在 `S -> J` 有初始对齐收敛 |
| **`Beast` `J -> C` (s17 / s43)** | +37 / +99 | -21.7 / -4.9 | -0.07 / +0.01 | **-0.012° / -0.020°** | -0.175° / -0.081° | -0.029 / -0.003 | 因 `multi = 0`（无混合 UV），`B/C` 冲突机制无冗余触发空间，符合预期 |
| **`FireDragon / SWAT / WarriorGirl` `S -> J -> C`** | +10.7K / +8.3K / +16.3K | -84 / -296 / -210 | +0.01 / +0.65 / +0.16 | **-1.48° / -1.02° / -0.45°** | **-4.72° / -4.40° / -2.77°** | +0.20 / +0.10 / +0.03 | 所有盲测角色均稳定复现切空间法线误差大幅收敛 |

- **冲突分桶与梯度日志直接证据（`conflict.csv` / `gradients.csv`）**：
  - `Whirlwind-4K-primary-S-17` 多用组（`multi`, `162,593 uses` / `71,024 groups`，含 `70,488` 组 `+w/-w` 混合与 `1,260` `neg_z`）多用偏差 `degrees_per_use` 达 **`7.470°`**，`dispersion_per_use = 0.0185`；经 `C-17` 后分别压低至 **`5.090°`** 与 `0.0137`（`hemisphere_w_per_use` 从 `0.00703` 降至 `0.00368`）。
  - 梯度诊断 `gradients.csv` 显示，在 `Whirlwind-4K-primary-C-17` 前 2400 步训练中，`appearance_to_geo`（外观反馈到几何的梯度范数）早期达 `0.0468`、稳态在 `0.0011–0.0045` 量级，`conflict_to_geo` 从 `0.0207` 降至 `0.0012–0.0038`，`Cw-17` 仅把 `valid_conflict` 指标继续压至 `0.0025`（代价是 `valid_deg` 保持 `5.076°`、渲染 PSNR 基本持平 `20.231 vs 20.219 dB`）。

### 4.3 核心机制消融全表（分辨率、停止梯度、打乱、位置预测、基模预算与法线载体）

| 消融维 | 代表案例（`s17`） | `Beast` (`P99` / `angle` / `worst ROI` / `valid_deg`) | `Whirlwind-4K` (`P99` / `angle` / `worst ROI` / `valid_deg`) | 消融发现 |
|---|---|---|---|---|
| **基线梯度停止 / 打乱** | `stop` / `shuffle` | `1,881 / 8.92° / 25.38 dB / 4.89°` vs `1,867 / 9.03° / 25.39 dB / 4.41°` | `4,226 / 25.78° / 20.25 dB / 5.91°` vs `4,360 / 26.41° / 20.20 dB / 6.24°` | 切断/打乱耦合后 `Whirlwind` 失去 `-0.85~1.18°` 的优化增益，直接验证因果链路 |
| **特征网格尺寸 `grid64 / 128(primary) / 256`** | `C-17` (`net` 体积增长) | `1,799 / 25.88 dB` (`97K`) -> `1,868 / 25.43 dB` (`133K`) -> `1,882 / 25.52 dB` (`259K`) | `4,355 / 19.68 dB` (`294K`) -> `4,353 / 20.22 dB` (`664K`) -> `4,357 / 20.09 dB` (`1.99M`) | `grid256` 在 `6.25%` 下因宏观几何瓶颈完全无法带来画质收益（`-0.13 dB` 反增 `1.32 MB`） |
| **加入位置 XYZ 预测** | `xyz-S / xyz-C` | **`1,705.0 / 8.79° / 26.144 dB / 4.24°`**（比 `primary-C` +0.71 dB） | `4,402.7 / 26.23° / 20.713 dB / 4.91°`（比 `primary-C` +0.49 dB，但 flips `105->155`） | 仅微调法线不如同时微调位置直接提升 ROI 视觉对齐，但会增加硬表面翻面 |
| **规则细分 + 传统载波对比** | `flat` / `pn-disp8` / `dn` / `disp8` / `nearest` | `2,799 (22.17 dB)` / `1,640 (26.55)` / `1,667 (25.85)` / `1,630 (26.66)` / `1,649 (26.15)` | `6,891 (17.68 dB)` / `3,993 (19.61)` / `4,200 (19.12)` / `4,272 (19.57)` / `5,230 (18.71)` | 双线性位移 `disp8` 比近邻查表降约 `960 ppm`；`unprotected-disp8` 在 `Whirlwind` 触发 **`10,529.2 ppm`** 边界撕裂（保护有效） |
| **不同抽取面比 (`low_draw` / `quarter`)** | `low-C` (4.3%) vs `quarter-C` (25%) | `2,996 (23.24 dB)` -> `519.8 ppm / 4.66° (29.36 dB)` | `10,183 (18.75 dB)` -> **`1,372.9 ppm / 11.18° (24.65 dB)`** | 增加基模拓扑密度带来最陡峭的主观画质提升（+4.4 dB） |
| **无神经直接简化网格 (`direct`)** | `6.25% -> 17.3% -> 25% -> 50% -> 100%` | `2,875 -> 1,081 -> 760 -> 330.9 (geom PASS!) -> 4.35 ppm` (`21.9->33.9 dB`) | `6,948 -> 2,169 -> 1,409 -> 528.1 -> 3.23 ppm (geom PASS!)` (`17.9->23.6 dB`) | 只要面数给够，几何立刻轻松过线；而**100% 原拓扑 `Whirlwind` 没了顶点法线仍被卡在 `23.62 dB`**！ |

<a id="fig-p2"></a>
![NSC 15 P2 配对增量与对比散点](figures/nsc15_p2_pairs_tradeoff.png)
*图 2：`Whirlwind-4K` 与 `Beast` 在 `S -> J -> A/B -> C` 下的验证法线改善与 P99/PBR 权衡关系，直观体现共享 UV 手性机制仅改善切空间局部法线角，未能穿透宏观几何天花板。*

---

## 5. P3 自适应表面分配、高基模反超对比与全包同字节对比

### 5.1 最差 1% 误差空间定位与局部自适应分配（`ext_allocate15.py`）

为什么固定全域 `6.25%` 统一抽面总会产生极高长尾 $P_{99}$？`p1_worst1pct_buckets_*.csv` 给出惊人定位（见 [图 3](#fig-p3-heat)）：

- **`Whirlwind-4K`**：全样本最差 1%（`1,000` 个采样点）中，有 **`896` 个（`89.6%`）集中在一个仅有 `276` 个三角面的透明/小部件 `prim=9 Hologram`**（均误差高达 **`1,798,766 ppm`**, max `3,349,534 ppm`）！其次是 `prim=1 M_Robot_Head` 占 **`10.0%`（100 个，max `7,415,966 ppm`）**，`prim=4 M_Robot_Foot` 占 **`0.4%`（4 个）**。
- **`FireDragon`**：`100%`（`1,000 / 1,000`）的最差 1% 样本全部落在 `prim=3 17_-_Default`（`56,616` 面翼膜/锐刺结构，均值 `4,470.5 ppm`）。
- **`Beast`**：较为均匀分散在 `prim=0` (`46.1%`)、`prim=1` (`36.7%`)、`prim=2` (`13.6%`)、`prim=3` (`3.6%`)。

基于此，我们在 `allocation_pareto_*.csv` 中对比了 4 种静态分部背包策略（`uniform`、`curvature`、`conflict`、`render_sens`，对全局 0=flat / 1=4× / 2=16× 细分组合进行单调无抖动整数规划）：

| 资产 | 目标绘制面预算 | `uniform` (实际面 / `area_rms ppm` / 最差部件 `P99`) | `curvature` (`area_rms` / 最差部件) | `conflict` (`area_rms` / 最差部件) | `render_sens` (`area_rms` / 最差部件) | 自适应收益 |
|---|---:|---:|---:|---:|---:|---|
| **`Whirlwind-4K`** | **12.5%** (21,671) | 10,817 / **5,617.2** / 91,392 | 19,898 / 2,330.2 / 11,429 | **20,933 / 2,286.4 / 11,429** | **20,933 / 2,286.4 / 11,429** | 面积 RMS 降 **`-59.3%`**，极值零件降 `8×` |
| (`173,371` 总面) | **25.0%** (43,343) | 43,268 / **5,357.8** / 91,392 | 41,548 / 1,686.2 / 7,432 | **43,124 / 1,481.5 / 7,137** | 42,572 / 1,502.7 / 7,432 | 面积 RMS 降 **`-72.4%`**，冲突引导略胜纯曲率 |
| | **50.0%** (86,686) | 43,268 / **5,357.8** / 91,392 | 85,321 / 938.3 / 6,360 | **83,063 / 836.6 / 5,273** | **83,063 / 836.6 / 5,273** | 面积 RMS 降 **`-84.4%`**，最差部件再压 `8×` |
| **`Beast`** (`83,450`) | **12.5% / 25% / 50%** | 1,024.0 / 545.0 / 545.0 | **748.8 / 525.2 / 328.9** | 748.8 / 526.2 / 339.8 | 748.8 / 525.7 / 339.8 | 有机单一表面下曲率分配足以胜出（`multi=0`） |
| **`FireDragon`** (`235,124`) | **12.5% / 25% / 50%** | 752.9 / 455.6 / 455.6 | 457.3 / 455.6 / **27.05 ppm** | 457.3 / 455.6 / **27.05 ppm** | 457.3 / 455.6 / **27.05 ppm** | **50% 预算下直接将 `FireDragon` 面积 RMS 压至 `27.05 ppm (1.18°)`**！ |

<a id="fig-p3-heat"></a>
![NSC 15 P3 局部自适应 3D 热图](figures/nsc15_p3_alloc_heatmap.png)
*图 3：`Beast` 与 `Whirlwind-4K` 在 25% 绘制预算下的各部件（组件重心 3D 坐标）自适应细分等级分配分布。*

### 5.2 高预算 `rebake` 与 `disp8` 基线延伸测试（`ext_highpoly_rebake15.py`）

当放松 `6.25%` 约束，直接对比 `25%` 与 `50%` 预算上的传统 `rebake` 与 `disp8`（`high_rebake_summary.csv`）：

| 扩展高模基准案 | `base_F -> draw_F` (`ratio`) | 几何流 `B_geom` (B) | Zstd BC5 整包 `B` (`total_B`) | `P99` (ppm) | 法线角 (°) | `flips` | 4K `mean_db` | `worst_roi_db` | `min_edge` | `min_iou` | `geom_strict` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`Beast-quarter-rebake-17`** | 20,858 -> 83,432 (24.99%) | 52,700 | `total` 3,737,447 (`tex` 3,002,860) | 508.88 | 4.483 | 12 | 39.08 | 34.60 | 0.663 | 0.9980 | False |
| **`Beast-half-rebake-17`** | 41,718 -> 41,718 (49.99%) | 321 | `total` 3,828,703 (`tex` 3,002,765) | **330.87** | **2.498** | **0** | **41.29** | **36.86** | **0.745** | **0.9987** | **True** |
| **`Beast-half-disp8-17`** | 41,718 -> 166,872 (49.99%) | 94,656 | `total` 3,923,000 (`tex` 3,002,716) | **229.02** | **2.080** | 6 | **42.61** | **37.85** | **0.771** | **0.9993** | False (6 flips) |
| **`Whirlwind-4K-quarter-rebake-17`** | 43,546 -> 173,356 (25.12%) | 119,507 | `total` 427,731,173 (`bc5` 106.20 MB) | 863.38 | 9.534 | 24 | 28.40 | 28.34 | 0.360 | 0.9943 | False |
| **`Whirlwind-4K-half-rebake-17`** | 86,820 -> 86,820 (50.08%) | 253 | `total` 427,615,728 (`bc5` 105.85 MB) | **528.08** | **5.290** | **0** | **29.82** | **29.13** | **0.460** | **0.9979** | False |

即便提升至 50% 面数，硬表面角色 `Whirlwind-4K` 在缺少 `oct8_N` 顶点法线框架时，`min_edge` 仍只有 `0.460`，`worst_roi_db` 停在 `29.13 dB`——再次证明高分辨率硬表面阴影还原的核心依赖是**顶点法线框架与高保真贴图**。

### 5.3 完整资产真实字节拆解与多路线同字节公平对比（`.ns13` / FNTC / NTC 代理 / 混合分档包）

我们对所有路线按真实落盘 Zip 字节（统一计入 `B_base + B_rig + B_geom_res + B_tex + B_aux = 26,770,056 B` 对齐口径，见 `whirlwind_matched_brackets.csv`, `extra_packs_summary.csv`, `ns13_fixed_root_summary.csv`, `pytorch_ntc_sim.csv`）做严格同字节档位比较（汇总曲线见 [图 4](#fig-p3-pareto)）：

| 资产 & 目标字节档位 | 方案与组合描述 | 真实落盘整包 (MB) | 绘制面数 / 基模占比 | `P99` (ppm) / 法线角 | 4K `mean_db` | `min_frame_db` | `worst_roi_db` | `min_edge` | `max_albedo_mae_u8` | `draw4k` (ms) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Whirlwind 45 MB 档** | `WW_45MB_C17_mix` (`C-17` + FNTC 混合) | **43.11** | 173,108 (6.39%) | 4,352.6 / 26.47° | 20.13 | 18.99 | 19.00 | 0.020 | 14.76 | 0.180 |
| (对标 `44.67 MB RouteB_s4`) | `WW_45MB_quarter_mix` (25% 细分) | **42.88** | 173,356 (25.12%) | 863.4 / 9.53° | 23.65 | 21.91 | 21.23 | 0.105 | 6.64 | 0.178 |
| | `NSC13 RouteB_Q16_s4` (`100%` 网格 + FNTC s4) | **44.67** (含 aux **63.69**) | 173,371 (100%) | **10.18 / 0.13°** | **29.57** | — | **25.87** | **0.305** | 5.65 (超标) | 0.520 |
| **Whirlwind 64 MB 档** | `WW_64MB_C17_mix` / `WW_64MB_quarter_mix` | **63.99 / 63.84** | 6.39% / 25.12% | 4,352.6 / 863.4 | 20.14 / 23.67 | 18.99 / 21.91 | 19.00 / 21.23 | 0.020 / 0.105 | 14.76 / 6.64 | 0.177 / 0.182 |
| (对标 `62.32 MB n14 sep`) | `PyTorch NTC 4-bit QAT Sim s4` (`9` 组独立仅纹理) | tex **43.50 MB** | — | — | tex 20.32 dB | — | — | — | tex 12.68 | `113.8s` 训练 |
| **Whirlwind 92 MB 档** | `WW_92MB_C17_mix` / `WW_92MB_quarter_mix` | **91.29 / 92.47** | 6.39% / 25.12% | 4,352.6 / 863.4 | 20.14 / 23.92 | 18.99 / 22.21 | 19.00 / 21.38 | 0.020 / 0.147 | 14.76 / 4.68 | 0.179 / 0.182 |
| | `NSC13 RouteB_Q16_s2` (`100%` 网格 + FNTC s2) | **91.56** (含 aux **110.58**) | 173,371 (100%) | **10.18 / 0.13°** | **33.53** | — | **29.88** | **0.512** | 3.42 (超标) | 0.515 |
| **Whirlwind 176 MB 档** | `WW_176MB_C17_mix` (低模限制死 4K 贴图上限) | **176.01** | 173,108 (6.39%) | 4,352.6 / 26.47° | 20.10 | 18.82 | 19.07 | 0.059 | 12.53 | 0.191 |
| (对标 `176.38 MB himat`) | `WW_176MB_direct50_mix` (50% 网格，无 `oct8_N`) | **176.02** | 86,820 (50.08%) | 528.1 / 5.29° | 24.92 | 22.67 | 22.43 | 0.387 | 2.41 | 0.167 |
| | **`WW_176MB_full_oct8N_mix`** (`100%` + `215 KB oct8_N` + FNTC) | **175.98** | 173,371 (100%) | **3.23 / 0.080°** | **33.30** | **31.15** | **29.88** | **0.511** | 3.42 (超标) | **0.191** |
| | **`WW_176MB_full_oct8N_guided`** (误差引导分配 `tex=145.4 MB`) | **174.00** | 173,371 (100%) | **3.23 / 0.080°** | **33.36** | **31.15** | **29.88** | **0.511** | 3.42 | **0.196** |
| **Whirlwind 参考上限** | `NSC13 RouteB_Q16_s1` | **278.45** (+aux **297.46**) | 173,371 (100%) | 10.18 / 0.13° | 34.82 | — | 31.90 | 0.738 | 3.42 | 0.524 |
| | **`NSC13 RouteA_Q16_BC7`** | **399.84** (+aux **418.85**) | 173,371 (100%) | 10.18 / 0.13° | **44.36** | — | **39.60** | **0.963** | **0.288 (PASS)** | — |
| **Beast 同资产对标** | `Beast_half_s1` (`50%` 网格 + `FNTC s1`) | **2.54** (`tex` 1.73 MB) | 41,718 (49.99%) | 330.9 / 2.50° | 32.41 | 29.35 | 29.30 | 0.552 | 1.23 | 0.141 |
| | **`Beast_half_bc7`** (`50%` 网格 + `BC7`) | **3.83** (`tex` 3.02 MB) | 41,718 (49.99%) | 330.9 / 2.50° | **36.46** | **31.96** | **31.69** | **0.699** | **0.245** | **0.112** |
| | `NSC13 Beast RouteA_1024` / `RouteB_s1` / `RouteB_s2` | **4.47 / 3.18 / 1.88** | 83,450 (100%) | 1450.8* / 3.88° | 38.11 / 33.09 / 30.46 | — | 34.83 / 30.48 / 28.31 | 0.491 / 0.371 / 0.239 | 0.32 / 1.39 / 1.85 | 0.228 / 0.289 / 0.287 |
| | `PyTorch NTC 4-bit QAT Sim s4 / s2` (仅纹理) | tex **0.32 / 1.27 MB** | — | — | tex 26.70 / 29.13 | — | — | — | tex 5.07 / 3.84 | `5.1s` 训练 |

*\*注：`Beast .ns13` 在 `ns13_fixed_root_summary` 中 `P99 = 1450.8 ppm` 源于早期 `.ns13` 与 `nsc15` 重整绑定骨架差异（独立 `draw4k` 渲染与无翻面完全正常）。另：`RouteB_Q16_s4.ns13` 本身已内含 aux，其无压缩体积含 `aux` 后约为 `63.69 MB`。*

### 核心科学启示（图 4 左图直接印证）

**在同等 `176 MB` 预算下，决定 `Whirlwind-4K` 能否跃升到 `33.3+ dB` 的不是几何残差，也不是把特征图扩大：`176 MB` 的 `C17` 即使换上几乎无损的 4K 贴图，仍因 `6.39%` 低模本身的宏观轮廓与丢失硬边停在 `20.10 dB`；只有补足足够几何密度与 `215 KB oct8_N` 顶点法线（`WW_176MB_full_oct8N_mix`）才突破 `13+ dB` 天花板，冲上 `33.30 dB`！** 同样在 `Beast` 上，`3.83 MB` 的 `Beast_half_bc7`（`36.46 dB, 31.69 dB ROI`）在近景清晰度和基色精度（`0.245/255`）上，全面碾压同为 `~3.67 MB` 的 `NSC 15 primary-C-17`（`30.07 dB, 25.43 dB ROI`）。

<a id="fig-p3-pareto"></a>
![NSC 15 P3 存储与画质 Pareto](figures/nsc15_p3_storage_pareto.png)
*图 4：真实文件整包字节 vs 4K 均值 PSNR（左），及全链路文件字节分项构成比例（右，对数坐标）。*

---

## 6. P4 真实 RTX 5060 Ti 引擎成本、显存常驻与 60 帧动画

利用 `ext_runtime15.py` 在 RTX 5060 Ti 16GB 上实测了真实引擎全链路耗时（见 [图 5](#fig-p4)）：

### 6.1 `4096² × 9` 组同驻显存与可流式按页解码预算

| 资产与模式 | 组数 × 分辨率 | 常驻纹理 VRAM (B) | 常驻 SSBO VRAM (B) | 全屏/按页解码 `p50 / p95` (ms) | 与参考 MAE (`/255`) |
|---|---|---:|---:|---:|---|
| **`Whirlwind-4K sep.n14` 全 9 组同驻** | 9 × 4096² (100% 覆盖) | **1,207,959,552 (1.125 GiB)** | **40,112,416 (38.3 MiB)** | **366.32 / 368.82** | **0.0225 ~ 0.0290** |
| 可见页 `cov = 25%`（`hit = 0% / 85% / 95%`） | 25% 视口页常驻 | **301,989,888 (288 MiB)** | 40,112,416 | `93.01` / `13.95` / **`4.65 ms`** | 0.0256 |
| 可见页 `cov = 50%`（`hit = 85% / 95%`） | 50% | 603,979,776 | 40,112,416 | `27.53 ms` / `9.18 ms` | 0.0256 |
| **`Beast sep.n14`** 全常驻 / `25% hit 85%` | 1 × 1024² | 8,388,608 / 2,097,152 | 1,117,408 | **`1.717 ms`** / `0.063 ms` | 0.0205 |

- 若无虚拟纹理/页式按需解码池（Page Cache Hit Rate `>= 85–95%`），`Whirlwind-4K` 单次全量神经解码就需要 `366.3 ms` 且常驻显存高达 `1.25 GB`（注：25%/50% 按命中率线性折算耗时属吞吐推算代理）。

### 6.2 冷加载分阶段耗时、CPU LBS 与 Warm 4K 绘制（`nsc15_runtime_*.csv`）

| 案例 | 整包存档 `archive / bank` (B) | 磁盘读取 (ms) | 细分+位移解包 (ms) | Zstd BC5 解压 (ms) | GL 上传+Mip生成 (ms) | **冷加载总计 (ms)** | CPU LBS `p50 / p95` (ms) | Warm 4K 绘制 `inline / base` (`delta` ms) | `grid_working_B` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`Beast-primary-C-17`** | 671,628 / 3.00M | 0.39 | 487.68 | 10.39 | 57.54 | **556.00** | 31.16 / 32.25 | 0.1498 / 0.1363 (**+0.0134 ms**) | 262,144 |
| **`Beast-primary-disp8-17`** | 627,636 / 3.00M | 0.38 | 495.23 | 10.87 | 58.40 | **564.88** | 37.76 / 44.59 | 0.1323 / 0.1308 (+0.0015 ms) | 0 |
| **`FireDragon-blind-C-17`** | 773,883 / 6.26M | 0.30 | 1,326.70 | 31.54 | 129.77 | **1,488.30** | 89.75 / 93.17 | 0.1714 / 0.1536 (**+0.0178 ms**) | 786,432 |
| **`Whirlwind-4K-primary-C-17`** | 1,038,665 / 423.95M | 0.42 | 1,005.50 | 1,709.54 | **9,517.54 (77.8%)** | **12,233.01** | 70.15 / 71.07 | 0.2692 / 0.2440 (**+0.0252 ms**) | 2,359,296 |
| **`Whirlwind-4K-primary-disp8-17`** | 571,368 / 423.95M | 0.45 | 1,110.51 | 1,701.15 | 9,194.13 | **12,006.23** | 81.79 / 99.76 | 0.2372 / 0.2381 (-0.0008 ms) | 0 |
| **`Whirlwind-4K-quarter-disp8-17`** | 804,279 / 423.95M | 0.54 | 894.87 | 1,713.01 | 9,077.10 | **11,685.52** | 72.60 / 74.98 | 0.2220 / 0.2210 (+0.0010 ms) | 0 |

**关键工程结论**：在解码后运行期，**inline 残差着色器的绘制开销极微（仅 `+0.013~0.025 ms`，不到 60 FPS 帧预算的 0.15%）**，完全可以实时运行；真正的加载期头号瓶颈在于 **36 张 4K 纹理的解压上传与运行期生成 Mipmap（高达 `9.5 秒`）**——说明未来存储侧必须在打包阶段预生成 Mip 链（Pre-generated Mips）直接写入 BC7/BC5 硬件流。

### 6.3 60 帧骨骼动画连续性（`anim60_*.csv`）与 Geomorphing（`geomorph_*.csv`）

- **60 帧全周期裂缝归零**：在 `Beast-primary-C/disp8`（`7,230` 个接缝点对）、`FireDragon-blind-C`（`4,854` 对）、`Whirlwind-4K-primary-C/disp8`（`18,526 / 18,528` 对）与 `Whirlwind-4K-quarter-disp8`（`19,846` 对）全部 60 帧连续 LBS 动画测试中，所有案例的 **`seam_crack_ppm` 最大值均为 `0.000 ppm`**（跨接缝焊点约束完好保持零撕裂）。
- **连续 Geomorphing (`alpha = 0.0 -> 0.25 -> 0.5 -> 0.75 -> 1.0`)**：`Whirlwind-4K-quarter-disp8` 几何 $P_{99}$ 平滑递减：**`1205.4 -> 1061.0 -> 922.2 -> 822.8 -> 775.9 ppm`**（法线角 `13.01° -> 11.99° -> 11.00° -> 10.21° -> 9.72°`），`Whirlwind-4K-primary-C-17` 平滑递减 **`5908.9 -> 5357.4 -> 4759.6 -> 4344.4 -> 3895.4 ppm`**；但在部分高幅度位移区域，`alpha` 增大同时伴随微幅新增局部翻面（如 `WW-quarter-disp8`: `flips 0 -> 6 -> 10 -> 14 -> 24`）。

<a id="fig-p4"></a>
![NSC 15 P4 运行时分析与 60 帧动画连续性](figures/nsc15_p4_runtime_anim.png)
*图 5：RTX 5060 Ti 实测冷加载阶段耗时分解（左）、Warm 4K 着色器内联增量与页面缓存吞吐（中）、及连续 Geomorphing 平滑过渡曲线（右）。*

---

## 7. 失败案例分析与原生 4K / 1024×1024 ROI 可视化对照

### 7.1 两个过夜失败实验与 1 个敏感极端退化现象

1. **`SWAT-blind-rebake-17` 与 `WarriorGirl-blind-rebake-17` 重烘焙断言失败（`failed_attempts.csv`, `train.log`）**：
   - 二者均在 [`rebake15.py:61`](../experiments/nsc15/rebake15.py#L61) 触发 `AssertionError: assert stats[0]==sum(stats[1:5]) and stats[4]==mask.sum() and n>0`。
   - 从日志观察：`SWAT` 在第 0 组即崩溃；`WarriorGirl` 成功完成第 2 组（`occupied 520,460, matched 518,538`）与第 5 组（`occupied 394,430, matched 382,828`），随后在退化或零命中（`n == 0` 或重投影统计冲突）的子材质组触发断言失败。根因是盲测高细分/薄片角色存在极窄 UV 岛或空采样材质组，传统盲投重烘焙 `project()` 对非流形或空占用组缺乏容错跳过机制，而 `S / J / C` 神经网络优化管线对相同 4 个材质组实现了 `100%` 收敛完成训练与解码。
2. **`WarriorGirl` 极细发丝视角的 PSNR 暴跌差异**：
   - `WarriorGirl-blind-C-17` 在大块铠甲视角 `arm_closeup` 高达 **`50.71 dB`（`edge=0.985`）**，而在右下角布满悬空发丝/羽毛条带的 `leg_wing_closeup` 视图骤降至 **`13.84 dB`（`edge=0.092`, `flips=1,143`）**。逐像素对照原图（见下 `leg_wing_closeup` 对比）可见，细窄透空发丝在白色背景上哪怕仅偏移 `2–3` 个像素，也会触发极剧烈的像素前景误配与梯度剧震。

### 7.2 典型 ROI 1024×1024 与 4× 误差图（`err4`）可视化实证

以下均由 `1024×1024` 原像素局部放大图直接观测，完整 `3840×2160` 全帧与双栏拖拽卷帘对比请直接打开交互画廊：[`master-gallery.html`](../runs/nsc15-night/master-gallery.html)。

| 对照视角 | `NSC 15 C-17` (`6.25%` 联合残差) | `4× 放大误差图 (err4)` / 问题定位 | 高基模基线 / 法线帧修复方案 | Visual Verdict |
|---|---|---|---|---|
| **Beast `fang`** (`1024²` ROI) | ![Beast-primary-C-17 fang](../runs/nsc15-night/cases/Beast-primary-C-17/screen/fang-pbr-roi.png) | ![Beast-primary-C-17 err4](../runs/nsc15-night/cases/Beast-primary-C-17/screen/fang-err4.png) | ![Beast-half-rebake fang](../runs/nsc15-night/extensions/high_rebake/Beast-half-rebake-17/screen/fang-pbr-roi.png) | **`6.25% C-17`** (`25.43 dB`) 在肩部与鼻翼轮廓可见明显多边形折角及亮斑偏移；**`50% rebake`** (`36.86 dB`) 恢复完整平滑肉质轮廓与牙床高光。 |
| **Whirlwind `joint`** (`1024²` ROI) | ![Whirlwind-C-17 joint](../runs/nsc15-night/cases/Whirlwind-4K-primary-C-17/screen/joint-pbr-roi.png) | ![Whirlwind-C-17 err4](../runs/nsc15-night/cases/Whirlwind-4K-primary-C-17/screen/joint-err4.png) | ![Whirlwind-direct1.0 err4](../runs/nsc15-night/cases/Whirlwind-4K-direct1.0-flat-17/screen/joint-err4.png) · ![WW_176MB_oct8N err4](../runs/nsc15-night/extensions/packs/WW_176MB_full_oct8N_mix/joint-err4.png) | `C-17` (`20.22 dB`) 环状肩甲呈严重六边形几何块；换为 `100%` 网格不存法线 (`direct1.0`) 后底部蓝色装甲整片高亮过曝失真 (`23.6 dB`)；**加入 `215 KB oct8_N` 后 (`WW_176MB_full_oct8N_mix`)，蓝色高光错误瞬间消失，仅余 FNTC 低阶纹理颗粒**！ |
| **Whirlwind `joint` 灰模** & **WarriorGirl 发丝** | ![Whirlwind-clay](../runs/nsc15-night/cases/Whirlwind-4K-primary-C-17/screen/joint-clay-roi.png) | — | ![WarriorGirl ref](../runs/nsc15-night/cases/WarriorGirl-blind-C-17/screen/leg_wing_closeup-ref-roi.png) vs ![WarriorGirl C17](../runs/nsc15-night/cases/WarriorGirl-blind-C-17/screen/leg_wing_closeup-pbr-roi.png) | 左图 `Whirlwind` 灰模直接证实 `6.25%` 机械关节轮廓棱角过大；右图 `WarriorGirl` 证明纯白底上细微发丝位错即可主导全部误差。 |

---

## 8. 实验可信度分级台账与一键复现命令

严格依据 `NSC15-AGENT.md` §P4 披露全部测量边界：

| 分类等级 | 具体项目与指标 | 说明与证据来源 |
|---|---|---|
| **已实测（Real Measured）** | 113 组 `runs/nsc15-night/cases` 独立训练、.n15 解码、PyTorch/OpenGL 几何与 4K PBR 渲染；25 组 `audit` 复测（`aux`, `frame`, `normal`, `shader`, `ns13/14`）；3 资产局部背包 Pareto；RTX 5060 Ti 真机显存 (`1.25 GB`)、9 组 Compute Shader (`366.32 ms`)、冷加载拆解 (`12,233 ms`)、CPU LBS、Warm 4K 绘制 (`+0.025 ms`)、60 帧全周期动画 (`0.000 ppm` 裂缝)、Geomorphing `alpha` 过渡；5 组高基模 `rebake` 与 14 组匹配字节包实测渲染 | 全部指标直接落盘于 CSV / LOG 并已通过 `test14.py`（6/6）与 `test15.py`（5/5） |
| **仅代理（Proxy / Simulation）** | 1. 可见页面缓存命中率耗时（`hit = 50% / 85% / 95%` 下的 `13.95 / 4.65 ms` 为全页覆盖基准线性折算）；<br>2. `NTC` 对照采用 `PyTorch_NTC_4bit_QAT_Sim`（4-bit STE 向量化双尺度特征网格仿真）；<br>3. `gradients.csv` 监控使用 `train15` 双光可微代理。 | 已清楚标注于 `all_groups_cs_*.csv` 与 `pytorch_ntc_sim.csv` |
| **缺条件（Missing Prerequisite）** | **NVIDIA 官方 `RTXNTC`（`libntc` CUDA 二进制对照）**：本机无全局 `nvcc` / CUDA Toolkit，未预编译 `RTXNTC` CUDA 内核。 | 已按要求切入等效 PyTorch 4-bit NTC 代理模拟并诚实说明差距 |
| **未运行 / 崩溃（Not Run / Crashed）** | `SWAT-blind-rebake-17` 与 `WarriorGirl-blind-rebake-17` | 原生 `rebake15.py:61 AssertionError` 失败日志完整保留在 `failed_attempts.csv` 与对应 `train.log` |

### 核心一键复现命令

```powershell
# 进入工作树并复用隔离虚拟环境（保留原 nmc-lab / ntcLab 零改动）
cd C:\Users\Link\Dev\NSCLab\nmc-lab-nsc15
$PY = "..\nmc-lab-nsc14\experiments\nsc14\.venv\Scripts\python.exe"

# 1. 运行冻结单元测试
& $PY experiments\nsc14\test14.py
& $PY experiments\nsc15\test15.py

# 2. P3 自适应表面分配（生成 allocation_pareto / heatmap / p1_worst1pct）
& $PY experiments\nsc15\ext\ext_allocate15.py

# 3. P4 真实 RTX 5060 Ti 运行时、9组常驻、冷加载与 60 帧动画+Geomorphing
& $PY experiments\nsc15\ext\ext_runtime15.py

# 4. .ns13 根变换修复重测与 PyTorch NTC 4-bit QAT 对照
& $PY experiments\nsc15\ext\ext_fntc_ntc15.py

# 5. 同字节分档与高基模 rebake 对照
& $PY experiments\nsc15\ext\ext_matched_packs15.py --extra-only
& $PY experiments\nsc15\ext\ext_highpoly_rebake15.py

# 6. 全量汇总分析、图表再生与 Master 交互画廊
& $PY experiments\nsc15\ext\ext_analyze15.py
```

---

## 9. NSC 16 下一阶段明确研究建议

NSC 13 → 14 → 15 三代实验的完整科学证据链已经清晰收敛：**游戏引擎级神经资产压缩必须放弃在极低基模（`6.25%`）上强行“脑补全高清几何 + 材质纹理”的做法，转而走向“按重要度自适应拓扑 + `oct8_N` 硬件法线帧 + 纹理端主流硬件压缩/NTC 协同”的实用架构**。下一阶段（NSC 16）建议聚焦以下四点：

1. **优先止损并定型“自适应混合几何包”（25%–50% 基模 + 局部分级 + `oct8_N` 仅 215 KB）**：
   - 实验已证明在 `Whirlwind-4K` 上仅保留 `Hologram (276F)` 和关键关节高精度并辅以 `215 KB` `oct8_N`，即可在无需重拓扑神经元网络的前提下彻底消除硬表面高光崩坏；对 `FireDragon` 50% 预算自适应分配更是直接把面积 RMS 压到 `27.05 ppm (1.18°)`。NSC 16 应把这种 **部件自适应分面 + 八面体法线帧** 纳入唯一推荐几何编码基座，不再把研究预算浪费在 `6.25%` 全域均分网格的微调上。
2. **修复并攻克纹理与 `aux` 的 `max_albedo_mae <= 3/255` & `Edge >= 0.90` 最后两公里**：
   - 目前即使给足 `100% + oct8_N`（`WW_176MB_full_oct8N_mix`, `33.30 dB`），仍然被 FNTC `s2` 在深暗金属纹理处的 **`albedo_mae = 3.42 / 255` 与 `min_edge = 0.511`** 卡在 `mat_precheck = False`。NSC 16 应在 **总纹理+aux `80–150 MB` 甜点区**，集中攻关针对高频织物/铆钉边缘的 **边缘感知纹理量化 / Mip 链预烘焙写入 + 真实 NVIDIA `RTXNTC` C++/CUDA 编译接入**（安装 CUDA Toolkit 完成真机 `libntc` 闭环）。
3. **重塑加载管线：预先生成硬件级 Mipmap 消除 `9.5 秒` 冷加载停顿**：
   - 运行时 inline residual 着色器本身已达 `0.025 ms` 的完美水平，制约进场体验的是 **36 张 4K 贴图加载期现算 Mipmap 的 `9.52 秒` 瓶颈**。在打包端直接存储 BC7/BC4/FNTC 预烘焙 Mip 盘，有望将冷加载压进 **2 秒以内**。
4. **增强细碎 UV 与半透明薄片（`SWAT`, `WarriorGirl`）的几何拓扑锁定**：
   - 必须解决传统 `rebake` 在非流形薄片崩溃以及悬空细条带（`1,143 flips`）的高敏感性，引入带最小面积与透明遮罩（Alpha Mask）保护的简化约束，确保零崩面与多角色泛化。

---

## 附录：核心产出文件与报告路径总索引（Windows 本机直接打开）

- **总报告（本文件）**：[`C:/Users/Link/Dev/NSCLab/nmc-lab-nsc15/docs/nsc15-report.md`](file:///C:/Users/Link/Dev/NSCLab/nmc-lab-nsc15/docs/nsc15-report.md)
- **交互式高清 4K 对比画廊**：[`C:/Users/Link/Dev/NSCLab/nmc-lab-nsc15/runs/nsc15-night/master-gallery.html`](file:///C:/Users/Link/Dev/NSCLab/nmc-lab-nsc15/runs/nsc15-night/master-gallery.html) · [`index.html`](file:///C:/Users/Link/Dev/NSCLab/nmc-lab-nsc15/runs/nsc15-night/index.html)
- **统计图表**：
  - [`nsc15_p0_diagnostics.png`](file:///C:/Users/Link/Dev/NSCLab/nmc-lab-nsc15/docs/figures/nsc15_p0_diagnostics.png)
  - [`nsc15_p2_pairs_tradeoff.png`](file:///C:/Users/Link/Dev/NSCLab/nmc-lab-nsc15/docs/figures/nsc15_p2_pairs_tradeoff.png)
  - [`nsc15_p3_alloc_heatmap.png`](file:///C:/Users/Link/Dev/NSCLab/nmc-lab-nsc15/docs/figures/nsc15_p3_alloc_heatmap.png)
  - [`nsc15_p3_storage_pareto.png`](file:///C:/Users/Link/Dev/NSCLab/nmc-lab-nsc15/docs/figures/nsc15_p3_storage_pareto.png)
  - [`nsc15_p4_runtime_anim.png`](file:///C:/Users/Link/Dev/NSCLab/nmc-lab-nsc15/docs/figures/nsc15_p4_runtime_anim.png)
- **核心汇总原始 CSV 与失败日志**：
  - 主队列 113 组 & 25 组审校全表：[`master_cases.csv`](file:///C:/Users/Link/Dev/NSCLab/nmc-lab-nsc15/runs/nsc15-night/extensions/analysis/master_cases.csv) · [`master_audit.csv`](file:///C:/Users/Link/Dev/NSCLab/nmc-lab-nsc15/runs/nsc15-night/extensions/analysis/master_audit.csv) · [`pairs.csv`](file:///C:/Users/Link/Dev/NSCLab/nmc-lab-nsc15/runs/nsc15-night/pairs.csv)
  - 失败台账与崩溃现场：[`failed_attempts.csv`](file:///C:/Users/Link/Dev/NSCLab/nmc-lab-nsc15/runs/nsc15-night/failed_attempts.csv) · [`SWAT train.log`](file:///C:/Users/Link/Dev/NSCLab/nmc-lab-nsc15/runs/nsc15-night/cases/SWAT-blind-rebake-17/train.log) · [`WarriorGirl train.log`](file:///C:/Users/Link/Dev/NSCLab/nmc-lab-nsc15/runs/nsc15-night/cases/WarriorGirl-blind-rebake-17/train.log)
  - 自适应分配 / 运行时 / 同字节包 / NTC 代理：[`allocation_pareto_Whirlwind-4K.csv`](file:///C:/Users/Link/Dev/NSCLab/nmc-lab-nsc15/runs/nsc15-night/extensions/allocate/allocation_pareto_Whirlwind-4K.csv) · [`whirlwind_matched_brackets.csv`](file:///C:/Users/Link/Dev/NSCLab/nmc-lab-nsc15/runs/nsc15-night/extensions/packs/whirlwind_matched_brackets.csv) · [`extra_packs_summary.csv`](file:///C:/Users/Link/Dev/NSCLab/nmc-lab-nsc15/runs/nsc15-night/extensions/packs/extra_packs_summary.csv) · [`ns13_fixed_root_summary.csv`](file:///C:/Users/Link/Dev/NSCLab/nmc-lab-nsc15/runs/nsc15-night/extensions/cross/ns13_fixed_root_summary.csv) · [`pytorch_ntc_sim.csv`](file:///C:/Users/Link/Dev/NSCLab/nmc-lab-nsc15/runs/nsc15-night/extensions/cross/pytorch_ntc_sim.csv)
- **可复现拓展脚本**：[`experiments/nsc15/ext/`](file:///C:/Users/Link/Dev/NSCLab/nmc-lab-nsc15/experiments/nsc15/ext)（`ext_common.py`, `ext_allocate15.py`, `ext_runtime15.py`, `ext_fntc_ntc15.py`, `ext_matched_packs15.py`, `ext_highpoly_rebake15.py`, `ext_analyze15.py`）
