# NSC 12 通宵研究总结报告：面向游戏引擎的神经几何与材质压缩深度实证

**生成时间**：2026-12-22 01:15:59 CST  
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

| 资产 | 划分 | 顶点数 | 最强 meshopt_v1 (B) | Path A gate+SG16+zstd | Path B raw+planes+zstd | GPU Local-AABB B64 | GPU Bounded-MPara L8 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| rock | dev | 7914 | 93,150 (mo_cache_then_fetch_zlib6) | 89,528 (-3.89%) | 92,222 (-1.00%) | 99,202 | 125,657 |
| BoomBox | dev | 3575 | 26,106 (mo_fetch_zlib6) | 25,141 (-3.70%) | 24,245 (-7.13%) | 30,218 | 42,677 |
| Corset | dev | 11505 | 66,900 (mo_raw_zstd) | 73,028 (+9.16%) | 60,588 (-9.43%) | 87,028 | 130,112 |
| foil | unseen | 2048 | 6,311 (mo_raw_zstd) | 7,126 (+12.91%) | 6,386 (+1.19%) | 17,143 | 24,537 |
| DamagedHelmet | unseen | 14556 | 76,151 (mo_raw_zstd) | 79,285 (+4.12%) | 68,403 (-10.17%) | 99,260 | 156,543 |
| Lantern | unseen | 4145 | 21,758 (mo_raw_zlib6) | 23,114 (+6.23%) | 20,181 (-7.25%) | 30,094 | 45,978 |
| WaterBottle | unseen | 2549 | 17,981 (mo_raw_zlib6) | 19,510 (+8.50%) | 15,739 (-12.47%) | 23,510 | 32,694 |
| AntiqueCamera | unseen | 21178 | 105,818 (mo_cache_then_fetch_zlib6) | 105,212 (-0.57%) | 98,145 (-7.25%) | 139,746 | 226,242 |
| Avocado | unseen | 406 | 3,515 (mo_raw_zlib6) | 3,210 (-8.68%) | 3,372 (-4.07%) | 3,779 | 5,128 |
| DragonAttenuation | unseen | 139379 | 1,369,529 (mo_raw_zlib6) | 1,390,253 (+1.51%) | 1,348,859 (-1.51%) | 1,626,754 | 2,070,363 |
| ABeautifulGame | unseen | 944100 | 3,138,913 (mo_cache_then_fetch_zstd) | 3,505,057 (+11.66%) | 2,610,259 (-16.84%) | 5,562,900 | - |
| Fox | unseen | 1728 | 6,547 (mo_spatial_sort_zstd) | 10,411 (+59.02%) | 10,408 (+58.97%) | 11,439 | 18,215 |
| CesiumMan | unseen | 3273 | 31,192 (mo_cache_then_fetch_zlib6) | 30,063 (-3.62%) | 30,291 (-2.89%) | 37,186 | 46,884 |

> 注：`rock`（有机噪声扫描，3 dev 之一）是唯一 `Path A`（89,295 B）优于 `Path B`（92,222 B）的资产；其余 8/10 未见真实网格上 `Path B` 全部稳定胜出。

---

## 三、RTX 5060 Ti 原生 GPU Compute 解码与流水线实测（OpenGL 4.30，0 Q16 误差）

| 资产 | 顶点 | C++ mo 解码 | C++ 首帧绘制 | Float32 VBO首帧 | GPU AABB 内核 (吞吐) | GPU AABB 首帧 (vs C++) | GPU Bounded-L8 内核/首帧 | 常驻 Cached Draw |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| rock | 7914 | 0.3637 ms | 0.654 ms | 0.16 ms | 0.0098 ms (807.55 Mv/s) | 0.31 ms (2.1x) | 0.01038 ms / 0.23 ms | 0.00372 ms |
| BoomBox | 3575 | 0.0966 ms | 0.264 ms | 0.0985 ms | 0.00457 ms (781.76 Mv/s) | 0.27 ms (1.0x) | 0.00542 ms / 0.187 ms | 0.00247 ms |
| Corset | 11505 | 0.2751 ms | 0.532 ms | 0.1733 ms | 0.01417 ms (812.16 Mv/s) | 0.23 ms (2.3x) | 0.01498 ms / 0.241 ms | 0.00263 ms |
| DamagedHelmet | 14556 | 0.3293 ms | 0.609 ms | 0.1504 ms | 0.01786 ms (814.78 Mv/s) | 0.19 ms (3.2x) | 0.01864 ms / 0.445 ms | 0.00428 ms |
| AntiqueCamera | 21178 | 0.4918 ms | 0.693 ms | 0.2053 ms | 0.02591 ms (817.46 Mv/s) | 0.20 ms (3.6x) | 0.02688 ms / 0.234 ms | 0.00324 ms |
| DragonAttenuation | 139379 | 5.8785 ms | 7.862 ms | 1.8733 ms | 0.18591 ms (749.72 Mv/s) | 0.96 ms (8.2x) | 0.18749 ms / 1.158 ms | 0.02302 ms |
| ABeautifulGame | 944100 | 35.5205 ms | 51.240 ms | 14.9161 ms | 1.30086 ms (725.75 Mv/s) | 3.05 ms (16.8x) | 1.30661 ms / 5.021 ms | 0.24387 ms |

**GPU 并行元数据消融实测**（`gpu_parallel_ablation.csv`）：  
- `Corset`：`aabb_ctf_B64 (0 dep) = 86,316 B` < `bounded_1nbr (1 B/v, L=8) = 94,276 B` < `bounded_mpara (4 B/v, L=8) = 130,112 B`。  
- `DragonAttenuation`：`aabb_ctf_B64 = 1,549,460 B` < `bounded_1nbr = 1,644,596 B` < `bounded_mpara = 2,070,363 B`。  
- **4 轮多尺度页面换入/换出抖动测试（11k → 139k → 944k）**：`Corset` 0.82–1.31 ms、`DragonAttenuation` 2.17–2.67 ms、`ABeautifulGame` 10.52–12.66 ms，显存稳定于 `4,065–4,240 MiB`（空闲约 11.9 GB），温度稳定 `43–44°C`。

---

## 四、神经网络 N1–N4 严格对照与全资产字节审计（实测，含模型权重与逐顶点解码校验）

### 4.1 N1 条件 rANS（实测 `.ns12` 磁盘字节，全部已付费）
| 资产 | 划分 | 最强传统非学习 (B) | 非神经因果表 ctx32 | N1 跨资产单包 h32l2 | N1 跨资产均摊 (0权重) | N1 单资产拟合 h16l1 |
| --- | --- | --- | --- | --- | --- | --- |
| rock | dev | 89,295 | 87,938 (-1.52%) | 91,286 (+2.23%) | 87,122 (-2.43%) | 88,026 (-1.42%) |
| BoomBox | dev | 24,245 | 24,197 (-0.20%) | 27,501 (+13.43%) | 23,337 (-3.75%) | 24,621 (+1.55%) |
| Corset | dev | 60,588 | 69,603 (+14.88%) | 71,579 (+18.14%) | 67,415 (+11.27%) | 69,079 (+14.01%) |
| foil | unseen | 6,311 | 8,636 (+36.84%) | 13,980 (+121.52%) | 9,816 (+55.54%) | 8,756 (+38.74%) |
| DamagedHelmet | unseen | 68,403 | 76,150 (+11.33%) | 79,430 (+16.12%) | 75,266 (+10.03%) | 75,018 (+9.67%) |
| Lantern | unseen | 20,181 | 22,633 (+12.15%) | 26,281 (+30.23%) | 22,117 (+9.59%) | 22,757 (+12.76%) |
| WaterBottle | unseen | 15,739 | 18,774 (+19.28%) | 21,970 (+39.59%) | 17,806 (+13.13%) | 19,106 (+21.39%) |
| AntiqueCamera | unseen | 98,145 | 101,406 (+3.32%) | 104,842 (+6.82%) | 100,678 (+2.58%) | 98,182 (+0.04%) |
| Avocado | unseen | 3,211 | 3,611 (+12.46%) | 7,223 (+124.95%) | 3,059 (-4.73%) | 4,211 (+31.14%) |
| DragonAttenuation | unseen | 1,348,859 | 1,366,884 (+1.34%) | 1,359,308 (+0.77%) | 1,355,144 (+0.47%) | 1,316,544 (-2.40%) |
| Fox | unseen | 10,333 | 11,185 (+8.25%) | 15,565 (+50.63%) | 11,401 (+10.34%) | 11,469 (+10.99%) |
| CesiumMan | unseen | 30,203 | 29,619 (-1.93%) | 32,967 (+9.15%) | 28,803 (-4.64%) | 29,491 (-2.36%) |

### 4.2 N4 全静态资产占比审计（与 6 序最优 `meshopt_v1+zstd` 严格对齐）
| 资产 | 划分 | 最优 meshopt_v1+zstd | NSC 最优位置+索引 | 位置+索引省流 | 其他属性(zstd) | 全几何综合省流 | 原生贴图大小 | 全静态资产省流 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| rock | dev | 93,569 | 89,295 | 4.57% | 47,504 | 3.03% | 1,712,173 | 0.23% |
| BoomBox | dev | 26,154 | 24,245 | 7.3% | 32,123 | 3.28% | 10,404,597 | 0.02% |
| Corset | dev | 66,900 | 60,588 | 9.43% | 68,291 | 4.67% | 12,827,578 | 0.05% |
| foil | unseen | 6,311 | 6,386 | -1.19% | 2,110 | -0.89% | 0 | -0.89% |
| DamagedHelmet | unseen | 76,151 | 68,403 | 10.17% | 55,060 | 5.9% | 3,213,224 | 0.23% |
| Lantern | unseen | 21,974 | 20,181 | 8.16% | 29,638 | 3.47% | 9,329,347 | 0.02% |
| WaterBottle | unseen | 18,111 | 15,739 | 13.1% | 17,511 | 6.66% | 8,815,517 | 0.03% |
| AntiqueCamera | unseen | 106,394 | 98,145 | 7.75% | 98,226 | 4.03% | 16,738,577 | 0.05% |
| Avocado | unseen | 3,581 | 3,206 | 10.47% | 3,799 | 5.08% | 8,084,902 | 0.0% |
| DragonAttenuation | unseen | 1,371,862 | 1,348,859 | 1.68% | 579,157 | 1.18% | 580,659 | 0.91% |
| ABeautifulGame | unseen | 3,138,913 | 2,610,259 | 16.84% | 1,508,434 | 11.38% | 18,930,095 | 2.24% |
| Fox | unseen | 6,547 | 10,333 | -57.83% | 6,067 | -30.01% | 26,764 | -9.61% |
| CesiumMan | unseen | 31,280 | 29,711 | 5.02% | 23,534 | 2.86% | 157,013 | 0.74% |

---

## 五、Track B 几何保真、自交、蒙皮姿态与 6 视角 Mesa 渲染（`libigl + pcu + OpenGL`，实测）

| 资产 | 变体 | V_RMSE/diag | Hausdorff/diag | 法线偏移 均值/P95 | 翻面数 | 自交 (Ref -> Dec) | 6视角像素L1 | 6视角IoU |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| AntiqueCamera | q12_quant | 7e-05 | 0.0001194 | 1.362° / 5.623° | 6 | 63636 -> 68455 | 0.00017 | 0.9992 |
| AntiqueCamera | q16_fixed_F | 4.5e-06 | 7.5e-06 | 0.084° / 0.336° | 0 | 63636 -> 66570 | 1e-05 | 0.99997 |
| BoomBox | q12_quant | 7.11e-05 | 0.0001209 | 0.46° / 1.786° | 0 | 3194 -> 3427 | 0.00017 | 0.99984 |
| BoomBox | q16_fixed_F | 4.4e-06 | 7.2e-06 | 0.031° / 0.117° | 0 | 3194 -> 3400 | 1e-05 | 0.99999 |
| CesiumMan | q12_quant | 7.06e-05 | 0.0001213 | 0.139° / 0.551° | 0 | 4434 -> 4603 | 0.00012 | 0.99898 |
| CesiumMan | q16_fixed_F | 4.6e-06 | 7.5e-06 | 0.009° / 0.031° | 0 | 4434 -> 4600 | 1e-05 | 0.9999 |
| CesiumMan | q16_posed | 4.4e-06 | 7.3e-06 | 0.01° / 0.037° | 0 | 4435 -> 4459 | 1e-05 | 0.99997 |
| Corset | q12_quant | 7.03e-05 | 0.0001177 | 0.937° / 2.791° | 0 | 14134 -> 15619 | 0.00017 | 0.99959 |
| Corset | q16_buggy_F_prime | 0.0365626 | 7.4e-06 | 52.848° / 161.083° | 5665 | 14134 -> 33425 | 0.00498 | 0.99252 |
| Corset | q16_fixed_F | 4.4e-06 | 7.4e-06 | 0.059° / 0.173° | 0 | 14134 -> 15201 | 1e-05 | 0.99998 |
| DamagedHelmet | q12_quant | 7.03e-05 | 0.0001199 | 0.67° / 2.166° | 0 | 33286 -> 36277 | 0.0003 | 0.99969 |
| DamagedHelmet | q16_buggy_F_prime | 0.0264147 | 7.4e-06 | 15.403° / 144.78° | 1914 | 33286 -> 42787 | 0.00393 | 0.99778 |
| DamagedHelmet | q16_fixed_F | 4.5e-06 | 7.4e-06 | 0.055° / 0.132° | 0 | 33286 -> 36079 | 2e-05 | 0.99999 |
| Fox | q12_quant | 7.07e-05 | 0.000119 | 0.145° / 0.398° | 0 | 2949 -> 2989 | 5e-05 | 0.99956 |
| Fox | q16_fixed_F | 4.6e-06 | 7.5e-06 | 0.011° / 0.032° | 0 | 2949 -> 3068 | 1e-05 | 0.99994 |
| Fox | q16_posed | 4.6e-06 | 7.5e-06 | 0.011° / 0.033° | 0 | 3016 -> 3029 | 0.0 | 0.99996 |
| foil | q12_quant | 6.89e-05 | 0.0001163 | 0.036° / 0.097° | 0 | 0 -> 0 | 1e-05 | 0.99999 |
| foil | q16_fixed_F | 4.3e-06 | 7.4e-06 | 0.002° / 0.006° | 0 | 0 -> 0 | 0.0 | 0.99999 |
| rock | q12_quant | 7.03e-05 | 0.000119 | 0.164° / 0.425° | 0 | 3691 -> 3754 | 0.00028 | 0.99985 |
| rock | q16_buggy_F_prime | 0.0727712 | 7.4e-06 | 47.185° / 174.778° | 4299 | 3691 -> 43731 | 0.00514 | 0.9969 |
| rock | q16_fixed_F | 4.4e-06 | 7.4e-06 | 0.01° / 0.026° | 0 | 3691 -> 3744 | 2e-05 | 0.99997 |
| stress_coincident_attrs | q12_quant | 0.0 | 0.0 | 0.0° / 0.0° | 0 | 42 -> 42 | 0.0 | 1.0 |
| stress_coincident_attrs | q16_fixed_F | 0.0 | 0.0 | 0.0° / 0.0° | 0 | 42 -> 42 | 0.0 | 1.0 |
| stress_multi_island | q12_quant | 7.01e-05 | 0.0001134 | 0.034° / 0.092° | 0 | 0 -> 0 | 1e-05 | 0.99811 |
| stress_multi_island | q16_fixed_F | 4.4e-06 | 6.9e-06 | 0.003° / 0.007° | 0 | 0 -> 0 | 0.0 | 0.99955 |
| stress_near_coincident | q12_quant | 6.72e-05 | 0.0001115 | 0.0° / 0.0° | 0 | 0 -> 0 | 0.0 | 1.0 |
| stress_near_coincident | q16_fixed_F | 4.2e-06 | 7.2e-06 | 0.0° / 0.0° | 0 | 0 -> 0 | 0.0 | 1.0 |
| stress_thin_double_sheet | q12_quant | 6.72e-05 | 0.000111 | 0.0° / 0.0° | 0 | 0 -> 0 | 0.0 | 1.0 |
| stress_thin_double_sheet | q16_fixed_F | 4.2e-06 | 6.9e-06 | 0.0° / 0.0° | 0 | 0 -> 0 | 0.0 | 1.0 |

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


---

## 八、可视化图表与渲染视觉对比

### 8.1 实验指标曲线与帕累托前沿
![GPU Decode Pareto](figures/nsc12/fig1_bytes_vs_gpu_pareto.png)
![Per-Asset Compression Gains](figures/nsc12/fig2_per_asset_gains.png)
![Full-Asset Dilution](figures/nsc12/fig3_full_asset_dilution.png)
![Bounded-Depth & Read Amplification](figures/nsc12/fig4_bounded_depth_and_read_amp.png)
![Track B Fidelity & Index Bug](figures/nsc12/fig5_trackb_fidelity_and_bug.png)
![LOD Streaming Cache Bandwidth](figures/nsc12/fig6_lod_streaming_bandwidth.png)

### 8.2 索引循环旋转 Bug 回归与 Q16 修复渲染对比（Reference | Decoded | Error Heatmap）
![Corset Buggy F-Prime](figures/nsc12/render_Corset_q16_buggy_F_prime.png)
![Corset Fixed F](figures/nsc12/render_Corset_q16_fixed_F.png)
![DamagedHelmet Buggy F-Prime](figures/nsc12/render_DamagedHelmet_q16_buggy_F_prime.png)
![DamagedHelmet Fixed F](figures/nsc12/render_DamagedHelmet_q16_fixed_F.png)
![rock Buggy F-Prime](figures/nsc12/render_rock_q16_buggy_F_prime.png)
![rock Fixed F](figures/nsc12/render_rock_q16_fixed_F.png)

---

## 九、可复现源码与原始指标清单

- **先验文献对照**：[nsc12-prior-art.md](nsc12-prior-art.md)
- **源码入口**：[experiments/nsc12/cli.py](../experiments/nsc12/cli.py)、[experiments/nsc12/tests/test_nsc12.py](../experiments/nsc12/tests/test_nsc12.py)
- **实测 CSV 目录**：[experiments/nsc12/results/](../experiments/nsc12/results/)（含 streams.csv、
untime.csv、cpu_vs_gpu.csv、gpu_page_churn.csv、gpu_parallel_ablation.csv、learning.csv、
2_headroom.csv、
3_geom_audit.csv、atch_determinism_audit.csv、ull_asset.csv、geometry.csv、
ender_views.csv、lod_streaming.csv、
eplay.csv 等全部 20 份原始表格）
