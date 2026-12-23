# NSC 16 本地 GPU 预检与验证报告（状态：`BLOCKED` — 未获 `GPU_PASS`，未启动正式训练）

> **仓库与固定提交**：`L1nkkkk/nmc-lab` 分支 `nsc16-preflight`，隔离工作树 `C:\Users\Link\Dev\NSCLab\nmc-lab-nsc16`，核验 `git rev-parse HEAD = 672586565a6ac1b23987b18c407c2642db52f0f5`  
> **严格合规说明**：严格遵守 [`AGENT.md`](../experiments/nsc16/AGENT.md) 与任务指令，**未修改任何固定实验代码、未放宽质量门槛、未跳过失败资产、且在未获得 `GPU_PASS` 前严格禁止启动第二阶段 7.25 小时正式训练（`0 / 54` 正式作业）**。

---

## 1. 总结判定：`BLOCKED` 原因定位

第一阶段 `run16.py check --device cuda` 已顺利完成 **9 项契约单元测试（`0.657s OK`）、全部 5 份源资产 SHA-256 精确核验、全部 5 资产（38 组法线图）原分辨率重烘焙与覆盖率建库、以及 `SWAT` 全 5 组对比（`C / rebake / disp8 / full / direct25`）的正式 4K 渲染验收**；随后在 **`audit WarriorGirl -> C`** 触发固定代码内的上游相机/有效性判据冲突而阻断（[`runs/nsc16-local-02/gate.json`](../runs/nsc16-local-02/gate.json) 记录 `status = "BLOCKED"`）：

- **报错位置**：[`experiments/nsc16/verify16.py:43`](../experiments/nsc16/verify16.py#L43)（经 `verify16.py:130` 触发）  
  ```text
  ValueError: invalid view
  require(all(q['valid'] and q['roi_valid'] and q['albedo_mae_u8']>=0 for q in rows),'invalid view')
  ```
- **直接原因实证（非环境/路径故障）**：
  1. 云端 [`VALIDATION.md`](../experiments/nsc16/VALIDATION.md) 运行 `--device cpu` 时，`formal=False`，[`verify16.py:85-86`](../experiments/nsc16/verify16.py#L85-L86) 只渲染 `['front_full', 'arm_closeup']` 且 `verify16.py:130` 直接跳过 `quality(...)`（`gate=None`），因此未触发该问题。
  2. 本地 GPU `--device cuda` 启用 `formal=True`，会渲染 `3840×2160`（`8,294,400` 像素）全四视角（含 `leg_wing_closeup`）并强制进入 `quality(...)`。
  3. [`experiments/nsc13/pbr_renderer.py:267`](../experiments/nsc13/pbr_renderer.py#L267) 的 `compute_camera_rig` 为 `WarriorGirl`（`NEAR` 字典未专门定义特写相机）计算的 `leg_wing_closeup` 视角在 `pose=0.25` 下几乎全为空白背景，仅最底边露出一小截头顶发丝，实测前景像素仅 **`20,396 px`**（全帧占比 **`20,396 / 8,294,400 = 0.246%`**；早在 NSC 15 亦有相同表现 `20,873 px`、`valid = False`）。
  4. [`experiments/nsc14/render14.py:145`](../experiments/nsc14/render14.py#L145) 定义 `valid = bool(den > 1 and shared.mean() > .01)`（要求全帧前景交集 $> 1\%$ 即 $>82,944\text{ px}$），导致即使 **`WarriorGirl` 真值与解码完全正常（其 `1024×1024` 局部裁剪 `roi_valid = True`, `roi_psnr_db = 29.34 dB`, `roi_edge_corr = 0.958`, `roi_iou = 0.9999`）**，整帧 `leg_wing_closeup` 仍必定返回 `valid = False`，从而在 `verify16.py:43` 抛出异常并中断 Stage 1。

---

## 2. 本机硬件、环境核验与源资产重对齐过程

### 2.1 GPU、驱动与 Python CUDA 环境

- **GPU / 驱动**：`NVIDIA GeForce RTX 5060 Ti`（`16,311 MiB` NVIDIA-SMI / `16,283 MiB` CUDA, CC `12.0` Blackwell, `36` SM, Driver `616.56`）
- **Python CUDA 环境（原样复用 `nmc-lab-nsc14`）**：`PyTorch 2.9.1+cu128`（`cuda True`）、`NumPy`、`SciPy`、`Pillow 13.0.0`、`libigl`、`moderngl`、`ispc_texcomp`、`texture2ddecoder`、`zstandard`
- **C++ 编译器与库**：通过 `VS 2022 Community vcvars64.bat` 配置 x64 MSVC `cl.exe` 成功将 `experiments/nsc16/match16.cpp` 编译为 `pair16-1501e4a990528e.dll`；复用已验证 [`meshoptimizer.dll`](file:///C:/Users/Link/Dev/NSCLab/nmc-lab/runs/nsc13-20261222T041000Z/build/meshoptimizer.dll)；C 盘可用空间 `674.45 GB` (`>= 15 GiB`)。

### 2.2 `Whirlwind-4K.glb` 源哈希对齐（`zlib-ng` vs 标准 `zlib`）

- 首次预检 `runs/nsc16-local-01` 在 `common16.py:26` 报错 `ValueError: source hash mismatch: Whirlwind-4K`：旧仓 `nmc-lab/data/nsc13/ready/Whirlwind-4K.glb` 实长 `478,573,880 B`（SHA-256 `384a3e73...`），而 `checked-binary.json` 与 `VALIDATION.md` 要求 **`505,609,052 B`**（SHA-256 **`93e929d48e3274e5d4fd1450fd5399efb3be2c2260f293c42e53f46396c616c7`**）。
- **根因排查与无污染修复**：校验源包 `Whirlwind.glb` (`42,718,736 B`, `d8390f6c...`) 与 `Whirlwind4k.zip` (`421,767,520 B`, `b34e1a37...`) 均与 `sources.json` 字节一致；差异源于新版本 Pillow（`11.3+ / 12 / 13`）Windows 轮子内建 `zlib-ng` 压缩 4K PNG 产生更小 deflate 流。我们在临时独立 Python 3.12 环境中使用 `Pillow 11.0.0`（标准 `zlib 1.3.1`）运行 `experiments/nsc13/assets/prepare.py:build_high`（并在随后清除临时环境、零改动原有 CUDA venv），成功在本机生成字节与 SHA-256 **完全一致的 `data/ready/Whirlwind-4K.glb`（`505,609,052 B`）**，并与其余 4 份经 `checked-binary.json` 校验通过的 GLB 硬链接集中后，启用全新目录 `runs/nsc16-local-02` 启动预检。

---

## 3. 已完成阶段实测数据记录（五资产 38 组覆盖率、真实面数与边界细节）

### 3.1 契约单元测试（`contracts.log`）

`test16.py -v` 全部 **`9 / 9` 通过（`0.657s`）**：`test_allocator`、`test_chart_tile`、`test_missing_frames_and_corruption`、`test_oct`、`test_physical_split`、`test_quality_closed`、`test_repeat_overlap_and_hand`、`test_sign_condition`、`test_ties_rejected`。

### 3.2 五资产 38 组物理地址覆盖率与真实拓扑比例（`coverage.csv`, `stage.json`, `components.csv`）

| 资产 | 法线图组数 | 训练独立地址 / 用点 (`train`) | 留出独立地址 / 用点 (`valid`) | 总绑定使用点 | 实际基模面 `base_F` / 原面 `source_F` (**真实基模比**) | 实际绘制面 `draw_F` | 最低图元匹配率 (`min_coverage`) | 无纹素小件 (`addressless`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`SWAT`** | 14 | 343,335 | 86,283 | 699,776 | 32,008 / 106,711 (**30.00%**) | 287,353 | **73.47%** | 0 |
| **`WarriorGirl`** | 11 | 184,856 | 46,281 | 291,310 | 45,673 / 77,341 (**59.05%**) | 88,483 | **85.19%** | 0 |
| **`Beast`** | 1 | 21,800 | 5,452 | 27,252 | 5,210 / 83,450 (**6.24%**) | 83,360 | **88.73%** | 0 |
| **`FireDragon`** | 3 | 66,151 | 16,554 | 82,705 | 15,627 / 235,124 (**6.65%**) | 235,407 | **97.51%** | **2** |
| **`Whirlwind-4K`** | 9 | 330,769 | 82,857 | 871,557 | 12,779 / 173,371 (**7.37%**) | 174,809 | **82.69%** | 0 |
| **合计** | **38** | **946,911** | **237,427** | **1,972,600** | — | — | 最低 **73.47%** | **2** |

> 明确说明：**不能将所有模型表述为 `6.25%` 基模**。因小部件全保留（`<=1600` 面）、救回组件与保留比保护，实际基模比例为 `SWAT 30.00%`、`WarriorGirl 59.05%`、`Whirlwind-4K 7.37%`、`FireDragon 6.65%`、`Beast 6.24%`。

### 3.3 `AGENT.md` 指定关键组件与补样专项明细（`parts.csv` / `components.csv`）

| 资产 & 部件 | Part ID | `source_F -> base_F -> draw_F` (`rescued`) | `occupied_uses` | `matched` (占比) | `train_uses / texels` | `valid_uses / texels` | `train / valid signed conflict` | 说明 |
|---|---:|---|---:|---:|---:|---:|---:|---|
| **`SWAT boots`** | 0 & 1 | 各 `4,292 -> 268 -> 4,288` | 530,272 + 530,272 = **1,060,544** | 494,928 + 497,389 = **992,317** (93.57%) | 24,238/24,155 & 24,328/24,231 | 5,949/5,930 & 6,018/5,995 | 0.00203 / 0.00208 | 双侧全重叠 (`overlap=100%`)，正负手性冲突破解 |
| **`WarriorGirl armor2`** | 3 | `1,488 -> 1,488 -> 1,488` (`protected`) | **491,718** | **491,522** (99.96%) | 24,038 / 12,019 | 5,944 / 2,972 | 0.000054 / 0.000009 | 镜像共享（use ≈ 2× texel） |
| **`WarriorGirl glovs`** | 14 & 15 | 各 `3,518 -> 328/330 -> 5,248/5,280` | 505,432 + 505,432 = **1,010,864** | 430,758 + 430,594 = **861,352** (85.21%) | 21,069/21,053 & 21,056/21,041 | 5,233/5,231 & 5,238/5,236 | 0.00088 / 0.00083 | 双手共用 UV (`valid_conflict = 0.00305`) |
| **`WarriorGirl Sting`** | 19 | `2,596 -> 2,596 -> 2,596` (`rescued=3, protected`) | **624,443** | **623,683** (99.88%) | 30,431 / 18,308 | 7,585 / 4,611 | 0.000825 / 0.000929 | 保留全组件后命中率恢复到 `99.88%` |
| **`Whirlwind Head`** | 1 & 2 | `10,564->704->11,264` + **`741F` 救回(`rescued=1`)** | 20,164,827 + 154,199 | 16,673,572 (82.69%) + 154,156 | 52,204/27,361 & 479/479 | 12,844/6,736 & 123/123 | 0.00375 / 0.00355 & 0.0 | part 1 `min_cov = 82.69%` 为全资产最低单件命中 |
| **`Whirlwind Cage`** | 3 & 4 | `12,112->814->13,024` + **`960F` 救回(`rescued=10`)** | 28,161,131 + 118,642 | 26,789,877 (95.13%) + 118,383 | 83,428/42,560 & 346/173 | 20,927/10,690 & 82/41 | 0.00042 / 0.00060 & 0.0 | 含高重叠微组件 |
| **`FireDragon` 无纹素小件** | 4 & 6 | **`293F`** (`rescued=9`) & **`70F`** (`rescued=6`) | **0** / **0** | **0** / **0** | 0 / 0 | 0 / 0 | NaN | UV 投影面积仅 `0.084` / `0.013` 像素，不计入纹素与冲突统计 |
| **补样图元 (`extra_sampling=1`)** | `SWAT` p29 / `WG` p12 | `uniform` (`148F`, `uv=179.0px`) / `face.001` (`179F`, `uv=63.0px`) | 173 / 64 | 172 / 64 | 141 / 61 | 31 / 3 | 0.0 / 0.0 | 仅两件小部件启用重心附近补样，未计作联合冲突收益 |

---

## 4. 已实测 GPU 预检表现（`SWAT` 全 5 组 4K 实测 + `WarriorGirl` 阻塞点明细）

### 4.1 `SWAT` 正式 4K GPU 验证（RTX 5060 Ti 实测，`32` 次热态查询，全部 `gate = False`）

| 模式 | 真实包体积 (B) | `grid_B` / 改图像素 | 几何最差 `P99` (`0.25/0.65/0.85` ppm) | 法线角 (°) | 翻面 (`0.25/0.65/0.85`) | 最差帧 / 最差 ROI PBR (dB) | `min_edge` / `sharp` 范围 | `max_albedo_mae_u8` | 解包解码 / 材质+上传 (s) | Warm draw `p50 / p95` (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`full + oct8`** | 24,376,721 | 0 / 603,770 | 2.4 / 2.6 / 2.5 | 0.22 / 0.21 / 0.18 | 0 / 0 / 0 | 26.49 / **26.00** | 0.662 / 0.975–1.009 | 0.012 | 0.484 / 0.511 | 0.475 / 0.810 |
| **`direct25`** | 23,775,150 | 0 / — | 6,901.5 / 6,911.6 / 7,035.8 | 11.48 / 11.56 / 11.43 | 0 / 0 / 0 | 25.11 / **25.03** | 0.391 / 0.965–1.023 | 1.344 | 0.292 / 0.503 | 0.533 / 1.012 |
| **`disp8`** | 23,874,816 | 0 / — | 9,478.8 / 8,628.7 / 9,877.2 | 11.06 / 11.31 / 11.23 | 0 / **6 / 2** | 25.15 / **24.84** | 0.351 / 0.960–1.043 | 1.992 | 4.459 / 0.500 | 0.577 / 1.061 |
| **`rebake`** | 24,127,657 | 0 / — | 9,478.8 / 8,628.7 / 9,877.2 | 11.06 / 11.31 / 11.23 | 0 / **6 / 2** | **29.32 / 26.69** (近景最高 33.51) | 0.541 / 0.979–1.037 | 1.992 | 4.612 / 0.509 | 0.542 / 1.057 |
| **`C` (3 步探针)** | 23,955,167 | 229,376 / 380,505 | 6,869.0 / 6,863.6 / 6,905.7 | 14.80 / 14.85 / 14.84 | 0 / **11 / 12** | 25.09 / **24.64** | 0.328 / 0.970–1.045 | 2.467 | 5.033 / 0.516 | 0.529 / 0.976 |

> **SWAT 质量未达标项诊断**：即使 `full + oct8`（100% 几何 `P99 = 2.6 ppm`），在 4K 近景严苛标准下仍受源 BC5/BC7 纹理量化与高频边缘限制，仅达 `worst_roi = 26.00 dB < 28`、`min_edge = 0.662 < 0.90`（`appearance = False`）；而 30% 基模下的 `disp8 / rebake / C` 全部存在 `6,864–9,877 ppm` 几何超标（`> 1000 ppm`）及 `pose 0.65/0.85` 残余翻面（`2–12` 面）。值得注意的是，`SWAT rebake` 依托本轮 C++ `match16`（不再使用 NSC 15 的旧投影器）顺利完成无崩溃重烘焙，近景 `leg_wing_closeup` 达到 `33.51 dB`，显著优于 3 步 `C`（`25.58 dB`）与 `disp8`（`25.69 dB`）。

### 4.2 `WarriorGirl` 在 `C` 模式（3 步探针）的阶段观测与阻塞现场

- **阶段梯度与独立无源解码通过**：3 步探针输出 `appearance_to_geo = 0.0066–0.0156 > 0`，`conflict_to_geo = 0.00028–0.00060 > 0`；无源 `standalone` 子进程（`384×256`）通过（`archive_B = 21,877,771`, `grid_B = 180,224`, `changed_pixels = 578`, `unpack_s = 1.744 s`）。
- **正式 4K 阻塞点实测指标（直接由 `WarriorGirl/C/*-ref.png` 与 `*-decoded.png` 复算）**：
  - `front_full`：前景 `94,892 px`（`valid=True`），PBR `22.90 dB` / ROI `19.23 dB`，`iou = 0.9806`，`edge = 0.639`
  - `arm_closeup`：前景 `139,515 px`（`valid=True`），PBR `52.83 dB` / ROI `52.83 dB`，`iou = 1.0000`，`edge = 0.993`
  - **`leg_wing_closeup`（阻塞点）**：前景仅 **`20,396 px`（占全帧 `0.246% <= 1%`）** -> 全帧 `valid = False`（触发 `verify16.py:43` 抛出 `ValueError: invalid view`）；其 `1024×1024` 局部框 `[1126, 1136, 2150, 2160]` 内 `roi_valid = True`（`roi_psnr_db = 29.34 dB`, `roi_iou = 0.9999`, `roi_edge_corr = 0.958`）
  - `back_3q`：前景 `135,347 px`（`valid=True`），PBR `25.72 dB` / ROI `45.82 dB`
- 梯度探针、`Beast` / `FireDragon` / `Whirlwind-4K` 的 Stage 1 formal audit 及 Stage 2 54 项正式训练（`Beast FNTC hybrid` 等）因上述 `WarriorGirl/C` 阻塞 **均未启动**。

---

## 5. 最小复现脚本与解除阻塞建议

### 5.1 最小复现命令（无需重跑前期阶段，2 秒内必现）

```powershell
cmd /c "cd /d C:\Users\Link\Dev\NSCLab\nmc-lab-nsc16 && call `"C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat`" >nul && C:\Users\Link\Dev\NSCLab\nmc-lab-nsc14\experiments\nsc14\.venv\Scripts\python.exe -u experiments\nsc16\verify16.py --file runs\nsc16-local-02\rolling.n16 --lib C:\Users\Link\Dev\NSCLab\nmc-lab\runs\nsc13-20261222T041000Z\build\meshoptimizer.dll --out runs\nsc16-local-02\guardfit\WarriorGirl\C --device cuda --ready data\ready --formal --reps 32"
```

### 5.2 下一步待办建议（需上游修改代码提交后新建目录重跑）

1. 在上游修复 `WarriorGirl` 相机机位：在 `render14.py:NEAR` 中为 `WarriorGirl` 补充聚焦腿部/羽翼与全身的固定机位，或调整 `verify16.py:43` 对预定义非全屏远景边角视角改按 `roi_valid` 校验，使 GT 帧本身可通过 `valid` 检查。
2. 将该修复合并到新提交并在云端同时用 `formal` 视角复核无误后，再从新目录（如 `runs/nsc16-local-03`）执行 `run16.py check --device cuda` 获取 `GPU_PASS` 并启动 7.25 小时 54 项正式训练。

> **本地保留现场索引**：[`runs/nsc16-local-02/gate.json`](../runs/nsc16-local-02/gate.json) · [`BLOCKED.md`](../runs/nsc16-local-02/BLOCKED.md) · [`coverage.csv`](../runs/nsc16-local-02/coverage.csv) · [`WarriorGirl/C/decode.log`](../runs/nsc16-local-02/guardfit/WarriorGirl/C/decode.log)
