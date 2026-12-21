# NSC 本地实验

用 Windows 原生 NVIDIA 跑编码器训练和 Shader 计时，用 WSL2 的 Linux 工具链复现 NSC 10 的几何与材质对照。两个环境分开安装。 [本地 Agent 任务书](LOCAL_AGENT.md) · [NSC 10 原始协议](protocol.md) · [NSC 11 设置](config/selector.json) · [复核设置](config/experiment.json)

## Windows 快速开始

从仓库根目录的 PowerShell 执行。准备 Git、64 位 Python 3.12 或 uv、当前 NVIDIA 驱动。首轮 CUDA 实验只需 Windows，不依赖 WSL、CUDA Toolkit、Visual Studio、tiny-cuda-nn 或原 NTC 项目的 Python 环境。

```powershell
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
.\experiments\nsc\windows.ps1 -Mode native
```

脚本在 experiments/nsc/.venv 创建专用环境，优先使用 uv，缺少 uv 时调用 py -3.12。PyTorch 2.9.1+cu128 与 [NTC 环境记录](https://github.com/L1nkkkk/ntc_learning/tree/main/experiments/00_env_setup) 同一版本。配置期望 RTX 5060 Ti 16 GB，旧环境记录是 RTX 5060 8 GB。脚本始终记录实际卡名、显存、驱动、CUDA 构建和计算能力。若显卡不同，检查实际选择，不自动改驱动。CPU 参考与 GPU 指标分开。

| 模式 | 运行内容 | 输出位置 |
|---|---|---|
| native | 三个模型留一，训练编码端 MLP，生成 81 份位置码流并独立校验 | runs/nsc11-*/selector.csv、environment.json |
| gpu | 读取预计算的 D、F 输入，在 Windows 上测 OpenGL 4.3 Compute | 输入目录的同级 gpu-*/ |
| smoke | WSL2 无资产小样，4 份码流，40 帧，随后 Windows 测 3 项 GPU | runs/nsc-smoke-*/ |
| review | WSL2 八资产重建与拓扑修复，随后 Windows 测 6 项 GPU | runs/nsc-review-*/ |
| full | WSL2 原 NSC 10 六种架构及对照全量重训，随后 Windows 测 6 项 GPU | runs/nsc-full-*/ |
| all | 顺序执行 native、smoke、review | 三个新目录，full 另行运行 |

每次生成新目录。Windows 的 -SkipGpu 只跳过 WSL 阶段后的 OpenGL 测试，native 的训练仍使用 CUDA。-Offline 禁止重新下载源资产，-SkipSetup 跳过依赖安装。完全离线时同时加这两个参数并提前备好环境和所需缓存。可用 -Distro Ubuntu-24.04 指定已安装的 WSL 发行版。PowerShell 执行策略受限时按设备规则使用可信本地脚本或直接运行 Python 入口，无需永久更改策略。

### NSC 11 的第一个可判定问题

假设每个块可以在五种可逆编码模式中选一种，在保持同一组 Q16 位置的条件下，学习决策究竟有多少空间？[selector.py](selector.py) 直接读公开样本的原始顶点顺序。每件资产的 XYZ 按轴量化为 16 位，按 64、128、256 个连续顶点分块。每个块独立使用 zlib 6。比较原始字节、字节平面、一阶差分、异或、二阶差分，另测启发式、逐块穷举、种子 17 与 43 的小型 MLP。网络使用另外两件资产的真实候选长度训练，测试资产不参加训练。离线 MLP 只选模式，解码时无需模型。训练脚本为了建立穷举对照会计算所有测试候选的成本，未证明编码加速。

- 统计 .ns11 的真实文件大小，包含 36 B 文件头、每块 3 B 模式和长度以及压缩负载。解码后的量化位置与尺度必须逐字节一致。Q16 相对浮点源有损，仍可能出现拓扑错误。这组实验没有编码索引、UV、材质和 LOD，不能换算成整件资产收益。
- vs_best_fixed_B 小于零表示比该资产该块长的最佳固定模式省字节。vs_exhaustive_B 是比逐块最小文件多出的字节。后者不能为负。云端 CPU 初测中穷举比最佳固定模式最多节省约 0.66%，这个上界只适用于本候选集、顺序与分块。优先找更有价值的预测器。
- [blocks.py](blocks.py) 只需 NumPy，即可从单个文件独立恢复量化坐标、尺度与还原坐标。verify_selector.py 验证全部落盘文件的散列、数量、穷举界和各模式间坐标一致性。CPU 解码为 Python 参考实现，读盘和训练不计入。

```powershell
$python = ".\experiments\nsc\.venv\Scripts\python.exe"
& $python -m unittest discover -s experiments/nsc/tests -v
& $python experiments/nsc/verify_selector.py <本次输出目录>
& $python experiments/nsc/blocks.py <文件.ns11> <新文件.npz>
```

### NSC 10 和补充复核

推荐 Windows 11 + Ubuntu 24.04 WSL2。检查 wsl.exe -l -v。在已有 Ubuntu 中准备以下依赖，管理员操作由机主决定。GNU C++17 编译 meshoptimizer v0.25 和 UV 光栅器，Mesa EGL 用于统一的离线渲染。使用独立的 Linux CPU 版 PyTorch 2.8.0 环境，默认在 ~/.venvs/nmc-lab-nsc-py312，可用 NSC_VENV 指向专用环境。

```bash
sudo apt-get update
sudo apt-get install -y g++ git python3.12-venv libegl1 libegl-mesa0 libgl1 libgl1-mesa-dri libgomp1 fonts-noto-cjk
```

在 Windows 文件系统中的短路径克隆仓库。启动脚本使用 wsl.exe --cd 把仓库路径交给 WSL。WSL 的输出保留在 Windows 可访问的 runs 下。WSL 侧会单独安装依赖，请预留充足磁盘空间。可选全量 full 会创建数百份 GLB、NPZ 和真实码流，耗时更长。

```powershell
.\experiments\nsc\windows.ps1 -Mode smoke
.\experiments\nsc\windows.ps1 -Mode review
# 需要全部原始架构的重训结果时再单独执行
.\experiments\nsc\windows.ps1 -Mode full
```

在 Linux 或 WSL 终端中可直接运行 bash experiments/nsc/linux.sh smoke 等命令。run.py 使用新目录，失败时保留 run.json 和 raw/*.log。离线渲染器记录在 raw/environment.log。为了避免污染物理显卡计时，Linux 参考路径显式使用 Mesa 软件渲染。Linux 单独运行不会自动开始 Windows 测量。

| 核验项 | 应检查的结果 |
|---|---|
| review | res/rebuilt.csv 193 行，rewrapped.csv 240 行全部 exact，cross_views.csv 1,770 行 |
| 实际混合表示 | res/hybrid.csv 104 行，weld.csv 63 行，verify_streams 日志共 167 条，conditional_pairs.csv 24 对 |
| 质量 | p99 ≤100 ppm，面法线均值 ≤2°，无新增裂缝、翻转、退化和自交等，保留与开发两组视角都过关，材质法线 P95 ≤12° |
| full | raw/all.csv 703 行、views.csv 7,030 行、truncations.csv 156 行，输出 NSC10.html 和 Mobile.html |

完整命令的矩阵固定，配置里的 expected 是覆盖率断言。新实验应另存配置、另命名输出，避免将试验结果覆盖基线。reference/ 中是参考输入、原包长度与哈希、可逆重编码记录、交叉替换与分组预算的轻量表。源输入哈希必须通过，训练结果可能随 CPU、数学库和驱动变化。不同机器上不要求重训 SHA 全同，须汇报差异。weld 的修复在原 CPU 复核中让 63 组里的 33 组由失败变为通过，Corset 仍有自交及法线误差。

### NVIDIA 原生计时

```powershell
.\experiments\nsc\windows.ps1 -Mode gpu -GpuInputs 'C:\path\to\gpu-inputs'
```

可读取本地交接包附带的 gpu-inputs，或 smoke、review、full 生成的同名目录。前者是云端准备的 Rock 07 和金属板 D/F 样本，仅供复测已有核函数。程序先用真实解码结果检查 Shader 输出，最大绝对误差必须小于 1e-4。GL_VENDOR 与 GL_RENDERER 必须识别到 NVIDIA，软件渲染和无效计时查询都不产生正式时间。Windows 多显卡机器若选错 GPU，可给专用 Python 解释器选择高性能显卡，再核对 device.json。

gpu_summary.csv 记录按每批 32 次派发平均、再取 51 批的中位和 P95，预热 10 次。gpu_samples.csv 保存原始样本。D 两层分别测，父邻域、权重和残差已展开。测量包含派发和内存屏障，排除输入准备、CPU 邻域搜索、上传、读回、光栅与整帧。它衡量桌面常驻数据下的核函数。手机性能、功耗、引擎帧耗及显存峰值需另测。Linux 上可用 python gpu_bench.py <gpu-inputs> --egl --validate-only 仅验证数值。

## 来源

- [Poly Haven CC0](https://polyhaven.com/license) 的 [Rock 07](https://polyhaven.com/a/rock_07)、[金属板](https://polyhaven.com/a/metal_plate_02)、[皮革](https://polyhaven.com/a/fabric_leather_01)、[砖墙](https://polyhaven.com/a/brick_wall_003)。
- Khronos 的 [BoomBox](https://github.com/KhronosGroup/glTF-Sample-Assets/tree/main/Models/BoomBox) 与 [Corset](https://github.com/KhronosGroup/glTF-Sample-Assets/tree/main/Models/Corset) 适用各模型的原许可。wave 与 foil 在本地生成。模型与权重均不随 Git 提交。下载地址、文件大小和 SHA-256 见 [来源清单](config/sources.json)。
- [meshoptimizer](https://github.com/zeux/meshoptimizer) v0.25 源码与 [MIT 许可](vendor/meshoptimizer/LICENSE.md) 随附。libigl/CGAL、ASTC 编码器作为离线依赖单独安装。原 NSC 10 研究代码及复核脚本经过路径与启动流程适配。仅处理可信的实验输入。
