# NSC 16 · 先做可核验的表面实验

从 NSC 15 的 `8c8462a9cf1aeefd34616b05655452a573d680e6` 分支。NSC 15 的原始结果和入口保留供复查。本轮用这里的入口，避免旧扩展的代理打分、旧 texel 投影器和内存拼包路径。先读 [云端校验记录](VALIDATION.md)，本地运行用 [Agent 执行说明](AGENT.md)。

## 相机修复后的复测

[本地首次预检](../../docs/nsc16-report.md)被 WarriorGirl 的旧机位阻断。[相机复核记录](CAMERAS.md)给出原始复现、修复和 4K 逐视角测量。NSC16 的正式渲染、CPU 预览和 4K 复核统一由 `views16.py` 提供机位及光照。相机协议为 `nsc16-views-v2`。有参考的评估逐项校验视角顺序、整帧和 ROI，不允许少测一项。无源验证依旧只画正面，用于检查解码与开关。

已有上次出错的 WarriorGirl 完整包时，可直接使用新工作树做一次最小复测。下面的变量依次对应 CUDA Python、旧工作树中的包、校验过的 ready 目录、库和一个新的单包输出目录。无需先重训。

~~~powershell
& $py experiments/nsc16/verify16.py --file $archive --ready $ready --lib $lib --out $replay --device cuda --formal --reps 32
if ($LASTEXITCODE -ne 0) { throw 'single archive failed' }
~~~

用 CPU 和软件 OpenGL 复核时把最后的 `--device cuda --formal --reps 32` 换为 `--device cpu --camera-audit`。它执行相同 3840×2160 视角、原生纹理、颜色通道、三姿势几何评价和 quality 函数，不出具 GPU 回执。结果写入 `camera_quality`，`formal` 为 false，`gate` 为空。不能与预览缩图、GPU 计时或正式标志组合。完整贴图在软件 GL 中也占用系统内存。

若机位有效性检查失败，查看对应目录的 `view-diagnostics.json`，其中逐帧记录参考与解码前景、交集像素数、相机、灯光、裁切和局部交集。单包成功后仍需在全新目录执行完整 check。

## Windows 与 RTX 5060 Ti 16 GB

建议用已有 NSC 14/15 的 x64 Python 3.10+、支持 Blackwell 的 CUDA 版 PyTorch 和 NVIDIA OpenGL 4.3+。沿用现有 meshoptimizer.dll，需导出 meshopt_simplifyWithAttributes。依赖包括 NumPy、SciPy、Pillow、libigl、moderngl、ispc_texcomp、texture2ddecoder、zstandard。用已配置的 VS x64 开发者命令行或 x64 g++ 编译 match16.cpp。不需要 nvcc 编译这个匹配器。预留至少 15 GiB 空间，额外下载的源资产另计。通过 GL 和 CUDA 实际查询适配器，并分别检查着色器和矩阵运算。

以下 PowerShell 例子在新工作树根目录执行。`$py` 指向已有 CUDA 环境，`$ready` 指向已核验的 GLB 目录，`$lib` 指向 meshoptimizer.dll，`$out` 首次使用空目录。也可以使用 `--reuse <旧仓库>` 从旧仓库 data/nsc13/ready 和 runs/nsc*/bin 或 build 中查找。库候选有多个时自动取最近修改的一个，优先显式指定经过验证的文件。

~~~powershell
$entry = Join-Path (Get-Location) 'experiments\nsc16'
$common = @('--ready', $ready, '--lib', $lib, '--out', $out, '--device', 'cuda')
& $py "$entry\run16.py" check @common
if ($LASTEXITCODE -ne 0) { throw 'check failed' }
$gate = Get-Content -Raw "$out\gate.json" | ConvertFrom-Json
if ($gate.status -ne 'GPU_PASS') { throw 'GPU preflight incomplete' }
& $py "$entry\run16.py" train @common --hours 7.25
if ($LASTEXITCODE -ne 0) { throw 'training interrupted' }
& $py "$entry\summary16.py" --out $out
if ($LASTEXITCODE -ne 0) { throw 'summary rejected' }
~~~

首次运行用新输出目录。已启动正式训练后只重跑相同的 train 和汇总命令。每个作业有自己的 checkpoint，进程中断时从最近的训练快照继续。时限在每个新作业前检查，当前作业可能超过时限。check 单独计时。禁止同一输出目录并发运行。输入、脚本、库、阶段文件或设备变化需重新检查。查看 gate.json 或 progress.json 里的具体原因，没有完成的任务必须标明。

若需要重新取得允许的研究输入，按 [资产许可和来源](../nsc13/assets/CREDITS.md) 处理。在独立数据目录运行 `python experiments/nsc13/assets/prepare.py SWAT WarriorGirl Beast FireDragon hero --out <目录>`，将其 ready 子目录传给 `--ready`。检查五份 GLB 的 SHA-256，不以低分辨率 Whirlwind 顶替 4K。不要发布模型、贴图或原始运行目录。

## 检查做了什么

1. `test16.py` 检查矩形贴图、正负平铺、镜像切线、歧义拒绝、按物理地址留出、符号条件下界、oct8、分配信号、颜色绝对误差以及缺段和破坏码流。历史代码中仍有断言，入口拒绝 Python -O。
2. `stage16.py` 对五件资产做原分辨率重烘焙。每张法线图先均匀抽 65,536 个候选地址，去重后保留可见的表面使用点。小保留片区必要时在面重心附近补样。记录 train / valid 的独立地址和使用点两种计数。全图重烘焙与训练走同一个原生匹配器。共享一张图的多个材质使用同一组物理地址。相同地址的所有使用点落入同一集合。留出只针对法线拟合采样，不代表整张贴图、几何或资产未被编码器看过。
3. `match16.py` 按原图元、索引连通域、未折叠 UV 瓦片和双向空间匹配分辨复用。保留拓扑可用面索引对应。无法配对、歧义和无效切线逐项计数。这里的切线由资产或仓库回退算法给出，不宣称 MikkTSpace 一致。镜像手性在匹配、网络和本轮 GLSL 中均取符号。高模和恢复网格按各自的 TBN 变换。
4. 本次工程筛查阈值为每个有纹素的图元匹配率至少 70%，两侧均有样本，每图至少 256 个训练使用点和 64 个验证使用点。这是修复过程中设定的技术下限，不能视为无偏采样证明。零像素例外只允许完整保留、投影面积小于一个像素且同槽其他部分有覆盖的图元。它们不贡献冲突统计，也没有被填成零误差。
5. 简化时完整保留不超过 1,600 面的小图元。消失的按精确位置连通的组件回填为独立原拓扑并计入基模。丢失超过 35% 面或待细分图元简化后仍超过 45% 时保留整件图元。位置量化为 Q16。必须报告实际基模、绘制面数以及码流字节。组件保护不能保证无破洞或逐面拓扑相同。
6. `common16.decode_surface` 除原有局部位移保护外，比较恢复网格与同拓扑平面基底。解码器用静止状态和包内动画时刻 0、0.25、0.50、0.75、1.00 限制有风险的位移。解码时间包含这项 CPU 工作。另测 0.65、0.85，任何翻面或退化面都使质量不通过。不可从三帧外推整个动画。
7. `bundle16.py` 将元数据、绑定、网格、网络或显式位移和材质写进一个文件。原拓扑对照必须含 oct8.seg。保留源色彩等非 normal 图，法线按真实 BC5 + zstd 编码。记录整包实际文件长度，内层数据不重复叠加。rolling.n16 是顺序复用的临时文件，保留每项 surface.n15、共享银行、单独帧段和文件摘要。必要时用同一 pack 函数重建，ZIP 时间戳可能变化。Beast 的 128² FNTC 是 3 步真实 BC7 + FP16 回归头的通路测试，禁止作为质量或体积基线。
8. `verify16.py` 在独立进程中从包读取，源资产只供参考和核查。GPU 检查对每个 C 另起无 GLB 参数的解码进程，比对解码位置哈希。对原拓扑和神经模型开关帧段或残差，要求成图发生改变。完整性证明不等于画质改善。
9. 显卡检查用原生贴图和 3840×2160 帧，固定相机、光照、GT 选定的 1024² ROI 及单独的 albedo 绝对误差。三个姿势各方向 100,000 点，按相同姿势下世界坐标包围盒归一化，取双向较差值。预检上限 P99 1,000 ppm、平均角误差 5°。严格档 P99 500 ppm、角误差小于 4°。另要求零丢件、零翻面、零退化、IoU ≥ 0.99、平均 PSNR ≥ 32 dB、最差帧 ≥ 28 dB、最差 ROI ≥ 28 dB（严格档 32 dB）、边缘相关 ≥ 0.9、锐度比在 0.9 到 1.1 内、albedo MAE ≤ 3。10% 基模为独立一栏。任一必要值缺失就拒绝判定。
10. 时间分拆为归档校验与解码、材质解码加上传、热态 PBR draw。只对最后一项做 GL 查询，预热 8 次再测 32 次。它不含蒙皮、IO、运行时细分、上传或读回。grid_B 和 PyTorch 峰值都不是整个引擎显存。当前几何保护开销较大，尚无移动端性能主张。

## 正式矩阵与报告

- 五个资产先测 full + oct8、direct25、disp8、同几何 rebake 四项。Whirlwind 另测相同面数上限的 uniform、conflict 和 signed。按图元从训练子集计算单位弦长平方误差，分配使用实际新增面数和指定的启发式排序。没有训练冲突数据就报错。该对照不能证明全局最优，也不代表等字节。旧的 std(UV)、错误字段和合并坐标系脚本不参与。
- 固定种子 17、43，每组 2,400 步，2,048 个训练地址，128² 残差网格。S 先训练几何再冻结训练材质，两阶段各 2,400 步。J 为联合，A 是 J 加冲突项，B 是 J 加切线符号条件，C 是 B 加共享冲突项，Cw 按符号分组计算冲突，stop 在 B 的外观到几何路径截断梯度。Cw 的目标与 C 口径不同，比较共同指标时用 conflict.csv 的同名单位弦长列。S 与 J 更新的分支次数相同，训练耗时可能不同。
- Whirlwind、SWAT、WarriorGirl 跑七组。Beast、FireDragon 的云端样本未测得多使用点冲突梯度，只跑 S、J、B。合计 54 个正式作业。程序如实记录硬件检查和质量是否达标，两者独立。即使预检几何不达标也允许开展研究性训练。每一项落盘、再解码、独立评价。summary16.py 排除未完成项，只对同资产同种子同采样集的已完成作业做差。metrics.csv 的 smoke_3_steps 只用于诊断。需要看实际字节差和画质变化，不能把每组都叫作等码率或胜出。
- 本轮没有集成 NVIDIA RTXNTC、移动设备、泛化到新资产的冻结权重或完整 PBR 变码率搜索。它验证给定材质后端上的几何、重烘焙和联合学习前提。要得出相对传统几何加 RTXNTC 的结论，仍需原生 SDK、同源完整材质、同预算和同画质曲线。

Linux CPU 可用 `python experiments/nsc16/run16.py check --device cpu --out <新目录> --ready <ready> --lib <libmeshoptimizer.so>` 复核。需要 EGL 和支持 GL 4.3 的软件或硬件实现。该命令按完整机位清单检查预览通路，返回 CPU_ONLY。图像输出受限于 384×256，贴图预览最长边 512，原分辨率重烘焙和按物理地址采样不受此上限影响。CPU 回执不能启动正式训练。
