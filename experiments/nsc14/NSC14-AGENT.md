# 本地 Agent 任务　NSC 14 联合训练与近景还原

你在我的 Windows 工作站上操作，显卡是 RTX 5060 Ti 16 GB。请实际执行训练、独立解码、渲染、计时、改进和复核。目标是从很小的基础网格和压缩特征恢复可绘制的近景几何与清晰材质。研究几何与材质是否值得共同学习。先给出可复核的结果，保留失败点。默认安排一次约 8 小时的实验，多轮按实测吞吐安排。没有要求自动上传，不使用 git push，不上传资产、权重、截图包和原始码流。

## 1　接手已有工程

仓库是 https://github.com/L1nkkkk/nmc-lab ，实验分支为 `nsc14-neural-lod`，基于 NSC 13 主线 e6dbcb1。优先复用已有 CUDA PyTorch、meshoptimizer.dll、nmc-lab、ntc_learning、原生 4K 母版和旧实验。读取适用的 AGENTS.md，检查 git status、分支、磁盘和显存。保护已有工作。若当前工作树已包含本版代码，可直接使用。否则从既有仓库取回分支，创建新 worktree，复用原数据路径。以下为 PowerShell 示例，按实机路径处理，任何 git 步骤失败就检查原因，避免重复创建。

```powershell
$repo = (git rev-parse --show-toplevel).Trim()
$ready = Join-Path $repo 'data\nsc13\ready'
$lib = Get-ChildItem (Join-Path $repo runs) -Recurse -Filter meshoptimizer.dll -ErrorAction SilentlyContinue | Sort-Object LastWriteTime -Descending | Select-Object -First 1 -ExpandProperty FullName
git fetch origin nsc14-neural-lod
$work = Join-Path (Split-Path $repo -Parent) ('nmc-nsc14-' + (Get-Date -Format yyyyMMdd-HHmmss))
git worktree add --detach $work FETCH_HEAD
Set-Location $work
git switch -c ('local/nsc14-' + (Get-Date -Format yyyyMMdd-HHmmss))
```

读 `experiments/nsc14/README.md`、profiles.json、train14.py、network14.py、codec14.py、gate14.py 和 NSC 13 报告。核对旧 D1/D2 的高模依赖、材质重复计费、蒙皮归一化、UV 接缝及色彩空间问题。查阅最接近的已有神经细分、位移微网格、压缩表面、可微渲染和 NTC 工作。列论文或实现链接、能复用的部分、本轮新变量。已有代码先跑通，检索与训练交错进行。不要整晚重写加载器和基线。

## 2　先验证，再启动正式训练

使用已有适配 Blackwell 的 CUDA 环境，确认 nvidia-smi、torch CUDA 实算及 OpenGL 渲染设备。仅补装缺失依赖，禁止为了安装依赖降级已有 CUDA torch。若 DLL 不含 meshopt_simplifyWithAttributes，运行 README 中的构建入口并更新路径。若缺资产，用原仓库的 experiments/nsc13/assets/prepare.py 分别准备 Beast、hero、FireDragon、SWAT、WarriorGirl，核对已存在文件及哈希。保留原作者与许可。

```powershell
python -c "import torch; print(torch.__version__,torch.version.cuda,torch.cuda.get_device_name(),(torch.ones(16,device='cuda')*2).sum())"
python experiments/nsc14/test14.py
$common = @('--ready', $ready, '--lib', $lib)
python experiments/nsc14/run14.py smoke @common
python experiments/nsc14/run14.py beast @common
python experiments/nsc14/run14.py pilot @common
python experiments/nsc14/run14.py hero @common
```

以上依次是验证、原生 1K Beast、同一 Whirlwind 母版降采样筛选、原生 4K 主实验。各命令跑完先读表再决定扩展。准备好 $lib 和 $ready 后再拼命令。检查每次退出码、日志、训练步数、GPU 利用率、分配峰值和剩余磁盘。预留时间给真正的 4K 近景对照。先估每 200 步耗时，必要时按 `--modes sep split2 stop joint` 优先跑齐主对照，coupled 与 balanced 再补。缩短时同步调整所有组，截断或未收敛点标注为预跑。OOM 优先减 batch、分片取样和烘焙，保持分辨率，记录总采样数。禁止用小图插值填充 4K。避免同卡并发抢显存。脚本没有自动断点续训，长跑前可在 runs 下追加可恢复的本地检查点，包含优化器、随机流、步数和配置哈希。

## 3　真正联合，几何必须能被单独验证

1. 先冻结原始预设。输出每件原模、码流基础网格、各 LOD 面数与顶点数、确实移动的新增点、基础面数比率、固定数据和可变数据字节。目标 6.25%，正式低模上限 10%。若某角色保缝简化失败，先报真实数量，再单列 permissive 及接缝代价。连接由细分产生，网络预测新点位移。原高模只允许监督和评测。禁止把原近景索引、顶点缓存、源法线或高模 UV 查询表作为隐形输入。
2. 比较 sep、split2、stop、joint、balanced、coupled，读取训练探针验证共享张量确实收到两种梯度。报告 paired seed 17 和复核 43。sep 与 joint 比头部容量，split2 与 joint 比相同低频原始字节，stop 与 joint 比反传，coupled 与 joint 比光照损失直接作用到几何头。额外做错位 UV 条件、低频置零、关闭几何并保持材质不变。共享空间如果损害任一任务，保留原表，再试共享低频加独立高频或只共享部分通道，计入全部新增参数。
3. flat、disp8、full 使用完全相同的 sep 材质。添加不需要网络的法线位移、PN 或其他几何预测作为强基线。如果 disp8 都未达到近景几何要求，优先修基础网格、投影对应关系、法线方向和 UV，再加网络容量。扩大基础面比 5%、6.25%、10% 并单列 12.5% 或 25% 诊断，比较时控制最终面数和显存。可试自适应细分和局部异常补丁。含高模补丁的是混合组，必须物理落盘、独立解码并计费。
4. 增加 NSC 13 最强传统量化网格 + FNTC、传统 LOD + 相同 FNTC、神经几何 + 相同 FNTC，以及原网格 + 原材质、低模恢复 + 原材质、原网格 + 解码材质。复用已验证的 FNTC 字节。用统一计费与相同渲染器重新比较。不要将本轮 full 称作 FNTC。所有方法都计入网络、特征、纹理、附加图、索引、UV、骨骼、权重、动画、容器、残差与回退。对辅助贴图另报统一重压后的敏感性，任何组都不能少算。固定 byte 档以真实文件长度配对，±1% 之外单列，质量匹配时比较最低字节，未通过质量门槛就没有合格节省率。

## 4　必须看清细节

先用原生贴图跑直通对照。Whirlwind 采用 Whirlwind-4K.glb 的 9 组 4096² 主材质，保留原全息罩。Beast 原图 1024²，17 槽只计一套。RGB 区分 sRGB 与线性，法线方向、粗糙度、金属度、透明和发光依资产定义。用 GPU 抓帧核对 mip、各向异性、曝光与材质倍率。发现自动 mip 或切线重算误差时补跑修正后的所有方法。

- 正式交付为固定机位 3840×2160 无损 PNG，每个机位配 1024×1024 原像素裁切，可 1∶1 原位切换、误差 ×4。原始图片逐张可打开。不要把整件资产缩在一张拼图里，也不要添加锐化滤镜。提供标清方法名、贴图原生分辨率、载入和绘制面数的本地 HTML。
- 首轮用 front_full、joint、macro、plate 和 Beast 的 hide、horn、fang。必须看几何灰模、纯底色、完整 PBR、原几何配解码底色、解码几何配原材质，以及同一材质关闭位移。给高光、刻线、划痕、关节和轮廓独立 ROI。默认固定 ROI 之外，加人工预注册细节框。空镜或被遮挡的镜头标无效，重新选择后对所有组一致重跑。最终另冻结未参与选型的视角、掠射光与动画片段。
- 执行 README 和 gate14.py 的全套筛选，按原配置永久保留失败行。额外报告线性底色、ΔE00、法线角误差、粗糙度和金属度分项、可见纹素区域和最差帧。梯度能量可能被噪声抬高，要结合梯度相关性和误差图。精细档可预注册局部 ≥ 32 dB、双向表面 P99 ≤ 500 ppm。全景平均不得掩盖局部失败。
- 查新增翻面、退化、错误焊接、裂缝、边界丢失、薄片和自交。记录保护前后和相对零位移的差异。位置按同姿势包围盒对角线归一。对 0.25、0.65、0.85 及至少 60 帧运动测 LBS、LOD 抖动和切换跳变。静态成功、动态失败分开报。近景不合格就注明具体差距。
- 若纹理不清晰，优先比较原网格 + 解码材质和解码网格 + 原材质。前者失败就加细节平面分辨率、法线独立残差或高频监督，复查量化前后。后者失败就修 UV 和几何对应，检查高频位移与法线贴图是否重复。若同一 UV 覆盖多个曲面，不允许让 0 号槽的几何信号替代其他部位。改进版与原始版都保留。

## 5　时间与交付

先用 Beast 与 Whirlwind 选型，再冻结超参数和预算规则，依次测 FireDragon、SWAT、WarriorGirl。单资产重训只说明架构可迁移，另设冻结解码器、仅优化特征或完全冻结实验来判断泛化。逐个验证独立读回和无源路径依赖。渲染器和所有源码按提交或文件哈希归档。

在 RTX 5060 Ti 上测 CUDA 前向、冷启动、IO、解压、拓扑生成、GPU 上传、位移、切线、蒙皮、烘焙、渲染、LOD 切换及峰值工作显存。脚本的 cuda_forward.csv 只覆盖热态 torch 前向。择优移植一条真实 Compute Shader 路径，区分按需解码、一次烘焙与每帧执行。报告 GPU 时间戳、p50/p95、缓存命中、驱动和分辨率，移动端缺真机就标未测。

交付中文报告、看图入口、实际结果 CSV、运行命令与复现清单。首页先放近景图和失败原因，然后给同质量最小文件、同字节最佳画质、速度和内存。明确联合训练是否有收益、网络是否改善真实几何、近景颜色和清晰度是否过关、相比传统 + FNTC 是否值得继续。保留负结果和不确定项。回报本机绝对路径，不公开原包和权重。
