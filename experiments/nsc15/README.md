# NSC 15 · 几何与着色细节联合分配

完整任务见 [NSC15-AGENT.md](NSC15-AGENT.md)。先跑本目录的可执行主实验，再按任务书补强剩余对照。请把 CUDA 训练和实测留给本地 RTX 5060 Ti。当前分支没有上传正式训练结果。

## 在 Windows 上启动

在已有 nmc-lab 克隆中执行，选一个不存在的工作目录。已有 nsc15 工作树时先检查状态，保留本地修改，能快进时再快进。不要在旧目录中签出其他版本或清理旧 runs。下例把 NSC14 和 NSC13 的仓库根目录记为 $old14 和 $old13，按本机实际位置赋值。

~~~powershell
$old14 = (Get-Location).Path
$old13 = Join-Path (Split-Path $old14) 'nmc-lab'
git fetch origin nsc15-surface-allocation
git worktree add --detach ..\nmc-lab-nsc15 FETCH_HEAD
Set-Location ..\nmc-lab-nsc15
$e = (Resolve-Path .\experiments\nsc15).Path
$py = 'python'
& $py "$e\test15.py"
& $py "$e\run15.py" --profile smoke --reuse $old14 $old13 --out runs\nsc15-smoke --hours 0.16
Get-Content runs\nsc15-smoke\status.csv
& $py "$e\run15.py" --reuse $old14 $old13 --out runs\nsc15-night --hours 7.25
~~~

- 使用已有 NSC14 的 CUDA 版 Python 3.10+ 环境，建议 torch 2.6+。必要时把 $py 指向旧 venv 的 python.exe。需要 NumPy、Pillow、libigl、SciPy、moderngl、pandas、ispc_texcomp、texture2ddecoder、zstandard 及原仓库依赖。首次运行可从 x64 Native Tools for VS 开 PowerShell，让 cl 能编译重烘焙内核，或指定 CXX 为兼容的 g++。找不到编译器时其他分支仍会执行。保留足够主存和磁盘，建议至少 30 GB 空闲磁盘。不要同时跑两条 GPU 队列。
- `--reuse` 查找旧仓库的 data/nsc13/ready、runs/nsc*/bin 或 build 中的 meshoptimizer 动态库，以及 runs 下的正式 NSC14 权重。验证 machine.json 的实际路径。可显式传 `--ready D:\data\nsc13\ready --lib D:\bin\meshoptimizer.dll --runs14 D:\lab\runs`。如有同源且验证过的 .ns13，附 `--ns13 'Whirlwind-4K=D:\...\route.ns13' 'Beast=D:\...\base.ns13'`。NSC13 硬件纹理上传依赖原驱动路径，需另行对齐源哈希和变换。只用可信的本地库、权重和存档。
- 默认锁定两个开发资产的云端哈希，见 run15.py。不同版本请核对分辨率、材质和骨骼后用 `--allow-alternate-glb` 加**新目录**并单列。正式旧权重自动选同源 Beast 1024² 且至少 6000 步、Whirlwind-4K 4096² 且至少 24000 步。其他预算和 hi_mat 由 Agent 单列补测。缺旧存档依然执行主实验。
- smoke 在 Beast 上跑 2 组、3 步网络、640×360 和独立回读。两行 rendered 才算跑通。报错看 errors.log、对应的 train/replay/render.log 与 events.jsonl。修复工具或路径后重试。小测试的分数不进入正式表。无 CUDA 时仅做显式 `--profile smoke --device cpu`。默认不降级。
- `--plan-only --out runs\preview` 生成 preview.json，不需资产和 CUDA。`--only Whirlwind-4K-primary-J-17 Whirlwind-4K-primary-C-17 --skip-audit` 可单独重试。只做编码、解码和几何时用 `--no-render --skip-audit`，后续同目录去掉这两项可补图。`--report-only --out runs\nsc15-night` 可重建摘要。
- 同参数同输出目录可续跑。每个子进程单独记录耗时，到时终止当前子进程，保留已完成的阶段和检查点。训练每 250 步保存一次，S 的第一段若中断需重跑。写入输出目录下名为 STOP 的空文件可在两个阶段之间停止，续跑前移走该文件。空闲磁盘低于 8 GB 时停止派发，可配置 `--min-free-gb`。小时数按每次启动重新计时。若已占用部分夜间时间，调小参数给复核留 45 分钟。重复启动不允许并发写同一目录。源代码、平台、模型配置或批量改变时另开目录。退出码 0 只表示调度结束，检查 status.csv 和失败日志。
- 目录命名中的 primary、blind、quarter 等用于分组。参数和实际面数看 job.json 与 components.csv。采样覆盖、网格和计费明确后再跨组比较。

## 过夜次序与实验边界

默认 115 个候选。Whirlwind-4K 和 Beast 各 50 组，FireDragon、SWAT、WarriorGirl 各 5 组。时间上限优先，未到的任务标为 pending。若预计跑不完，优先保证两资产的第一组配对和复核。留出资产只按预先锁定配置跑。它们是同配方逐件重训的迁移检查，不能称为冻结权重泛化。

1. 复测 NSC14 的着色器、辅助图、法线帧、完整拓扑的 oct8 N 附加段，以及正式旧权重的几何和材质隔离画面。旧 shader14 的计时属于单独微基准，不能当作九组纹理同时驻留的时延。
2. 在同一基模和细分级别比较无额外位移、int8 XYZ、int8 标量法向、XYZ 加传统法线重烘焙和 BC5。primary 的 flat 表示零额外位移，仍用相同的折痕感知 PN 基底。纯线性基底消融见 flat-base 与 linear-nearest。默认保护不超过 512 面的完整图元，无法保证所有连通片都存活。UV 教师要求同图元、同索引连通片、未取模 UV 对应，冲突或无解时回退到该图元最近点。
3. S 冻结几何后训练材质，J 端到端求导，A 只加冲突项，B 只开手性条件，C 同时开启，Cw 再按手性分组。stop 截断外观梯度，shuffle 仅训练时打乱符号，评估时使用真实手性。主组种子 17、43，默认每头 2400 次更新、每步最多 2048 个物理地址、每法线图抽取 65536 个候选地址、残差网格 128²。S 分两段各 2400 步。统一修改 `--steps --batch --points --resolution` 时另开目录。另测 λ 0.03、0.1、0.3，0 由 J 和 B 给出。
4. 采样在未展开的物理法线图上按地址固定约 20% 验证集，在展开 UV 空间按图元与连通片找使用实例。同一 tile 内多义、手性不稳等情况拒收并报告覆盖。有效 TBN、随机视角下的 GGX 直射光是训练代理，缺少遮挡、透明及间接光。几何从位置、法向、允许半径、位置正弦余弦和已计费的逐顶点两通道 latent 预测标量或三维位移。支持折叠惩罚和解码保护，姿势下仍须检查翻面。
5. 传统重烘焙使用原生法线图与解码帧重投影，依赖单位 normalScale、方图、V 在 [0,1] 且边长不超过 4096。共享地址使用正半球内的合并方向，不能匹配处保留源法线。联合组从 BC5 回读值开始，加 4 通道 int8 低分辨率网格与 FP16 仿射头生成的 XY 修正。手性来自解码的切线帧，片元内计算 0.45 tanh(r.xy + w r.zw)。无条件组取 w=1。温态预展开为 RGBA32F 残差纹理，实测工作字节另列。这一轮主实验隔离几何和法线，其他材质保留源图字节。
6. 独立存档由 surface.n15 加 bank.txt 定位的 .textures 两部分组成，复制时两者都要保留。total_B 对每组全额收取共同纹理包一次，包含图像、骨骼、动画、基模、残差、权重和容器元信息。bank.txt 是本地定位信息。独立进程不读 GLB，检查纹理包 SHA、图像可解码与位置哈希。源图只用于训练和参考评估。重放示例如下。

~~~powershell
$d = 'runs\nsc15-night\cases\Whirlwind-4K-primary-C-17'
$b = Join-Path $d (Get-Content "$d\bank.txt" -Raw)
& $py "$e\trial15.py" --decode "$d\surface.n15" --bank $b --lib $lib --device cuda
~~~

## 明早先看

|文件|用途|
|---|---|
|index.html|本地离线切换原图与重建，空格切换，1:1 与 2×，固定 4 倍绝对 PBR 误差，原尺寸 PNG 链接|
|report.md、status.csv、failed_attempts.csv|实际已测和缺项。失败记录包含已成功重试的历史|
|summary.csv、pairs.csv|整包、基模面数、最终绘制面数、最坏方向误差、画质及右组减左组的同配置差值。pair_1pct 只检查字节与面数|
|views.csv、geometry.csv、components.csv、teacher.csv|原尺寸像素、三姿势双向各 10 万点、消失连通片、教师覆盖及限幅|
|coverage.csv、conflict.csv、gradients.csv|唯一和复用纹素、混合手性、负 Z、单位方向下界、正半球下界和按 w 条件化下界。平方弦长和角度分列。梯度为末层权重探针，冲突权重为零时仍列假设启用的梯度|
|warm_draw.csv|原图和候选的热态 OpenGL 时间查询，预热 8 次，默认 32 次采样，可用 --reps 修改。已上传顶点和索引，包含绘制与清屏，排除蒙皮、细分、上传和读回。请剔除软件渲染器与无效查询|

正式原生输出 3840×2160，按参考图冻结 1024² 近景框。检查 pbr、geo_only、material_pbr、off、color、clay。off 仅关闭预测位移，保留解析基底。几何和 PBR 初筛只用于排错。跨 LOD、时序、真实峰值显存、完整加载路径、专用辅助通道和质量门槛仍按任务书另验。

**交给本地 Agent 的扩展**　主队列没有自动实现新自适应拓扑、全套 FNTC 或官方 NTC 重新编码、动态 60 帧和完整运行时预算。请按任务书补充并分别标注完成度。测到两组相同源图加 BC5 的字节差，只能说明本实验的边际成本。若 45/64/92/176 MB 预算下没有同质量合格整包，写明无法计算节省率。不得把网格缩小倍数、生成面数或理论显存当作整包节省。
