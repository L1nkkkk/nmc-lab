# Windows 本机 Agent 执行单 · NSC 17 KD

请在 Windows、RTX 5060 Ti 16 GB 上完成整轮训练、蒸馏、评测、结果核对及中文汇报。先读本目录 README.md 和 profile.json。以本目录实际实现为准。PR #1 的 64 个候选是研究草案，正式入口只执行本轮队列。无需在预检与正式阶段之间等待回复。使用当前用户有权使用的本地资产。保留负结果。

## 找到原有环境

1. 在已有 L1nkkkk/nmc-lab 仓库确认 origin 和 git status。fetch origin nsc17-kd-5060ti 后对照用户提供的完整 SHA。在新的短路径下用 git worktree add --detach 创建独立工作树。如果已有这次运行，使用原工作树和原 SHA 续跑。不要覆盖、重置或清理旧实验。
2. 优先复用 NSC16 成功时的资源。在用户 Dev 目录的 NSCLab 项目中找 nmc-lab-nsc16-v2/runs/nsc16-local-03/environment.json。可从同级 nmc-lab-nsc16/data/ready 读取 Whirlwind-4K.glb，匹配 NSC13 的 checked-binary.json。正确文件长度 505609052 B，SHA-256 为 93e929d48e3274e5d4fd1450fd5399efb3be2c2260f293c42e53f46396c616c7。不要用另一个 Whirlwind.glb。
3. 复用 NSC14 的 Python 3.12.14、torch 2.9.1+cu128 和 NSC13 的 meshoptimizer.dll，核对上一轮 environment.json 的 library 哈希和包版本。使用 VS 2022 x64 开发者 PowerShell，确保 cl.exe 和链接器可用，或使用已验证的 x64 g++。检查 nvidia-smi、torch.cuda、CUDA 计算能力、磁盘。输出盘至少留 26 GiB，建议 40 GiB。不要升级现有环境或驱动。缺文件先检查其他已有工作树，不绕过资产哈希。
4. 进入新工作树根目录，用实际绝对路径设置 $py、$ready 和 $lib。$py 指向 python.exe，$ready 指向 GLB 所在目录，$lib 指向 DLL。先在 PowerShell 核对环境。

~~~powershell
& $py -c "import torch,igl,moderngl,numpy,scipy,ispc_texcomp,texture2ddecoder,zstandard,PIL; print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0))"
if ($LASTEXITCODE -ne 0) { throw 'Missing NSC dependencies' }
Get-FileHash -Algorithm SHA256 (Join-Path $ready 'Whirlwind-4K.glb')
Get-FileHash -Algorithm SHA256 $lib
Get-Command cl.exe, g++.exe -ErrorAction SilentlyContinue
~~~

## 一次启动

~~~powershell
$out = Join-Path (Get-Location) 'runs\nsc17-kd-01'
& .\experiments\nsc17\start17.ps1 -Python $py -Ready $ready -Meshopt $lib -RunDir $out -Background
~~~

- 本回合持续监控至完成。启动器返回 PID、标准输出和错误文件位置，启动成功不代表训练完成。首轮编译匹配器，建立两种真实拓扑，原生重烘焙、匹配及 4K 渲染期间 GPU 可以很空闲。监控对应 PID、runs/nsc17-logs、输出目录的 gate.json、progress.json、gpu.csv 和 jobs 下的曲线。不要为提高占用率并发开其他实验。主程序 all 只在同一配置的 GPU_PASS 后训练。
- 后台服务重启可能结束子进程。确认 PID 和命令行、日志更新及 GPU 情况，进程已消失才使用完全相同的命令和目录续跑。自动重验指纹，已完成作业复用，训练中断从最近持久化的模型、优化器和采样器状态继续。保留错误和历史日志。不要伪造或手改 gate、pilot、checkpoint、freeze 或分数。
- 若仅 CUDA Graph 捕获不兼容，先记录报错，确认旧进程退出，再用全新 $out 及 -Eager 跑预检和训练。模型、预算、质量协议保持不变。若环境缺失优先修正已装工具路径。正式运行不准切到 CPU。若出现重复性程序错误或全程无可用批量，请返回具体堆栈、错在哪个阶段、已完成数和最小复现。不要修改基准来通过检查。
- 若只能前台运行，去掉 -Background。若已有经过验证的 VS 开发环境但无法执行 ps1，直接执行下列等价命令。只选一个入口。

~~~powershell
& $py -u experiments/nsc17/run17.py all --device cuda --ready $ready --lib $lib --out $out
if ($LASTEXITCODE -ne 0) { throw 'Check logs and last_failure.json' }
~~~

## 完成后

核对 gate.status 为 GPU_PASS、progress.status 为 COMPLETED、freeze.json 和 summary.csv 对应的每一项均存在。继续用同一个 CUDA 环境执行以下独立检查。若失败，保留原始输出并注明复核未通过。

~~~powershell
& $py experiments/nsc17/tests/contracts.py --out $out --lib $lib --device cuda
if ($LASTEXITCODE -ne 0) { throw 'CUDA replay check failed' }
~~~

在输出目录生成中文 results-zh.md，并给用户摘要。

- 按种子对照 E1 / E0、同终点的传统重烘焙、E1uv、V1 / V0、KD2 / V1、KD3 / KD2、KD3 / V1 及 KD3 / KD1 验证集胜者。报告两种子的共同趋势和最差反例。KD1 只从 kd1_17.json、kd1_43.json 取胜者。时间差超过 10% 的比较注明未配平。另报教师导出、读取及整套实际墙钟时间。
- 每项列出真实面数、两个文件合计字节、最差盲测 ROI、最差双向 P99、轮廓、反照率误差、翻面退化、原地动画扫描、显存和绘制 p50/p95。检查直接简化、AR 和冻结拓扑来源。CUDA 计时、硬件利用率用本次实测，按训练与评估阶段拆开说明。输出样本每秒和实际 batch。不要拿显存占用百分比充当算力利用率。
- 从 reference 和 final 取统一坐标的 4K 原图、1024² ROI 和局部误差图，至少覆盖 macro、joint、最差盲测。保留 GT、R14、R15、R16、E1、V1、KD1 胜者、KD2、KD3。禁止更改裁切、锐化或单组调色。仅本地保存。质量未通过也完整报告。
- 原始 GLB、图片、模型、权重、运行目录和报告只留本机，不自动推送。将报告与原始 CSV 路径、GPU 读数、是否值得继续扩大教师模型、仍未验证的项目返回用户。
