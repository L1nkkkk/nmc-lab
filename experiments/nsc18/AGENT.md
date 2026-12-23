# NSC 18b 本机执行单

> **补跑 ff912ad6 的 210/285 结果时只执行 [RETRY.md](RETRY.md)。** 下文仅适用于从零开始的独立运行。

你只负责执行、监督、记录、复核并把可公开的测量记录 **push 到 GitHub**。Astra 负责分析、写报告和决定下一轮。不要写研究结论、筛选胜者、删掉负结果、改算法、调参、放宽门槛或另做实验。旧轮次 AGENT.md 中写报告、仅留本地等指令只适用于旧轮次。读本目录 README.md 和 profile.json 了解数据口径。

## 1. 固定来源与环境

- 在既有 L1nkkkk/nmc-lab 仓库核对 origin 读写 URL 和 Git 身份。fetch origin nsc18b-5060ti，把 FETCH_HEAD 与用户提供的完整 SHA 核对。用 git worktree add --detach 在短路径下新建独立工作树，进入其根目录。续跑用原工作树、原提交、原输出。不要清理或修改旧工作树。若已生成结果提交，直接核对远端或按第 4 节补推。
- 复用 Windows x64、RTX 5060 Ti 16 GB、NSC 17 跑通的 Python 环境和 meshoptimizer.dll。可在 C:\Users\Link\Dev\NSCLab 下的 nmc-lab-nsc17\runs\nsc17-kd-01、nmc-lab-nsc16-v2\runs\nsc16-local-03\environment.json、nmc-lab-nsc16\data\ready 和 NSC 13/14 工作树查找。优先用 Python 3.12 和 torch 2.9.1+cu128。使用 VS 2022 x64 开发者 PowerShell 并确保 cl 和 link 可用，或沿用已验证的 x64 g++。不要升级驱动或改变全局环境。
- 设置 PowerShell 变量 $py、$ready、$lib 为实际 python.exe、GLB 目录、meshoptimizer.dll 的绝对路径。$ready 包含 Beast.glb、Whirlwind-4K.glb、WarriorGirl.glb、FireDragon.glb、SWAT.glb，脚本核对 nsc13/assets/checked-binary.json。路径分散时可以在本轮忽略目录 runs/ready 内准备本地副本或硬链接。不要替换模型。输出盘建议预留至少 50 GiB，正式运行和独立复核都要有超过 24 GiB 可用空间。
- 本轮尽量独占 GPU，避免其他训练影响计时。不能为本任务结束用户的其他进程。在根目录依次运行下列命令。不得启用 Python -O。

~~~powershell
$ErrorActionPreference = 'Stop'
$out = Join-Path (Get-Location) 'runs\18b'
git status --short
nvidia-smi
& $py -c "import torch,igl,numpy,scipy,moderngl,PIL,ispc_texcomp,texture2ddecoder,zstandard; print(torch.__version__,torch.version.cuda,torch.cuda.get_device_name(0))"
if ($LASTEXITCODE -ne 0) { throw 'Check the previous NSC environment' }
& $py experiments/nsc18/contracts18.py
if ($LASTEXITCODE -ne 0) { throw 'Contract check failed' }
& $py experiments/nsc18/run18.py plan
if ($LASTEXITCODE -ne 0) { throw 'Plan failed' }
~~~

核对清单为 285 个步骤，其中 48 个 cage、117 个 render、8 个 residual。不要把步骤数当作神经网络训练次数。

## 2. 执行与监督

默认下载并校验 NVIDIA 官方 Windows 发布包，缓存于 runs/vendor18。若有相同版本完整安装，可把下面 $launch 中最后一个参数 '--fetch-ntc' 替换成两个参数 '--ntc', $ntc，$ntc 为 ntc-cli.exe 的绝对路径。不要用其他编码器代替 RTXNTC。

~~~powershell
$launch = @('experiments/nsc18/launch18.py','--ready',$ready,'--lib',$lib,'--out',$out,'--fetch-ntc')
& $py -u @launch --background
if ($LASTEXITCODE -ne 0) { throw 'Launch failed' }
~~~

- **持续监控到队列退出、复核和推送完成**。启动只返回 PID、日志和输出路径。不能启动后就交差。若不适合后台，去掉 --background，以长超时前台执行。只能开一份。查看 PID 及命令行、runs/logs18、$out 下 gate.json、progress.json、gpu.csv 和各任务的本地日志。GPU_PASS 仅证明设备预检通过。CPU 计算、4K 保存、读盘和 CLI 编码期间可长时间无步骤变动。
- 中断时先确认进程已结束，使用完全相同的命令和输出目录续跑。已完成任务与材质组按指纹核对后复用，中途未落盘的任务重跑。勿删除锁、改回执或覆盖已有输出。若代码、设备、依赖、输入或 CLI 指纹变化，先尝试恢复原环境。确需新运行则换全新 $out 并重新构建 $launch，保留旧记录。
- CLI 下载失败时先尝试缓存或本地同版 CLI。队列会将依赖失败的项标记 BLOCKED，其他项目照跑。若首轮已用 MISSING 写入指纹，且确实没有可用工具，续跑和复核时去掉 --fetch-ntc，保持 MISSING。恢复可用 CLI 后另起输出目录跑全量。不可伪造 NTC 数据。不能切到 CPU 作为正式结果。
- 失败时保留 error.json 与日志在本地。仅修复路径、进程中断、临时读写或工具可用性等环境问题。同指纹重试，确定性重复故障不无限重跑。质量低、翻面、指标未达标都属于有效测量，不准以此为由重训、删行或中止。

## 3. 复核

队列退出后用相同参数前台重验，确认核对文件的本次时间及身份一致。若发现回执损坏，先按第 2 节同目录续跑修复，再重新复核。

~~~powershell
& $py -u @launch --verify
$verificationCode = $LASTEXITCODE
if ($verificationCode -notin @(0,2)) { throw 'Verification failed' }
$g = Get-Content -Raw (Join-Path $out 'gate.json') | ConvertFrom-Json
$p = Get-Content -Raw (Join-Path $out 'progress.json') | ConvertFrom-Json
$v = Get-Content -Raw (Join-Path $out 'verified.json') | ConvertFrom-Json
if ($g.status -ne 'GPU_PASS' -or $v.planned -ne 285 -or $v.verified -ne $p.completed -or $g.identity -ne $v.identity) { throw 'Evidence mismatch' }
$p.jobs.psobject.Properties | Where-Object { $_.Value -ne 'DONE' } | Select-Object Name,Value
$v
~~~

## 4. 必须 push 测量记录

只在固定 SHA 的干净 detached 工作树执行。正常结束为 MEASURED、COMPLETE、285/285、退出码 0。若独立项目已跑完、重试后仍有技术性缺测且终态为 PARTIAL、退出码 2，则保留缺测并明确提交 PARTIAL。仍在运行、预检失败、没有可复核数据或证据不一致时禁止伪造完成状态。

~~~powershell
if ($verificationCode -eq 0 -and $p.status -eq 'MEASURED' -and $v.status -eq 'COMPLETE' -and $v.verified -eq 285) {
    & $py experiments/nsc18/publish18.py --out $out --push
} elseif ($verificationCode -eq 2 -and $p.status -eq 'PARTIAL' -and $v.status -eq 'PARTIAL' -and $v.verified -gt 0) {
    & $py experiments/nsc18/publish18.py --out $out --push --allow-partial
} else { throw 'Queue has no publishable terminal state' }
if ($LASTEXITCODE -ne 0) { throw 'Check publish output and Git state' }
~~~

发布器自动生成 docs/records/nsc18b/nsc18b-results-<UTC>/ 下的 CSV、JSON 和 SHA-256 清单，精确暂存，创建一次结果提交，推到 origin 的新分支 nsc18b-results-<UTC>，再用 ls-remote 校验 SHA。**不得只 commit 不 push。** 不向 main、脚本分支或旧结果分支写入。不用 git add .、force、reset 或清理工作树。不要上传模型、原图、裁图、码流、权重、缓存、运行目录、机器路径或原始日志。保留本地结果。

若已提交但远端推送中断，核对 HEAD 路径清单，按原输出 RETRY IF NEEDED 的完整命令重试同一分支。不要再运行发布器创建重复提交。用 git ls-remote --heads origin refs/heads/<结果分支> 核对远端与 git rev-parse HEAD 完全一致。若推送权限确实不足，保留本地提交并如实报告阻塞，不可称已推送。

## 5. 最后只回执行回执

仅回复 COMPLETE 或 PARTIAL、已复核数/285、FAILED 和 BLOCKED 数、结果分支、远端完整 SHA、GitHub 记录目录永久链接。若受阻，给出阻塞阶段、任务 ID、脱敏的首条错误和本地记录位置。不要给研究总结、性能解释、方案推荐或实验改动。
