# NSC 19 本机执行单

只执行、监督、记录、复核并 **push 到 GitHub**。Astra 根据公开记录再做研究总结。持续执行至核对远端分支和 SHA，不能只启动队列就交差。不改代码、配置、数据、门槛、机位或种子。不挑结果、不调参、不取消其他进程、不替用户写分析。旧实验执行单不适用。

## 1　建立独立环境

按用户提供的固定提交和分支，在已有 L1nkkkk/nmc-lab 的同级短路径建立干净 detached worktree。重启只能复用此次工作树、提交和输出目录。核对 Git origin 的读取与推送地址都指向 L1nkkkk/nmc-lab。不要更改原仓库分支、全局 Git、驱动或其他实验。先通读本目录 README.md 和 profile.json。

使用 Windows x64，RTX 5060 Ti 16 GB。复用已成功完成 NSC 18b 的 Python 3.12、CUDA PyTorch、meshoptimizer.dll 和 GLB。可以在 C:\Users\Link\Dev\NSCLab 下查看 nmc-lab-nsc18b 以及后续修复工作树 runs 的记录、nmc-lab-nsc17 和 nmc-lab-nsc16-v2。复用上次通过的 VS 2022 x64 developer shell，确保 cl、link 在 PATH 中，用于编译已有 match16.cpp。脚本不使用 ntc-cli、CUDA 扩展或额外的 ntc_learning 工作树。

在当前 PowerShell 中设置 $py、$lib、$ready 三个变量为已有环境的 python.exe、meshoptimizer.dll、五件 GLB 所在目录的绝对路径。目录内须有 Beast.glb、Whirlwind-4K.glb、FireDragon.glb、WarriorGirl.glb、SWAT.glb，程序核对 NSC 13 的 SHA-256。分散时在本轮 runs/ready 内准备已有文件的副本或硬链接。不要下载替代模型。在仓库根目录工作。建议至少 35 GiB 空间，用于参考帧、重烘焙、检查点和本地截图。确认当前用户拥有硬件 OpenGL 会话。

~~~powershell
$ErrorActionPreference = 'Stop'
$out = Join-Path (Get-Location) 'runs\19'
$env:PYTHONUTF8 = '1'
$env:PYTHONUNBUFFERED = '1'
git status --short
git rev-parse HEAD
nvidia-smi
& $py -c "import torch,igl,numpy,scipy,moderngl,PIL,ispc_texcomp,texture2ddecoder,zstandard,lz4.frame; print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0))"
if ($LASTEXITCODE -ne 0) { throw 'Resolve the NSC18b environment first' }
& $py experiments/nsc19/workflow_tests19.py
if ($LASTEXITCODE -ne 0) { throw 'Queue contracts failed' }
$plan = & $py experiments/nsc19/run19.py plan | ConvertFrom-Json
if ($LASTEXITCODE -ne 0 -or $plan.jobs -ne 59 -or $plan.pilot -ne 10 -or $plan.pairs -ne 11) { throw 'Plan mismatch' }
$run = @('experiments/nsc19/run19.py','--ready',$ready,'--lib',$lib,'--out',$out)
~~~

## 2　一次启动预检和正式队列

~~~powershell
& $py -u @run all --background
if ($LASTEXITCODE -ne 0) { throw 'Launch failed' }
~~~

如宿主销毁子进程树，可用已验证的独立 Windows 进程或去掉 --background 长超时前台执行同一命令，保留上述环境变量和工具链。不要并发开两份。后台启动返回的是进程号。盯住进程和文件，使用 5–10 分钟巡检，直到全部任务结束。

- 自动执行 CPU 几何准备、CUDA 合约、五资产参考、传统重烘焙、10 个短 CUDA 试验及解码检查。短测覆盖 Beast 的 B、BC、D、E、F、S、H 和 Whirlwind-4K 的 D、E、F。每个短测保留正式尺寸和编解码路径，减少步数、光线、机位与姿态。只有 gate.json 为 GPU_PASS 才会自动进入正式队列。短测不计入 59 项。
- 关注 runs/19 下的 queue.log、gate.json、progress.json、gpu.csv，各子目录中的 *.log、curve0.csv、fit.json、audit.json。active 字段给出当前工作。每个子任务结束时进度更新。实际训练在 CUDA 上，图像加载、编解码和部分检查使用 CPU，绘制使用硬件 OpenGL。看门狗不得只根据 GPU 短期负载或总计时结束任务。
- 先查进程、命令行和错误日志。仅处理环境路径、暂时性 I/O、工具链和意外中断。主进程消失时若还有同一任务子进程，等其退出再操作。确认没有同一输出目录的活动进程后，原命令原目录恢复。不要删锁、覆盖回执或加载外来的 .pt。阶段与训练按指纹和哈希复用，末尾回拟合中断从最后的浮点检查点重做。已完成但质量未达标的项是有效观测。
- 确定性预检失败、身份不一致或文件校验损坏要保留现场并回传准确错误。不能绕过 GPU_PASS 或修改门槛。个别正式项技术性失败时等所有独立项跑完。可解决的环境问题修复后同目录续跑。相同原因反复失败不要无限重试。

## 3　复核后必须 push

队列退出且 progress.json 的 status 为 COMPLETE 或 PARTIAL 后，运行独立复核。下面两段使用同一会话内的 $run 和 $out。

~~~powershell
& $py -u @run verify
$code = $LASTEXITCODE
if ($code -notin @(0,2)) { throw 'Verification failed' }
$g = Get-Content -Raw (Join-Path $out 'gate.json') | ConvertFrom-Json
$v = Get-Content -Raw (Join-Path $out 'verified.json') | ConvertFrom-Json
$p = Get-Content -Raw (Join-Path $out 'progress.json') | ConvertFrom-Json
if ($g.status -ne 'GPU_PASS' -or $g.identity -ne $v.identity -or $v.planned -ne 59 -or $p.completed -ne $v.verified -or $p.status -ne $v.status) { throw 'Evidence mismatch' }
$p.jobs.psobject.Properties | Where-Object { $_.Value -ne 'DONE' } | Select-Object Name,Value
$v
~~~

~~~powershell
if ($code -eq 0 -and $v.status -eq 'COMPLETE' -and $v.verified -eq 59) {
    & $py experiments/nsc19/publish19.py --out $out --push
} elseif ($code -eq 2 -and $v.status -eq 'PARTIAL' -and $v.verified -gt 0) {
    & $py experiments/nsc19/publish19.py --out $out --allow-partial --push
} else { throw 'Not publishable' }
if ($LASTEXITCODE -ne 0) { throw 'Inspect publisher output and retry the same publish command' }
~~~

发布器使用独立临时 Git 索引，在固定源码提交上创建 nsc19-results-<UTC>-<摘要> 分支，推送后精确核验该分支的 SHA。当前 worktree 的 HEAD 保持原始源码提交。记录在 docs/records/nsc19/<结果分支>/。网络中断时重试同一发布命令，凭本地 push 回执复用同一提交。禁止只 commit 不 push、git add .、force、切换 main 或向源分支写入。只允许发布器导出的 CSV、JSON。模型、权重、原始日志、截图、缓存、检查点和压缩流均留在本机。

## 4　最终答复

只回 COMPLETE 或 PARTIAL、已复核数/59、FAILED 和 BLOCKED 数量、结果分支名、完整远端 SHA、GitHub 记录目录永久链接。受阻时回报实际阶段、任务 ID、脱敏后的首条错误和本地记录路径。不要把 GPU_PASS 当作训练完成，不要提交研究判断。
