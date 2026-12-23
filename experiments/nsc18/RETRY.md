# NSC 18b · 补跑 RTXNTC 75 项

仅执行、监督、记录、复核和推送。Astra 负责分析。本单适用于结果 ff912ad6c1d46885e4fbb46e3b86ec06845762fe 的原始 runs/18b。不要重新执行旧 AGENT.md 的 285 项全新启动流程。不要改脚本、参数、资产、记录、门槛和远端已有分支。

## 准备

1. 在 L1nkkkk/nmc-lab 中 fetch origin nsc18b-ntc-repair-5060ti，核对用户提供的完整 SHA，用 git worktree add --detach 在新的短路径创建干净独立工作树。进入新工作树根目录。已启动过本次补跑则复用补跑工作树和输出路径，先核对 PID，禁止并发。旧工作树和旧输出保持原样。
2. 用上次的 Windows x64、RTX 5060 Ti 16 GB、Python、DLL、五资产和官方 CLI。沿用 $py、$ready、$lib 的绝对路径。若需找回路径，在旧工作树的本机启动记录或 NSC16/17 环境文件中查找。不要升级任何环境。不要移动原数据、删除失败记录或改旧目录。脚本对照先前发布的 210 项回执 SHA、依赖和输出文件，也核对设备、驱动、包版本、工具、协议、输入和非补丁代码。缺原始文件时先找原目录，不得用 GitHub 汇总表伪造或改写回执。
3. 输出盘建议 45 GiB 以上，运行与复核都要求空余大于 24 GiB。命令以 PowerShell 为例。旧路径存在变动时仅修正路径。必须用完整发行目录中的原 ntc-cli.exe，同包内有依赖文件。

~~~powershell
$ErrorActionPreference = 'Stop'
$old = 'C:\Users\Link\Dev\NSCLab\nmc-lab-nsc18b'
$prev = Join-Path $old 'runs\18b'
$ntc = Join-Path $old 'runs\vendor18\bin-1798033845731556700\bin\windows-x64\ntc-cli.exe'
$out = Join-Path (Get-Location) 'runs\18b-ntc'
if ((Get-FileHash -Algorithm SHA256 -LiteralPath $ntc).Hash -ne 'cb2353fc7e14a42d27399c700915d4cb303a2396ac90fdc800a5fd2d5cbfdb49') { throw 'Use the original official CLI' }
& $py experiments/nsc18/tests/test_repair.py
if ($LASTEXITCODE -ne 0) { throw 'Repair tests failed' }
& $py experiments/nsc18/contracts18.py
if ($LASTEXITCODE -ne 0) { throw 'Contract tests failed' }
$entry = @('experiments/nsc18/launch18.py','--lib',$lib,'--ready',$ready,'--ntc',$ntc,'--reuse',$prev,'--out',$out)
& $py -u @entry --check
if ($LASTEXITCODE -ne 0) { throw 'Stop at the failed preflight and inspect the new logs' }
$probe = @(Import-Csv -LiteralPath (Join-Path $out 'ntc-check\ntc_check.csv'))
if ($probe.Count -ne 10) { throw 'Missing real CLI channel observations' }
$probe
~~~

## 执行与监督

预检应输出 GPU_PASS 和 NTC_PASS，并实际训练、保存、重新解码一次 256² 校验样例。要求 10 行数值检查全部通过。若失败，核对原路径、哈希和新输出目录下 ntc-check 的 encode.log、decode.log、ntc_check.csv。只修复本机路径或环境可用性问题，仍失败则反馈第一条脱敏错误。不要跳过校验、降低精度或推另一份零增量结果。

~~~powershell
& $py -u @entry --background
if ($LASTEXITCODE -ne 0) { throw 'Launch failed' }
~~~

也可沿用已验证的 WMI 独立进程方式，执行上面的入口但去掉 --background。只选一种方式。记录 PID、日志和输出位置，持续监控到完成并推送。入口会重验旧目录并复用已通过的自检。原 210 项保持原回执，新数据包括 1 个自检、20 个材质库、54 个渲染对照。progress.json 按原 285 项清单计数，因此数字会跳跃。每材质库包含多个训练组，长时间停在一项时查看进程、gpu.csv 和组内日志。后台进程退出且确认无写入者后才可重启同一命令，已完成的组会逐项核验复用。不要为占满显卡并跑多份。

## 复核和推送

~~~powershell
& $py -u @entry --verify
$code = $LASTEXITCODE
if ($code -notin @(0,2)) { throw 'Verification failed' }
$p = Get-Content -Raw (Join-Path $out 'progress.json') | ConvertFrom-Json
$v = Get-Content -Raw (Join-Path $out 'verified.json') | ConvertFrom-Json
$g = Get-Content -Raw (Join-Path $out 'gate.json') | ConvertFrom-Json
if ($v.planned -ne 285 -or $v.verified -ne $p.completed -or $g.status -ne 'GPU_PASS' -or $v.identity -ne $g.identity) { throw 'Identity or count mismatch' }
$v
$p.jobs.psobject.Properties | Where-Object { $_.Value -ne 'DONE' } | Select-Object Name,Value
~~~

技术性缺测时先保留本地错误，在同配置下重试可恢复的问题、重新核验。其余独立项跑完后，仍有确定性缺测才允许提交有新增数据的 PARTIAL。画质低或出现翻面仍是完成的测量。禁止以质量为由删选记录。

~~~powershell
$publish = @('experiments/nsc18/publish18.py','--out',$out,'--reuse',$prev,'--push')
if ($code -eq 0 -and $v.status -eq 'COMPLETE' -and $p.status -eq 'MEASURED' -and $v.verified -eq 285) {
    & $py @publish
} elseif ($code -eq 2 -and $v.status -eq 'PARTIAL' -and $p.status -eq 'PARTIAL' -and $v.verified -gt 210) {
    & $py @publish --allow-partial
} else { throw 'No publishable terminal state' }
if ($LASTEXITCODE -ne 0) { throw 'Inspect push output and Git state' }
~~~

必须推送到独立 nsc18b-results-<UTC> 新分支。发布器会精确暂存、commit、push 并比对远端 SHA。若已提交但推送失败，按原输出 RETRY IF NEEDED 命令补推同一结果提交，核对 git ls-remote --heads origin refs/heads/<结果分支> 与 git rev-parse HEAD。不要重复创建提交。仅上传发布器导出的 CSV 和 JSON，禁止上传原图、截图、模型、日志、权重、码流、runs 及本机路径。禁用 git add .、force、reset。结果目录里的 jobs.csv 必须有 210 项 reused=1，保留 ntc_check.csv 和原始失败分支。

最终仅回传 COMPLETE 或 PARTIAL、复核数/285、新增数、FAILED/BLOCKED 数、结果分支、完整远端 SHA 与记录目录永久链接。若阻塞，回传任务 ID、脱敏首错及本机位置。不要写分析报告。
