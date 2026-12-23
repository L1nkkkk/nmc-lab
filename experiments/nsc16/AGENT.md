# 给 Windows 本地 Agent 的任务

请执行 L1nkkkk/nmc-lab 的 NSC 16 验证和训练。先完整读本文件、[README](README.md) 和 [云端证据](VALIDATION.md)。机器是 Windows + NVIDIA GeForce RTX 5060 Ti 16 GB。目标是确认改进后的对应、显式重烘焙、逐图元冲突分配和联合网络是否在真实解码和近景下有效。允许负结果，不允许改门槛、偷换数据或只选好看的视角。

## 接续被相机阻断的 nsc16-local-02

本次修复的协议为 `nsc16-views-v2`，详见[机位复核记录](CAMERAS.md)。保留上次的工作树、失败输出和包。读取[本地诊断](../../docs/nsc16-report.md)中的环境配置，使用新的隔离工作树。本地已有的 `nmc-lab-nsc16/data/ready` 才是校准过 4K 哈希的五件套。显式传 `--ready`，不要误用原仓库旧的 478,573,880 B 文件。沿用已验证的 NSC14 CUDA Python、VS 2022 x64 环境和 NSC13 meshoptimizer.dll。

若旧 `runs/nsc16-local-02/rolling.n16` 仍为 WarriorGirl 的 C 包，可先按 README 的单包命令，在新目录复核六个视角。不复用旧的 gate.json 或任何完成标志。无旧包也能直接执行 check。第一阶段和正式训练共用全新输出目录，优先使用 `runs/nsc16-local-03`，若已占用就选未使用的编号。只在 check 进程成功退出且这次回执为 GPU_PASS 后运行一次 7.25 小时的 train。无需等待人工确认。

WarriorGirl 现在单独评估正面全身、脸和肩甲、握剑手、腿甲、独立的 cover、背面。每个有参考的结果必须恰好包含这六项。不得把旧机位数据和本轮均值直接配对。核对同机位的 GT 裁切坐标一致。发生异常时留存对应的 view-diagnostics.json 和 decode.log。全帧和 ROI 必须同时有效。若图像可测但未达质量指标，保留质量失败项，按既定计划继续。原拓扑发片的最近面法线误差另列说明，不得擅自换成同面索引误差。

## 先隔离旧数据

- 新建独立 Git worktree，检出用户给的完整提交 SHA，运行 git rev-parse HEAD 和 git status --short 核验。不要重置、清理或覆盖旧工作区。记录 SHA 和实际命令，禁止升级或改写原有 CUDA 环境。优先复用 NSC 15、14 的 Python 和 meshoptimizer.dll，以及原始的五个已验证 GLB。不要运行 nsc15/ext、旧 night 脚本或旧简化器作为本轮入口。
- 找到旧仓库和 Python，使用已配置 x64 MSVC 的终端或已有 x64 g++，从新工作树根目录使用 README 的 PowerShell 命令。核对五份 GLB、库文件、GPU、驱动和剩余空间。优先复用已有资产。文件分散时可在新目录用本地副本或硬链接集中，用 --ready 显式指定，不动原始文件。缺少时只允许用仓库已有的公开准备脚本，检查授权和 SHA。Whirlwind-4K 必须匹配 hero。
- 若常用工具不可见，检查现有 venv、VS 开发者环境和本机驱动选择。运行查看 nvidia-smi 和 torch.cuda.get_device_properties(0)。不能使用 CPU 降级来启动正式任务。不要安装系统驱动、泄露环境变量或把模型发给外部服务。

## 第一阶段只执行 check

1. 使用全新输出目录，例如 runs/nsc16-local-03。运行 run16.py check --device cuda。检查退出码和 gate.json，只有 GPU_PASS 才能进入下一阶段。若失败，读对应的 stage.log、decode.log、contracts.log 或异常栈。在相同代码和相同参数下可修正路径或已有编译环境并重试。源文件、库、环境或输入变化时使用全新输出目录重新检查。禁止改动已固定的实验代码、放宽门槛、伪造回执或跳过失败项。确实无法继续就保存 BLOCKED 原因和最小复现并报告。
2. 记录 GPU 环境、五资产 38 组的覆盖率和实际面数。按物理地址检查 train 与 valid，单独列出 SWAT boots、WarriorGirl armor2 / glovs / Sting、Whirlwind Head / Cage 和 FireDragon 两个无纹素小件。不能把所有模型都描述为 6.25% 基模。不得把补样、未匹配点或零冲突资产包装成联合学习收益。
3. 核对两个 Beast FNTC 完整包可无源解码、神经残差和 oct8 开关改变像素。确认 PBR、颜色、翻面、P99、轮廓、锐度和最差 ROI 都有记录。GPU_PASS 只代表测量流程通过。逐模型列明质量未达标项。不得用三步 C 作为正式训练结果。FNTC 通路测试不能冒充 NVIDIA RTXNTC，不能据此宣布整体压缩获胜。

## 第二阶段在 GPU_PASS 后执行 train

使用完全相同的工作树、输出目录、库、Python 和五份 GLB。运行 run16.py train --device cuda --hours 7.25 并保留第一阶段的 --reuse 或 --ready 和 --lib 参数。单卡串行。预算在每个新作业前判断，允许当前任务完成。不要自动开第二个时段。中断后保留 checkpoint 和日志。严禁同时向同一目录写两个作业。

- 54 项正式队列由脚本生成。每项 2,400 步，S 分两个阶段，固定种子 17 和 43。每资产对比 full + oct8、direct25、disp8、独立 rebake，以及 S、J、B。对有共享冲突信号的 Whirlwind、SWAT、WarriorGirl 再看 A、C、Cw、stop。Whirlwind 另对比均匀、无符号、按符号冲突分配。切勿自行训练额外候选或删除失败记录。
- 运行 summary16.py --out <同一目录>。只对完成且相同资产、相同种子的成对任务比较。汇报已完成数、剩余清单和失败原因。检查未完成的作业绝不计为完成。若训练进程异常，先保存 progress.json 的原始状态，保留失败原因，再汇总已验收的配对。
- 为 Whirlwind 和 Beast 各选固定近景，给出 GT、直接简化、显式重烘焙、S、J、B 和已完成的 C。保留 4K 原图及完全相同坐标的 1024² ROI。另附最差近景、最差姿势和失败案例。按源数据许可仅在本地保存。禁止单独调曝光、色调映射、补锐或按候选重新选区。
- 将结果写在本地 runs 下的中文报告。给出实际整包 B、真实基模和绘制三角数、三姿势最差双向 P99、翻面和退化、albedo MAE、最差 ROI PSNR、IoU、边缘相关、锐度、热态 draw p50/p95 和完整加载分项。区分实际材质解码加上传与纯 GPU 绘制，不能称为移动端帧耗。只在两方案都过相同质量门槛时谈节省百分比。两种子仅作一致性检查。最后判断共享冲突项和切线手性各自的贡献、保护组件的代价及尚不能回答的问题。
- 保留所有本地输入、码流、权重、图像和回执。只向用户返回报告位置、指标摘要和待办。未得到本轮明确授权，不把结果、源码改动或资产推到外部。
