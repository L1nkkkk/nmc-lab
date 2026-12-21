# 本地 Agent 执行任务

你在 Windows + NVIDIA 工作站上接手 NMC Lab 的 NSC 研究。预计显卡为 RTX 5060 Ti 16 GB。先读 experiments/nsc/README.md、protocol.md、config/experiment.json 和 config/selector.json。完成实验并用中文交付可复核结果。不要只写方案。

1. 记录当前 Git 提交、工作树状态、Windows、实际 CPU/GPU、显存、驱动、Python、uv、WSL2 和可用磁盘空间。可参考现有 ntc_learning 的环境记录，保持原 NTC 仓库、虚拟环境和系统 CUDA 不变。显卡如与预期不一致，以 nvidia-smi 和实际 CUDA、OpenGL 设备名为准，说明差异。避免同时运行竞争 GPU 的任务。
2. 在仓库根目录先运行 .\experiments\nsc\windows.ps1 -Mode native。确认 CUDA 真正在执行、模型按资产留一、81 份 NSC 11 码流全部 exact_q16。执行单元测试和 verify_selector.py。按每件资产、每种块长报告最佳固定模式、启发式、逐块穷举、MLP 双种子的真实文件字节、相对节省和 CPU 解码 P50/P95。保留负结果。
3. 如果交接包带有 gpu-inputs，立即用 -Mode gpu -GpuInputs 指定其绝对路径测 D、F 核函数。没有交接数据就使用下一步输出。确保实际 GL 设备为 NVIDIA。每个测试报告最大误差、每批次数、GPU 时间 P50/P95、输入输出字节、驱动和设备。禁止把 CUDA 是否可用等同于实际 Shader 跑在独显。无效时间要标注缺测。
4. 检查已有 WSL2，按 README 的顺序执行 -Mode smoke、-Mode review。没有 WSL2 或需要管理员更改时，保留已完成的 Windows 结果，说明具体阻塞和最小补救步骤，不要擅自更改驱动或重启。用 -SkipGpu 可把 WSL 复核与原生计时分开。逐项验证 run.json 数量、240 份可逆恢复、167 份独立解码和 24 对条件预测。对照 reference 解释偏差。资源允许时再执行 -Mode full，产出六架构重训、交互页和原始指标，说明是否跑完。
5. 分开回答还原是否安全、整件资产省多少、解码增加多少工作。用固定 ASTC 的 HL、HS、HG、HJ 对照 T，按同质量筛选。检查焊接前后薄片、BoomBox、Corset 的位置 P99、新增退化、自交和法线误差。交叉替换贴图只用于诊断，不能赋予虚构字节数。NSC 11 精确复现 Q16 位置只涉及位置流，不证明原始拓扑安全。
6. 确认穷举上界再投入研究。若现有候选仅能节省不到 1%，停止调同一个分类器。先查 meshoptimizer 顶点编码、Draco 预测、渐进网格及 GPU 友好的分块编码现有实现，列出可复用部分。选择一个不同的候选族做小规模可逆试验，例如利用已知连接的局部残差预测。对照相同拓扑可用信息的传统方法。真实打包并计入模式、目录、重排、例外与权重成本。只在穷举显示可观的空间后训练新的选择器。不得用保留视角反复调参。
7. 输出独立的 runs 目录，保留原始 CSV、JSON、真实码流、日志、环境及可复制命令。写中文 summary.md，列出成功与失败、每项验证的证据路径、桌面核函数与端到端性能的区别，以及下一轮优先级。未测移动 GPU 就明确写未测。不要提交下载资产、权重、密钥或本地运行结果。仅执行交接提示词已授权的首次 GitHub 发布，后续研究变动留在本地待审阅。
