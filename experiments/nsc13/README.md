# NSC 13 · 复杂游戏资产上的整包压缩

[完整 Agent 任务书](NSC13-AGENT.md) · [模型来源与许可](assets/CREDITS.md) · [模型统计](assets/checked.csv) · [NSC 12 复核](reference/NSC12-review/review.md) · [历史整包对照](reference/paired/README.md)

比较传统几何 + FNTC、NSC 12 几何 + 同一份 FNTC 和联合神经表面压缩。保持几何、材质、动画和渲染质量要求一致，计算整件资产的实际文件字节与 GPU 代价。这里提供任务、输入工具和旧实验参考。NSC 13 候选实现、训练、解码与真机计时由本地 Agent 继续完成。

## 本地 Agent 入口

在仓库根目录使用 Windows PowerShell 和 Python 3.11 或 3.12。以下两项检查可离线运行，仅依赖标准库。

```powershell
python experiments/nsc13/verify_handoff.py
python experiments/nsc13/assets/prepare.py list
```

把这段交给本地 Agent 即可。

> 完整阅读 experiments/nsc13/NSC13-AGENT.md，按约 8 小时的研究任务直接执行。先校验交接文件，再复用本机的 nmc-lab、ntc_learning 和 RTX 5060 Ti 16 GB 环境。优先获得 Whirlwind 整件资产的 B 对 D 同质量比较和真实 GPU 时延。记录实际文件、失败与未测项，输出中文报告。保护已有工作，不自动推送。

## 准备 4K 主模型

有 Pillow 10 或更新版本时直接执行 `python experiments/nsc13/assets/prepare.py hero`。如需独立环境，可在仓库根目录运行以下命令。这个轻量环境只负责模型准备，训练沿用本机 CUDA 环境。

```powershell
py -3 -m venv experiments/nsc13/assets/.venv
$prep = ".\experiments\nsc13\assets\.venv\Scripts\python.exe"
& $prep -m pip install "Pillow>=10"
& $prep experiments/nsc13/assets/prepare.py hero
```

首次下载约 464 MB，构建建议至少预留 3 GB。默认输出为 `data/nsc13/ready/Whirlwind-4K.glb`。下载脚本核对上游文件长度与 SHA-256。已有模型缓存可用 `--out` 指定。若 4K 纹理源暂时不可用，先运行 `python experiments/nsc13/assets/prepare.py Whirlwind` 获取 1K 调试版。正式分辨率对照从同一份 4K 母版生成。其他角色见 [资产说明](assets/README.md)。

## 可选的历史复核

`python experiments/nsc13/stage_reference.py` 复用仓库已有的 NSC 10 和 meshoptimizer 源码，将两组历史实验复制到全新的 `runs/nsc13-reference/`。默认离线，不覆盖旧目录，另选位置可用 `--out`。需要重训历史岩石样例时在首次准备副本时追加 `--inputs`，详见 [复核说明](reference/paired/README.md)。

Git 仅保存代码、来源、统计和历史 CSV。原始模型、贴图包、训练权重与二进制码流在本地生成或复用。新实验产物放在 `runs/nsc13-<UTC>/`，勿覆盖参考表。历史记录不计作 NSC 13 的实测结果。
