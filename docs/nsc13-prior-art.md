# NSC 13 先验研究与代码复用清单

遵循 `experiments/nsc13/NSC13-AGENT.md` §2，按候选路线与研究假设逐一列出最近已有方法、本机可直接复用的实现路径、NSC 13 改变的核心变量以及明确失败/停机判据。

| 路线 / 模块 | 最近已有方法 | 本机复用实现位置 | NSC 13 改变的变量与实验设计 | 明确失败 / 停机判据 |
|---|---|---|---|---|
| **A：硬件块压缩基线** | Intel ISPC `BC7` / `BC5` + `astcenc` + `meshoptimizer v1` | `C:/Users/Link/Dev/ntcLab/tools/astcenc/.../astcenc-avx2.exe`；`experiments/nsc13/.venv` (`ispc_texcomp==1.0.1`, `texture2ddecoder==1.0.6`) | 在真实 10 槽 `Whirlwind-4K` 与动画骨骼下按通道（sRGB Albedo / Linear ORM+AO 用 `BC7`，Normal XY 用 `BC5`）+ mipmap + zstd，并与离线 ASTC 对比 | 若某通道转换（如 DX->GL 法线、线性域过滤）导致切线空间误差或 alpha 边缘严重失真，立刻修复采样规则再重跑 |
| **B：强传统几何 + 独立 FNTC** | `FlexibleDecoderFNTCModel` (`B0` 双链 `1R+0.5R`, 8-bit QAT, ASTC/BC7 候选 + `solve_affine_decoder_lstsq` + FP16 头) 与 `TRAIN-008/009` | `experiments/nsc13/reference/paired/ntc_lab/models/fntc.py`, `codecs/astc_aware.py`; `C:/Users/Link/Dev/ntcLab/training/train009/` | 从 128² CPU 扩展至 RTX 5060 Ti CUDA 训练 `512²`–`4096²` 9+1 槽；桌面端实测 **BC7** 特征链采样与解压（同时列 ASTC `4x4..8x8`）；几何侧并列最强 `meshopt_v1`、`pos_dict` 与简洁 `Q16+zstd` | 若某槽无效透明区/空白 UV 导致误差失真，排除无效纹素并对透明/高光槽保真回退；若 BC7 重拟合后降噪不稳则固定 QAT 与回拟合步数 |
| **C：NSC 12 几何 + 同字节 FNTC** | NSC 12 `Path B (raw + mpara + planes + zstd)`、位置去重 `position_dict`、GPU 并行 `local_aabb_raw B=64` | `experiments/nsc12/nsc12_codecs.py`, `gpu_nsc12.py`; `experiments/nsc13/reference/NSC12-review/position_dict.py`, `guard.py` | 严格锁定与 B 完全相同的 FNTC 纹理字节（含 `Hologram` 与骨骼/动画字段），仅替换几何与翻面微修复包；另测 RTX 5060 Ti 端到端完整管线首帧延迟 | 若 C−B 整包差额无法由几何与容器字节精确解释，或引入新增翻面/蒙皮裂缝，先停并修正容器与索引契约 |
| **旧 D：顶点材质插值上限** | NSC 10 架构 D（顶点采样 + UV 线性烘回 + 渐进网格残差） | `experiments/nsc/src/learn.py` (`D` 函数), `format10.py` | **先做无量化浮点理论上限实测**：将 512²/1024²/2048²/4096² 原图以浮点采至 109,517 顶点并直接线性插值回 UV 逐槽评测 | 若即使无量化浮点插值，在 1024²–4096² 主槽上前景/有效纹素 PSNR 仍远低于 32 dB（受顶点密度的物理采样率瓶颈限制），立即停扩旧 D，保留负证据并转向保留 2D 细节的新联合架构 |
| **新 D-1：几何引导预算分配 (`GeoGuidedFNTC`)** | 基于图像局部 MSE 的位率分配 vs 几何感知分配 | 新建 `experiments/nsc13/joint_nsc.py` | 仅从**已解码绑定姿势网格**计算逐槽有效世界表面积/曲率/纹素拉伸率，联合分配各槽特征尺度与 BC7/ASTC 块大小 | 必须同预算胜过**仅看纹理误差**的独立分配器；若目录/分支开销抵消收益或只因整体下调某槽预算获益，报告归因失败 |
| **新 D-2：几何条件特征还原 (`GeoCondFNTC`)** | 解码期从网格局部几何信号补全纹理细节（减少低频特征通道或降维 `F1`） | 新建 `experiments/nsc13/joint_nsc.py` | 从解码网格栅格化 UV 空间确定性几何图 `G_uv`（面法线、曲率、伸展），搭配少通道/降分辨率特征平面重建 8 通道材质；设零条件、错位几何、同容量独立模型与线性回归对照 | 若消融中错位几何/去几何后分数相当，或增加额外显存/编译成本大于真实省流，记录失败并诚实退回 B/C |

## 历史参考边界（仅用于代码回归，不计入 NSC 13 实测结果）
- `paired` 历史记录（64²/128²）：5 件共同合格资产 N=233,081.5 B vs D=274,275 B（D 大 17.67%）；岩石 240 KB 档 N=238,269 B / 37.82 dB vs D=239,635 B / 36.54 dB。
- `NSC12-review` 教训：严禁仅凭桌面 CPU/llvmpipe 推测移动/真机帧耗时；必须用 `texture2ddecoder` / 原生 OpenGL BC7 实测解码后图像质量，并严守全网格 Q16、蒙皮多帧姿态、与源面法线翻面/退化检查。
