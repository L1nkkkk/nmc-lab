# NSC 14 先验技术与查重清单（Prior Art & Variables）

依据 [`experiments/nsc14/NSC14-AGENT.md`](../experiments/nsc14/NSC14-AGENT.md) §1，梳理本轮 NSC 14 涉及神经细分、位移微网格、神经表面场、可微渲染代理与神经材质纹理压缩的已有论文与开源实现，明确可直接复用组件与本轮新增验证变量。

| 方向 | 代表性论文 / 开源实现 | 参考链接 | 可直接复用部分 | NSC 14 本轮新变量与严格检验边界 |
| :--- | :--- | :--- | :--- | :--- |
| **低模网格简化与保缝/保属性** | `meshoptimizer` (`meshopt_simplifyWithAttributes`, vertex/index codec v1) | [meshoptimizer](https://github.com/zeux/meshoptimizer) | 本机已有带 `meshopt_simplifyWithAttributes` 的 `meshoptimizer.dll`；`nsc12/mesh_ops.py`、`nsc13/geom_codecs.py` | 默认 6.25%（1/16 基准面比）带 UV 权重简化，`Q16` 位置+UV+蒙皮编码独立落盘后在其上执行 1:4 细分；验证哪些复杂资产会出现保缝失败（需 `--permissive`） |
| **神经细分表面（Neural Subdivision）** | Liu et al., *Neural Subdivision*, SIGGRAPH 2020 | [arXiv:2005.01819](https://arxiv.org/abs/2005.01819) | 固定 1:4 规则细分拓扑 + 局部邻域条件预测细化位移 | 从无纹理静态几何扩展到带蒙皮权重归并、UV 继承与低频特征网格的动态角色；对比无需网络的平面/法向位移基线 (`flat`, `disp8`) |
| **位移微网格（Displaced Micro-Mesh / DMM）与 NGF** | NVIDIA Micro-Mesh (.bary)；Sivaram et al., *Neural Geometry Fields for Meshes*, SIGGRAPH 2024 | [NVIDIA Micro-Mesh](https://developer.nvidia.com/rtx/ray-tracing/micro-mesh) · [NGF](https://neural-geometry-fields.github.io/) | 粗基网 + 细分尺度归一化的有界残差位移、局部边界/接缝锁定与防翻转阻尼 (`limit_motion`) | 以全高模最近点监督（仅训练期），禁止任何运行时高模查询；实测 8 位显式位移 `disp8` 与紧凑 MLP 位移在近景（LOD 2）及动画（0.25/0.65/0.85 + 60 帧）下的表面 P99 与无翻面能力 |
| **随机访问神经材质压缩（NTC / FNTC）** | Vaidyanathan et al., *NTC*, SIGGRAPH 2023；本仓库 NSC 13 独立 Dual-Chain FNTC | [NVIDIA NTC](https://research.nvidia.com/publication/2023-07_random-access-neural-compression-material-textures) · [`nsc13-report.md`](nsc13-report.md) | 2D 双尺度特征网格（`coarse` + 私有 `fine`）+ 有符号 8-bit STE 量化 + `zstd` 码流 + FP16 权重 | 本轮核心科学对照：测试 **`sep` vs `split2` vs `stop` vs `joint` vs `balanced` vs `coupled`**，严格核查共享低频张量是否收到双路梯度，并与同渲染器下的 **NSC 13 传统几何+FNTC / 传统 LOD+FNTC / 神经几何+FNTC** 对齐比较 |
| **可微表面光照耦合与 4K 近景感知筛选** | `train14.py` 双光漫反射可微代理 + `render14.py` 4K OpenGL 4.30 PBR/灰模/纯底色隔离渲染 | [`train14.py`](../experiments/nsc14/train14.py) · [`render14.py`](../experiments/nsc14/render14.py) | `pbr_renderer.py` Cook-Torrance + Clearcoat + Emissive + BLEND 着色器管线 | 在 3840×2160 无损像素下同时筛查前景 PSNR、轮廓 IoU、亮度梯度能量比、梯度相关性、线性底色偏差与多槽复用（如 `Beast` 17 槽共享 1 套图）问题 |

## 需继承与避坑的 NSC 13 已知结论（`nsc13-report.md`）
1. **旧 D1/D2 教训**：按槽位各自光栅化 `G_uv` 会在 **多槽共用一张贴图（如 `Beast` 17 槽）** 时破坏共享纹理，且运行期展开上传 `G_uv` 会严重膨胀显存；`nsc14` 中所有槽复用同一组 `reps` 时按 `(group, uv)` 采样且**禁止把 0 号槽几何塞入其他槽材质**。
2. **色彩与渲染一致性**：必须严格区分 sRGB Albedo 与线性 ORM/Normal；对透明/全息及辅助贴图按真实字节计费，不得漏算；在所有筛选未通过前不得宣称有效压缩率。
