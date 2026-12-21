# NSC 12 查重与先验技术综述（Prior Art）

> 创建时间：2026-12-22（UTC+8）  
> 目标：梳理 NSC 12 几何/索引/局部并行压缩与学习型熵编码/预测器所依赖的已有论文、标准与开源实现，明确可直接复用组件、公平基线与仍待回答的研究问题，避免重复造轮子。

---

## 1. 传统网格编码与 GPU 友好的块压缩

| 工作 / 仓库 | 核心机制与对应源码/规范 | 许可证 | 已解决的问题 | 本轮复用方式与待验证差异 |
|---|---|---|---|---|
| **meshoptimizer v0.25** (`zeux/meshoptimizer`) | 顶点编码器 `v0/v1`（16 元素字节组 1/2/4/8-bit + sentinel、byte/u16/xor 通道、level 0–3）；索引编码器 `v0/v1`（FIFO 顶点缓存 + 边表 + varint，**会循环旋转三角形起点**）；`spatialSortRemap`、`optimizeVertexCache`、`optimizeVertexFetch`、`buildMeshlets` | MIT（已随附 `experiments/nsc/vendor/meshoptimizer/`） | 极快（>1 GB/s SIMD）通用顶点/索引编解码；支持与外层 zlib/zstd 配合；提供实验性 Slang GPU meshlet 解码示例（`demo/meshletdec.slang`） | 已在 Windows 编译原生 `meshoptimizer.dll` 与 WSL2 `libmeshoptimizer.so`；直接作为同输入强对照及分簇器；**待验证**：`mpara` 预测 + SG/rANS 对比 `meshopt v1`（5 种顺序）在加入属性、索引和 GPU 解码后的真实净收益 |
| **EXT_meshopt_compression / KHR_meshopt_compression** | glTF 2.0 `bufferView` 级独立压缩（`TRIANGLES`、`INDICES`、`ATTRIBUTES`），面向流式与外层 gzip/zstd/Brotli 协同 | Khronos / MIT | 与资产结构正交，不破坏 primitive 语义或角属性契约 | 作为 glTF 整件资产传输包的公平传统基线口径 |
| **Google Draco** (`google/draco`) | Edgebreaker（CLERS 拓扑遍历）+ **Parallelogram / Multi-Parallelogram / Constrained Multi-Parallelogram (CMP)** 几何与 UV 预测 + ANS 熵编码 | Apache-2.0 | 跨接缝/折痕限制（CMP）避免属性或硬边外推过冲；高传输压缩率 | 复用其 parallelogram / multi-parallelogram 与 CMP（不跨高二面角/UV 接缝预测）机制；Draco 改变顶点/面序需额外逆映射，而我们的 `gate_f` 在保持原 `F` 等价前提下实现 **0 字节置换表** |
| **Towards Practical Meshlet Compression** (Kuth et al., VMV 2024 / CAG 2025, `Bloodwyn/compressed-meshlet-paper`) | MILP 最优广义三角带（GTS）索引压缩 + **Meshlet 局部包围盒量化与分块位打包**，在 Mesh Shader 内实时解压绘制 | 学术论文 / HLSL 开源参考 | GPU 实时解压 1,550 万三角形（RX 7900 XTX 上 ~0.59 ms），索引约 16:1，无跨 meshlet 数据依赖 | 复用其“Meshlet 局部 AABB 量化 + 块内全并行位解包”作为 RTX 5060 Ti **零依赖 GPU 基线**；同时实测其边界顶点重复（halo）在 Q16 下的真实存储代价 |
| **Progressive Meshes** (Hoppe, SIGGRAPH 1996) | 粗底网 $M_0$ + `ecol`/`vsplit` 逆变换流 + 基于邻域的几何预测残差 | 经典学术论文 | 连续 LOD 与渐进传输 | 借鉴局部顶点裂分/粗锚点细化思路，验证可截断 LOD 流与跨页裂缝控制 |
| **MPEG G-PCC** (ISO/IEC 23090-9) | 八叉树占用编码 + 预测树（Predictive Tree）空间预测 + 上下文自适应算术编码（CABAC） | ISO 标准 / TMC13 | 大规模点云/离散几何的空间预测树与局部上下文熵模型 | 借鉴“局部因果上下文 + 分桶/残差位宽上下文算术编码”思想，用于 NSC 12 的 N1 条件概率试验 |
| **DGF (Dense Geometry Format)** (AMD GPUOpen) & **Micro-Mesh / vk_tessellated_clusters** (NVIDIA) | DGF：64-tri/64-vert 块内定点量化网格与直接硬件/着色器解压；Micro-Mesh：底网格 + 位移方向 + 标量位移 | MIT / Apache-2.0 | 论文已给出重要反例（DGF 表 5 光追测试减少 L2 未命中但算力增加导致变慢）；提示带宽节省必须与解压耗时同台权衡 | 作为“算力换带宽”与显式标量位移的参考对照组 |

---

## 2. 神经几何/材质压缩与熵编码库

| 工作 / 工具 | 核心机制 | 许可证 / 状态 | 已解决的问题 | 本轮可验证问题 |
|---|---|---|---|---|
| **NGF (Neural Geometry Fields for Meshes)** (`iveevi/ngf`) | 四边形粗面片控制点插值 + 位置编码 + 3 层 64 宽 MLP 预测 3D 位移 | 学术开源 | 隐式细分表面细节；本地 `experiments/ngf-audit/` 已核对其文件/展开字节与 FP16 量化风险（极小三角形翻转） | 不直接用于任意非结构化三角网的 Q16 无损/同拓扑恢复；只作为参数化位移对比参考 |
| **FNTC / RTXNTC** (`JackFishxxx/NeuralTextureTraining`, `NVIDIA-RTX/RTXNTC`) | 局部特征网格 + 量化感知训练 + 轻量 MLP 按像素/采样点解码 PBR 纹理 | 开源研究 / NVIDIA SDK | 高倍压缩多通道 PBR 贴图且保持硬件/着色器采样友好 | **严格区分口径**：NTC 压缩纹理采样，不解决原始顶点位置、索引与拓扑保真；在 N4 整件资产中对比固定 ASTC/BC7 与纹理占比稀释效应 |
| **DJM (2026) / GATE (HPG 2025) / TexF (2026)** | DJM：映射约束下 1D 标量位移；GATE：三角形表面特征加速 AO 推理 | 学术预印本 / 论文 | 局部表面特征访问优于全局哈希网格 | 本轮重点看 **N1/N2/N3**：在 `mpara` 残差上，神经条件概率（rANS）或局部几何模型能否真正压低**真实文件字节** |
| **`constriction`** (`bamler-lab/constriction`) | Python/Rust 固定点 rANS（`AnsCoder`）与 Range Coder，支持 `Categorical` / `QuantizedGaussian` / `CustomModel` 精确 CDF | MIT / Apache-2.0 | 避免浮点概率在跨平台或自回归熵解码时产生四舍五入不一致 | 直接复用其精确固定点 rANS，验证 N1（学残差零值率/位宽桶/符号分布条件概率）的真实压缩与独立解码闭环 |

---

## 3. 本轮查重结论与避免重复造轮子的原则

1. **不重复实现通用压缩器与基础几何工具**：所有 LZ/熵编码直接调用 `zlib`、`zstandard`、`lz4`、`constriction`（rANS）；所有网格分簇与 cache/fetch 重排直接调用编译好的 `meshoptimizer v0.25`。
2. **明确区分“已知结论”与“待验证研究问题”**：
   - 已知：`raw` 序 5 模式分类器上限 <0.66%；FP32 轻量跨资产 MLP 修正器经 FP16 序列化后净增字节（负结果）；旧 `D/F` 0.022–0.239 ms 为展开输入耗时；`meshopt_encodeIndexBuffer` 会循环旋转三角形从而破坏未经规范化的 `gate_f`。
   - **待在 NSC 12 回答的核心空白**：
     1. 修正索引循环旋转契约后，**完整位置+索引+属性+材质**在 6–12 件未见资产上的净收益是多少？
     2. `gate_f + mpara` 的**全局串行依赖链**（794–3,877 层）在切断跨岛回退与限定页内深度 $L_{\max} \in \{2,4,8,16\}$ 后，损失多少压缩率、在 RTX 5060 Ti 上真实紧凑页 Compute 解码与绘制需要多少毫秒？
     3. 真正可落盘、独立解码的 **N1 条件概率熵编码（rANS）** 与 **N3 局部几何残差预测**，在扣除全部表/权重成本后能否击败 `meshoptimizer v1` 与“去掉学习模块并重新优化的传统方案”？
