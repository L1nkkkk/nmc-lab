# 实时 Mesh 压缩的推理成本

2026 年 12 月 18 日　｜　桌面 GPU · 静态三角网格 · Vulkan 光栅化

## 1　实时 Mesh 压缩的推理成本

我们要验证的是，在相同可见精度下，能否让高模少占显存，并把每帧新增的 GPU 时间控制在项目预算内。先以静态不透明网格、桌面 Vulkan 光栅化和 RTX 5060 Ti 为目标。

### 先决定解码发生在哪一步

| 路径 | 执行频率 | 首要指标 | 适用条件 |
| --- | --- | --- | --- |
| 加载时解码 | 每个资产或流入页一次 | 首帧等待、峰值内存 | 只需缩小下载量，或解码结果能长期复用 |
| 按需解码并缓存 | 仅为新可见或升档的块执行 | 缺页成本、命中率、P95 | 相机连续移动，多帧与多次绘制复用几何 |
| 绘制时直接解码 | 每次绘制可见块时执行 | 新增 GPU 毫秒、常驻字节 | 显存紧张，解码足够轻且能先剔除 |

### 一套网络，细分密度决定了调用次数

- 8 × 8 采样　2.5 ms
- 15 × 15 采样　8.5 ms
- 22 × 22 采样　15.0 ms
- 29 × 29 采样　32.0 ms

NGF 补充材料图 2，同为 1,000 个面片。这里测量的是示例渲染器完整帧时间，包含几何生成和基础着色。补充材料未单列显卡型号。

**最值得先试的是按可见性解码。** 先剔除并确定细分级别，再比较三种实现：显式量化位移、轻量神经位移、按需展开后缓存。三者共用同一组面片、相机与着色，才能看清算力换带宽是否划算。

60 FPS 的整帧预算约为 16.67 ms，120 FPS 约为 8.33 ms。假设几何原来用 1.2 ms，替换后用 1.5 ms，其他阶段不变时真正需要权衡的是新增的 0.3 ms。这只是预算示例。

> **第一项决策**　先用显式位移测出可用时间。若网络在相同字节下没有改善轮廓或法线，就保留离线学习，把运行时改成查表。几何与材质共享特征留到单独测试，避免同时改变两个瓶颈。

证据分为论文数据、代码推算和本次 CPU 检查。文中没有 RTX 5060 Ti 实测成绩，也没有把其他 GPU 的帧率换算成目标卡耗时。

资料　[NGF 主文 §4.4](https://cseweb.ucsd.edu/~ravir/venkatsig.pdf#page=8) · [NGF 补充图 2](https://cseweb.ucsd.edu/~ravir/venkatsig_supp.pdf#page=2) · [Nanite 两种表示](https://advances.realtimerendering.com/s2021/Karis_Nanite_SIGGRAPH_Advances_2021_final.pdf#page=129) · [NVIDIA 连续 LOD](https://github.com/nvpro-samples/vk_lod_clusters) · [项目背景](https://github.com/L1nkkkk/ntc_learning/blob/pc/pc/README.md)

---

## 2　NGF 的毫秒数分别测了什么

Neural Geometry Fields for Meshes 将表面分成四边形面片。对每个细分点，插值四个控制顶点的位置和特征，拼接位置编码，再用 MLP 预测三维位移。它提供了可直接研究的 Vulkan 实现。

### 先分清三种计时范围

| 来源与条件 | 报告值 | 能回答的问题 |
| --- | --- | --- |
| 正文表 3 · RTX 2080 Ti / PyTorch，1,000 面片 | k = 4 / 8 / 16 → 0.51 / 1.97 / 8.14 ms | 从表示提取网格的 GPU 时间。还没有计入游戏渲染。 |
| 补充图 2 · Vulkan / 1,000 面片 | k = 8 / 15 / 22 / 29 → 2.5 / 8.5 / 15 / 32 ms | 完整示例帧。不同配置间可观察细分成本，不能和正文相减。 |
| 官方 README · 1K 面片 / RTX 4090 / 3060 Mobile | 0.8 / 4.0 ms，示例帧时间 | 未给出完整测试设置。公开示例的 UI 读取 ImGui 帧率，不能据此推断独立着色器耗时。 |

k 为每个方向的采样点数。示例程序的默认值为 k = 15，窗口初始为 1920 × 1080。README 没有确认跑分采用这些默认值。

### 按公开着色器重算一次

正文第 6 页的配置写了两个 64 宽隐藏层。公开的 Python、GLSL 和五个二进制样例均有三个隐藏层。对 F = 20，每点附加 8 级正余弦位置编码，共 48 维。下表采用公开实现，假设所有面片都通过剔除。

| 每 1,000 个面片 | k = 8 | k = 15 |
| --- | ---: | ---: |
| 理论网格点数 / 输出三角形 | 64,000 / 98,000 | 225,000 / 392,000 |
| 工作组数 / 网络求值次数 | 1,000 / 64,000 | 4,000 / 256,000 |
| 全连接乘加总数 | 0.815 G MAC | 3.260 G MAC |

每个 8 × 8 工作组覆盖 7 × 7 个网格单元。k = 15 时四组在边界重复求值，单面片 225 个位置需要 256 次网络计算，多出 13.8%。

若目标是让 1,000 个面片在 k = 15 时用 1 ms 完成网络计算，按上述执行次数至少需要 2.56 亿次求值/秒，等效 3.26 万亿次乘加/秒。这是吞吐需求，未包含网络之外的工作。

> **单点成本**　68 × 64 + 2 × 64² + 64 × 3 = 12,736 MAC。另有位置编码、访存、同步、法线和光栅化。着色器第一层还会反复写共享内存并同步。目标卡上的瓶颈需要性能计数器确认。

资料　[NGF 正文 §3 与表 3](https://cseweb.ucsd.edu/~ravir/venkatsig.pdf#page=6) · [补充图 1/2](https://cseweb.ucsd.edu/~ravir/venkatsig_supp.pdf) · [作者跑分](https://github.com/iveevi/ngf/blob/1cfe0b8a8f2381b65d7ee354337e1b38d6a982dc/README.md#rasterization) · [网络定义](https://github.com/iveevi/ngf/blob/1cfe0b8a8f2381b65d7ee354337e1b38d6a982dc/source/ngf.py#L12-L55) · [Task Shader](https://github.com/iveevi/ngf/blob/1cfe0b8a8f2381b65d7ee354337e1b38d6a982dc/rasterizer/shaders/ngf.task) · [Mesh Shader](https://github.com/iveevi/ngf/blob/1cfe0b8a8f2381b65d7ee354337e1b38d6a982dc/rasterizer/shaders/ngf.mesh) · [UI 计时](https://github.com/iveevi/ngf/blob/1cfe0b8a8f2381b65d7ee354337e1b38d6a982dc/rasterizer/main.cpp#L38-L80)

---

## 3　哪些结果可以借鉴到实时推理

判断一篇论文能否用于逐帧绘制，先看它能不能独立解码一个可见块，再看计时是否包含熵解码、建网格、写回和绘制。下列数据保留各自的实验条件。

### 完整资产解码主要影响加载和流送

| 研究 | 公开计时 | 方法与适用范围 |
| --- | --- | --- |
| QNDF · 2025，表 6 | GTX 1080 Ti，270 / 800 ms | Ganesha 输入 210 万三角形。粗网格细分 2 / 3 次后求位移。输出密度不同。 |
| Hierarchical Neural Surfaces · 2025，表 II | RTX 2070，230 至 440 ms | 两级网络重建球面参数化网格。使用 8 级二十面体球模板，能扩展到纹理，实验限于零亏格。 |
| NeCGS · ICCV 2025，表 1 | RTX 3090 平台，98.95 ms / 模型 | 共享网络压缩一组资产。计时为单个模型的整体解压，不能用来估计局部查询。 |
| OctMesh · 2026 预印本表 IV | 双 RTX 5090 D 服务器，1.579 s / 帧 | 八叉树无损压缩量化后的几何与连接。288 个网格帧平均，排除面选择。这里一帧是一份动态网格。 |

### 更接近我们的问题：能否简化每一次求值

**DJM（2026 预印本）** 通过约束映射失真改变底网格及位移方向，把三维位移简化为沿插值方向的一维标量。其表 2 的 20 个流形模型上，Chamfer 从对照 NGF 的 0.609 降至 0.252（均乘 10⁻³）。两组的底网格和网络配置都不同，未证明更快。

**RTF2Mesh（TVCG 2026）与 SIR-SNC（ICLR 2026）** 分别用带特征的点和稀疏距离场减少显式表面数据。前者重建基面后再预测位移，后者需要恢复稀疏表面。这里依据摘要和可用实现分类，暂不作帧时间判断。

**Neural Geometry Images with OT（2025 预印本）** 用一次超分辨推理生成几何图，再通过 mip 层级取样。可借鉴其缓存思路，代价是展开后的纹理、层级和接缝处理。

> **筛选结论**　完整解压适合做冷加载对照。对逐帧路线，NGF 的面片求值和 DJM 约束下的标量位移更有可比性。仍要用相同输出密度、相同相机补齐 GPU 测试。

资料　[QNDF 表 6](https://arxiv.org/pdf/2504.01027#page=9) · [分层曲面表 II](https://arxiv.org/pdf/2512.15985#page=4) · [NeCGS 表 1](https://openaccess.thecvf.com/content/ICCV2025/papers/Ren_Neural_Compression_for_3D_Geometry_Sets_ICCV_2025_paper.pdf#page=7) · [OctMesh 表 IV](https://arxiv.org/pdf/2610.04281#page=12) · [DJM 表 2](https://arxiv.org/pdf/2606.22880#page=8) · [RTF2Mesh 摘要](https://pubmed.ncbi.nlm.nih.gov/42340894/) · [SIR-SNC](https://openreview.net/forum?id=AzsN1qdLwv) · [开源实现](https://github.com/yydlmzyz1/SIR-SNC) · [几何图与 OT](https://arxiv.org/pdf/2511.18679)

---

## 4　先和同一条渲染管线比较

一个新方案可能胜过普通顶点管线，却慢于用相同剔除策略的基础 Mesh Shader。任何“压缩后更快”的结论，都要把管线变化和解码开销拆开。

### 传统方法已能在 GPU 上直接解压

**Kuth 等，Towards Practical Meshlet Compression（VMV 2024）。** 用广义三角带压缩局部索引，用定点量化保持边界一致。Rock 的 1,550 万三角形在 RX 7900 XTX 上解压并绘制约 0.59 ms。测试为 Direct3D 12、500 × 500、贴图与 Phong 着色，突出几何阶段。

| Rock · 表 2，单位 MiB | 索引 | 块信息 | 顶点 | 合计 |
| --- | ---: | ---: | ---: | ---: |
| 原始顶点管线 | 178 | – | 239 | 417 |
| 基础 Mesh Shader | 44.5 | 2.01 | 295 | 341.51 |
| GTS-Reuse + 16 位属性 | 11.0 | 2.01 | 154 | 167.01 |

基于论文已舍入数据求和。只看索引是约 16 倍，全部所列缓冲约 2.50 倍。0.59 ms 对应论文的 GTS 测试，不能将它与最小字节配置拼成同一次测量。作者在 GPUOpen 指出，给基础 Mesh Shader 加解压通常会降速。

### 不同工作安排解码的位置

**Nanite（SIGGRAPH 2021）** 把磁盘编码和显存内随机访问格式分开。约 5 bit/三角形的索引方案支持常数时间访问，仍因解码慢而放到流入转码阶段。NVIDIA 的 vk_lod_clusters 示例也在上传前由 CPU 解压组数据。

**meshoptimizer** 支持逐 meshlet 组织顶点引用与局部索引，附带 Slang 解码示例。直接用它验证批量解压与写回，再用 Kuth 的着色器验证绘制时解码，两者需分列时间。

**Micro-Mesh Construction（2023）** 将底网格与方向、标量位移分开存储。可用 NVIDIA 的 vk_tessellated_clusters 复现动态细分与位移对照。旧 DMM Toolkit 已归档，首轮无需依赖已撤下的专用 Vulkan 扩展。

> **反例　／　少读内存仍可能更慢**　DGF 表 5 的 RX 7900 XT 软件光追测试中，Crytek Sponza 的 L2 未命中从 5,600 万降至 3,500 万，遍历耗时却从 14.30 增至 34.09 ms。1080p、3 spp、最多 3 次反弹。这一结果只说明解析和计算代价可能抵消带宽收益。

资料　[Kuth 论文与表 2](https://arxiv.org/pdf/2404.06359#page=7) · [GPUOpen 解读](https://gpuopen.com/learn/mesh_shaders/mesh_shaders-meshlet_compression) · [HLSL 代码](https://github.com/Bloodwyn/compressed-meshlet-paper) · [2025 后续论文](https://doi.org/10.1016/j.cag.2025.104292) · [Nanite 第 143 页](https://advances.realtimerendering.com/s2021/Karis_Nanite_SIGGRAPH_Advances_2021_final.pdf#page=143) · [NVIDIA LOD](https://github.com/nvpro-samples/vk_lod_clusters) · [微网格论文](https://research.nvidia.com/publication/2023-08_micro-mesh-construction) · [细分示例](https://github.com/nvpro-samples/vk_tessellated_clusters) · [DMM 状态](https://github.com/NVIDIAGameWorks/Displacement-MicroMap-Toolkit) · [DGF 表 5](https://gpuopen.com/download/publications/DGF.pdf#page=12) · [DGF SDK](https://github.com/GPUOpen-LibrariesAndSDKs/DGF-SDK) · [meshoptimizer](https://github.com/zeux/meshoptimizer)

---

## 5　文件体积会低估 NGF 的运行时占用

读取官方提交 1cfe0b8 的五份模型，逐个核对 Git 对象哈希。文件按控制顶点存储特征，示例加载器把四角特征展开成每面片 F 个 RGBA32F 纹素。以下是数据内容字节，未计驱动对齐、分配粒度与临时缓冲。

### 只改变特征布局，网络和控制点不变

| 模型 | 文件 B | 原布局 B | 共享 FP32 | 共享 FP16 | 共享 U8 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Armadillo | 321,968 | 931,760 | 331,920 | 231,840 | 181,960 |
| Buddha | 158,848 | 403,232 | 162,752 | 123,152 | 103,512 |
| Dragon | 158,460 | 400,832 | 162,352 | 122,872 | 103,292 |
| Ganesha | 159,232 | 403,632 | 163,152 | 123,392 | 103,672 |
| Nefertiti | 159,968 | 403,760 | 163,920 | 123,840 | 103,960 |

设面片数 P、控制点数 V，F = 20。固定内容为 16(P+V) + 51,728 B。原特征占 16PF B，共享 FP32 占 4VF B，FP16 占 2VF B，U8 占 VF + 8F B。后者为每通道另存 FP32 的起点和步长。

共享 FP16 让五个样例的逻辑字节数比示例布局少 **69.3% 至 75.1%**。其中大部分收益来自去重。按顶点间接读取可能降低缓存局部性，仍需和展开 FP16 放在同一次 GPU 测试中比较。

### 量化代价，固定 k = 15

| 模型 | FP16 位置 | U8 位置 | FP16 法线 | U8 法线 |
| --- | ---: | ---: | ---: | ---: |
| Armadillo | 1.43 | 58.15 | 0.045° | 1.842° |
| Buddha | 3.08 | 120.99 | 0.071° | 2.849° |
| Dragon | 4.81 | 191.69 | 0.104° | 4.112° |
| Ganesha | 3.85 | 156.44 | 0.074° | 2.885° |
| Nefertiti | 1.87 | 68.76 | 0.066° | 2.574° |

逐模型 P99。位置单位为 FP32 重建包围盒对角线的百万分之一。法线为固定参考短对角线剖分后的面法线夹角。只量化存储的特征，恢复成 FP32 再推理。参考为原网络输出，未与高模或最终图像比较。

**极小三角形。** FP16 下 Buddha 有 3 个、Dragon 有 18 个三角形的夹角超过 90°，其中 6 个按退化计 180°。这些面的参考面积最大仅约各自模型中位面的百万分之一。应单看近退化面与轮廓，不能凭 P99 判断无瑕疵。

共评估 1,460,475 个面片采样点。固定参考剖分，避免把对角线切换和量化误差混在一起。相邻面片分开计数，未在 GPU 上测实际接缝与运动稳定性。

资料　[五份模型](https://github.com/iveevi/ngf/tree/1cfe0b8a8f2381b65d7ee354337e1b38d6a982dc/resources/models) · [文件布局](https://github.com/iveevi/ngf/blob/1cfe0b8a8f2381b65d7ee354337e1b38d6a982dc/rasterizer/io.cpp) · [上传前展开](https://github.com/iveevi/ngf/blob/1cfe0b8a8f2381b65d7ee354337e1b38d6a982dc/rasterizer/main.cpp#L137-L218) · [推理公式](https://github.com/iveevi/ngf/blob/1cfe0b8a8f2381b65d7ee354337e1b38d6a982dc/source/ngf.py#L12-L55) · [着色器](https://github.com/iveevi/ngf/blob/1cfe0b8a8f2381b65d7ee354337e1b38d6a982dc/rasterizer/shaders/ngf.mesh)

---

## 6　先降低每帧求值次数，再缩小解码器

NTC 通常在像素着色时查询材质。网格几何必须先决定位置、覆盖与深度，阴影和深度预通过还可能重复求值。共享存储有潜力，但要把几何数据与像素数据的访问频率分别算清。

### 四个角点加线性层，能恢复多少细节

若 f(u,v) 只是四个角特征的双线性插值，且输出是固定的 Wf + b，那么可先对四角应用 Wf + b，再插值。结果仍为双线性曲面，无法独立表达面片内部的高频位移。这一结论只针对不带额外坐标基函数的仿射解码。

| 候选方案 | 每次求值做什么 | 需要付出的代价 |
| --- | --- | --- |
| 显式标量位移 | 粗网格 + 插值方向 × 位移值。比较 R8、R16 和 BC4。 | 存储随采样密度上涨，BC4 在接缝处需一致处理。 |
| 局部基函数 | 按面片存系数，按细分坐标查共享基函数，用点积得到位移。 | 需要把基表、系数、边界样本都算入字节。 |
| 小型非线性网络 | 例如 8 个输入、16 个隐藏单元、1 个标量输出，矩阵共 144 MAC。 | 坐标与特征的构造、利用率和实际精度都要另测。 |
| 按需解码缓存 | Compute 写出可见块，多次绘制复用。缓存满时按块淘汰。 | 主动写回和二次读取，失效时可能出现帧时间尖峰。 |

**只改输出维度，收益有限。** 将公开 NGF 的最后一层从 64 × 3 改为 64 × 1，每点只少 128 MAC，约占全网 1.0%。标量位移的价值在于有机会连同隐藏层、输入编码一起简化。

**缓存的收支条件。** 若同一几何块平均复用 R 次，首次解码并写入耗时 G，每次重读耗时 L，直接解码耗时 D，串行近似下缓存需满足 G/R + L < D。把阴影和深度复用计入 R，同时报告失效帧和峰值显存。

### 几何与材质共享特征的两条相关证据

**GATE（HPG 2025）** 把特征放到三角形表面。RX 9070 XT 的 Bistro 外景、1080p 神经环境光遮蔽推理，从多级哈希网格的 2.05 ms 降至 0.70 ms。两者输入维度等配置也不同。这支持测试局部特征访问，不能直接推算几何加速比。

**TexF / 3DNTC（2026 预印本）** 在固定几何上压缩表面属性。RTX A6000、2048² 输出下，MPEG 集平均每帧 10.8 ms，属性解码占 6.5 ms。AOM 集为 23.1 和 15.8 ms。它没有同时压缩几何。

> **最小联合实验**　用同一块岩石做“分离存储、共享低频特征、全部共享”三组。保持几何端只取位移所需特征，材质端按可见像素查询。共同计入额外寻址、跨阶段传递与两端重复读取的成本。

资料　[GATE 表 1](https://gpuopen.com/download/GATE.pdf#page=4) · [TexF / 3DNTC §IV](https://arxiv.org/pdf/2609.23606#page=11) · [DJM 一维位移](https://arxiv.org/pdf/2606.22880#page=8) · [动态细分与位移](https://github.com/nvpro-samples/vk_tessellated_clusters) · [NGF 插值实现](https://github.com/iveevi/ngf/blob/1cfe0b8a8f2381b65d7ee354337e1b38d6a982dc/source/ngf.py)

---

## 7　怎样量出真正的新增帧时间

用同一条相机轨迹、可见列表和材质做配对测试。独立计算基准用于解释慢在哪里，项目取舍看端到端帧时间和实际常驻显存。下列设置是建议，尚未在目标卡上运行。

### 先做三个对照，再加入神经方案

| 对照 | 控制变量与测量目的 |
| --- | --- |
| A　基础 Mesh Shader | 显式顶点和索引，不压缩。B 使用完全相同的可见 meshlet 和绘制顺序。 |
| B　压缩 meshlet | 用 GTS 或等价的块索引，加位置量化与法线编码。用 B−A 量出传统解压增量。 |
| C　显式位移 | 共用底网格、方向、边界、细分率与采样点，只查 R8 / R16 / BC4 位移。 |
| D　神经或基函数位移 | 先以固定几何拓扑比较 D−C。再在相同轮廓与法线误差下，分别和 B、C 比总字节及总时间。 |

### 三组时间都要报

**① 求值基准。** 用 Compute 读取真实面片和采样坐标，每个变体写同样大小的结果并校验。记录每百万次求值的毫秒数、缓存命中、寄存器与溢出。另测仅搬运的对照，差值只作诊断。

**② 几何通道。** 同队列 GPU 时间戳包住剔除、解码或细分、写回与绘制，也单列整段时间。融合的 Mesh Shader 用替换解码逻辑的配对差值估算增量，不能把它叫作独立网络时间。

**③ 整帧。** 1440p 固定近景、连续漫游、快速转身各跑三次。建议每次预热 120 帧，采样 600 帧，交错 A/B 顺序。统计逐帧差值中位数、P95 及各自绝对帧时间，冷启动另列。加入深度、阴影、PBR 和现有 NTC，检查重复解码。

### 可比条件与停止标准

先用雕塑、岩石和薄片硬边模型，跑 k = 8 / 15 与混合 LOD，再将高模实例放到 Sponza 漫游。报告实际求值数、输出三角形、裂缝、法线角、轮廓像素误差、运动闪烁、常驻和峰值字节。缓存路径另报命中率和新增页数。

> **决策规则**　在质量可比时，若 D 更慢且更占显存，就停止该变体。若节省显存但增加时间，交付节省的 MiB 与帧时间增量的 P95 的成对结果。没有明确帧预算前，不预设可接受阈值。

资料　[Vulkan 时间戳](https://docs.vulkan.org/samples/latest/samples/api/timestamp_queries/README.html) · [Mesh Shader 扩展](https://docs.vulkan.org/refpages/latest/refpages/source/VK_EXT_mesh_shader.html) · [meshoptimizer](https://github.com/zeux/meshoptimizer) · [GPU 解码示例](https://github.com/zeux/meshoptimizer/blob/master/demo/meshletdec.slang) · [GTS HLSL](https://github.com/Bloodwyn/compressed-meshlet-paper) · [Vulkan LOD](https://github.com/nvpro-samples/vk_lod_clusters) · [NTC 纹理研究](https://github.com/L1nkkkk/ntc_learning/blob/pc/pc/README.md)

---
