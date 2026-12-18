# 静态 Mesh 还原误差评测原型 v0.1

本目录对应[还原误差报告](../../docs/mesh-fidelity-benchmark.md)第 5、6 节。以下命令在本目录执行。若只想快速运行对照，可在仓库根目录执行 `python3 reproduce.py`。两张网格沿用原始相对位置，不做 ICP、修复、焊接或独立归一化。最终比较对象应为压缩前的资产和真实解码路径输出的网格。

## 复跑

在 Linux x86-64、Python 3.12.14 上验证。libigl 的 Python 包需要包含 igl.copyleft.cgal 模块，发布或集成时核对相应依赖的许可。正式使用前对目标平台重跑测试。

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
export OPENBLAS_NUM_THREADS=1
python3 -m unittest -v
python3 pilot.py --out rerun
python3 views.py --out rerun/views.csv
python3 bounds.py --out rerun/brackets.json
python3 summarize.py rerun
```

结果目录 results 为本次实测。共有 13 组对照、原件与 5 档量化。每个配置 3 份 JSON，metrics.csv 共 57 行数据。views.csv 有 5 组正面测试和 96 条 Bunny 视角数据。brackets.json 包含 7 组自适应区间演示。summary.csv 是各配置按种子取中位数后的结果。种子只描述采样波动。

### 复现 Bunny 扫描

模型来自 [Stanford Computer Graphics Laboratory](https://graphics.stanford.edu/data/3Dscanrep/)，仅用于本次研究，不随包分发。请遵守原站使用条款。原件为 bunny/reconstruction/bun_zipper.ply，脚本核对该文件的 SHA-256。

```bash
curl -fL https://graphics.stanford.edu/pub/3Dscanrep/bunny.tar.gz -o bunny.tar.gz
tar -xOzf bunny.tar.gz bunny/reconstruction/bun_zipper.ply > bun_zipper.ply
python3 pilot.py --bunny bun_zipper.ply --out rerun
python3 views.py --bunny bun_zipper.ply --out rerun/views.csv
python3 summarize.py rerun
```

- 摘要值为 b1acc63bece78444aa2e15bdcc72371a201279b98c6f5d4b74c993d02f0566fe。
- 用被引用顶点的逐轴最小值和跨度归一化，乘以 2^b − 1，舍入到最近的整数，恰好在中间时取偶数，裁至合法区间，再反量化。未引用点也会裁剪，只计入全数组检查。位置流的实测大小见 [position_rates.csv](results/position_rates.csv)。在仓库根目录运行 `python3 reproduce.py --bunny data/bun_zipper.ply` 会生成这张表与解码网格。

## QPS1 位置流

`qpos.py` 实现一个便于复查的 CPU 参考格式。每个轴用相同位数 b（1 至 16）存储一个无符号量化整数。常量轴还原为该轴最小值。顶点按原编号存储，每个顶点依次写 x、y、z，整数低位先写，每字节从低位填起，末尾补零。

| 偏移 | 内容 |
| ---: | --- |
| 0 | 4 字节 ASCII 标识 QPS1 |
| 4 | 小端 uint32 顶点数 N |
| 8 | uint8 位宽 b，随后 3 个填充字节 |
| 12 | 原包围盒下界 xyz，3 个小端 float64 |
| 36 | 原包围盒各轴跨度，3 个小端 float64 |
| 60 | ⌈3Nb / 8⌉ 字节的连续位置流 |

`positions.qpos` 可以独立还原位置数组。命令行生成的 `decoded.npz` 额外复制来源网格的面索引，以便做成对评测。只统计 QPS1 的字节数，尚未编码索引、属性和容器。该 CPU 参考实现在内存中展开比特，不适合直接用于 GPU 性能估算。

## 自己的模型

优先输入 npz，内含 V[N,3] 实数坐标和 F[M,3] 零起点整数三角形索引。也可用 libigl 支持的三角化 PLY、OBJ 或 OFF。预先锁定导入器、坐标系、位姿和单位。脚本只处理几何，OBJ 的逐角属性、拓扑来源和切线等须另行保留。多边形应提前固定三角化。输入文件应来自可信的资产管线。

```bash
python3 mesh_eval.py ref.npz decoded.npz --track fixed --out fixed.json
python3 mesh_eval.py ref.npz remeshed.npz --track surface --seed 17 --samples 100000 --threshold-ppm 100 500 1000 --out surface.json
python3 views.py --pair ref.npz decoded.npz --views 16 --size 384 --out custom_views.csv
python3 bounds.py --pair ref.npz remeshed.npz --gap-ppm 10 --budget 300000 --out custom_bounds.json
```

- fixed 假设顶点编号已还原，允许面顺序和角点循环重排。请用编码器保存的双射先还原顶点顺序及面索引。三角形多重集不一致会返回非零退出码。重复的三角形可能导致面配对不唯一，应根据稳定面 ID 消歧。匹配成功也不证明语义 ID 正确。vertices_exact_all 只检验读入数值相等，无法证明原始比特或其他属性无损。
- fixed 可选 --seams seams.csv，每行两个零起点顶点编号，以逗号分隔，无表头。只填资产声明必须重合的点对。max_gap_growth_ppm 记录相对原件的最大新增间隙。没有提供声明时不会推断接缝。
- surface 允许重剖分，保留两侧各自的结构统计、双向距离与方向。跨网格的部件对应、孔边界匹配和新交叉定位仍需人工或外部检查。
- 程序正常退出仅表示已产生指标。空字段、null 和未测项均不等于通过。示例容差未经项目校准。对无效输入、无有效面或中止的数据记失败或未决，保留原因，禁止静默丢弃。

## 读数约定

1. D 取原件中被三角形引用的顶点构成的轴对齐包围盒对角线，ppm = 距离 / D × 1,000,000。原始坐标与面积沿用输入单位。双倍面积不超过 1e−14 D² 标记为数值退化，完整索引用于拓扑计数，只用有效面做表面、法线和相交查询。此阈值对超大场景很敏感，应按独立对象复测。接近退化的面单独复核。
2. 每向独立按面积采 100,000 点，源面上均匀采样，目标在连续三角面上用 AABB 树查最近点。ref_to_dec 用种子 s，dec_to_ref 用 s+1，s 为 17、43、101。coverage 顺序和 thresholds 一致，R 为前向，P 为反向，均用 ≤。双向均方均值开根得到 RMS，P99 报两方向较大值。面积抽样使用 NumPy 默认线性分位数。
3. 最坏点诊断另加每个有效面的顶点和面心，不影响平均或分位。witness_xyz 是源点和目标最近点的坐标，witness_target_face 是目标原始面号。sampled_max_lower_estimate_ppm 仅为下方观测值。最近面在棱边或薄层上可能不唯一，法线角以 atan2 计算，保留方向。
4. fixed 的 normal_p99_area_deg 对两侧均有效的对应面按原面积加权，采用累计权重首次到达 99% 的角度。≥90° 计数与退化数分开。area_correspondence_rms_ppm 在原有效面上积分对应位移，即使解码三角形退化也保留参数对应。regular_surface_upper_ppm 仅在两侧有效面集合匹配时输出保守上界。margin_unproved_faces 表示不满足 2δₜ < h 的面数，并不说明这些面都翻向。
5. 原网格与解码网格的结构计数基于索引，无法识别设计上分开的重合缝。libigl/CGAL 的相交对可含接触，重点审查新增 ID 对，先检查分裂顶点和原件的既有缺陷。--skip-intersections 会将该项置空。examples 最多列 10 项。工业级验收应留存完整问题列表。
6. views.py 使用像素中心、单样本、正交投影、无贴图和默认背面剔除。可用 --two-sided 对照。视线相反方向为 CSV 记录的 eye，所有视角共享原件中心及 1.05 D 画幅。前景用并集，深度用交集。轮廓是前景减四邻域腐蚀，欧氏距离变换给出两个方向的较大 P95 和最大值，包含孔边缘。若均为空则 IoU 留空。没有交集时深度留空。极小结构的可见性会受像素网格影响，应在真实引擎复核。该实现与 MPEG IBSM 不同。
7. bounds.py 用同一原件尺度和原点变换两张网格。对源子三角形的三个角及面心查距离得到下界。取目标侧一个共同三角形，在其上为三个源角各构造一个对应点。由凸性，最大对应距离给出该子三角形上界。保留剪枝上界并细分未决区域。超过预算就返回当前区间，必须检查 tolerance_reached。浮点误差没有严格封闭，退化面排除，仅适合小规模验证。正式复核建议使用 [CGAL 的有界误差接口](https://doc.cgal.org/latest/Polygon_mesh_processing/index.html#PMPDistance) 并保存版本、容差与前提。

## 对照与使用范围

identity、face_order、same_surface 验证等价结果。winding 检验反绕序。translate 给出已知法向平移。reconnect 在非共面四边形上换对角线。sliver_flip、collapse、crossing、extra_piece、split_seam、one_hole、slide 依次覆盖几何翻向、退化、相交、悬浮片、裂缝、孔和面内滑移。测试中正方形缺孔的解析距离为 0.025 × (√2 − 1) × 1,000,000 ppm。

完整评测还需属性、分部件及边界审查、实际游戏镜头、材质、NTC 联合对照、码流和 GPU 计时。实验记录模板是 trial_template.csv，每行对应资产 × 码率 × LOD × 方法 × 重复。使用外部逐帧记录保留原始 GPU 时序。未决项不参加已达标的方法排序。
