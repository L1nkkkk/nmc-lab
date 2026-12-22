# NMC Lab · Neural Mesh Compression Lab

**在原始模型的形状、连接和渲染质量都达标时，神经解码器能比直接量化省下多少存储，又会多花多少 GPU 时间？**

NMC Lab 研究面向实时光栅化的静态三角网格压缩。它与 [NTC 纹理研究](https://github.com/L1nkkkk/ntc_learning) 分开维护。第一条路线保留顶点对应、面索引和逐角属性，只编码位置。允许重剖分的方法单列评测。

## NSC 神经表面压缩实验

**NSC 13 复杂游戏资产实验**　[NSC 13 实证报告](docs/nsc13-report.md) · [先验对比](docs/nsc13-prior-art.md) · [实验结果 CSV](experiments/nsc13/results/) · [本地启动](experiments/nsc13/README.md) · [Agent 任务书](experiments/nsc13/NSC13-AGENT.md) · [模型清单](experiments/nsc13/assets/checked.csv)

[Windows + NVIDIA 入门](experiments/nsc/README.md) · [本地 Agent 任务](experiments/nsc/LOCAL_AGENT.md) · [原始评测协议](experiments/nsc/protocol.md)

从仓库根目录在 PowerShell 执行 `.\experiments\nsc\windows.ps1 -Mode native`，运行 NSC 11 位置分块实验。NSC 10 的六种架构及混合表示复核使用 WSL2。NVIDIA 原生 OpenGL 计时单独执行。下方早期 CPU 保真度实验仍可独立运行。

[评测方法](docs/mesh-fidelity-benchmark.md) · [实时解码调研](docs/mesh-compression-runtime.md) · [实验计划](docs/experiments.md) · [RTX 5060 Ti 复核与 NSC 11 探索报告](docs/nsc-rtx5060ti-report.md) · [NSC 12 深度实证报告](docs/nsc12-overnight-report.md) · [先验对比](docs/nsc12-prior-art.md) · [逐模型结果](benchmarks/fidelity/results/summary.csv)

## 跑通第一个实验

在仓库根目录使用 Python 3.12。下列命令适用于 Linux，依赖安装完成后，默认测试无需网络、GPU 或模型下载。

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
python3 reproduce.py
```

脚本先运行单元测试，再运行 13 组合成对照。每次生成独立的 `runs/cpu-*/` 目录。先看 `summary.csv`，再从单次 JSON 中查找最坏点和异常面的编号。

**一个值得先看的案例**　把正方形中的一个三角形反绕序，两个曲面仍然重合。距离 F-score 为 1，但打开背面剔除后，正面轮廓 IoU 只有 0.502。这个案例解释了为什么要同时检查索引、面朝向和屏幕覆盖。

## 位置量化基线

使用原始 Stanford Bunny，固定连接，逐轴量化后按位打包，再从字节流还原坐标。表中位置流含 60 字节头部，未包含面索引、UV、法线及其他属性。原始 35,947 个顶点按 XYZ FP32 计为 431,364 字节。

| 每轴位宽 | 位置流字节 | 表面 P99（ppm） | 对应面法线 P99 | 新增退化面 | 16 视角平均轮廓 IoU |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | 107,901 | 1,100.36 | 34.27° | 75 | 0.994090 |
| 10 | 134,862 | 273.44 | 8.21° | 0 | 0.998601 |
| 12 | 161,822 | 68.21 | 2.06° | 0 | 0.999583 |
| 14 | 188,782 | 16.97 | 0.51° | 0 | 0.999929 |
| 16 | 215,742 | 4.26 | 0.13° | 0 | 0.999972 |

1 ppm 为原模型被引用顶点的包围盒对角线的百万分之一。表面 P99 取两个方向的较大值，再取三次抽样的中位数。法线角按原面面积加权。这些结果仅代表一份扫描模型。500 ppm 下 10 位和 12 位的 F-score 都是 1，法线角却相差约四倍。

[位置流大小](benchmarks/fidelity/results/position_rates.csv) · [逐次指标](benchmarks/fidelity/results/metrics.csv) · [逐视角数据](benchmarks/fidelity/results/views.csv) · [Bunny 来源与复现](benchmarks/fidelity/README.md)

## 测试自己的网格

```bash
# 输入应预先三角化。输出目录必须是新目录。
python3 benchmarks/fidelity/qpos.py model.ply --bits 12 --out runs/mine-q12
python3 benchmarks/fidelity/mesh_eval.py model.ply runs/mine-q12/decoded.npz \
  --track fixed --out runs/mine-q12/quality.json
python3 benchmarks/fidelity/views.py --pair model.ply runs/mine-q12/decoded.npz \
  --out runs/mine-q12/views.csv
```

- **fixed** 用于顶点 ID 已还原的结果。面可以重排，绕序反转单列。关注新增退化面、自交、接缝间隙、最大位移和法线角。
- **surface** 用于重新划分三角形的结果。按面积采样并查询对侧连续表面。还需检查关键部件、孔洞和边界的对应关系。
- 采样最大值可能漏掉局部缺陷。脚本报告诊断信息，正式验收仍需指定项目容差、对最大误差做有界复核，并验证真实材质和运动镜头。

## 扩展复现

按 [Bunny 说明](benchmarks/fidelity/README.md) 和 [NGF 说明](experiments/ngf-audit/README.md) 取得各自上游数据后，可任选其一或同时运行。

```bash
python3 reproduce.py --bunny data/bun_zipper.ply --ngf data/ngf/resources/models
```

NGF 实验比较量化特征与原网络 FP32 解码输出。它衡量特征量化引入的额外误差。判断最终模型还原质量时，仍须对照原始高模。

## 数据与引用

感谢 [Stanford Computer Graphics Laboratory](https://graphics.stanford.edu/data/3Dscanrep/) 和 [Neural Geometry Fields for Meshes](https://github.com/iveevi/ngf) 作者提供研究数据。仓库保留复现脚本与测量结果。原始网格和权重由各自上游提供。NSC 随附 meshoptimizer 的源码与 MIT 许可，其他依赖和模型请遵守各自条款。
