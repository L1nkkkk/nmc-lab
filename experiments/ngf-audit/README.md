# NGF 公开样例复核

本目录配套[实时 Mesh 压缩的推理成本](../../docs/mesh-compression-runtime.md)第 2、5 节。只读五个上游模型，推算示例程序的纹理数据量，并在 CPU 上测量仅降低特征存储精度带来的变化。没有训练或测量 GPU 时间。

## 复现

需要 Python 3.10 或更新版本和 NumPy。本次使用 Python 3.12、NumPy 2.3.5、单线程 OpenBLAS。建议从 [NGF 固定版本](https://github.com/iveevi/ngf/tree/1cfe0b8a8f2381b65d7ee354337e1b38d6a982dc/resources/models) 取五个原始 .bin。脚本不联网，按 Git blob 哈希逐个验证。下方命令在本目录内运行。

```bash
git clone --no-checkout https://github.com/iveevi/ngf.git ngf-reference
git -C ngf-reference checkout 1cfe0b8a8f2381b65d7ee354337e1b38d6a982dc -- resources/models
python3 -m pip install numpy
OPENBLAS_NUM_THREADS=1 python3 ngf_audit.py ngf-reference/resources/models --out reproduced
```

## 解释结果

- storage.csv 每行一个文件。as_uploaded_B 只算官方程序八个模型纹理的内容。按 RGBA32F 或 RGBA32I 每纹素 16 字节计，未计物理分配对齐、场景资源、驱动、缓存与临时上传区。shared 三列是理论布局。它们保留 32 位权重和偏置以及原有控制点，按顶点只保存一份特征。按原始索引采样时有额外间接读取。
- 五个文件均有 20 维特征及四个全连接权重矩阵。k15_samples 按每面片 15² 计，k15_shader_evals 按 4 组 × 64 个线程计，均未作剔除。k15_total_mlp_mac 只含全连接层，一次乘加记一个 MAC。
- positions.csv 用 k = 15 的规则格点、原始网络及 FP32 运算对比。CPU 只算每个面片的 225 个格点，面片之间不去重。f16 表示存为半精度再转回 FP32。u8 使用每个模型逐特征通道的最小值与步长做无符号 8 位量化，额外计入两个 FP32 向量。无再训练。位置误差单位为参考包围盒对角线的百万分之一。所有参考均为解码后的原网络，未评估相对原高模的失真。
- 法线以 FP32 解码所得几何为参考。用较短的参考对角线分割每个单元，冻结该剖分。每面等权。叉积模长不超过参考包围盒对角线平方的 1e-14 倍时视为退化。参考退化面跳过。新增退化面按 180° 计入 normal_gt90。gt90_area_fraction 是这些异常面在有效参考总面积中的占比，gt90_max_area_div_median 是最大异常面参考面积除以参考中位面积。
- 不同数学库的正弦、矩阵乘法和舍入略有差异。极小三角形的法线很敏感，尾部计数可能变化。按屏幕面积加权的误差、接缝、真实显存与 GPU 性能仍须另测。
- sources.csv 列出报告引用入口，完整实验条件以论文原文为准。timings.csv 为人工摘录，按 scope 分开，禁止将不同口径直接相减。
