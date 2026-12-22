# 传统几何 + NTC 与联合 NSC 的整包对照

在运行副本中用 `python explore.py` 生成 NSC-vs-NTC.html，可离线查看结果。all.csv 每行是一件资产在一种训练种子、一个几何档和一个材质档下得到的整包。views.csv 是渲染观测。所有字节数均来自序列化后的真实数据，raw 为完整 S10a 码流，gzip 为使用 Gzip 6 后传输的长度。计入几何、索引、顶点属性、三档 LOD 所需数据、材质、权重和目录。不包含外部应用程序、通用引擎或动画，评测只看解码到完整近景的结果。各方案都从解出的纹理生成 mip。

## 对照方法

- N 为传统几何与独立 FNTC。使用 [ntc_learning 的 f86d13a 版本](https://github.com/L1nkkkk/ntc_learning/tree/f86d13aed3baf0a9fe32afa85c97108b963daef1/ntc_lab) 中的 FlexibleDecoderFNTCModel、train_fntc_regularized、solve_affine_decoder_lstsq、特征量化和纹素中心采样。8 个输出通道为颜色 RGB、AO、法线 XY、粗糙度和金属度。A_affine 网络使用 1R 与 0.5R 两张 RGBA 特征图、8 位量化感知训练、6×6 endpoint_fit 正则 0.05，CPU 800 步，每步 4096 个样本，均匀通道权重。取消边界强制相等，保留循环双线性采样。统一用 NSC 10 的 ASTC 编码器压缩这两张特征图，枚举同尺寸块 4×4、5×5、6×6、8×8。对每档解码后的特征重新拟合线性层，入包 144 B FP16 权重及偏置。一次训练复用到全部档位。这是小尺寸数据适配版，未复现 EXP007 全部训练、旋转搜索、分块候选优化等流程，未运行 NVIDIA RTXNTC SDK。ntc_lab 目录取自以上版本，仅保留相关模块，exp006_decoders.py 保留模型定义并删掉无关实验依赖。
- I 为原 NSC 10 对照。使用相同的传统几何，材质以 4×4 纹素为一个块，每块存 m 个 INT8 特征，m 取 4、8、12、16。原版训练 350 步，24 隐藏单元。N 和 I 对不规则网格使用 12 至 16 位位置量化和 meshoptimizer，对规则面使用 8 至 12 位高程差分编码。
- D 为 NSC 10 联合渐进预测。沿用原模型和训练，按原解码器协议将每一档独立闭环重编码，几何残差位数 g 为 5 至 9，材质残差位数 m 为 3 至 6。代码确保三档原始组合与本机重新训练原程序的二进制结果逐字节相同。模型在量化前拟合，可复用到 20 个组合。NSC 12 的 [N4](https://github.com/L1nkkkk/nmc-lab/blob/851d4a02c84e3c75893c4b912970a517b61ef671/experiments/nsc12/stage_neural.py#L509-L570) 采用原始贴图字节，未作为新联合编码器参赛。

## 怎么比较

8 件资产 × 2 个训练种子 × 3 种方法 × 20 个组合，共 960 个候选、9600 帧。每份数据都从压缩码流解出后送入原版 192² 渲染器。材质为 64² 或 128²。种子 17 与 43 各自选档，逐资产求均值。位数与特征数不代表训练次数。以下统计只代表已扫描的离散档位。

1. 最小合格文件按开发视角先选 gzip 字节最小者，再验证 4 个保留视角，结果写入 minimum.csv。要求位置 P99 ≤ 100 ppm，面积加权面法线偏差 ≤ 2°，无新增翻面、退化面、裂缝和自交对，面连接与绕序等价、边界计数相同、不增加非流形边。法线贴图角度 P95 ≤ 12°。6 个开发视角和 4 个保留视角各自须满足最小轮廓 IoU ≥ 0.99、平均前景 PSNR ≥ 32 dB 且最差 ≥ 28 dB。34 次开发选档全部通过保留验证。共同成功的五件为岩石、金属板、皮革、砖墙与合成波面。两种独立法另通过合成薄片，D 在薄片上几何不达标。BoomBox、Corset 没有方法通过全套门槛。共同资产统计见 common.csv。
2. 岩石近景按传输上限 240,000 B 且位置 P99 ≤ 10 ppm，选开发 PSNR 最高的合格档，见 rock_budget.csv。这个预算用于复查历史约 240 KB 的档位，属于事后分析。曾经研究过这批模型和机位，未采用本次保留分数挑选配置，也不可视为面向新资产的盲测。六份历史文件可用下方脚本在本地 streams 目录重建，参考哈希保存在 all.csv。rock_fields.csv 是 Gzip 前的字段大小。相同布局的三段顶点缓冲，N 合计 159,022 B，D 的粗缓冲和位置残差合计 160,551 B。N 的材质特征、块标识和解码参数共 20,625 B。D 仅材质残差就有 31,656 B，另有预测器和尺度。这些原始字段差值不能当作外压之后的分项贡献。
3. N、I、D 在五件共同合格资产上每种子总传输均值分别为 233081.5、264028、274275 B。相对于 N，D 大 17.67%，同时最低合格档的每件平均保留视角 PSNR 更高。这个比例不能解释为相同画质差距。岩石近景对照中，N 的传输均值小 1365.5 B，保留 PSNR 高 1.28 dB，位置 P99 更低。若位置要求低于 6.90 ppm，当前独立方案的 16 位精度会限制可用档位。两个训练种子不足以估计普遍的统计置信度。
4. cpu.csv 来自 Xeon Platinum 8573C 的单线程 Python 参考实现。每份文件预热 5 遍，随机交错测 31 遍，按方法两次训练共 62 项取中位数。测量包括读内存码流、还原最高精度网格和基础纹理，未计磁盘、外层解压、mip 生成和绘制。N 用 PyTorch 采样并用 NumPy 求仿射输出，D 用 NumPy 和 SciPy 在 CPU 查询邻域，时延不能换算成 GPU 或移动设备帧耗。

## 复核

本表是历史数据。运行脚本前先在仓库根目录创建副本，避免脚本改写已提交的 CSV。只复算表格时执行 `python experiments/nsc13/stage_reference.py`，再进入 `runs/nsc13-reference/paired`，使用 NumPy 和 pandas 运行 `python summarize.py` 与 `python explore.py`。

重建 6 个岩石码流时，使用有 NumPy 与 Pillow 的环境准备输入。可复用仓库 data/nsc 的缓存，如全部齐备，可追加 `--offline`。以下命令使用新的输出目录。已在本机保存的六份样例也可以放入运行副本的 streams/，跳过下载与重训，直接执行最后的验证命令。

```bash
python3 experiments/nsc13/stage_reference.py --inputs --out runs/nsc13-legacy
cd runs/nsc13-legacy/paired
```

历史环境为 Linux x86_64、Python 3.12、C++17、Mesa EGL。以下依赖与 CPU 版 Torch 仅供历史实验，使用独立环境，避免改动主实验的 Windows CUDA 环境。

```bash
python3 -m pip install -r requirements-review.txt PyYAML==6.0.3
python3 -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
export PYTHONPATH="$PWD/src" MKL_CBWR=AVX2 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 LP_NUM_THREADS=1
mkdir -p bin
g++ -std=c++17 -O3 -fPIC -shared vendor/meshoptimizer/src/*.cpp -o bin/libmeshoptimizer.so
g++ -std=c++17 -O3 -fPIC -shared src/raster.cpp -o bin/raster.so
python3 summarize.py
python3 rock.py
python3 rock.py --verify
```

仅重跑岩石可执行下列命令。全量重跑时去掉命令末尾的 rock。完整重跑后执行 summarize.py 合并散表，再执行 explore.py 更新网页。rock.py 不加 --verify 时重训和重写六个岩石样例，cpu_benchmark.py 重测参考 CPU 时间。跨平台时浮点实现和训练结果可能导致码流哈希不同。

```bash
python3 paired.py 17 rock
python3 paired.py 43 rock
python3 paired.py 17 --ntc rock
python3 paired.py 43 --ntc rock
```

原始输入按 input_sha256.csv 核验。准备脚本按需取得 [Rock 07](https://polyhaven.com/a/rock_07)、[Metal Plate 02](https://polyhaven.com/a/metal_plate_02)、[Fabric Leather 01](https://polyhaven.com/a/fabric_leather_01)、[Brick Wall 003](https://polyhaven.com/a/brick_wall_003) 的 NSC 10 输入，见 [Poly Haven CC0](https://polyhaven.com/license)。wave 和 foil 由程序构造。另两件来自 Khronos [BoomBox](https://github.com/KhronosGroup/glTF-Sample-Assets/tree/main/Models/BoomBox) 与 [Corset](https://github.com/KhronosGroup/glTF-Sample-Assets/tree/main/Models/Corset)，也由脚本放到 inputs。src、gpu 和 vendor 来自原 NSC 10 复核包，保留 meshoptimizer 许可证。
