# NSC 12 复核包

先读 `review.md`。以 [L1nkkkk/nmc-lab 的 851d4a0](https://github.com/L1nkkkk/nmc-lab/tree/851d4a02c84e3c75893c4b912970a517b61ef671) 为准。脚本放在仓库外即可。源码、原始表和模型从项目或公开来源取得，包内不转发模型、权重与第三方库。请从仓库根目录运行 `python experiments/nsc13/stage_reference.py`，进入 `runs/nsc13-reference/NSC12-review` 副本中复跑，脚本会在自身目录更新同名实验 CSV。`SHA256SUMS` 校验交付时的文件，复跑会改变计时和部分训练数字。

## Windows 上优先复测 5060 Ti

在已有 NSC 12 环境打开 PowerShell，进入运行副本目录。将 `$repo` 指向现有仓库。只有首轮下载或本地缓存不全时才需要 `prepare_inputs.py`。复测脚本默认只使用本地资产。

```powershell
$repo = 'D:\nmc-lab'
$lib = Get-ChildItem -Path "$repo\runs\nsc12-*\build\meshoptimizer.dll" | Sort-Object FullName | Select-Object -Last 1
if (-not $lib) { throw '请指定本机 NSC 12 的 meshoptimizer.dll 路径' }
python matching_draw.py $repo --lib $lib.FullName --smoke --assets rock BoomBox Corset
$out = Join-Path $PWD ("draw-" + (Get-Date -Format 'yyyyMMdd-HHmmss'))
python matching_draw.py $repo --lib $lib.FullName --reps 31 --assets rock BoomBox Corset DamagedHelmet AntiqueCamera DragonAttenuation ABeautifulGame --out $out
```

请使用原来跑 NSC 12 的 64 位 Python 解释器和 ModernGL。冒烟检查通过后才做计时。正式模式检查 NVIDIA GL 上下文。四条路径为已展开 Float32 直接上传、meshoptimizer 解码再展开 Float32、meshoptimizer 解码后将 Q16 直接交顶点着色器、原序 AABB B64 用 Compute 展开。所有路径都从内存中的字节开始，都在每次测量中新建和上传索引缓冲，执行 512×512 单色绘制并等 GPU 完成。固定种子打乱顺序并保存逐次墙钟时间，控制台给出 P50 和 P95。`cpu_prepare_ms` 已包含在 `memory_to_draw_ms` 内，不能重复加。预展开路径的输入本来就更大。

范围只含准备和绘制。磁盘、程序编译、完整属性和材质不计。首次上下文与冷启动延迟需另测。传统和 AABB 两条压缩路径都用原序、无外层压缩，未测 Path B。Python 封装和内存拷贝仍会耗时。验证用 GPU Q16 读回缓冲已从计时内核移除。性能结果必须来自用户的实机。`gl-smoke.txt` 仅为 Linux 软件渲染器验证记录。

## CPU 复现

云端使用 Python 3.12.14、NumPy 2.3.5、Pillow 13.0.0、zstandard 0.25.0、lz4 4.4.5、constriction 0.5.0、torch 2.8.0+cpu、moderngl 5.13.0、仓库内 meshoptimizer 0.25。用独立 Python 环境即可。Linux 若无编译库，可从包目录执行以下命令，将路径换成自己的检出位置。Windows 已有 DLL 时，可以将下面的共享库参数改成 DLL 路径，或使用仓库自动查找功能。

```bash
repo=/path/to/nmc-lab
lib="$PWD/libmeshoptimizer.so"
g++ -O3 -fPIC -shared -std=c++17 "$repo"/experiments/nsc/vendor/meshoptimizer/src/*.cpp -o "$lib"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python prepare_inputs.py "$repo"
python rollup.py "$repo"
python recheck.py "$repo" "$lib"
python instances.py "$repo" "$lib"
python guard.py "$repo"
python rans_replay.py "$repo" "$lib"
python position_dict.py "$repo" "$lib" --chess
python fresh_eval.py "$repo" "$lib"
python dict_neural.py "$repo" "$lib"
python dict_neural.py "$repo" "$lib" --fresh
python table_rans.py "$repo" "$lib"
python summary.py
```

- `prepare_inputs.py` 将缺失的网格缓存到仓库 `data/nsc` 和 `data/nsc12`，校验原表哈希前缀与新增 8 件的全哈希。SciFiHelmet 从 glTF JSON 和外部 bin 拼接校验。`fresh_inputs.csv` 为冻结清单。无需单独运行 `fresh_inputs.py`，它会重建清单。
- 只想复算汇总时直接在本包运行 `python summary.py`，只依赖 Python 标准库。`rollup.py` 另读仓库原表。不要用 `python -O`，脚本用断言验证解码。
- `recheck.csv` 检查两条路径的 Q16、索引、文件长度、哈希、CPU 布局错误与量化安全。`aggregate.csv` 统一 Path B 对照。`instance_totals.csv`、`instance_parts.csv` 和 `guard.csv` 是单独的控制实验。
- `position_dict.csv`、`fresh_test.csv` 检验位置复用。`dict_neural.csv` 与 `fresh_neural.csv` 是补充传统 rANS 表之前的结果。最终比较读 `table_rans.csv` 及 `summary.csv`。`cpu_n1_s`、`cpu_zstd_s` 是单次诊断值，包含 Python 数据准备和派生索引。
- `DICT_ID=200` 只供本包的实验解码器使用。位置表用模式 0 或 1，模式 2 到 5 在同一字典上做因果残差和熵编码。内层索引依据已付费的原索引和引用表重建，依赖固定版本 meshoptimizer 的编码顺序。神经权重及归一化信息均计入每个文件。生产格式仍需固定跨设备算术、做版本控制和输入检查。
- 原 13 件均重新验证固定 Path B 和入选 meshoptimizer。新 8 件以未经改动的字典算法对照 34 组传统配置，回放入选对照和两种字典流。原 N1 未覆盖棋盘，神经实验总计 20 件。此处单资产训练不会验证冻结模型的泛化。
