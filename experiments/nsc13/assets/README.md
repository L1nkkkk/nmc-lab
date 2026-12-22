# NSC 复杂模型测试集

查看 [13 件模型的来源和许可](CREDITS.md)、[网格与动画](checked.csv)、[各材质槽](slots.csv) 和 [源文件哈希](sources.json)。模型按需从公开来源下载。准备时保留归档文件，支持复用通过 SHA-256 校验的本地缓存。

## Windows 上准备 4K 主样本

在本目录下使用 Python 3.11 或 3.12。可双击 build-4k.cmd，或使用下面的命令。自动入口在本目录新建 Python 虚拟环境并安装 Pillow。脚本不需要 CUDA。

```powershell
py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install "Pillow>=10"
.\.venv\Scripts\python.exe prepare.py hero
```

默认输出位于仓库根目录的 `data/nsc13/ready/Whirlwind-4K.glb`。首次需要下载 421,767,520 B 的原图 ZIP 和 42,718,736 B 的原始 GLB。建议构建时至少有 3 GB 空间。已有的原图压缩包可命名为 `data/nsc13/Whirlwind4k.zip`。测试构建的 GLB 为 505,609,052 B，PNG 编码器版本会影响字节数。脚本核实全部非贴图缓冲、全息罩和 40 张 4096² 贴图。

## 更多输入

- python prepare.py list 显示可用的标识。
- python prepare.py coast_rocks_02 rock_07 可准备 4K 岩石对照。两个 glTF 都要连同对应目录下的 bin 和 textures 文件使用。
- `python prepare.py all` 会准备全部 13 件资产和 Whirlwind 4K。来自 Objaverse 的八个兼容版放在缓存的 ready 子目录。其余文件在缓存根目录或同名子目录。可用 `--out` 指定其他数据目录。
- 复查已准备的模型可执行 `python -m pip install numpy Pillow DracoPy`，再执行 `python check.py`。Nemetona 需要 Draco 和 WebP。Khronos 检查使用 Node.js 和 gltf-validator 2.0.0-dev.3.10，如 `node validate.cjs ../../../data/nsc13 Whirlwind Whirlwind-4K SWAT`。两个工具将统计表或验证结果写入缓存目录，保留本目录下的历史记录。

## 验证与限制

1. checked.csv 的顶点按 POSITION 访问器去重，三角形按网格图元统计，不重复展开节点实例。pbr_slots 要求同时绑定底色、法线和金属粗糙度纹理，pbr_triplets 按图像编号三元组去重。pbr_tri_pct 为上述槽覆盖的三角形占比，未做屏幕面积加权。slots.csv 列出实际分辨率与金属度倍率，倍率为零时不能把贴图蓝通道视作有效金属度。
2. 八个归档文件的动画采样缓冲声明了多余的 byteStride。脚本仅对连续且未与非动画访问器共享的专用缓冲移除该声明，并在元数据补充改动说明。八份兼容版的 BIN 部分均与归档原件相同，见 checked-binary.json。
3. Whirlwind 的 9 个主体槽都有 4K 底色、法线、AO、粗糙度和金属度。比较作者原图与现有 UV 布局后，按垂直翻转和 DirectX 法线绿色分量取反转换至 glTF。将 Mixed_AO、Roughness、Metallic 依次写入 RGB。沿用原材质绑定的发光与清漆，未添加原 GLB 没有的纹理绑定。全息罩原图的底色与归档版不匹配，完整保留归档版 1K RGBA。alignment.csv 比较原图按面积缩至 1K 后各通道与归档版的相关性和平均绝对误差，相关性用于检查空间对应。原图与归档版本的处理过程可能不同。严格的纯分辨率实验应从同一份 4K 主样本统一生成各档，归档 1K 可供快速调试。
4. validation.json 记录 14 份输入的 Khronos 检查，无错误。重复的零权重关节索引警告在复检时过滤，以免截断其他检查，未改动任何蒙皮数据。initial-validation.json 保留首次检查，其中 4K 项为去除冗余声明之前的适配版。部分模型仍有蒙皮节点非根等警告。Nemetona 的 Draco 网格由 DracoPy 独立解码，检测到原有的 29 个零面积三角形。校验结果不代表已通过各引擎的姿态和渲染验收。
5. skin_tri_pct 以存在 JOINTS_0 的图元计数，animated_joint_nodes 只统计关键帧输出有变化的关节节点，不代表这些关节都有可见形变。SWAT 的部分装备是刚性节点。Robot 没有蒙皮顶点，按刚性运动处理。Beast 的 17 个槽共享同组源图，传统基准也应去重。
6. 此包用于选择实验输入，未进行 NSC 或 FNTC 训练和性能测试。旧 NSC 10 读取器的简化材质路径会丢失信息。正式比较需保留全部节点变换、图元、材质与 UV，双方统一处理动画、蒙皮、透明、清漆及 mip，并单列原有网格缺陷。

## 署名与许可

详见 CREDITS.md 与 sources.json。请保留原作者署名和链接。如发布派生模型，请注明改动并遵循各自条款。此包不包含作品页面音轨。
