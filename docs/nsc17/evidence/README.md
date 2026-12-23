# NSC 16 补充诊断数据

[回到设计审查稿](../README.md) · [本地正式报告](https://github.com/L1nkkkk/nmc-lab/blob/9a6a7192fc49d14e34f5ff6cf494c93bd2c70d48/docs/nsc16-report.md)

这里收录基于 [NSC 16 实验代码](https://github.com/L1nkkkk/nmc-lab/tree/9855264c5f6082ee6312e4e79dd85b51733d96ca/experiments/nsc16) 的云端独立复核读数。使用同源 GLB，Linux、PyTorch CPU 和 Mesa llvmpipe 软件渲染。4K 指 3840 × 2160 画布。没有重新训练本地 54 项，也没有产生新的显卡性能结论。NSC 17 尚处于设计审查阶段。

| 复核问题 | 文件与解读 |
| --- | --- |
| 明确保存教师位移后，表面 P99 能否达标？ | [Whirlwind](Whirlwind-4K.json) · [Beast](Beast.json) · [SWAT](SWAT.json) · [FireDragon](FireDragon.json) · [WarriorGirl](WarriorGirl.json)。在相同基模、保护策略和三姿势采样下比较法向投影 dN8 与 XYZ disp8。surface_B 只含表面段。multi_groups 计留出集的重复地址，multi_uses 计使用点 |
| 退化面来自哪里？ | [精度消融](precision.csv)。位置 16 位取真实解码，32 位取源值，其他位数为模拟。权重列区分原始和 Q12 |
| 为什么 SWAT 原拓扑画质损失很大？ | [源顶点法线与切线](source_nt.csv) · [引用源属性的诊断](swat_4k.csv) · [实际编码付费的切线段](swat_paid.csv)。abs_nt_gt_01 统计法线与切线单位向量点积绝对值大于 0.1 的引用顶点数。仅归因组使用原始属性，不能用于宣称部署成本 |
| 修补是否有用？ | [SWAT](SWAT-repair.json) · [FireDragon](FireDragon-repair.json)。保持原拓扑。两者按静止和五个保护时刻的三角形有向面积投影选择位置与蒙皮权重例外，SWAT 另存稀疏切线。extra_B 含扩展封装。修补方案在观察到失败后提出，仍需独立数据复核 |
| 三个姿势是否够用？ | [41 个动画时刻](animation.csv)。每 1/40 动画周期采样一次。deg 统计退化面，opp 统计相对同索引、同绕序源面方向差超过 90° 的非退化面。与正式报告中相对平面基底的 reversed 是不同指标。角度异常不能直接等同于自交 |

数据中不包含模型、贴图、权重或完整码流。
