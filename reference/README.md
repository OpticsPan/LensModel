# 跨物镜选框与固定样本评价参考实现

本目录提供两个独立入口。`search.py select` 从给定处方的可动镜片中选框，`search.py evaluate` 接收已冻结的镜框编号，用同一批装调误差与在线漂移评价其补偿能力。实现使用 Python 3.11、NumPy 和 SciPy，光学输入由该处方的 Zemax 模型获得。Table 3 的原工程结果使用 v6 选框器及固定评价器 v1，见仓库内的 Table 3 算例。

## 从仓库根目录运行小算例

以下命令使用新的输出目录。`demo_inputs.py` 生成四片合成系统，用于检查文件接口、机械约束和统计流程。其瞳函数、校准目标数、行程和门槛都是软件测试参数。

```shell
python reference/demo_inputs.py run_demo
python reference/search.py select --config run_demo/config.json --model run_demo/model.npz --panel run_demo/design.npz --out run_demo/selection
python reference/search.py evaluate --config run_demo/config.json --model run_demo/model.npz --panel run_demo/holdout.npz --mount run_demo/selection/result.json --out run_demo/confirmation
```

在 NumPy 1.26.4 和 SciPy 1.11.4 下，示例选出 L4-Z、L2-XY，其中 L4-Z 在线保留。独立确认得到 9/9。示例的 65% 置信下界目标与有限样本数匹配；实际项目按交付目标设值。

第三条命令也接受外部算法提供的极简 JSON，例如 `{"z":["L4"],"xy":["L2"],"online_z":["L4"]}`。评价器会校验传入组合的机械可行性、离线和在线秩。使用本工具的冻结记录时还会校验配置、模型、控制器的 SHA-256 和留出样本编号。外部算法的训练集与留出集隔离由其提交方记录。

## 准备新处方的输入

已有 Zemax 零扰动指纹和各自由度正负端点时，运行 `python reference/build_model.py data/endpoints.json data/model.npz` 即可生成模型和逐列审计记录。端点单位、同场同瞳要求、波长色散及复位核验见[采集说明](ACQUISITION.md)。

以 `demo_inputs.py` 生成的 JSON 为字段模板。模型 NPZ 只含下表五个键。设 F 为场点数、D 为全部自由度数。

| 键 | 形状 | 定义和单位 |
|---|---|---|
| `S` | F × 37 × D | Zemax Fringe Z1–Z37 灵敏度，名义像点参考。前两维为场号和 Fringe 项号。机械平移、旋转、波长三类分母分别统一为 µm、µrad、pm，随后使用同单位的物理命令。输入若为每 nm 波长的导数，先除以 1000 转成每 pm。 |
| `fingerprint` | F × 37 | 相同参考面、场序、瞳、波长下的设计指纹，waves。 |
| `field_xy_mm` | F × 2 | 晶圆端名义场坐标，mm。任意均匀或非均匀场表均按给定顺序等权处理；拟合基必须满列秩。 |
| `dof_names` | D | 唯一字符串标签，须与各执行器映射一致。全矩阵可含 RS、WS 与各镜片的五轴，以及中心波长。只有分配给当前阶段的列可以接受命令。 |
| `pupil_G` | F × 33 × 33 | `norm(G[f] @ z[f,4:37])` 等于该场有效瞳上、去除瞳均值后的 Z5–Z37 RMS，waves。可用 `pupil_factor(basis, weights)` 从实际 Fringe 基函数和有效瞳像素权重生成；单位换算由评价器按当前波长完成。 |

固定样本集 NPZ 包含唯一整数 `sample_ids`，以及两个 M × F × 37 的 waves 数组。`manufacturing_delta_wave` 为相对设计指纹的补偿前扰动；若输入来自真实初测，将初测波前减去设计指纹再写入。在线的 `drift_wave` 与相同样本逐台配对。该层可接收 Zemax 逐例追迹的场扰动，也可由预先冻结的公差模型计算 `S·δp + δW_figure`。每片面形 sag 到波前的传播应通过该处方验证。样本创建完成后保存误差来源、场序、ID、光学版本和样本文件哈希。

配置如下。

- `lenses` 把任意镜片编号映射到其 X、Y、Z 列名。三列的绝对限位来自 `absolute_limits`。XY 采用 `(Tx/ux)²+(Ty/uy)²≤1`，两轴限位相同即为半径限制。Z 和 XY 两种镜框互斥。必须的 RS-Z、λ 和独立追焦 WS-Z 分别由 `reticle_z`、`wavelength`、`wafer_z` 指定。
- `candidate_z`、`candidate_xy` 是机械设计允许的候选池。`forbidden_pairs` 可列任意二元冲突，例如 `[["L1","z"],["L2","xy"]]`。将净间距、通光直径、安装侧、运动包络和不可动元件等机规映射成这两类输入。L1 与其他位置遵循同一套规则。
- `field_origin_mm`、`field_scale_mm` 定义多项式自变量，`polynomial_degree` 选择二维全阶基。自变量为 `(X−X₀)/sx,(Y−Y₀)/sy`。若拟合原始毫米坐标，令比例为 1 mm 并作相应单位解释。`calibration_modes` 中的每项为 `[Fringe序号, x幂, y幂]`，例如 `[2,1,0]` 表示 Z2 的 x 一次系数，`[4,2,0]` 表示 Z4 的 x 平方系数。设置 `z`、`x`、`y` 三组可控模式和 `rank_rtol`。
- `signed_nm_per_wave` 是倾斜位移、共同焦位、同场 H−V 焦差的三个**带符号**标定系数。以 Table 3 基准为例，三者依次为 `−λ/NA, −4λ/NA², +4λ/NA²`。先确认波长、成像介质、OPD 参考、Fringe 归一化、标记方向和签名；迁移后应通过横移和扫焦试验重新标定。默认采用相同 X/Y 倾斜比例、各场统一焦位标度，适用于这种单面等效模型。若需场依赖或图形依赖焦位标定，应替换该光学评价层并重新验证。
- `wafer_rigid_registration` 开启时只扣除共同 X/Y/Rz。实际用到 WS-Rx/Ry 或配准存在驱动限位时，应改为有行程限制的物理台模型并重新冻结标准。`limits_nm` 按 NCE、IPD、RMS、AST 提供四个独立正值。工业门限须来自交付规格。

## 算法与结果解释

1. 对每个波前模态拟合全场多项式，取用户指定的系数形成校准响应。秩检查时将公用 WS-Z 对拟合 Z4 常数项的追焦响应计入，按物理行程缩放各列并按行归一，再分别检查 Z 与 X/Y 两通道及在线子集。Z 框数量的必要下界为 `max(在线Z框数, 轴向目标个数−2, 0)`，其中两列为 RS-Z 和 λ。XY 框数下界为两个方向目标数的较大值。实际满秩和实际可补偿幅度均由候选验证。
2. 按物理框数从少到多搜索。单通道候选按秩、最小奇异值与正则化奇异值体积排序，与另一个通道组合后再施加互斥和冲突检查。`beam_width` 为每种通道每层的扩展预算，`pair_quota` 为每种框数分配保留的布局数。两值设为 0 表示在给定框数/候选池内完整枚举，适合小系统。大物镜可设置预算或提交其他算法的外部布局。截断搜索只证明本次评过的候选结果。对每个入围布局枚举合法的在线 Z 子集。
3. 使用独立于镜片编号的统一控制器。将全部四门按交付限值归一，最小化其中最大利用率。二维/瞳内欧氏范数约束分别代表 NCE 和 RMS，H/V 合并跨度通过一个公共中点变量表达，AST 使用同一场的绝对焦差。优化按名义波长线性化，最终按实际波长 `λ₀+δλ_pm/1000` 重评。WS-Z 作为实际响应列参加追焦，优先满足 Z4 截距；若共同焦位不可达，报告追焦失败。其他镜框的校准也可能产生公共焦移，此时与 WS 协同抵消。数值 SLSQP 迭代只接受可行且不劣于可行起点的指令，并报告收敛计数。
4. 应用实际物理指令后得到每台的装调后指纹。锁定非在线镜框，叠加归档漂移，在线只允许已选的 Z 镜片、RS-Z、λ、WS-Z 改变。边界作用于绝对终点，所有锁定镜框维持其离线终点。
5. 四阶段均按全场物理量统计。NCE 取残余位移矢量模的场内最大值；IPD 取全体 H/V 焦位跨度；RMS 取各场 Z5–Z37 瞳内 RMS 最大值；AST 取同场 H−V 绝对值的全场最大值。只有离线合格且在线保持合格的样本进入端到端分子。判据使用端到端和在线条件两项比例的单侧 95% Wilson 下界。先选达标的最少框数，再按通过数、在线条件下界、最坏指标占限 P95 和行程排序。若没有候选达标，输出最佳已尝试组合，`qualified=false`。

评价输出的 `result.json` 载明布局、求解状态、通过数、单侧置信下界、行程和各阶段 P95；`samples.npz` 保留逐台四门物理值、每个自由度离线/在线的绝对指令、追焦及通过标志。用相同模型、协议、控制器和完全相同的样本 ID 比较不同选框算法；拟升级标准时应另行冻结版本。

## 验证边界

Table 3 冻结工程和本参考实现采用各自的搜索与优化策略。以下命令从仓库随附的数据生成确认结果，再复放已冻结的**同一组物理指令**，独立核对跨处方实现的四门计算。

```shell
python cases/table3/run_case.py replay --out runs/table3-replay --linear-only
python reference/check_reference.py cases/table3 --run runs/table3-replay
```

已在 500 台 × 4 个阶段核验 91 场波前及其最终 NCE/IPD/RMS/AST，最大全局统计量差为 5.12×10⁻¹³ nm。在新处方上还应以原生 Zemax 对独立样本重读初始波前、施加有界命令并按实际有效瞳重新追迹。单面线性模型、大行程非线性、标记方向和波长色散的适用性均要用该处方自身的结果确认。
