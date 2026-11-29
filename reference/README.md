# 跨物镜选框与固定样本评价参考实现

本目录提供两个离线入口。`search.py select` 从给定处方的候选镜片中选框，`search.py evaluate` 接收已冻结的镜框编号，用固定的加工和装调误差评价交付像质。实现使用 Python 3.11、NumPy 和 SciPy，光学输入来自该处方的 Zemax 模型。Table 3 的正式离线基准采用工程评价器和固定 500 台样本。[Table 3 算例](../cases/table3/README.md)

## 从仓库根目录运行小算例

以下命令使用新的输出目录。`demo_inputs.py` 生成四片合成系统，用于检查文件接口、机械约束和统计流程。其瞳函数、校准目标数、行程和门槛都是软件测试参数。

```shell
python reference/demo_inputs.py run_demo
python reference/search.py select --config run_demo/config.json --model run_demo/model.npz --panel run_demo/design.npz --out run_demo/selection
python reference/search.py evaluate --config run_demo/config.json --model run_demo/model.npz --panel run_demo/holdout.npz --mount run_demo/selection/result.json --out run_demo/confirmation
```

在 NumPy 1.26.4 和 SciPy 1.11.4 下，示例选出 L4-Z、L1-XY，独立确认得到 9/9。示例选择 65% 作为单侧 95% 置信下界的目标，实际项目按交付目标设定。

第三条命令也接受外部算法提供的镜框，例如 `{"z":["L4"],"xy":["L1"]}`。评价器校验机械可行性和离线校准模式的秩。使用本工具的冻结记录时还会校验配置、模型、控制器的 SHA-256 和留出样本编号。外部算法的训练集与留出集隔离由提交方记录。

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

固定样本集 NPZ 需要唯一整数 `sample_ids` 和 M × F × 37 的 `manufacturing_delta_wave`（waves）。后者为相对设计指纹的加工、装调扰动。来自实物的初测波前先减去设计指纹再写入。可输入 Zemax 逐例追迹的场扰动，也可由冻结的公差模型计算 `S·δp + δW_figure`。面形矢高到系统波前的传播需按处方验证。归档应包含误差来源、场序、ID、光学版本及样本文件哈希。历史文件中附带的漂移数组不参与当前评价。

配置如下。

- `evaluation_scope="offline"` 选择加工和装调的离线评价。物镜热像差的时序、场分布和对应曝光条件齐备后，才可定义在线补偿试验。若仅激光中心波长偏离已标定的工作点，由光源稳波回路回到该工作点。
- `lenses` 把镜片编号映射到 X、Y、Z 列名。绝对限位来自 `absolute_limits`。默认 `xy_constraint="independent"` 表示每片独立满足 `abs(X)≤ux`、`abs(Y)≤uy`。Table 3 本次设定 X、Y、Z 各 ±50 µm，波长相对设计中心 ±20 pm，RS-Z ±200 µm，WS-Z ±100 µm。同一片可同时达到 X=+50 和 Y=+50 µm。以上是试算限位，实机能力需要依据设备数据确认。若其他处方具有机械椭圆约束，应显式设置 `xy_constraint="elliptical"` 并冻结相应配置。
- Z 和 XY 两种镜框互斥。RS-Z、中心波长设定指令、独立追焦 WS-Z 分别由 `reticle_z`、`wavelength`、`wafer_z` 指定。
- `candidate_z`、`candidate_xy` 是机械设计允许的候选池。`forbidden_pairs` 可列任意二元冲突，例如 `[["L1","z"],["L2","xy"]]`。将净间距、通光直径、安装侧、运动包络和不可动元件等机规映射成这两类输入。L1 与其他位置遵循同一套规则。
- `field_origin_mm`、`field_scale_mm` 定义多项式自变量，`polynomial_degree` 选择二维全阶基。自变量为 `(X−X₀)/sx,(Y−Y₀)/sy`。若拟合原始毫米坐标，令比例为 1 mm 并作相应单位解释。`calibration_modes` 中的每项为 `[Fringe序号, x幂, y幂]`，例如 `[2,1,0]` 表示 Z2 的 x 一次系数，`[4,2,0]` 表示 Z4 的 x 平方系数。设置 `z`、`x`、`y` 三组可控模式和 `rank_rtol`。
- `signed_nm_per_wave` 是倾斜位移、共同焦位、同场 H−V 焦差的三个**带符号**标定系数。以 Table 3 基准为例，三者依次为 `−λ/NA, −4λ/NA², +4λ/NA²`。先确认波长、成像介质、OPD 参考、Fringe 归一化、标记方向和签名；迁移后应通过横移和扫焦试验重新标定。默认采用相同 X/Y 倾斜比例、各场统一焦位标度，适用于这种单面等效模型。若需场依赖或图形依赖焦位标定，应替换该光学评价层并重新验证。
- `wafer_rigid_registration` 开启时只扣除共同 X/Y/Rz。实际用到 WS-Rx/Ry 或配准存在驱动限位时，应改为有行程限制的物理台模型并重新冻结标准。`limits_nm` 按 NCE、IPD、RMS、AST 提供四个独立正值。工业门限须来自交付规格。

## 算法与结果解释

1. 对每个波前模态拟合全场多项式，取所需的系数形成校准响应。秩检查将公用 WS-Z 对 Z4 常数项的追焦响应计入，按行程缩放各列并按行归一，再分别检查离线 Z、X、Y 通道。Z 框数量的必要下界为 `max(轴向目标个数−2, 0)`，两列必选项为 RS-Z 和 λ。XY 框数下界为两个方向目标数的较大值。独立性与可补偿幅度由候选验证。
2. 按物理框数从少到多搜索。单通道候选按秩、最小奇异值与正则化奇异值体积排序，再将 Z 和 XY 配对并检查互斥和机械冲突。`beam_width` 为每种通道每层的扩展预算，`pair_quota` 为每种框数分配保留的布局数。两值设为 0 表示在给定框数与候选池内完整枚举。大物镜可设置预算或提交其他算法的布局。截断搜索只覆盖实际评过的候选。
3. 使用独立于镜片编号的统一控制器。将全部四门按交付限值归一，最小化其中最大利用率。二维/瞳内欧氏范数约束分别代表 NCE 和 RMS，H/V 合并跨度通过一个公共中点变量表达，AST 使用同一场的绝对焦差。优化按名义波长线性化，最终按实际波长 `λ₀+δλ_pm/1000` 重评。WS-Z 作为实际响应列参加追焦，优先满足 Z4 截距；若共同焦位不可达，报告追焦失败。其他镜框的校准也可能产生公共焦移，此时与 WS 协同抵消。数值 SLSQP 迭代只接受可行且不劣于可行起点的指令，并报告收敛计数。
4. 施加一组离线指令后得到每台的装调后指纹。按相同定义评价装调初始及离线补偿后的四项物理量。NCE 取残余位移矢量模的场内最大值，IPD 取所有 H/V 焦位跨度，RMS 取各场 Z5–Z37 瞳内 RMS 最大值，AST 取同场 H−V 绝对值的全场最大值。
5. 四项同时在限的台数进入离线联合通过率的分子。按单侧 95% Wilson 下界判断是否达到目标良率，另报追焦可达性和求解收敛状态。优先选达标的最少框数，随后按通过数、最差指标占限 P95 与行程利用率 P95 排序。若没有候选达标，输出最佳已尝试组合及 `qualified=false`。

评价输出的 `result.json` 载明布局、求解状态、离线通过数、单侧置信下界、行程和两个阶段的 P95。`samples.npz` 保留逐台四门物理值（M × 2 × 4）、各自由度的离线绝对指令（M × D）、追焦及通过标志。比较选框算法时，共用同一模型、协议、控制器和样本 ID。改变评价口径时应另行冻结版本。

## 验证边界

Table 3 冻结工程和本参考实现采用各自的搜索与优化策略。以下命令从仓库随附的数据生成确认结果，再复放已冻结的**同一组物理指令**，独立核对跨处方实现的四门计算。

```shell
python cases/table3/offline_v2/evaluate.py --out runs/table3-offline-v2 --verify
python reference/check_reference.py cases/table3 --run runs/table3-offline-v2
python reference/check_offline.py run_demo
```

500 台 × 91 场的初始与装调后波前均从已归档的机械误差、系统等效面形 OPD 和实际离线指令重新构建，独立重算四项验收量与 v2 工程基准的最大差为 6.69×10⁻¹³ nm（本地回归）。`check_offline.py` 核验纯离线面板，以及同一 XY 镜框达到 (+X,+Y)、(+X,−Y) 极限的两个工况。`check_reference.py --legacy-v1` 可根据已有 v1 存档复查历史读数。在新处方上还应以原生 Zemax 对独立样本重读初始波前、施加有界命令并按实际有效瞳重新追迹。
