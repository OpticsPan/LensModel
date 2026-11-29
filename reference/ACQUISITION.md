# 从新物镜的 Zemax 端点生成灵敏度矩阵

在独立的 OpticStudio 设计副本上读取一次零扰动设计指纹，再对每个自由度分别读取正、负端点。逐列导入器把端点的实际位移单位换成 µm、µrad 或 pm，计算有符号中心差分。默认排列可沿用 L0（RS）、各镜片、最后一组（WS）的 X/Y/Z/Rx/Ry，末列为波长。每列的单位、顺序和实际行程都由清单和采集包交叉核对。

```bash
python reference/build_model.py data/endpoints.json data/model.npz
python reference/check_acquisition.py scratch
```

需要 Python 3.11+、NumPy、SciPy。第一条命令生成可交给通用求解器的模型和同目录的 `model.audit.json`。第二条用独立混合姿态、已知带符号导数和逐像素瞳 RMS 检查导入器。运行示例时可将 `scratch` 指向实际项目的暂存目录。

## 清单与端点文件

清单中的路径相对于清单所在目录。下面的单列示例用于说明文件格式。实际用于选框的模型需要提供全部参选、必选以及需要的误差自由度。

```json
{
  "setup_id": "example-digest-of-nominal-model-and-readout-settings",
  "nominal": "nominal.npz",
  "columns": [{"name":"L1-Z","kind":"translation","unit":"mm","step":0.001,
               "plus":"L1-Z-plus.npz","minus":"L1-Z-minus.npz"}],
  "checks": ["L1-Z-half-positive.npz"]
}
```

每个 NPZ 用普通数值数组和 Unicode 字符串保存。设 F 为场数，D 为列数。

|键|值或形状|
|---|---|
|`setup_id`, `basis`|两个标量字符串，前者与清单一致，后者为 `zemax_fringe_waves`|
|`fringe_terms`|顺序为 1…37|
|`dof_names`, `dof_units`|D 个自由度名称与 D 个原始单位，均按清单次序|
|`delta`|D 个**相对零扰动设计的实际有符号偏差**，逐项用 `dof_units` 表示。端点文件只有试验列非零|
|`field_ids`, `field_xy_mm`|F 个不同的场标签及 F×2 个晶圆名义坐标（mm），端点保持指纹场序和坐标|
|`coeff_wave`|F×37，当前实际工作波长下的有符号 Fringe 系数（waves）|
|`pupil_basis`, `pupil_weights`|仅指纹需要。P×33 或 F×P×33 的 Z5–Z37 样值及 F×P 的有效瞳权重，遮挡或无效像素权重设为 0|

指纹也可提供逐场的 `pupil_G[F,33,33]`。它满足 `||G @ c||₂` 等于重构 Z5–Z37、减去有效瞳加权均值后的 RMS。两种瞳输入同时提供时会核对等效二次型。冻结设计瞳用于快速筛选；有光阑裁切变化时，最终 Zemax 复算仍以每个实际状态的有效瞳为准。

支持 `translation` 的 mm/um/nm、`rotation` 的 deg/rad/mrad/urad 和 `wavelength` 的 um/nm/pm。`step` 是该原始单位的正半步长。若 L1-Z 的端点为 ±0.001 mm，输出每场每项的导数为 `(Z_plus − Z_minus) / 2 µm`。输入全精度数值可避免文本舍入引起符号或数值失真。

## 谁负责设置和恢复状态

ZOS-API 采集程序负责模型和实际位姿，导入器负责核验记录和中心差分。建议将设计文件版本、视场表、参考面、名义映射、中心波长、Zernike 体系、瞳采样和单位约定共同生成 `setup_id`，在每个端点中使用同一个标识。

1. 在独立副本上设置固定评价面、视场和波长。Definition 3 用各场名义晶圆点作 OPD 参考，锁定 Fringe 编号、波前方向和坐标正向。用已知正位移和独立光线位置核对符号。Table 3 在 S52 上使用映射 −0.25 以及 `(dx,dy)=−(λ/NA)(Z2,Z3)`。对不同设计重新核对。
2. 在设计绝对状态读取指纹和有效瞳。每个端点都从保存的名义状态构造完整绝对状态，再施加单列有符号偏差。落实刚体移动的两个镜面、明确的转轴中心、RS/WS 参考和波长对应的材料色散。逐列测量时焦面与各项求解设置固定；若 WS 本身是试验列，施加指定的 WS 位姿。通过实际镜面齐次变换、波长和材料读回确认偏差，写入 `delta` 和标签。
3. Table 3 中，[PhysicalState.apply 与 verify_poses](../cases/table3/native_pack/optical_model/work/mc_yield_study/poses.py) 从名义坐标构造绝对位姿并核对全局变换；[MCReader.read](../cases/table3/native_pack/optical_model/work/mc_yield_study/measure_mc.py) 设定各场的名义参考，通过 MFE 读取 Z1–Z37，再通过原生 Wavefront Map 获取有效瞳。此示例固定了 Table 3 的曲面编号和场网格。迁移时须按新设计定义镜片分组、转轴、坐标正向、气隙/玻璃材料、参考面与场网格。
4. 采集程序在 `try/finally` 中复位全部变换、波长/材料、面型误差和临时 OPD 参考；若 API 调用中断或复位核对失败，重新载入干净设计副本。下一列从名义系统重新开始。建议同时归档原始采样、Zemax 版本与测量设置。

## 独立点与线性区间

`checks` 接收独立追迹的半步、额外行程或多轴组合姿态，可只测规定场序的一个子集。导入器拒绝把中心差分的端点或指纹重复登记为验证。审计记录每列的偶次响应 `max|(Z+ + Z−)/2 − Zfp|`，以及独立验证的全采样波前增量相对误差 `||S·δu − (Zmeas − Zfp)||₂ / ||Zmeas − Zfp||₂` 与最大绝对误差（waves）。分母为零时只解释绝对误差。缺少独立姿态时审计明确记录缺项。

需要估计**某一列**的线性区间时，沿该列正负方向分别增加实测步长，用同一套场、项和误差判据比较。Table 3 的约定为相对误差 ≤5%；若复用先前只含 Z1–Z25 的判据，应单独在同一项集上计算。此导入器的独立点报告使用所提供场的全部 37 项。到测试上限仍合格只报告“至少到此”。独立混合姿态用于检验叠加近似；不同瞳采样密度的独立光线读取可另外量化数值采样误差。
