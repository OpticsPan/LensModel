# LensModel

光刻投影物镜功能框选择与补偿验证。输入是处方导出的全视场 Zernike 指纹和灵敏度、装调及加工误差、执行器行程和曝光验收指标。输出是离线镜框、在线镜框子集，以及两阶段补偿后的交付概率、残余像质和行程余量。

| 要做的事 | 入口 |
|---|---|
| 理解选框和补偿闭环 | [方法论：从光学设计到交付验收](docs/methodology.md) |
| 为另一支物镜准备数据并开始选框 | [跨物镜参考实现、输入格式及示例](reference/README.md) |
| 公平比较两种选框算法的结果 | [固定 MC 评价标准](docs/benchmark.md) |
| 确定制造及装调的起始误差预算 | [装调与面形公差的一手公开资料](docs/tolerances.md) |
| 核对真实处方的数值结果、运行实际 v6 算法 | [US6788387 Table 3 算例与代码](cases/table3/README.md) |

### 校准和验收

LensModel 描述一项物理指令如何改变可校准模态，$dq=LM\,du$。例如倍率和三阶畸变由全场 $Z_2$ 的空间多项式系数描述。交付验收在共同晶圆位姿上读取补偿后的 **NCE、IPD、波前 RMS、AST**。这保留了高阶残余、模态串扰以及受行程限制未能补足的低阶误差。

离线用较多功能框补偿装调和面形误差，锁定准可动框后重测所得的装调后指纹作为在线起点。固定协议逐台复用同一机械误差、加工波前与漂移，给每种架构使用同一补偿器与同一验收口径。

### 已验证的 Table 3 算例

离线选出 Z 框 **L5、L9、L12、L17**，XY 框 **L4、L6、L13、L15**。在线保留四个镜片 Z 框、RS-Z 和波长，合计六个补偿自由度，另用 WS-Z 追焦。在本例设定的公差及漂移下，500 个独立线性样本从初始 0/500、离线 500/500、漂移后 130/500，到在线调节后 500/500。NCE、IPD、RMS、AST 的在线 P95 分别为 **5.51、47.86、2.30、19.13 nm**。原生 Zemax 离线复核另有 8 个系统等效 OPD 样本和 2 个三面真实矢高样本，均通过条件性门限。

![US6788387 Table 3 离线及在线功能框](cases/table3/reference/mounts.png)

在仓库根目录、使用 Python 3.11 执行以下命令，可从 44 个入围布局的存档复评成绩重算优胜者，重新生成确认样本并核对光学结果。

```sh
python -m pip install -r cases/table3/requirements.txt
python cases/table3/run_case.py replay --out runs/table3-replay
```

用 `python cases/table3/run_case.py select --out runs/table3-selection` 可从灵敏度矩阵开始重做候选搜索。复现归档测量只需数值环境。对新的实际物理指令重新追迹，需要相应版本的本地 Zemax OpticStudio、ZOS-API、玻璃目录和许可证。[运行说明](cases/table3/README.md)

新增设计和修改评价基准的约定见[仓库维护说明](CONTRIBUTING.md)，发布内容见[变更记录](CHANGELOG.md)。
