# LensModel

光刻投影物镜功能框选择与补偿验证。当前发布的评价基准关注一项工程决策：对同一批加工和装调误差，选定镜框能在给定行程内让多少台物镜同时满足四项离线交付指标？每台物镜保存补偿后的全场波前和工作波长，作为离线装调后指纹。

| 用途 | 入口 |
|---|---|
| 从处方建立灵敏度、选择镜框、定义交付像质 | [工程方法](docs/methodology.md) |
| 给其他物镜准备输入并运行选框与离线评价 | [通用算法与小算例](reference/README.md) |
| 用同一批误差公平比较框组 | [统一离线 MC 协议](docs/benchmark.md) |
| 查阅装调精度和面形误差的公开依据 | [公差调研](docs/tolerances.md) |
| 复算 US6788387 Table 3 的 500 台 | [运行说明](cases/table3/README.md) · [试算配置](cases/table3/offline_v2/protocol.json) · [逐台结果](cases/table3/offline_v2/baseline/samples.csv) |

## Table 3 当前基准

沿用四个 Z 框 **L5、L9、L12、L17** 与四个 XY 框 **L4、L6、L13、L15**。镜片 X、Y 和 Z 各取 **±50 µm**。同一 XY 框的 X、Y 彼此独立，例如 (+50, +50) µm 为允许位置。RS-Z 为 ±200 µm，WS-Z 为 ±100 µm；中心波长的绝对设定偏移为 **±20 pm**，参考波长为 248.338 nm。以上是本轮补偿试算采用的行程，实机调节能力须由机构、光源和整机标定确认。

| 500 台中各物镜的 91 场验收值 | 联合通过 | NCE P95（nm） | IPD P95（nm） | 波前 RMS P95（nm） | AST P95（nm） |
|---|---:|---:|---:|---:|---:|
| 加工与装调误差施加后 | 0/500 | 213.097 | 356.103 | 14.439 | 140.711 |
| 离线补偿后 | **500/500** | **5.488** | **14.722** | **2.118** | **8.098** |
| 本次四项交付上限 | | 13 | 100 | 3.5 | 65 |

这 500 台沿用样本 8001–8500，基于本地 Zemax 的全场灵敏度和有效瞳做一阶 MC。加工误差采用系统等效波前代理。离线良率的单侧 95% Wilson 下界为 **99.46%**。[完整统计](cases/table3/offline_v2/baseline/summary.json)

安装依赖后，在仓库根目录运行以下命令即可根据原始误差重建并核对全部 500 台。

```sh
python -m pip install -r cases/table3/requirements.txt
python cases/table3/run_case.py replay --out runs/table3-offline-v2
```

**在线热像差补偿留待取得这支物镜在曝光条件下的热致全场波前数据后开展。** 光源自身漂移由激光器稳波回路纠正，跟踪每台物镜离线确定的工作波长。旧版合成漂移试算保留在[历史版本说明](cases/table3/v1/README.md)。仓库维护与发布记录见[贡献约定](CONTRIBUTING.md)和[变更记录](CHANGELOG.md)。

---

## 成果归属区分（Codex vs Antigravity）

本仓库并行收录两组独立完成的工程研究与验证成果，目录完全隔离、互不覆盖：

| 归属方 | 目录入口 | 核心研究范围与亮点 |
| :--- | :--- | :--- |
| **Codex 成果** | `docs/` · `cases/table3/` · `reference/` | 上述既有主基准：冻结单一 `4Z+4XY`（`L5,L9,L12,L17` + `L4,L6,L13,L15`）在独立 `±50 µm / ±20 pm` 限位与 `13/100/3.5/65 nm` 红线下的 500 台可复现离线基准 |
| **Antigravity 成果** | [antigravity/](antigravity/README.md) · [方法论](antigravity/METHODOLOGY.md) · [PDF 仿真报告](antigravity/Antigravity_SemiActive_Compensation_Limit_Report.pdf) | 物理约束下多规模 Semi-Active（7 组 `4Z+3XY` 至 `7Z+5XY`）对比选型、严苛双档红线（`5/40/5/25 nm` 与 `3/25/3.5/15 nm`）配对 MC 良率评估、**1D/2D 装调与面型补偿极限边界标定**（推荐冠军 `SA_5Z_5XY` 将 95% 装调容限提升至 `1.25 µm/µrad`，揭示 `2.06–2.23 nm` 刚体面型物理墙）及 Zemax ZOS-API 34 组近极限非线性闭环复核 |
