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
