# US6788387 Table 3 离线补偿基准

当前协议评价已选框组对加工与装调误差的补偿能力。物镜的设计波长为 248.338 nm，NA 为 0.80，名义倍率为 −0.25。使用 S52 上 26 × 6 mm 晶圆端视场内的 13 × 7 个名义像点，按相同的 91 场指纹、Z1–Z37 灵敏度和有效瞳评分。[专利处方及勘误](https://patentimages.storage.googleapis.com/d5/88/59/19e583c6a3d7f8/US6788387.pdf#page=13)

| 配置 | 本次设定 |
|---|---|
| 离线物理框 | L5、L9、L12、L17 沿 Z 可动。L4、L6、L13、L15 各有独立 X、Y 指令 |
| 镜片绝对行程 | Z ±50 µm。X ±50 µm，Y ±50 µm，四个角 (±50, ±50) µm 均允许 |
| 波长与台面 | 中心波长相对 248.338 nm 的绝对偏移 ±20 pm；RS-Z ±200 µm，WS-Z ±100 µm |
| 固定误差集 | 样本 8001–8500。25 片各平移轴 σ=0.5 µm、各倾转轴 σ=0.5 µrad，系统等效加工波前 0.004 wave（场间共用 Z10–Z25 OPD） |
| 四项同时达标 | 最坏场 NCE ≤13 nm、H/V 全场跨度 IPD ≤100 nm、最坏场有效瞳 Z5–Z37 RMS ≤3.5 nm、同场 H−V 的最大绝对差 AST ≤65 nm |

行程、公差分布和交付门限均为这次研究设定。实际硬件能力与制造良率需要实机标定与制造统计。离线波长命令是绝对设定值相对设计值的偏移；曝光时激光器围绕离线工作波长稳波。在线热补偿需取得本物镜的热致波前数据。[完整配置](offline_v2/protocol.json)

## 从仓库根目录运行

```sh
python -m pip install -r cases/table3/requirements.txt
python cases/table3/run_case.py replay --out runs/table3-offline-v2
python reference/check_reference.py cases/table3 --run runs/table3-offline-v2
```

第一条评价命令从冻结的制造误差抽样重建初始波前，核对样本 ID、机械误差和加工 OPD 的指纹，重新求解离线命令并与发布的 500 台逐项比对。第二条独立重建两阶段的 91 场四项 IQ。运行目录的 `fingerprints.npz` 保存初始与补偿后指纹，`samples.csv` 含每台 IQ、联合判定和有符号调节命令，`summary.json` 含良率、分位数和行程占用。[复现代码](offline_v2/evaluate.py)

已经冻结的外部框组也可按同一协议评价。以下命令演示当前框组的提交格式和配对比较方式。

```sh
python cases/table3/evaluate_frames.py --z 5 9 12 17 --xy 4 6 13 15 --out runs/submitted
python cases/table3/compare_designs.py runs/table3-offline-v2 runs/submitted
```

使用其他处方时，通用选框器可在设计样本上搜索合格框组，再用独立评价样本核验。[通用选框与评价](../../reference/README.md)

## 冻结的 500 台结果

| 状态 | 联合通过 | NCE P95（nm） | IPD P95（nm） | RMS P95（nm） | AST P95（nm） |
|---|---:|---:|---:|---:|---:|
| 装调和加工误差施加后 | 0/500 | 213.097 | 356.103 | 14.439 | 140.711 |
| 离线补偿后 | 500/500 | 5.488 | 14.722 | 2.118 | 8.098 |

三类镜片轴的峰值为 X **6.805 µm**、Y **5.994 µm**、Z **14.790 µm**，波长偏移峰值为 **13.920 pm**。当前样本均处于独立轴限位内部。另设角点回归，覆盖初始限位和超标后的约束求解，确保同一框可以同时抵达两个轴的端点。[500 台逐项数据](offline_v2/baseline/samples.csv) · [统计与哈希](offline_v2/baseline/summary.json) · [几何边界回归](offline_v2/check_constraints.py)

v1 的框组选取过程、合成漂移与历史光线追迹可在[归档说明](v1/README.md)追溯。v2 保留其已选框组与制造样本，当前良率只统计离线四门。
