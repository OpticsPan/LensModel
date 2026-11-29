# 历史协议 v1

v1 将制造误差与一个假设的在线漂移模型串接，XY 框使用半径 100 µm 的圆形行程，镜片 Z ±150 µm、波长 ±100 pm。该协议用于复现首次发布的研究过程。合成漂移成绩不作为当前物镜热补偿能力的证据。当前离线协议及 500 台基准见 [Table 3](../README.md)。

历史框组由 v6 选框器产生，共 44 个入围方案，冻结后使用编号 8001–8500 的独立样本。保留了 [v1 配置](protocol.json)、[500 台历史参考值](../reference/confirmed_500.json)、[历史原生抽查](../reference/native_8_plus_2.json)及[最初发布时的完整代码与说明](https://github.com/OpticsPan/LensModel/tree/991aecd02005f97669b25175ffae04f502be2c3f/cases/table3)。仅在显式指定历史协议时调用该试验，例如 `python cases/table3/run_case.py legacy-v1 replay --linear-only --out runs/history-v1`。
