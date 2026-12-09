# 光刻投影物镜 Semi-Active 功能框选择、公差补偿能力与补偿极限方法论（Antigravity 成果）

> **成果归属声明（Antigravity vs Codex）**：本文档与配套 PDF 仿真报告、选框/公差极限扫描代码及 Zemax 闭环复核脚本均为 **Google Antigravity** 独立完成的研究成果，存放于本仓库 `antigravity/` 目录；仓库既有的 `docs/`、`cases/table3/`、`reference/` 属于 **Codex** 成果，二者相互独立、互不覆盖，便于从不同方法学与公差/红线视角进行交叉印证。

---

## 1. 工程问题定义与两层闭环架构

对于 248 nm KrF 高数值孔径（$\text{NA}=0.80$、$4\times$ 缩倍、像方视场 $26\text{ mm}\times 6\text{ mm}$ 共 91 视场点）光刻投影物镜（原型：`US6788387_Table3.zmx`，25 片镜片含 23 片光学透镜 L1–L23 与 2 片平晶 L24–L25，光阑位于 L17 与 L18 之间的 S35），在光学设计完成并锁定设计指纹 $\mathbf{IQ}_{\text{fp}}$ 后，本方法论回答两项核心工程问题：

1. **补偿达标概率（Yield）**：在给定镜片装调与面型加工公差、以及物理限位约束下，所选 Semi-Active 功能框组合有多大概率将补偿后像质 $\mathbf{IQ}_{\text{comp}}$ 拉回交付指标 $\mathbf{IQ}_{\text{spec}}$ 以内？
2. **补偿极限（Tolerance Envelope）**：每组 Semi-Active 功能框组合的补偿极限在哪里？即在维持 $\ge 95\%$ 交付良率的前提下，系统最大可容忍多少装调公差与面型加工误差，其主导物理瓶颈是什么？

### 1.1 两层解耦映射：`d_iq = LM · dx` 与 `IQ = Function(iq, ho)`

- **调控子空间（LensModel 可控像质 `iq`，12 项 ZDC）**：
  $$\Delta\mathbf{iq} = \mathbf{LM}\cdot\Delta\mathbf{x}, \quad \mathbf{iq}=[M_x(Z_{2,1}),\text{FC}_x(Z_{4,2}),D_{3x}(Z_{2,3}),\text{AC}_x(Z_{5,2}),Z_{7,1},Z_{9,0}\mid Z_{7,0},Z_{4,1x},Z_{2,2x}\mid Z_{8,0},Z_{4,1y},Z_{3,2y}]^T$$
- **交付验收空间（曝光四项像质 $\mathbf{IQ}_{\text{spec}} = [\text{NCE},\text{IPD},\text{RMS},\text{AST}]$）**：
  - **畸变不可校准残差 NCE (nm)**：全场 91 点像面畸变矢量经硅片台刚体对齐投影算子 $P_{\text{rig}}$（扣除 $t_x,t_y,\theta$）后的最大矢量幅值；换算系数 $S_{\text{dist}}=\lambda/\text{NA}=310.42\text{ nm/wave}$。
  - **焦面偏移 IPD (nm)**：基于高 NA 精确焦距换算 $S_{\text{focus}}=2\lambda/(1-\sqrt{1-\text{NA}^2})=1241.69\text{ nm/wave}$，经硅片台 6-DOF 调焦与平面调平算子 $P_{\text{lvl}}$ 扣除全局离焦与倾斜后，叠加局部 H/V 像散焦距劈裂 $\pm\frac{1}{2}\Delta z_{\text{HV}}$ 形成的 H/V 焦面包络峰谷值（PV）。
  - **全视场波像差 RMS (nm)**：去除活塞/倾斜/离焦后的高阶 Fringe Zernike（$Z_5\text{–}Z_{25}$）全场最大波前均方根值，$S_{\text{WFE}}=248.34\text{ nm/wave}$。
  - **像散劈裂 AST (nm)**：全场最大局部 H-V 像散焦距差 $\max_f S_{\text{focus}}\sqrt{Z_5^2+Z_6^2}$。
- **验收双档红线**：
  - **Balanced 交付基准**：$\text{NCE}\le 5.0\text{ nm},\ \text{IPD}\le 40.0\text{ nm},\ \text{RMS}\le 5.0\text{ nm}\ (20.1\text{ m}\lambda),\ \text{AST}\le 25.0\text{ nm}$。
  - **Strict 严苛内控**：$\text{NCE}\le 3.0\text{ nm},\ \text{IPD}\le 25.0\text{ nm},\ \text{RMS}\le 3.5\text{ nm}\ (14.1\text{ m}\lambda),\ \text{AST}\le 15.0\text{ nm}$。

---

## 2. 物理现实约束与 v5 闭环选框算法

为避免选框结果在光机结构上不可制造，选框阶段硬性强制以下 **6 类物理现实约束**：

| 约束类别 | 具体工程规则（Table 3 实测几何） | 工程依据 |
| :--- | :--- | :--- |
| 1. 零灵敏度平晶剔除 | 自动剔除 L24、L25 | 保护窗/平晶对像差灵敏度为零 |
| 2. 非球面锁定 | 强制锁定全部 3 片非球面 **L1、L3、L10** | 非球面定心/应力极其敏感，通常设为基准固定框 |
| 3. 大口径重镜剔除 | 有效口径 $>260\text{ mm}$ 禁止做活动框（剔除 **L18=261.7、L19=260.7、L20=263.6 mm**） | 大质量镜片驱动刚度低、支撑自重变形风险高 |
| 4. 光阑下方 Z 框禁止 | 光阑 S35 下方 **L18–L25** 禁止选作 Z 向活动框 | 下部高 NA 区域结构紧凑，Z 向驱动易引发像方遮挡与干涉 |
| 5. 机械最小间隙约束 | Z–Z 相邻间隙 $\ge 15.0\text{ mm}$；XY–XY 及 Z–XY 跨通道间隙 $\ge 5.0\text{ mm}$ | 规避 0.75 mm 极窄空气间隙对（如 L6–L10、L15–L17 等）驱动机构干涉 |
| 6. 通道解耦约束 | Z 功能框与 XY 功能框严格互斥（纯 Z + 纯 XY，无单镜 3 轴耦合） | 降低镜框机械复杂度与寄生串扰，保留在线 4-Z+RS+$\lambda$ 独立升级接口 |

**v5 两级闭环选框流程**（`select_pure_z_xy_compensators_v5.m`）：
1. **第一级（双池海选与互斥配对）**：分别在轴对称（Z + RS-Z + $\lambda$，解析消去 WS-Z 追焦）与非对称（X/Y）子空间中，联合优化补偿残差、几何均衡条件数 $\kappa_{\text{eq}}$、串扰与行程利用率，筛选满足上述全部空间间隙约束的 Top-$K$ 互斥 $(Z,XY)$ 组合；
2. **第二级（全视场物理硬限位联合 MC 终审）**：在全视场 $25\times 91$ 波前矩阵上引入 WS 刚体对齐与调平投影，采用盒约束（Z/RS/$\lambda$）+ 圆盘约束（$\sqrt{u_X^2+u_Y^2}\le u_{XY,\max}$）联合 FISTA 求解，以最终交付良率与最坏分位裕量锁定每个 $(K_Z,K_{XY})$ 规模下的最优功能框组合。

---

## 3. 公差建模、物理硬限位求解与三因失效归因

### 3.1 相关性全镜装调 + 面型加工公差模型
每组蒙特卡罗样本在设计指纹 $\mathbf{Z}_{\text{fp}}$ 上叠加两类物理扰动：
- **全镜 5 自由度装调公差**（L1–L23 共 23 片光学镜片 × 5 DOF = 115 个独立随机自由度）：平动 $\Delta X,\Delta Y,\Delta Z \sim \mathcal{N}(0,\sigma_{\text{xyz}}^2)$，倾斜 $\Delta R_x,\Delta R_y \sim \mathcal{N}(0,\sigma_{\text{tilt}}^2)$，经实测 Zemax 灵敏度矩阵 $\mathbf{S}$ 映射为物理自洽的跨视场相关波前畸变；
- **镜片面型加工不规则误差**：按系统等效波前 RSS 误差 $\sigma_{\text{surf}}$（nm RMS）分解至 $Z_5\text{–}Z_9$（低中阶 50% 能量）与 $Z_{10}\text{–}Z_{25}$（高阶 50% 能量），并遵循精确 Fringe Zernike 均方根方差权重；
- **标准三档 DUV 公差基线**：
  - **G1（精密级）**：$0.5\ \mu\text{m}/0.5\ \mu\text{rad} + 1.0\text{ nm}$ 系统面型 RMS；
  - **G2（标准工程级）**：$1.0\ \mu\text{m}/1.0\ \mu\text{rad} + 1.5\text{ nm}$ 系统面型 RMS；
  - **G3（宽松边界级）**：$2.0\ \mu\text{m}/2.0\ \mu\text{rad} + 2.0\text{ nm}$ 系统面型 RMS。

### 3.2 物理硬限位优化与失效归因
对每台扰动后的物镜 $\mathbf{Z}_{\text{ini}}$，求解交付红线加权的有约束最小二乘问题（`comp_solver.py`）：
$$\min_{\mathbf{u}}\ \left\|\mathbf{W}_{\text{IQ}}\cdot \mathbf{P}_{\text{WS}}\big(\mathbf{Z}_{\text{ini}}+\mathbf{S}_{\text{sel}}\mathbf{u}\big)\right\|_2^2 \quad \text{s.t.}\quad |u_{\text{RS}}|\le 200\,\mu\text{m},\ |u_Z|\le 150\,\mu\text{m},\ \sqrt{u_{X,k}^2+u_{Y,k}^2}\le 100\,\mu\text{m},\ |\Delta\lambda|\le 100\,\text{pm},\ |u_{\text{WS}}|\le 300\,\mu\text{m}$$
同时测试紧凑限位对照工况（$|u_Z|\le 50\,\mu\text{m},\ |u_{XY}|\le 50\,\mu\text{m},\ |\Delta\lambda|\le 20\,\text{pm},\ |u_{\text{WS}}|\le 100\,\mu\text{m}$）。对所有未通过交付验收的样本执行 **三因自动归因**：
1. **Actuator（行程撞墙）**：任意自由度触及 $\ge 99\%$ 硬限位；
2. **LowOrder（低阶欠补）**：未撞墙，但 12 项可控低阶 ZDC 残差仍导致 NCE/IPD 越限（自由度秩不足）；
3. **HighOrder（高阶不可补）**：未撞墙且低阶已控，由 $Z_{10}\text{–}Z_{25}$ 不可校正高阶波前导致 RMS 越限。

---

## 4. 补偿极限标定与 Zemax 非线性闭环复核

1. **一维装调公差极限扫描**：固定面型误差 $1.0\text{ nm}$，在 $[0.25, 2.50]\ \mu\text{m}/\mu\text{rad}$ 区间执行 12 档配对 MC（每档 $N=400$），线性插值提取 95% 与 90% 交付良率对应的最大允许装调公差 $\sigma_{\text{asm,max}}^{@95\%}$；
2. **一维面型误差极限扫描**：固定精密装调 $0.5\ \mu\text{m}/0.5\ \mu\text{rad}$，在 $[0, 5.0]\text{ nm}$ 区间扫描 11 档（每档 $N=400$），标定刚体自由度面对高阶面型的物理天花板 $\sigma_{\text{surf,max}}^{@95\%}$；
3. **二维「装调 × 面型」安全包络区**：在 $8\times 7$ 二维公差网格（每点 $N=250$）上绘制 95% / 90% 等良率安全边界曲线，直接服务光机装调与光学加工公差联合分配；
4. **Zemax ZOS-API 真实三维非线性 3 轮闭环复核**：直接在 `US6788387_Table3.zmx` 中对 23 片镜片插入坐标断点（Coordinate Break），注入真实 5-DOF 装调误差 + 中心厚度误差（$1.0\text{–}2.0\ \mu\text{m}$）+ 46 个光学表面矢高曲率误差（$1.5\text{–}2.0\text{ nm/面}$），通过 3 轮实测波前反馈与限位截断闭环求解，将线性灵敏度预测值与 Zemax 实测追迹值逐样本比对，验证线性 MC 框架的工程保真度。

---

## 5. Antigravity 与 Codex 成果差异及分工对照

| 对比维度 | Codex 成果（`docs/`、`cases/table3/`、`reference/`） | Antigravity 成果（`antigravity/`） |
| :--- | :--- | :--- |
| 核心定位 | 冻结单一基准 `4Z+4XY`（`L5,L9,L12,L17` + `L4,L6,L13,L15`）的可复现 500 台离线 MC 协议与参考包 | 多规模 Semi-Active 组合体系（7 组 `4Z+3XY` 至 `7Z+5XY`）选框对比、**一维/二维补偿极限边界标定**及 **Zemax 近极限非线性配对复核** |
| 交付验收红线 | 宽松基准：`NCE≤13 / IPD≤100 / RMS≤3.5 / AST≤65 nm` | 严苛双档：Balanced `5 / 40 / 5 / 25 nm` 与 Strict `3 / 25 / 3.5 / 15 nm` |
| 物理行程与 XY 约束 | 独立盒限位 `X/Y/Z ±50 μm`、`λ ±20 pm` | 标准离线圆盘限位 `Z ±150 μm`、`√(X²+Y²)≤100 μm`、`λ ±100 pm`，并同步对照 `±50 μm / ±20 pm` 紧凑限位敏感度 |
| 关键新增发现 | 证实紧凑 `4Z+4XY` 在 `13/100/3.5/65 nm` 红线下 500/500 达标 | 揭示在严苛红线（`NCE≤5 nm`）下：**5-XY（尤其含光阑下方 L21 的 `SA_5Z_5XY`）可将装调容限由 `0.64` 翻倍至 `1.25 μm/μrad`**；而高阶面型存在 **`2.06–2.23 nm` 刚体补偿物理墙** |
| 交付物形式 | Markdown 文档 + Python/JSON 可复现基准包 | 方法论文档 + **排版完整的中文 PDF 仿真报告** + 高清 1D/2D 包络与 Zemax 校验图 + 全流程可复现代码 |
