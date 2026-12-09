# Antigravity 独立研究成果（Semi-Active 功能框选型、补偿概率与补偿极限）

> **成果归属区分**：本目录（`antigravity/`）全部文档、PDF 报告、图表、统计结果与仿真脚本均为 **Google Antigravity** 独立产出；仓库既有的 `docs/`、`cases/table3/`、`reference/` 为 **Codex** 产出，二者完全独立存放，互不覆盖。

## 核心交付物导航

| 交付物 | 路径 | 说明 |
| :--- | :--- | :--- |
| **中文 PDF 仿真报告** | [Antigravity_SemiActive_Compensation_Limit_Report.pdf](Antigravity_SemiActive_Compensation_Limit_Report.pdf) | 4 页完整仿真报告：7 组选型、G1–G3 配对 MC、1D/2D 公差补偿极限、Zemax 非线性复核与工程建议 |
| **方法论文档** | [METHODOLOGY.md](METHODOLOGY.md) | 两层闭环评价架构（`Δiq = LM·Δx → IQ = Function(iq, ho)`）、6 项物理约束、v5 算法、极限扫描及 Antigravity vs Codex 对比 |
| **高清工程图表** | [figures/](figures/) | `fig1`（7 组达标率与行程）、`fig2`（1D 装调/面型极限）、`fig3`（2D 安全包络区）、`fig4`（Zemax 34 组闭环复核） |
| **结构化结果数据** | [data/](data/) | 7 组选型 JSON、N=500 MC 统计 JSON、1D/2D 极限扫描 JSON、Zemax 配对实测 JSON |
| **可复现核心脚本** | [code/](code/) | MATLAB v5 选框脚本、Python 硬限位求解器/MC/极限扫描、Zemax ZOS-API 复核脚本与 PDF 编译器 |

## 关键量化结论摘要（US6788387 Table 3，248 nm / NA=0.80）

- **交付红线（Balanced）**：`NCE ≤ 5.0 nm`, `IPD ≤ 40.0 nm`, `RMS ≤ 5.0 nm (20.1 mλ)`, `AST ≤ 25.0 nm`
- **推荐冠军方案**：**`SA_5Z_5XY`**（10 框 / 17 DOF：`Z=[L2,L9,L11,L13,L16]`，`XY=[L4,L5,L12,L14,L21]`）
  - **G1 精密公差（0.5 μm / 0.5 μrad + 1.0 nm）**：Balanced 良率 **100.0%**（Strict 98.8%），P95 行程 **16.3%**
  - **G2 工程公差（1.0 μm / 1.0 μrad + 1.5 nm）**：Balanced 良率 **98.4%**（Wilson 95% 下界 97.2%），P95 行程 **25.2%**
  - **95% 良率最大允许装调公差**：**1.25 μm / 1.25 μrad**（较 8 框 `SA_4Z_4XY` 的 0.64 μm/μrad 提升 **1.95×**）
  - **面型加工误差物理天花板**：刚体功能框体系在 **2.06–2.23 nm** 系统等效 RMS 处达到高阶不可校正极限
  - **Zemax ZOS-API 3 轮闭环复核**：G1 + 近极限 G2 共 12 组真实三维公差 + 46 面矢高误差样本 **12/12（100%）同时通过 Balanced 与 Strict 双标准**
