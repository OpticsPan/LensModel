"""Step 6a: Generate Publication Figures 1 & 2 for Semi-Active Compensation Report."""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DIR = os.path.dirname(os.path.abspath(__file__))
FIG_DIR = os.path.join(DIR, "report_figures")
os.makedirs(FIG_DIR, exist_ok=True)

plt.rcParams.update({
    "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "font.size": 9.5,
})

with open(os.path.join(DIR, "step3_mc_combo_summary.json")) as f:
    s3 = json.load(f)
with open(os.path.join(DIR, "step4_tolerance_limits.json")) as f:
    s4 = json.load(f)

order = ["SA_4Z_3XY", "SA_4Z_4XY", "SA_5Z_4XY", "SA_6Z_4XY", "SA_5Z_5XY", "SA_6Z_5XY", "SA_7Z_5XY"]
short = ["4Z+3XY\n(7框)", "4Z+4XY\n(8框)", "5Z+4XY\n(9框)", "6Z+4XY\n(10框)", "5Z+5XY\n(10框★)", "6Z+5XY\n(11框)", "7Z+5XY\n(12框)"]

# ---- Figure 1: Yield across G1/G2/G3 & G2 Normalized IQ / Stroke ----
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.9), dpi=180)
x = np.arange(len(order))
w = 0.25
for gi, (gk, lbl, col) in enumerate([("G1", "G1 (0.5μm+1.0nm)", "#2ca02c"),
                                     ("G2", "G2 (1.0μm+1.5nm)", "#1f77b4"),
                                     ("G3", "G3 (2.0μm+2.0nm)", "#d62728")]):
    vals = [s3[gk]["combos"][k]["bal_yield_pct"] for k in order]
    bars = ax1.bar(x + (gi - 1) * w, vals, w, color=col, alpha=0.88, label=lbl)
    for b, v in zip(bars, vals):
        if v >= 15:
            ax1.text(b.get_x() + b.get_width() / 2, v + 1.2, f"{v:.0f}%", ha="center", va="bottom", fontsize=7.2)
ax1.axhline(95.0, color="#444444", ls="--", lw=1.1, label="95% 交付良率目标")
ax1.set_xticks(x); ax1.set_xticklabels(short, fontsize=8.3)
ax1.set_ylim(0, 126); ax1.set_ylabel("Balanced 综合达标率 [%]")
ax1.set_title("(a) 7 组 Semi-Active 功能框在 G1/G2/G3 公差下的达标率 (N=500)")
ax1.legend(fontsize=8, loc="upper left", ncol=2); ax1.grid(axis="y", alpha=0.3)

# Right panel: G2 P95 normalized residuals + stroke line
w2 = 0.20
for mi, (mk, sp, lbl, col) in enumerate([("p95_NCE", 5.0, "NCE / 5nm", "#1f77b4"),
                                         ("p95_IPD", 40.0, "IPD / 40nm", "#2ca02c"),
                                         ("p95_RMS", 5.0, "RMS / 5nm", "#d62728"),
                                         ("p95_AST", 25.0, "AST / 25nm", "#9467bd")]):
    vals = [s3["G2"]["combos"][k][mk] / sp for k in order]
    ax2.bar(x + (mi - 1.5) * w2, vals, w2, color=col, alpha=0.85, label=lbl)
ax2.axhline(1.0, color="red", ls="--", lw=1.2, label="交付上限 (1.0)")
ax2_r = ax2.twinx()
stks = [s3["G2"]["combos"][k]["p95_stk_pct"] for k in order]
ax2_r.plot(x, stks, "ko-", lw=1.6, ms=5, label="P95 最大行程占比 (%)")
ax2_r.set_ylim(0, 90); ax2_r.set_ylabel("P95 物理行程占比 [%]")
ax2.set_xticks(x); ax2.set_xticklabels(short, fontsize=8.3)
ax2.set_ylim(0, 2.2); ax2.set_ylabel("G2 工况 P95 归一化指标 (IQ / IQ_spec)")
ax2.set_title("(b) G2 公差下补偿后 P95 残差结构与物理行程消耗")
h1, l1 = ax2.get_legend_handles_labels(); h2, l2 = ax2_r.get_legend_handles_labels()
ax2.legend(h1 + h2, l1 + l2, fontsize=7.6, loc="upper right", ncol=2); ax2.grid(axis="y", alpha=0.3)
plt.tight_layout()
fig.savefig(os.path.join(FIG_DIR, "fig1_combo_yield_comparison.png"))
plt.close(fig)

# ---- Figure 2: 1D Tolerance Compensation Limit Curves ----
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.8), dpi=180)
asm_g = np.asarray(s4["asm_grid"])
srf_g = np.asarray(s4["surf_grid"])
styles = [
    ("SA_4Z_3XY", "4Z+3XY (7框)", "#7f7f7f", ":", "v"),
    ("SA_4Z_4XY", "4Z+4XY (8框)", "#d62728", "--", "s"),
    ("SA_5Z_4XY", "5Z+4XY (9框)", "#ff7f0e", "-.", "^"),
    ("SA_6Z_4XY", "6Z+4XY (10框)", "#8c564b", ":", "d"),
    ("SA_5Z_5XY", "5Z+5XY (10框★)", "#1f77b4", "-", "o"),
    ("SA_6Z_5XY", "6Z+5XY (11框)", "#2ca02c", "-", "P"),
    ("SA_7Z_5XY", "7Z+5XY (12框)", "#9467bd", "--", "D"),
]
for k, lbl, col, ls, mk in styles:
    r = s4["res_1d"][k]
    lw = 2.4 if k == "SA_5Z_5XY" else 1.5
    ax1.plot(asm_g, r["y_asm_bal"], color=col, ls=ls, marker=mk, ms=4.5, lw=lw,
             label=f"{lbl} [95%极限={r['asm_lim95_bal']:.2f}μm]")
    ax2.plot(srf_g, r["y_srf_bal"], color=col, ls=ls, marker=mk, ms=4.5, lw=lw,
             label=f"{lbl} [95%极限={r['srf_lim95_bal']:.2f}nm]")

ax1.axhline(95.0, color="red", ls="--", lw=1.1, alpha=0.8)
ax1.axvline(1.25, color="#1f77b4", ls=":", lw=1.1, alpha=0.7)
ax1.annotate("SA_5Z_5XY\n1.25 μm/μrad", xy=(1.25, 95), xytext=(1.55, 84),
             arrowprops=dict(arrowstyle="->", color="#1f77b4"), fontsize=8.5, color="#1f77b4", fontweight="bold")
ax1.set_xlabel("镜片装调误差 1σ (X/Y/Z 单位 μm，Rx/Ry 单位 μrad) [固定系统面型 1.0 nm]")
ax1.set_ylabel("Balanced 综合达标率 [%]"); ax1.set_ylim(0, 106); ax1.set_xlim(0.2, 2.55)
ax1.set_title("(a) 装调公差补偿极限扫描 (N=400)")
ax1.legend(fontsize=7.6, loc="lower left"); ax1.grid(alpha=0.3)

ax2.axhline(95.0, color="red", ls="--", lw=1.1, alpha=0.8)
ax2.axvspan(2.06, 2.23, color="orange", alpha=0.18, label="刚体补偿高阶物理墙 (2.06–2.23 nm)")
ax2.set_xlabel("系统等效面型不规则误差 RMS [nm] [固定装调 0.5 μm / 0.5 μrad]")
ax2.set_ylabel("Balanced 综合达标率 [%]"); ax2.set_ylim(0, 106); ax2.set_xlim(0, 5.1)
ax2.set_title("(b) 面型加工误差补偿极限扫描 (N=400)")
ax2.legend(fontsize=7.6, loc="lower left"); ax2.grid(alpha=0.3)
plt.tight_layout()
fig.savefig(os.path.join(FIG_DIR, "fig2_tolerance_limit_curves.png"))
plt.close(fig)
print("Saved fig1 & fig2 ->", FIG_DIR)
