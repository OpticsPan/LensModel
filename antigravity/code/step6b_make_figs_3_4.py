"""Step 6b: Generate Publication Figures 3 (2D Envelope) & 4 (Zemax Nonlinear Verification)."""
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

with open(os.path.join(DIR, "step4_tolerance_limits.json")) as f:
    s4 = json.load(f)
with open(os.path.join(DIR, "step5_zemax_limit_verify.json")) as f:
    s5 = json.load(f)
z7 = np.load(os.path.join(DIR, "mc_zemax_verify.npz"), allow_pickle=True)["zmx_res"].item()

# ---- Figure 3: 2D Safe Operating Region (Assembly x Surface) ----
fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.4), dpi=180, sharey=True)
asm_2d = np.asarray(s4["asm_2d"])
srf_2d = np.asarray(s4["srf_2d"])
A, S_g = np.meshgrid(asm_2d, srf_2d)
panels = [
    ("SA_4Z_4XY", "(a) SA_4Z_4XY (8 框紧凑方案)"),
    ("SA_5Z_5XY", "(b) SA_5Z_5XY (10 框推荐冠军 ★)"),
    ("SA_7Z_5XY", "(c) SA_7Z_5XY (12 框全规模方案)"),
]
for ax, (k, title) in zip(axes, panels):
    Z = np.asarray(s4["grid_2d"][k])
    cf = ax.contourf(A, S_g, Z, levels=np.linspace(0, 100, 21), cmap="RdYlGn", vmin=0, vmax=100)
    cs95 = ax.contour(A, S_g, Z, levels=[95.0], colors=["white"], linewidths=2.2)
    ax.clabel(cs95, fmt="95%%", fontsize=8.5, inline=True)
    cs90 = ax.contour(A, S_g, Z, levels=[90.0], colors=["#111111"], linestyles="--", linewidths=1.3)
    ax.clabel(cs90, fmt="90%%", fontsize=8.0, inline=True)
    ax.scatter([0.5, 1.0], [1.0, 1.5], marker="*", s=85, c=["cyan", "yellow"], edgecolors="black", zorder=5)
    ax.text(0.54, 0.80, "G1", color="black", fontsize=8.2, fontweight="bold")
    ax.text(1.04, 1.32, "G2", color="black", fontsize=8.2, fontweight="bold")
    ax.set_xlabel("装调公差 1σ [μm / μrad]")
    ax.set_title(title)
    ax.grid(alpha=0.25, color="gray")
axes[0].set_ylabel("系统等效面型误差 RMS [nm]")
fig.suptitle("二维「装调误差 × 面型误差」95% 良率安全包络区对比（每网格点 N=250）", fontsize=11.5, fontweight="bold")
fig.subplots_adjust(left=0.06, right=0.88, bottom=0.14, top=0.84, wspace=0.10)
cax = fig.add_axes([0.90, 0.14, 0.016, 0.70])
cbar = fig.colorbar(cf, cax=cax)
cbar.set_label("Balanced 交付良率 [%]")
fig.savefig(os.path.join(FIG_DIR, "fig3_2d_allowable_envelope.png"))
plt.close(fig)

# ---- Figure 4: Zemax ZOS-API 3-Iter Nonlinear Verification ----
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.8), dpi=180)
labels, r4_rms, r5_rms, r4_nce, r5_nce = [], [], [], [], []
for gk, tag in [("G1_0.5um", "G1"), ("G2_1.0um", "G2")]:
    for i in range(6):
        labels.append(f"{tag}\n#{i+1}")
        r4_rms.append(s5[gk]["SA_4Z_4XY"][i]["rms"]); r5_rms.append(s5[gk]["SA_5Z_5XY"][i]["rms"])
        r4_nce.append(s5[gk]["SA_4Z_4XY"][i]["nce"]); r5_nce.append(s5[gk]["SA_5Z_5XY"][i]["nce"])

x = np.arange(len(labels)); w = 0.36
ax1.bar(x - w / 2, r4_rms, w, color="#d62728", alpha=0.82, label="SA_4Z_4XY (8框) 波前 RMS")
ax1.bar(x + w / 2, r5_rms, w, color="#1f77b4", alpha=0.90, label="SA_5Z_5XY (10框★) 波前 RMS")
ax1.axhline(5.0, color="red", ls="--", lw=1.2, label="Balanced RMS 红线 (5.0 nm)")
ax1.axhline(3.5, color="darkorange", ls=":", lw=1.1, label="Strict RMS 红线 (3.5 nm)")
ax1.axvline(5.5, color="gray", ls="-.", lw=1.0)
ax1.text(2.5, 10.3, "G1 精度 (0.5μm+1.5nm/面)", ha="center", fontsize=8.5, fontweight="bold")
ax1.text(8.5, 10.3, "G2 近极限 (1.0μm+2.0nm/面)", ha="center", fontsize=8.5, fontweight="bold")
ax1.set_xticks(x); ax1.set_xticklabels(labels, fontsize=7.8)
ax1.set_ylim(0, 11.2); ax1.set_ylabel("Zemax 3 轮闭环补偿后全场最大 RMS [nm]")
ax1.set_title("(a) Zemax 配对非线性复核：SA_4Z_4XY vs SA_5Z_5XY")
ax1.legend(fontsize=7.6, loc="upper right", bbox_to_anchor=(0.99, 0.90)); ax1.grid(axis="y", alpha=0.3)

# Right panel: Linear prediction vs Zemax 3-iter raytrace across all 22 cases
pts = {"NCE": ([], [], 5.0, "o", "#1f77b4"), "IPD": ([], [], 40.0, "s", "#2ca02c"),
       "RMS": ([], [], 5.0, "^", "#d62728"), "AST": ([], [], 25.0, "D", "#9467bd")}
for gk in ("G1_0.5um", "G2_1.0um"):
    for cname in ("SA_4Z_4XY", "SA_5Z_5XY"):
        for r in s5[gk][cname]:
            for k, kl in [("NCE", "nce"), ("IPD", "ipd"), ("RMS", "rms"), ("AST", "ast")]:
                sp = pts[k][2]
                pts[k][0].append(r[f"lin_{kl}"] / sp); pts[k][1].append(r[kl] / sp)
for k, kl in [("NCE", "nce"), ("IPD", "ipd"), ("RMS", "rms"), ("AST", "ast")]:
    sp = pts[k][2]
    pts[k][0].extend((np.asarray(z7[f"lin_{kl}"]) / sp).tolist())
    pts[k][1].extend((np.asarray(z7[kl]) / sp).tolist())

for k, (xl, yz, sp, mk, col) in pts.items():
    ax2.scatter(xl, yz, marker=mk, color=col, s=28, alpha=0.80, label=f"{k} / {sp:.0f}nm")
ax2.plot([0, 2.0], [0, 2.0], "k--", lw=1.1, label="y = x (完全一致)")
ax2.set_xlim(0, 1.95); ax2.set_ylim(0, 1.95)
ax2.set_xlabel("线性灵敏度框架预测值 (IQ / IQ_spec)")
ax2.set_ylabel("Zemax 3 轮非线性光线追迹实测值 (IQ / IQ_spec)")
ax2.set_title("(b) 线性 MC 框架 vs Zemax 实测保真度校验 (共 34 组闭环解)")
ax2.legend(fontsize=8, loc="upper left"); ax2.grid(alpha=0.3)
plt.tight_layout()
fig.savefig(os.path.join(FIG_DIR, "fig4_zemax_nonlinear_verify.png"))
plt.close(fig)
print("Saved fig3 & fig4 ->", FIG_DIR)
