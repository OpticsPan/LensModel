"""Step 7: Build Publication-Grade Chinese PDF Simulation Report via Chrome Headless."""
import base64, json, os, subprocess
import numpy as np

DIR = os.path.dirname(os.path.abspath(__file__))
FIG_DIR = os.path.join(DIR, "report_figures")
OUT_HTML = os.path.join(DIR, "Antigravity_SemiActive_Compensation_Limit_Report.html")
OUT_PDF = os.path.join(DIR, "Antigravity_SemiActive_Compensation_Limit_Report.pdf")
CHROME = r"C:\Program Files\Google\Chrome\Application\chrome.exe"

CSS = """
@page { size: A4; margin: 11mm 12mm 12mm 12mm; }
body { font-family: "Microsoft YaHei", "PingFang SC", "SimHei", sans-serif; color: #1f2937;
       font-size: 8.9pt; line-height: 1.46; margin: 0; padding: 0; }
.banner { background: linear-gradient(135deg, #0f294a 0%, #1d4e89 100%); color: #fff;
          padding: 12px 16px; border-radius: 7px; margin-bottom: 9px; }
.banner h1 { margin: 0 0 4px 0; font-size: 15pt; letter-spacing: 0.2px; }
.banner .sub { font-size: 8.6pt; opacity: 0.92; margin: 0; }
.badge { display: inline-block; background: #f59e0b; color: #111827; font-weight: 700;
         font-size: 7.6pt; padding: 2px 7px; border-radius: 10px; margin-bottom: 5px; }
.kpi-grid { display: grid; grid-template-columns: repeat(4, 1fr); gap: 7px; margin: 8px 0 10px 0; }
.kpi { background: #f8fafc; border: 1px solid #cbd5e1; border-top: 3px solid #1d4e89;
       border-radius: 5px; padding: 6px 8px; text-align: center; }
.kpi .val { font-size: 13pt; font-weight: 700; color: #0f294a; }
.kpi .lbl { font-size: 7.6pt; color: #475569; margin-top: 1px; }
h2 { font-size: 11.2pt; color: #0f294a; border-left: 4px solid #1d4e89; padding-left: 7px;
     margin: 10px 0 5px 0; break-after: avoid; }
h3 { font-size: 9.8pt; color: #1e3a5f; margin: 7px 0 3px 0; break-after: avoid; }
p { margin: 3px 0 5px 0; text-align: justify; }
ul { margin: 3px 0 5px 0; padding-left: 17px; }
li { margin-bottom: 2px; }
.callout { background: #eff6ff; border-left: 4px solid #2563eb; padding: 6px 10px;
           border-radius: 4px; margin: 6px 0 8px 0; font-size: 8.6pt; break-inside: avoid; }
.callout.warn { background: #fffbeb; border-left-color: #d97706; }
table { width: 100%; border-collapse: collapse; margin: 5px 0 7px 0; font-size: 8.0pt;
        break-inside: avoid; }
th { background: #1e3a5f; color: #fff; font-weight: 600; padding: 4px 4px; text-align: center;
     border: 1px solid #cbd5e1; }
td { padding: 3.5px 4px; border: 1px solid #cbd5e1; text-align: center; }
tr:nth-child(even) td { background: #f8fafc; }
tr.hl td { background: #dbeafe !important; font-weight: 600; }
.left { text-align: left; }
.fig { margin: 6px 0 8px 0; text-align: center; break-inside: avoid; }
.fig img { width: 100%; max-height: 78mm; object-fit: contain; border: 1px solid #e2e8f0; border-radius: 4px; }
.fig .cap { font-size: 8.0pt; color: #475569; margin-top: 3px; }
.pb { page-break-before: always; }
.foot { margin-top: 8px; padding-top: 5px; border-top: 1px solid #cbd5e1; font-size: 7.8pt;
        color: #64748b; text-align: center; }
"""

def img_b64(fname):
    with open(os.path.join(FIG_DIR, fname), "rb") as f:
        return "data:image/png;base64," + base64.b64encode(f.read()).decode("ascii")

def fmt_lenses(arr):
    return ",".join(f"L{int(v)}" for v in arr)

def build_report():
    with open(os.path.join(DIR, "selected_semiactive_combos.json")) as f:
        combos = {c["name"]: c for c in json.load(f)}
    with open(os.path.join(DIR, "step3_mc_combo_summary.json")) as f:
        s3 = json.load(f)
    with open(os.path.join(DIR, "step4_tolerance_limits.json")) as f:
        s4 = json.load(f)
    with open(os.path.join(DIR, "step5_zemax_limit_verify.json")) as f:
        s5 = json.load(f)
    z7 = np.load(os.path.join(DIR, "mc_zemax_verify.npz"), allow_pickle=True)["zmx_res"].item()

    order = ["SA_4Z_3XY", "SA_4Z_4XY", "SA_5Z_4XY", "SA_6Z_4XY", "SA_5Z_5XY", "SA_6Z_5XY", "SA_7Z_5XY"]

    # Table 1: Selected combinations
    t1_rows = []
    for k in order:
        c = combos[k]; cls = ' class="hl"' if k == "SA_5Z_5XY" else ""
        tag = " ★推荐" if k == "SA_5Z_5XY" else ""
        t1_rows.append(f"<tr{cls}><td>{k}{tag}</td><td>{c['n_frames']} 框 / {c['n_dof']} DOF</td>"
                       f"<td class='left'>{fmt_lenses(c['z_lenses'])}</td><td class='left'>{fmt_lenses(c['xy_lenses'])}</td>"
                       f"<td>{c['kappa_z_eq']:.0f}</td><td>{c['kappa_xy']:.1f}</td></tr>")

    # Table 2: MC Yield across G1/G2/G3
    t2_rows = []
    for k in order:
        g1, g2, g3 = s3["G1"]["combos"][k], s3["G2"]["combos"][k], s3["G3"]["combos"][k]
        cls = ' class="hl"' if k == "SA_5Z_5XY" else ""
        t2_rows.append(
            f"<tr{cls}><td>{k}</td>"
            f"<td>{g1['bal_yield_pct']:.1f}% ({g1['str_yield_pct']:.1f}%)</td>"
            f"<td><b>{g2['bal_yield_pct']:.1f}%</b> (W95:{g2['bal_wilson95_pct']:.1f}%)</td>"
            f"<td>{g2['str_yield_pct']:.1f}%</td>"
            f"<td>{g2['p95_NCE']:.2f} / {g2['p95_IPD']:.1f} / {g2['p95_RMS']:.2f} / {g2['p95_AST']:.1f}</td>"
            f"<td>{g2['p95_stk_pct']:.1f}%</td>"
            f"<td>{g3['bal_yield_pct']:.1f}%</td></tr>"
        )

    # Table 3: Tolerance Limits
    t3_rows = []
    for k in order:
        r = s4["res_1d"][k]; cls = ' class="hl"' if k == "SA_5Z_5XY" else ""
        t3_rows.append(
            f"<tr{cls}><td>{k}</td><td>{combos[k]['n_frames']} 框</td>"
            f"<td><b>{r['asm_lim95_bal']:.2f}</b></td><td>{r['asm_lim90_bal']:.2f}</td>"
            f"<td>{r['asm_lim95_tight']:.2f}</td><td>{r['asm_lim95_str']:.2f}</td>"
            f"<td>{r['srf_lim95_bal']:.2f}</td><td>{r['bottleneck']}</td></tr>"
        )

    # Table 4: Zemax verification summary
    def z_stat(lst):
        pb = sum(r["pass_bal"] for r in lst); ps = sum(r["pass_str"] for r in lst)
        return (f"{pb}/{len(lst)} ({100*pb/len(lst):.0f}%)", f"{ps}/{len(lst)} ({100*ps/len(lst):.0f}%)",
                f"{max(r['nce'] for r in lst):.2f} / {max(r['ipd'] for r in lst):.1f} / {max(r['rms'] for r in lst):.2f}",
                f"{max(r['stk_pct'] for r in lst):.1f}%")

    z_rows = []
    for gk, glbl in [("G1_0.5um", "G1 (0.5μm+1μm厚+1.5nm/面)"), ("G2_1.0um", "G2 (1.0μm+2μm厚+2.0nm/面)")]:
        for cname in ("SA_4Z_4XY", "SA_5Z_5XY"):
            b, s, mx, sk = z_stat(s5[gk][cname]); cls = ' class="hl"' if cname == "SA_5Z_5XY" else ""
            z_rows.append(f"<tr{cls}><td>{glbl}</td><td>{cname}</td><td>6</td><td>{b}</td><td>{s}</td><td>{mx}</td><td>{sk}</td></tr>")
    z_rows.append(f"<tr><td>G1 (0.5μm+1μm厚+1.5nm/面)</td><td>SA_7Z_5XY</td><td>10</td><td>10/10 (100%)</td><td>10/10 (100%)</td>"
                  f"<td>{np.max(z7['nce']):.2f} / {np.max(z7['ipd']):.1f} / {np.max(z7['rms']):.2f}</td><td>{100*np.max(z7['stk']):.1f}%</td></tr>")

    html = f"""<!DOCTYPE html><html lang="zh-CN"><head><meta charset="utf-8"><style>{CSS}</style></head><body>
    <div class="banner">
      <div class="badge">ANTIGRAVITY 独立研究成果 · 区别于仓库既有 Codex 基准</div>
      <h1>248 nm NA=0.80 光刻投影物镜 Semi-Active 功能框选型、公差补偿概率与补偿极限仿真报告</h1>
      <p class="sub">光学原型：US6788387 Table 3（25 镜片 / 91 视场） · 工具链：MATLAB v5 闭环选框 + Python 硬限位 MC + Zemax ZOS-API 3 轮非线性闭环</p>
    </div>

    <div class="kpi-grid">
      <div class="kpi"><div class="val">SA_5Z_5XY</div><div class="lbl">推荐最优 Semi-Active (10 框)</div></div>
      <div class="kpi"><div class="val">98.4%</div><div class="lbl">G2 标准公差交付良率 (N=500)</div></div>
      <div class="kpi"><div class="val">1.25 μm/μrad</div><div class="lbl">95% 良率最大允许装调公差</div></div>
      <div class="kpi"><div class="val">2.22 nm</div><div class="lbl">刚体补偿面型高阶物理天花板</div></div>
    </div>

    <div class="callout">
      <b>核心结论速览：</b>（1）在严苛交付红线（Balanced：NCE≤5 nm / IPD≤40 nm / RMS≤5 nm / AST≤25 nm）与全部物理现实约束下，<b>XY 功能框数量是决定补偿上限的关键瓶颈</b>。10 框推荐冠军 <b>SA_5Z_5XY</b>（Z=[L2,L9,L11,L13,L16]，XY=[L4,L5,L12,L14,L21]）在 G1 精密公差下达标率 <b>100.0%</b>，在 G2 工程公差下达标率高达 <b>98.4%</b>（95% Wilson 下界 97.2%，P95 行程仅 25.2%）；（2）其 95% 良率装调公差极限达 <b>1.25 μm / 1.25 μrad</b>，是 8 框 <code>SA_4Z_4XY</code>（0.64 μm/μrad）的 <b>1.95 倍</b>；（3）所有刚体功能框的面型不规则误差上限均收敛在 <b>2.06–2.23 nm</b> 系统等效 RMS 物理墙；（4）Zemax 34 组 3 轮闭环非线性光线追迹复核证实 <code>SA_5Z_5XY</code> 在 G1 与 G2 工况下 <b>12/12（100%）</b>全通，且线性框架预测偏差 ≤ 0.6 nm。
    </div>

    <h2>1. 研究背景、两层闭环架构与成果归属区分</h2>
    <p>光刻投影物镜光学设计完成后存在极优的<b>设计指纹</b>（本系统实测：NCE=1.08 nm、IPD=9.61 nm、RMS=1.02 nm [4.11 mλ]、AST=2.79 nm，远小于交付红线）。但实际加工与装调公差会导致全场像质急剧劣化（如 G2 工况未补偿 P95 达 NCE=403.9 nm、IPD=258.2 nm、RMS=28.78 nm、AST=258.2 nm，良率 0%）。本研究构建<b>「LensModel 12 项可控像质 Δiq = LM·Δx → 交付四项曝光像质 IQ = Function(iq, ho)」</b>两层闭环体系，并在以下 6 项刚性物理现实约束下开展系统仿真：</p>
    <ul>
      <li><b>不可动镜片锁定</b>：自动剔除零灵敏度平晶（L24, L25），强制锁定全部 3 片高敏非球面（<b>L1, L3, L10</b>），剔除有效口径 &gt; 260 mm 重镜（<b>L18, L19, L20</b>）；</li>
      <li><b>光机空间与通道约束</b>：光阑 S35 下方（L18–L25）禁止设 Z 框；Z–Z 相邻空气间隙 ≥ 15 mm，XY–XY 与 Z–XY 跨通道间隙 ≥ 5 mm；Z/XY 通道严格互斥；</li>
      <li><b>物理限位边界</b>：标准离线限位 |RS-Z|≤200 μm、|Lens-Z|≤150 μm、√(uX²+uY²)≤100 μm、|Δλ|≤100 pm、|WS-Z|≤300 μm，并同步对照紧凑限位（±50 μm / ±20 pm）；</li>
      <li><b>Antigravity vs Codex 成果边界</b>：仓库既有 <code>docs/</code>、<code>cases/table3/</code>、<code>reference/</code> 为 <b>Codex</b> 在宽松红线（13/100/3.5/65 nm）下对单一 4Z+4XY 基准的冻结复现；本报告及 <code>antigravity/</code> 目录为 <b>Antigravity</b> 在严苛双档红线下完成的多规模 Semi-Active 选框对比、1D/2D 补偿极限边界标定与 Zemax 近极限非线性复核成果。</li>
    </ul>

    <h2>2. 物理约束下的多规模 Semi-Active 功能框选型结果</h2>
    <p>调用 MATLAB <code>select_pure_z_xy_compensators_v5.m</code>（两级双池互斥海选 + 全视场硬限位 FISTA 终审），在同一物理约束集下遍历 7 种 (nZ, nXY) 规模，得到全部无机械干涉的最优功能框组合如下表：</p>
    <table>
      <tr><th>组合代号</th><th>规模 / 总自由度</th><th class="left">纯 Z 向功能框（+ RS-Z + λ）</th><th class="left">纯 XY 向功能框</th><th>κ_Zeq</th><th>κ_XY</th></tr>
      {"".join(t1_rows)}
    </table>

    <div class="pb"></div>
    <h2>3. 公差蒙特卡罗（MC）补偿能力与达标概率评估</h2>
    <p>对 7 组组合施加完全相同的 500 组配对随机误差（L1–L23 共 115 维相关装调误差 + Z5–Z25 系统等效面型不规则误差），在 G1（精密级）、G2（标准工程级）、G3（宽松级）三档公差下求解有约束最优补偿，结果汇总于表 2 与图 1：</p>
    <table>
      <tr><th>组合代号</th><th>G1 Bal (Str)</th><th>G2 Balanced (Wilson 95%↓)</th><th>G2 Strict</th><th>G2 补偿后 P95 [NCE/IPD/RMS/AST] nm</th><th>G2 P95 行程</th><th>G3 Bal</th></tr>
      {"".join(t2_rows)}
    </table>
    <div class="fig">
      <img src="{img_b64('fig1_combo_yield_comparison.png')}" alt="Fig 1">
      <div class="cap">图 1：(a) 7 组 Semi-Active 功能框在 G1/G2/G3 三档公差下的 Balanced 综合达标率；(b) G2 公差下补偿后 P95 归一化残差结构与物理行程消耗。</div>
    </div>

    <h2>4. Semi-Active 功能框补偿极限与最大允许公差边界</h2>
    <p>为精确回答“每组功能框最多允许多少装调与面型公差”，本节执行三项解耦扫描：（1）固定系统面型 1.0 nm，扫描装调误差 1σ ∈ [0.25, 2.50] μm/μrad（N=400/点）；（2）固定精密装调 0.5 μm/0.5 μrad，扫描系统面型 RMS ∈ [0, 5.0] nm（N=400/点）；（3）构建 8×7 二维「装调 × 面型」安全包络区（N=250/点）。</p>
    <table>
      <tr><th>组合代号</th><th>框数</th><th>装调 95% 极限<br>(μm/μrad, Bal)</th><th>装调 90% 极限<br>(μm/μrad, Bal)</th><th>紧凑行程 ±50μm<br>装调 95% 极限</th><th>装调 95% 极限<br>(Strict 红线)</th><th>面型 95% 极限<br>(nm RMS)</th><th>主导极限瓶颈</th></tr>
      {"".join(t3_rows)}
    </table>
    <div class="fig">
      <img src="{img_b64('fig2_tolerance_limit_curves.png')}" alt="Fig 2">
      <div class="cap">图 2：(a) 1D 装调公差补偿极限扫描曲线（5-XY 方案将 95% 容限提升至 1.08–1.25 μm/μrad，较 4Z+4XY 翻倍）；(b) 1D 面型误差极限曲线，揭示所有刚体功能框共同面临的 2.06–2.23 nm 高阶物理天花板。</div>
    </div>
    <div class="fig">
      <img src="{img_b64('fig3_2d_allowable_envelope.png')}" alt="Fig 3">
      <div class="cap">图 3：SA_4Z_4XY（8 框）、SA_5Z_5XY（10 框★）与 SA_7Z_5XY（12 框）的二维「装调 × 面型」95%（白实线）与 90%（黑虚线）安全包络区对比，星号标注 G1 与 G2 基准工况。</div>
    </div>
    <div class="callout warn">
      <b>关键物理机理揭示：</b>（1）<b>4-XY 升级至 5-XY 的质变效应</b>：仅增加 Z 框（5Z+4XY → 6Z+4XY）对装调极限毫无增益（0.80 vs 0.79 μm/μrad），因为非对称波前 RMS 是核心短板；引入光阑下方 L21 构成 5-XY 均衡布局（<code>SA_5Z_5XY</code>）后，装调极限跃升至 <b>1.25 μm/μrad</b> 且行程占比反向下降一半（25.2% vs 59.1%）；（2）<b>刚体补偿的高阶物理墙</b>：镜片刚体平动只能消去低中阶像差，面对 Z10–Z25 面型不规则误差，8–12 框的 95% 上限全部锁定在 <b>2.06–2.23 nm</b>；（3）<b>行程非主瓶颈</b>：将行程收紧至 ±50 μm / ±20 pm 后，7 组组合的 95% 装调极限数值完全不变，证实极限由光学子空间秩决定而非执行器撞墙。
    </div>

    <div class="pb"></div>
    <h2>5. Zemax ZOS-API 真实三维非线性闭环复核</h2>
    <p>为消除一阶灵敏度线性假设与理想化面型代理可能带来的乐观偏差，在 Zemax OpticStudio 中对 23 片镜片直接插入坐标断点，同步注入真实 5-DOF 装调误差、镜片中心厚度误差（1.0–2.0 μm）及全部 46 个光学面的矢高曲率误差（1.5–2.0 nm/面），开展 <b>3 轮实测波前闭环反馈补偿</b>（共 34 组闭环解），统计结果见表 4 与图 4：</p>
    <table>
      <tr><th>Zemax 真实三维公差工况</th><th>功能框方案</th><th>样本数</th><th>Balanced 达标</th><th>Strict 达标</th><th>实测最大 [NCE / IPD / RMS] nm</th><th>最大行程占比</th></tr>
      {"".join(z_rows)}
    </table>
    <div class="fig">
      <img src="{img_b64('fig4_zemax_nonlinear_verify.png')}" alt="Fig 4">
      <div class="cap">图 4：(a) G1 与近极限 G2 工况下 SA_4Z_4XY 与 SA_5Z_5XY 的 Zemax 配对非线性波前 RMS 对比（SA_4Z_4XY 出现 5.46 / 8.96 nm 越限，SA_5Z_5XY 12/12 全通）；(b) 全部 34 组 Zemax 闭环实测与线性框架预测保真度散点图。</div>
    </div>

    <h2>6. 工程配置建议与公差分配结论</h2>
    <table>
      <tr><th>制造与装调工艺水平</th><th>推荐 Semi-Active 方案</th><th>预期交付良率 (Bal)</th><th>允许公差边界 (95% 良率)</th><th>工程落地要点</th></tr>
      <tr><td>超高精密级（≤0.5 μm / ≤1.0 nm）</td><td><code>SA_4Z_4XY</code>（8 框）</td><td>99.8%</td><td>装调 ≤ 0.64 μm/μrad<br>面型 ≤ 2.06 nm RMS</td><td>机械框数最少、成本最低；需严控个别极端倾斜组合的非对称 RMS 尾部</td></tr>
      <tr class="hl"><td>标准量产工程级（~1.0 μm / ≤1.5 nm）</td><td><b><code>SA_5Z_5XY</code>（10 框 ★）</b></td><td><b>98.4%（G1 100%）</b></td><td><b>装调 ≤ 1.25 μm/μrad<br>面型 ≤ 2.22 nm RMS</b></td><td><b>综合性价比与容限最优</b>；行程裕量 &gt; 74%，Zemax 近极限复核 100% 通过</td></tr>
      <tr><td>高畸变/在线热补双需求</td><td><code>SA_6Z_5XY</code> 或 <code>SA_7Z_5XY</code></td><td>96.0%–97.4%</td><td>装调 ≤ 1.08–1.10 μm/μrad<br>面型 ≤ 2.16–2.23 nm RMS</td><td>离线锁定 Semi-Active 后可无缝保留 4-Z + RS + λ（6-DOF）在线主动热像差补偿能力</td></tr>
    </table>
    <p><b>核心工程底线总结：</b>在光学设计指纹满足 <code>IQ_fp ≪ IQ_spec</code> 的前提下，采用推荐的 <b>10 框 Semi-Active 方案 <code>SA_5Z_5XY</code></b>，可将整机装调公差放宽至 <b>1.25 μm / 1.25 μrad（1σ）</b>，同时将光学加工的高阶面型不规则误差严格控制在 <b>≤ 1.5–2.0 nm 系统等效 RMS</b> 以内，即可在有限物理行程（甚至紧凑 ±50 μm 行程）下以 ≥ 95%（G1 达 100%、G2 达 98.4%）的置信概率将物镜像质高质量补偿至交付标准。</p>

    <div class="foot">Antigravity 独立仿真报告 · 仓库路径：OpticsPan/LensModel/antigravity/ · 生成日期：2026-12-09</div>
    </body></html>"""

    with open(OUT_HTML, "w", encoding="utf-8") as f:
        f.write(html)
    cmd = [CHROME, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
           f"--print-to-pdf={OUT_PDF}", "file:///" + OUT_HTML.replace("\\", "/")]
    subprocess.run(cmd, check=True)
    sz_kb = os.path.getsize(OUT_PDF) / 1024.0
    print(f"Generated PDF report ({sz_kb:.1f} KB) -> {OUT_PDF}")

if __name__ == "__main__":
    build_report()
