"""Step 3: Paired Tolerance MC Yield Benchmark across 7 Algorithm-Selected Semi-Active Combos."""
import json
import math
import os
import sys
import time
import numpy as np
import pandas as pd

DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(DIR)
sys.path.insert(0, DIR)
from iq_metrics import SC_DIST, DEFAULT_IQ_SPEC, STRICT_IQ_SPEC, evaluate_IQ
from comp_solver import BoundedCompensator
from mc_engine import generate_mc_samples, summarize_metrics


def wilson_lower(k, n, z=1.6448536):
    p = k / n
    denom = 1.0 + z * z / n
    center = p + z * z / (2.0 * n)
    rad = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)
    return max(0.0, (center - rad) / denom)


def main():
    t0 = time.time()
    fp = np.load(os.path.join(ROOT, "mc_nominal_fp.npz"))
    x_f, y_f = fp["x_f"], fp["y_f"]
    Nf = len(x_f)
    Z_fp = fp["Z_nom"].copy()
    Z_fp[1, :] -= fp["dx_nom_nm"] / SC_DIST
    Z_fp[2, :] -= fp["dy_nom_nm"] / SC_DIST
    Z_fp_flat = Z_fp.reshape((-1,), order="F")

    S_full = pd.read_csv(os.path.join(ROOT, "sensitivity_matrix.csv")).iloc[:, 7:].to_numpy(dtype=np.float64)
    with open(os.path.join(DIR, "selected_semiactive_combos.json"), "r") as f:
        combos = json.load(f)

    grades = [
        ("G1", "G1 (0.5um/0.5urad + 1.0nm Surf)", 0.5, 0.5, 1.0),
        ("G2", "G2 (1.0um/1.0urad + 1.5nm Surf)", 1.0, 1.0, 1.5),
        ("G3", "G3 (2.0um/2.0urad + 2.0nm Surf)", 2.0, 2.0, 2.0),
    ]
    n_mc = 500
    summary = {}
    raw_store = {}

    # Pre-instantiate one dummy compensator to grab ops for uncompensated stats
    ops0 = BoundedCompensator(S_full, x_f, y_f, combos[0]["z_lenses"], combos[0]["xy_lenses"]).ops

    for gkey, gname, s_xyz, s_tilt, s_surf in grades:
        Z_ini = generate_mc_samples(S_full, Z_fp_flat, Nf, n_mc, s_xyz, s_tilt, s_surf, seed=2026)
        ini_r = [evaluate_IQ(Z_ini[:, m].reshape((25, Nf), order="F"), ops0, DEFAULT_IQ_SPEC) for m in range(n_mc)]
        ini_p95 = {k: float(np.percentile([r[f"{k}_nm"] for r in ini_r], 95)) for k in ("NCE", "IPD", "RMS", "AST")}
        ini_pass = float(100.0 * np.mean([r["pass"] for r in ini_r]))
        print(f"\n=== {gname} (N={n_mc}) | Uncomp Yield={ini_pass:.1f}% | P95: NCE={ini_p95['NCE']:.1f}, IPD={ini_p95['IPD']:.1f}, RMS={ini_p95['RMS']:.2f}, AST={ini_p95['AST']:.1f} nm ===")
        summary[gkey] = {"label": gname, "tol": [s_xyz, s_tilt, s_surf], "ini_yield_pct": ini_pass, "ini_p95": ini_p95, "combos": {}}

        for c in combos:
            cname = c["name"]
            comp = BoundedCompensator(S_full, x_f, y_f, c["z_lenses"], c["xy_lenses"], iq_spec=DEFAULT_IQ_SPEC)
            _, Z_cmp, max_stk, sat_mask = comp.solve_batch(Z_ini)
            sb = summarize_metrics(Z_cmp, comp, max_stk, sat_mask, DEFAULT_IQ_SPEC)
            ss = summarize_metrics(Z_cmp, comp, max_stk, sat_mask, STRICT_IQ_SPEC)
            k_bal = int(round(sb["yield_pct"] / 100.0 * n_mc))
            rec = {
                "n_frames": c["n_frames"], "n_dof": c["n_dof"],
                "z_lenses": c["z_lenses"], "xy_lenses": c["xy_lenses"],
                "bal_yield_pct": sb["yield_pct"],
                "bal_wilson95_pct": float(100.0 * wilson_lower(k_bal, n_mc)),
                "str_yield_pct": ss["yield_pct"],
                "p95_NCE": sb["p95_NCE"], "p95_IPD": sb["p95_IPD"],
                "p95_RMS": sb["p95_RMS"], "p95_AST": sb["p95_AST"],
                "p95_stk_pct": sb["p95_stk"], "sat_pct": sb["sat_pct"],
                "fail_act_pct": sb["fail_act"], "fail_low_pct": sb["fail_low"], "fail_ho_pct": sb["fail_ho"],
            }
            summary[gkey]["combos"][cname] = rec
            raw_store[f"{gkey}_{cname}"] = np.vstack([sb["nce"], sb["ipd"], sb["rms"], sb["ast"], sb["max_stk"]])
            print(f"  {cname:10s} ({c['n_frames']:2d}fr/{c['n_dof']:2d}dof) | Bal={rec['bal_yield_pct']:5.1f}% (W95={rec['bal_wilson95_pct']:5.1f}%) Str={rec['str_yield_pct']:5.1f}% | "
                  f"P95[{rec['p95_NCE']:4.2f},{rec['p95_IPD']:4.1f},{rec['p95_RMS']:4.2f},{rec['p95_AST']:4.1f}] | Stk95={rec['p95_stk_pct']:4.1f}% | Fail(A/L/H)={rec['fail_act_pct']:2.0f}/{rec['fail_low_pct']:3.0f}/{rec['fail_ho_pct']:2.0f}%")

    with open(os.path.join(DIR, "step3_mc_combo_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    np.savez_compressed(os.path.join(DIR, "step3_mc_combo_results.npz"), **raw_store)
    print(f"\nStep 3 finished in {time.time() - t0:.1f}s -> saved step3_mc_combo_summary.json & .npz")


if __name__ == "__main__":
    main()
