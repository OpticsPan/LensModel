"""Step 4: Compensation Limit & Maximum Allowable Tolerance Boundary Sweep."""
import json
import os
import sys
import time
import numpy as np
import pandas as pd

DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(DIR)
sys.path.insert(0, DIR)
from iq_metrics import SC_DIST, DEFAULT_IQ_SPEC, STRICT_IQ_SPEC
from comp_solver import BoundedCompensator, DEFAULT_STROKE_LIMITS
from mc_engine import generate_mc_samples, summarize_metrics


def interp_limit(x_grid, y_pct, target=95.0):
    """Find largest x where yield >= target (linear interpolation on first crossing)."""
    if y_pct[0] < target:
        return 0.0
    for i in range(len(x_grid) - 1):
        if y_pct[i] >= target and y_pct[i + 1] < target:
            t = (y_pct[i] - target) / max(y_pct[i] - y_pct[i + 1], 1e-9)
            return float(x_grid[i] + t * (x_grid[i + 1] - x_grid[i]))
    return float(x_grid[-1])


def bottleneck_metric(sb):
    ratios = {
        "NCE": sb["p95_NCE"] / DEFAULT_IQ_SPEC["NCE_nm"],
        "IPD": sb["p95_IPD"] / DEFAULT_IQ_SPEC["IPD_nm"],
        "RMS": sb["p95_RMS"] / DEFAULT_IQ_SPEC["RMS_nm"],
        "AST": sb["p95_AST"] / DEFAULT_IQ_SPEC["AST_nm"],
    }
    return max(ratios, key=ratios.get)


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

    n_mc = 400
    asm_grid = np.array([0.25, 0.40, 0.50, 0.65, 0.80, 1.00, 1.20, 1.40, 1.60, 1.80, 2.00, 2.50])
    surf_grid = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0])
    tight_limits = {"RS_Z_um": 200.0, "Lens_Z_um": 50.0, "Lens_XY_um": 50.0, "Lambda_pm": 20.0, "WS_Z_um": 100.0}

    # Pre-generate paired samples for 1D sweeps
    Z_asm_list = [generate_mc_samples(S_full, Z_fp_flat, Nf, n_mc, a, a, 1.0, seed=3000 + i) for i, a in enumerate(asm_grid)]
    Z_srf_list = [generate_mc_samples(S_full, Z_fp_flat, Nf, n_mc, 0.5, 0.5, s, seed=4000 + i) for i, s in enumerate(surf_grid)]

    res_1d = {}
    print("=== 1D Tolerance Limits (Balanced Spec 5/40/5/25nm, N=400) ===")
    for c in combos:
        cname = c["name"]
        comp_std = BoundedCompensator(S_full, x_f, y_f, c["z_lenses"], c["xy_lenses"], limits=DEFAULT_STROKE_LIMITS, iq_spec=DEFAULT_IQ_SPEC)
        comp_tht = BoundedCompensator(S_full, x_f, y_f, c["z_lenses"], c["xy_lenses"], limits=tight_limits, iq_spec=DEFAULT_IQ_SPEC)

        y_asm_bal, y_asm_str, y_asm_tht, stk_asm = [], [], [], []
        bn_at_lim = "RMS"
        for idx, Zi in enumerate(Z_asm_list):
            _, Zc, ms, sm = comp_std.solve_batch(Zi)
            sb = summarize_metrics(Zc, comp_std, ms, sm, DEFAULT_IQ_SPEC)
            ss = summarize_metrics(Zc, comp_std, ms, sm, STRICT_IQ_SPEC)
            y_asm_bal.append(sb["yield_pct"]); y_asm_str.append(ss["yield_pct"]); stk_asm.append(sb["p95_stk"])
            if sb["yield_pct"] < 95.0 and bn_at_lim == "RMS":
                bn_at_lim = bottleneck_metric(sb)
            _, Zt, mst, smt = comp_tht.solve_batch(Zi)
            y_asm_tht.append(summarize_metrics(Zt, comp_tht, mst, smt, DEFAULT_IQ_SPEC)["yield_pct"])

        y_srf_bal, y_srf_str = [], []
        for Zi in Z_srf_list:
            _, Zc, ms, sm = comp_std.solve_batch(Zi)
            y_srf_bal.append(summarize_metrics(Zc, comp_std, ms, sm, DEFAULT_IQ_SPEC)["yield_pct"])
            y_srf_str.append(summarize_metrics(Zc, comp_std, ms, sm, STRICT_IQ_SPEC)["yield_pct"])

        lim_asm95 = interp_limit(asm_grid, y_asm_bal, 95.0)
        lim_asm90 = interp_limit(asm_grid, y_asm_bal, 90.0)
        lim_asm95_tht = interp_limit(asm_grid, y_asm_tht, 95.0)
        lim_asm95_str = interp_limit(asm_grid, y_asm_str, 95.0)
        lim_srf95 = interp_limit(surf_grid, y_srf_bal, 95.0)

        res_1d[cname] = {
            "y_asm_bal": y_asm_bal, "y_asm_str": y_asm_str, "y_asm_tight": y_asm_tht, "stk_asm": stk_asm,
            "y_srf_bal": y_srf_bal, "y_srf_str": y_srf_str,
            "asm_lim95_bal": lim_asm95, "asm_lim90_bal": lim_asm90,
            "asm_lim95_tight": lim_asm95_tht, "asm_lim95_str": lim_asm95_str,
            "srf_lim95_bal": lim_srf95, "bottleneck": bn_at_lim,
        }
        print(f"  {cname:10s} | Asm@95%(Bal)={lim_asm95:4.2f}um/urad (Tight50um={lim_asm95_tht:4.2f}, Str={lim_asm95_str:4.2f}) | "
              f"Asm@90%={lim_asm90:4.2f} | Surf@95%={lim_srf95:4.2f}nm | Bottleneck={bn_at_lim}")

    # 2D Envelope (Assembly x Surface) for 3 flagship combos (N=250 per grid point)
    asm_2d = np.array([0.25, 0.50, 0.75, 1.00, 1.25, 1.50, 1.75, 2.00])
    srf_2d = np.array([0.0, 0.75, 1.50, 2.25, 3.00, 3.75, 4.50])
    flagships = ["SA_4Z_4XY", "SA_5Z_5XY", "SA_7Z_5XY"]
    cmap = {c["name"]: c for c in combos}
    comps_2d = {k: BoundedCompensator(S_full, x_f, y_f, cmap[k]["z_lenses"], cmap[k]["xy_lenses"], iq_spec=DEFAULT_IQ_SPEC) for k in flagships}
    grid_2d = {k: np.zeros((len(srf_2d), len(asm_2d))) for k in flagships}

    for isf, s in enumerate(srf_2d):
        for ia, a in enumerate(asm_2d):
            Zi = generate_mc_samples(S_full, Z_fp_flat, Nf, 250, a, a, s, seed=5000 + isf * 20 + ia)
            for k in flagships:
                _, Zc, ms, sm = comps_2d[k].solve_batch(Zi)
                grid_2d[k][isf, ia] = summarize_metrics(Zc, comps_2d[k], ms, sm, DEFAULT_IQ_SPEC)["yield_pct"]

    out = {"asm_grid": asm_grid.tolist(), "surf_grid": surf_grid.tolist(), "res_1d": res_1d,
           "asm_2d": asm_2d.tolist(), "srf_2d": srf_2d.tolist(),
           "grid_2d": {k: v.tolist() for k, v in grid_2d.items()}}
    with open(os.path.join(DIR, "step4_tolerance_limits.json"), "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nStep 4 finished in {time.time() - t0:.1f}s -> saved step4_tolerance_limits.json")


if __name__ == "__main__":
    main()
