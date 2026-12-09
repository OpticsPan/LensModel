"""
Subtask 3: Offline Semi-Active MC Yield & Tolerance-Budget Engine.
Evaluates P(IQ_comp <= IQ_spec) where IQ = [NCE, IPD, RMS, AST] for candidate frame sets
under realistic DUV assembly (5-DOF) + surface figure irregularity (low-to-high Z5..Z25) + IQ_fp.
Saves aligned post-compensation wavefronts (realistic aligned fingerprints) for Subtask 4.
"""
import math
import os
import time
import numpy as np
import pandas as pd

from iq_metrics import (
    SC_DIST, SC_WFE, FRINGE_VAR, DEFAULT_IQ_SPEC, STRICT_IQ_SPEC, evaluate_IQ,
)
from comp_solver import BoundedCompensator

CANDIDATES = {
    "CaseB_7_5":   {"z": [2, 6, 9, 11, 12, 15, 17], "xy": [4, 5, 13, 14, 21]},  # Lock all aspheres [1,3,10]
    "CaseA_6_5":   {"z": [2, 4, 7, 12, 15, 17],     "xy": [10, 13, 14, 21, 23]}, # Lock L1 [1]
    "Compact_5_4": {"z": [2, 4, 7, 9, 11],          "xy": [5, 13, 14, 15]},      # Lock all aspheres, 9 frames
}

TOL_GRADES = [
    ("G1 (0.5um/0.5urad + 1.0nm Surf)", 0.5, 0.5, 1.0),
    ("G2 (1.0um/1.0urad + 1.5nm Surf)", 1.0, 1.0, 1.5),
    ("G3 (2.0um/2.0urad + 2.0nm Surf)", 2.0, 2.0, 2.0),
]


def generate_mc_samples(S_full, Z_fp_flat, Nf, n_mc, sig_xyz, sig_tilt, surf_rms_nm, seed=2026):
    """Generate M correlated assembly (23 lenses x 5 DOF) + surface irregularity wavefront samples."""
    nZ = 25
    rng = np.random.default_rng(seed)
    pert_cols = [c for k in range(1, 24) for c in (5*k, 5*k+1, 5*k+2, 5*k+3, 5*k+4)]
    sig_vec = np.tile([sig_xyz, sig_xyz, sig_xyz, sig_tilt, sig_tilt], 23)
    P = rng.normal(0.0, sig_vec, size=(n_mc, len(sig_vec)))
    E_asm = S_full[:, pert_cols] @ P.T  # (2275, n_mc)

    # Surface figure irregularity (Z5..Z25): total system WFE RSS = surf_rms_nm (split 50% Z5..Z9, 50% Z10..Z25)
    Z_surf = np.zeros((nZ, Nf, n_mc), dtype=np.float64)
    if surf_rms_nm > 0:
        d_rms = np.sqrt(1.0 / FRINGE_VAR)
        surf_w = surf_rms_nm / SC_WFE
        sig_lo = (surf_w * math.sqrt(0.5)) / math.sqrt(5)   # Z5..Z9 (5 terms)
        sig_ho = (surf_w * math.sqrt(0.5)) / math.sqrt(16)  # Z10..Z25 (16 terms)
        for zi in range(4, 9):
            Z_surf[zi, :, :] = (sig_lo * d_rms[zi]) * rng.standard_normal((1, 1, n_mc))
        for zi in range(9, nZ):
            Z_surf[zi, :, :] = (sig_ho * d_rms[zi]) * rng.standard_normal((1, 1, n_mc))

    return Z_fp_flat[:, None] + E_asm + Z_surf.reshape((nZ * Nf, n_mc), order="F")


def summarize_metrics(Z_batch, comp, max_stk, sat_mask, iq_spec):
    nZ, Nf, M = 25, comp.Nf, Z_batch.shape[1]
    nce = np.zeros(M); ipd = np.zeros(M); rms = np.zeros(M); ast = np.zeros(M)
    ok_all = np.zeros(M, dtype=bool)
    causes = {"PASS": 0, "Actuator": 0, "LowOrder": 0, "HighOrder": 0}
    for m in range(M):
        Zm = Z_batch[:, m].reshape((nZ, Nf), order="F")
        r = evaluate_IQ(Zm, comp.ops, iq_spec=iq_spec, ws_leveling=True)
        nce[m] = r["NCE_nm"]; ipd[m] = r["IPD_nm"]; rms[m] = r["RMS_nm"]; ast[m] = r["AST_nm"]
        ok_all[m] = r["pass"]
        causes[comp.classify_failure(Zm, r, bool(sat_mask[m]))] += 1
    nf = M - causes["PASS"]
    return {
        "yield_pct": float(np.mean(ok_all) * 100.0),
        "p95_NCE": float(np.percentile(nce, 95)),
        "p95_IPD": float(np.percentile(ipd, 95)),
        "p95_RMS": float(np.percentile(rms, 95)),
        "p95_AST": float(np.percentile(ast, 95)),
        "p95_stk": float(np.percentile(max_stk, 95) * 100.0),
        "sat_pct": float(np.mean(sat_mask) * 100.0),
        "fail_act": 0.0 if nf == 0 else causes["Actuator"] / nf * 100.0,
        "fail_low": 0.0 if nf == 0 else causes["LowOrder"] / nf * 100.0,
        "fail_ho":  0.0 if nf == 0 else causes["HighOrder"] / nf * 100.0,
        "nce": nce, "ipd": ipd, "rms": rms, "ast": ast, "max_stk": max_stk,
    }


def main():
    t0 = time.time()
    fp = np.load(r"d:\work\LensModel_248\mc_nominal_fp.npz")
    x_f, y_f = fp["x_f"], fp["y_f"]
    Nf = len(x_f)
    Z_fp = fp["Z_nom"].copy()
    Z_fp[1, :] -= fp["dx_nom_nm"] / SC_DIST
    Z_fp[2, :] -= fp["dy_nom_nm"] / SC_DIST
    Z_fp_flat = Z_fp.reshape((-1,), order="F")

    S_full = pd.read_csv(r"d:\work\LensModel_248\sensitivity_matrix.csv").iloc[:, 7:].to_numpy(dtype=np.float64)
    n_mc = 500
    all_summary = {}
    aligned_fp_store = {}

    for g_name, s_xyz, s_tilt, s_surf in TOL_GRADES:
        print(f"\n================ {g_name} (N_MC={n_mc}) ================")
        Z_ini = generate_mc_samples(S_full, Z_fp_flat, Nf, n_mc, s_xyz, s_tilt, s_surf, seed=2026)
        for cname, cfg_c in CANDIDATES.items():
            comp = BoundedCompensator(S_full, x_f, y_f, cfg_c["z"], cfg_c["xy"], iq_spec=DEFAULT_IQ_SPEC)
            U, Z_cmp, max_stk, sat_mask = comp.solve_batch(Z_ini)
            s_bal = summarize_metrics(Z_cmp, comp, max_stk, sat_mask, DEFAULT_IQ_SPEC)
            s_str = summarize_metrics(Z_cmp, comp, max_stk, sat_mask, STRICT_IQ_SPEC)
            print(
                f"  [{cname:<11}] Bal(5/40/5/25): Y={s_bal['yield_pct']:5.1f}% | Str(3/25/3.5/15): Y={s_str['yield_pct']:5.1f}%"
                f" | P95[NCE={s_bal['p95_NCE']:4.2f}, IPD={s_bal['p95_IPD']:4.1f}, RMS={s_bal['p95_RMS']:4.2f}, AST={s_bal['p95_AST']:4.1f}nm]"
                f" | Stk95={s_bal['p95_stk']:4.1f}%(Sat={s_bal['sat_pct']:3.1f}%) | Fail(A/L/H)={s_bal['fail_act']:2.0f}/{s_bal['fail_low']:3.0f}/{s_bal['fail_ho']:2.0f}%"
            )
            all_summary[(g_name, cname, "bal")] = s_bal
            all_summary[(g_name, cname, "str")] = s_str
            # Store G1 aligned fingerprints (post-compensation wavefronts) for Subtask 4 online handoff
            if g_name.startswith("G1"):
                aligned_fp_store[cname] = Z_cmp[:, :200]

    out_path = r"d:\work\LensModel_248\iq_comp_framework\mc_offline_results.npz"
    np.savez(out_path, summary=all_summary, aligned_fp=aligned_fp_store, x_f=x_f, y_f=y_f)
    print(f"\nSubtask 3 finished in {time.time() - t0:.1f}s -> saved {out_path}")


if __name__ == "__main__":
    main()
