"""
Subtask 1: Standardized Exposure IQ Evaluation Module (IQ = Function(iq, ho))
Computes the 4 delivery acceptance metrics for 248 nm / NA=0.80 lithography objectives:
  - NCE (nm): Non-Correctable Distortion Error (max across field after WS rigid tx,ty,rot)
  - IPD (nm): Image Plane Deviation (total H/V best-focus envelope PV after WS 6-DOF leveling)
  - RMS (nm): Max full-field wavefront RMS (Z5..Z25, excluding piston/tilt/defocus)
  - AST (nm): Max full-field H-V astigmatic focus split (from Z5, Z6)
Also computes 12-term controllable ZDC vector `iq` and dimensionless pass score Q_iq.
"""
import math
import numpy as np

LAM_NM = 248.338
NA_IMG = 0.80
SC_DIST = LAM_NM / NA_IMG                                     # 310.4225 nm/wave
SC_FOCUS = 2.0 * LAM_NM / (1.0 - math.sqrt(1.0 - NA_IMG**2))  # 1241.6900 nm/wave
SC_WFE = LAM_NM                                               # 248.3380 nm/wave

# Exact Fringe Zernike Z1..Z25 mean-square variance weights over unit pupil
FRINGE_VAR = np.array([
    1.0, 1/4, 1/4, 1/3, 1/6, 1/6, 1/8, 1/8, 1/5,
    1/8, 1/8, 1/10, 1/10, 1/12, 1/12, 1/7,
    1/10, 1/10, 1/12, 1/12, 1/14, 1/14, 1/16, 1/16, 1/9,
], dtype=np.float64)

# Default 248 nm / NA=0.80 delivery acceptance specs IQ_spec = [NCE, IPD, RMS, AST] (nm)
DEFAULT_IQ_SPEC = {
    "NCE_nm": 5.0,    # Max residual distortion after WS trans/rot (nm)
    "IPD_nm": 40.0,   # Total H/V focal plane envelope PV after WS focus+tilt leveling (nm)
    "RMS_nm": 5.0,    # Max full-field wavefront RMS Z5..Z25 (nm, ~20.1 mλ)
    "AST_nm": 25.0,   # Max local H-V astigmatic focus split (nm, ~20 mλ Z5/Z6)
}

STRICT_IQ_SPEC = {
    "NCE_nm": 3.0,
    "IPD_nm": 25.0,
    "RMS_nm": 3.5,    # ~14.1 mλ
    "AST_nm": 15.0,
}


def build_field_operators(x_f, y_f):
    """Precompute WS rigid alignment projector P_rig, WS focus/tilt leveling P_lvl, and ZDC T_proj."""
    Nf = len(x_f)
    M_rig = np.zeros((2 * Nf, 3), dtype=np.float64)
    M_rig[:Nf, 0] = 1.0; M_rig[:Nf, 2] = -y_f
    M_rig[Nf:, 1] = 1.0; M_rig[Nf:, 2] = x_f
    P_rig = np.eye(2 * Nf) - M_rig @ np.linalg.pinv(M_rig)

    # Wafer stage 6-DOF leveling removes uniform focus (Z4_0) and global plane tilt (px*x + py*y)
    M_lvl = np.column_stack([np.ones(Nf), x_f, y_f])
    P_lvl = np.eye(Nf) - M_lvl @ np.linalg.pinv(M_lvl)

    hx, hy = float(np.max(np.abs(x_f))), float(np.max(np.abs(y_f)))
    xb, yb = x_f / max(hx, 1e-12), y_f / max(hy, 1e-12)
    Phi = np.column_stack([
        np.ones(Nf), xb, yb, xb**2, xb * yb, yb**2,
        xb**3, (xb**2) * yb, xb * (yb**2), yb**3,
    ])
    T_proj = np.linalg.pinv(Phi)
    return {"P_rig": P_rig, "P_lvl": P_lvl, "T_proj": T_proj, "Nf": Nf}


def extract_12_iq(Z_mat, T_proj):
    """Extract the 12 LensModel-controllable ZDC coefficients (wave) from Z_mat (25 x Nf)."""
    defs = [
        (2, 2), (4, 4), (2, 7), (5, 4), (7, 2), (9, 1),   # Axi 6: Mx, FCx, D3x, ACx, Z7_1, Z9_0
        (7, 1), (4, 2), (2, 4),                            # X 3:   Z7_0, Z4_1x, Z2_2x
        (8, 1), (4, 3), (3, 6),                            # Y 3:   Z8_0, Z4_1y, Z3_2y
    ]
    return np.array([float(T_proj[p - 1, :] @ Z_mat[z - 1, :]) for z, p in defs], dtype=np.float64)


def evaluate_IQ(Z_mat, ops, iq_spec=None, ws_leveling=True):
    """
    Core mapping IQ = Function(Z_mat) -> [NCE, IPD, RMS, AST] (nm).
    Z_mat: (25, Nf) Fringe Zernike matrix (waves), where Z2/Z3 encode total distortion.
    """
    if iq_spec is None:
        iq_spec = DEFAULT_IQ_SPEC
    Nf = ops["Nf"]

    # 1) NCE (nm): Distortion after WS rigid translation & rotation
    dxy = np.concatenate([Z_mat[1, :] * SC_DIST, Z_mat[2, :] * SC_DIST])
    dxy_res = ops["P_rig"] @ dxy
    nce_nm = float(np.max(np.hypot(dxy_res[:Nf], dxy_res[Nf:])))

    # 2) AST (nm): Max local H-V focal plane split across field from Z5 & Z6
    dz_hv = SC_FOCUS * np.hypot(Z_mat[4, :], Z_mat[5, :])
    ast_nm = float(np.max(dz_hv))

    # 3) IPD (nm): Total H/V focal envelope PV after WS 6-DOF focus+tilt leveling (or focus-only)
    f0 = Z_mat[3, :] * SC_FOCUS
    f0_lvl = (ops["P_lvl"] @ f0) if ws_leveling else (f0 - np.mean(f0))
    f_h = f0_lvl + 0.5 * dz_hv
    f_v = f0_lvl - 0.5 * dz_hv
    ipd_nm = float(max(np.max(f_h), np.max(f_v)) - min(np.min(f_h), np.min(f_v)))

    # 4) RMS (nm): Max full-field wavefront RMS (Z5..Z25) + coma monitor
    wfe_fld_nm = np.sqrt(np.sum((Z_mat[4:, :] ** 2) * FRINGE_VAR[4:, None], axis=0)) * SC_WFE
    rms_nm = float(np.max(wfe_fld_nm))
    coma_nm = float(np.max(np.hypot(Z_mat[6, :], Z_mat[7, :]) * math.sqrt(FRINGE_VAR[6]) * SC_WFE))

    ratios = {
        "NCE": nce_nm / iq_spec["NCE_nm"],
        "IPD": ipd_nm / iq_spec["IPD_nm"],
        "RMS": rms_nm / iq_spec["RMS_nm"],
        "AST": ast_nm / iq_spec["AST_nm"],
    }
    q_max = max(ratios.values())
    return {
        "NCE_nm": nce_nm, "IPD_nm": ipd_nm, "RMS_nm": rms_nm, "AST_nm": ast_nm,
        "Coma_nm": coma_nm, "Q_max": q_max, "pass": q_max <= 1.0,
        "pass_flags": {k: (v <= 1.0) for k, v in ratios.items()},
    }


if __name__ == "__main__":
    fp = np.load(r"d:\work\LensModel_248\mc_nominal_fp.npz")
    x_f, y_f = fp["x_f"], fp["y_f"]
    Z_fp = fp["Z_nom"].copy()
    Z_fp[1, :] -= fp["dx_nom_nm"] / SC_DIST
    Z_fp[2, :] -= fp["dy_nom_nm"] / SC_DIST
    ops = build_field_operators(x_f, y_f)
    res_bal = evaluate_IQ(Z_fp, ops, DEFAULT_IQ_SPEC, ws_leveling=True)
    res_str = evaluate_IQ(Z_fp, ops, STRICT_IQ_SPEC, ws_leveling=True)
    print("=== Subtask 1 Unit Test: Nominal Design Fingerprint IQ_fp ===")
    print(f"  NCE={res_bal['NCE_nm']:.3f} nm | IPD={res_bal['IPD_nm']:.2f} nm | RMS={res_bal['RMS_nm']:.3f} nm ({res_bal['RMS_nm']/SC_WFE*1000:.2f} mλ) | AST={res_bal['AST_nm']:.2f} nm | Coma={res_bal['Coma_nm']:.3f} nm")
    print(f"  vs Balanced IQ_spec (5/40/5/25 nm): Q_max={res_bal['Q_max']:.3f} (PASS={res_bal['pass']})")
    print(f"  vs Strict   IQ_spec (3/25/3.5/15 nm): Q_max={res_str['Q_max']:.3f} (PASS={res_str['pass']})")
