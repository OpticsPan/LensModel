"""
Subtask 2: Bounded-Stroke Compensation Solver & 3-Cause Failure Classifier.
Solves min || W_IQ * (Z_ini + S_sel * u) ||_2^2  s.t. physical box (Z/RS/Lam/WS) + disk (XY) limits,
with WS 6-DOF rigid alignment (P_rig) and focus/tilt leveling (P_lvl) analytically projected out.
"""
import math
import numpy as np
from scipy.optimize import lsq_linear

from iq_metrics import (
    SC_DIST, SC_FOCUS, SC_WFE, FRINGE_VAR, DEFAULT_IQ_SPEC,
    build_field_operators, evaluate_IQ,
)

DEFAULT_STROKE_LIMITS = {
    "RS_Z_um": 200.0,
    "Lens_Z_um": 150.0,
    "Lens_XY_um": 100.0,
    "Lambda_pm": 100.0,
    "WS_Z_um": 300.0,
}


class BoundedCompensator:
    """Reusable bounded-stroke compensator for any selected (z_lenses, xy_lenses) frame set."""

    def __init__(self, S_full, x_f, y_f, z_lenses, xy_lenses,
                 iq_spec=None, limits=None, use_rs=True, use_lambda=True, ws_leveling=True):
        self.iq_spec = dict(DEFAULT_IQ_SPEC if iq_spec is None else iq_spec)
        self.limits = dict(DEFAULT_STROKE_LIMITS if limits is None else limits)
        self.z_lenses = list(z_lenses)
        self.xy_lenses = list(xy_lenses)
        self.ws_leveling = ws_leveling
        self.ops = build_field_operators(x_f, y_f)
        self.Nf = len(x_f)
        self.nZ = 25

        # Assemble active physical columns (0-based in S_full) and stroke upper bounds
        cols, ub, tags = [], [], []
        if use_rs:
            cols.append(2); ub.append(self.limits["RS_Z_um"]); tags.append(("RS_Z", 0))
        for k in self.z_lenses:
            cols.append(5 * k + 2); ub.append(self.limits["Lens_Z_um"]); tags.append(("Z", k))
        for k in self.xy_lenses:
            cols.append(5 * k + 0); ub.append(self.limits["Lens_XY_um"]); tags.append(("X", k))
            cols.append(5 * k + 1); ub.append(self.limits["Lens_XY_um"]); tags.append(("Y", k))
        cols.append(5 * 26 + 2); ub.append(self.limits["WS_Z_um"]); tags.append(("WS_Z", 26))
        if use_lambda:
            cols.append(S_full.shape[1] - 1); ub.append(self.limits["Lambda_pm"]); tags.append(("LAM", 0))

        self.cols = cols
        self.tags = tags
        self.ub = np.array(ub, dtype=np.float64)
        self.S_sel = S_full[:, cols].copy()
        self.n_dof = len(cols)

        # Build projected & IQ_spec-weighted system matrix Aw (nZ*Nf x n_dof)
        self.idx_z2 = 1 + self.nZ * np.arange(self.Nf)
        self.idx_z3 = 2 + self.nZ * np.arange(self.Nf)
        self.idx_z23 = np.concatenate([self.idx_z2, self.idx_z3])
        self.idx_z4 = 3 + self.nZ * np.arange(self.Nf)

        w_z = np.zeros(self.nZ, dtype=np.float64)
        w_z[1] = 1.6 / (self.iq_spec["NCE_nm"] / SC_DIST)
        w_z[2] = 1.6 / (self.iq_spec["NCE_nm"] / SC_DIST)
        w_z[3] = 1.0 / (0.5 * self.iq_spec["IPD_nm"] / SC_FOCUS)
        for zi in range(4, self.nZ):
            w_rms = math.sqrt(FRINGE_VAR[zi]) / (self.iq_spec["RMS_nm"] / SC_WFE)
            if zi in (4, 5):  # Z5, Z6 also contribute directly to AST & IPD
                w_ast = 0.8 / (self.iq_spec["AST_nm"] / SC_FOCUS)
                w_z[zi] = math.hypot(w_rms, w_ast)
            else:
                w_z[zi] = w_rms
        self.w_full = np.tile(w_z, self.Nf)

        S_proj = self._project_rows(self.S_sel)
        self.Aw = S_proj * self.w_full[:, None]
        self.H = self.Aw.T @ self.Aw + 1e-8 * np.eye(self.n_dof)

    def _project_rows(self, M):
        out = M.copy()
        out[self.idx_z23] = self.ops["P_rig"] @ out[self.idx_z23]
        if self.ws_leveling:
            out[self.idx_z4] = self.ops["P_lvl"] @ out[self.idx_z4]
        else:
            out[self.idx_z4] = out[self.idx_z4] - np.mean(out[self.idx_z4], axis=0, keepdims=True)
        return out

    def _check_xy_disk(self, u):
        u_out = u.copy()
        xy_max = 0.0
        for i, (kind, _) in enumerate(self.tags):
            if kind == "X":
                r = math.hypot(u_out[i], u_out[i + 1])
                xy_max = max(xy_max, r / self.limits["Lens_XY_um"])
                if r > self.limits["Lens_XY_um"]:
                    sc = self.limits["Lens_XY_um"] / r
                    u_out[i] *= sc; u_out[i + 1] *= sc
        return u_out, xy_max

    def solve_batch(self, Z_ini_flat):
        """
        Solve bounded compensation for M samples Z_ini_flat (2275 x M).
        Returns u_opt (n_dof x M), Z_comp_flat (2275 x M), max_stk (M,), sat_mask (M,).
        """
        M = Z_ini_flat.shape[1]
        Z_proj = self._project_rows(Z_ini_flat)
        rhs_w = -(Z_proj * self.w_full[:, None])
        U = np.linalg.solve(self.H, self.Aw.T @ rhs_w)
        max_stk = np.zeros(M, dtype=np.float64)
        sat_mask = np.zeros(M, dtype=bool)

        for m in range(M):
            u = U[:, m]
            u_disk, xy_r = self._check_xy_disk(u)
            if np.any(np.abs(u) > self.ub) or xy_r > 1.0:
                sol = lsq_linear(self.Aw, rhs_w[:, m], bounds=(-self.ub, self.ub), method="trf")
                u, xy_r = self._check_xy_disk(sol.x)
            U[:, m] = u
            stk_r = max(float(np.max(np.abs(u) / self.ub)), xy_r)
            max_stk[m] = stk_r
            sat_mask[m] = stk_r >= 0.995

        Z_comp = Z_ini_flat + self.S_sel @ U
        return U, Z_comp, max_stk, sat_mask

    def classify_failure(self, Z_comp_mat, iq_res, is_sat):
        """Stage-5 3-cause failure classifier: PASS | Actuator | LowOrder | HighOrder."""
        if iq_res["pass"]:
            return "PASS"
        if is_sat:
            return "Actuator"
        if not (iq_res["pass_flags"]["NCE"] and iq_res["pass_flags"]["IPD"] and iq_res["pass_flags"]["AST"]):
            return "LowOrder"
        # Failed on RMS only: check if Z10..Z25 high-order alone exceeds 70% of RMS spec
        ho_rms = float(np.max(np.sqrt(np.sum((Z_comp_mat[9:, :] ** 2) * FRINGE_VAR[9:, None], axis=0))) * SC_WFE)
        return "HighOrder" if ho_rms > 0.70 * self.iq_spec["RMS_nm"] else "LowOrder"


if __name__ == "__main__":
    import pandas as pd
    fp = np.load(r"d:\work\LensModel_248\mc_nominal_fp.npz")
    x_f, y_f = fp["x_f"], fp["y_f"]
    Z_fp = fp["Z_nom"].copy()
    Z_fp[1, :] -= fp["dx_nom_nm"] / SC_DIST; Z_fp[2, :] -= fp["dy_nom_nm"] / SC_DIST
    S_full = pd.read_csv(r"d:\work\LensModel_248\sensitivity_matrix.csv").iloc[:, 7:].to_numpy(dtype=np.float64)

    comp = BoundedCompensator(S_full, x_f, y_f, z_lenses=[2, 6, 9, 11, 12, 15, 17], xy_lenses=[4, 5, 13, 14, 21])
    rng = np.random.default_rng(42)
    pert_cols = [c for k in range(1, 24) for c in (5*k, 5*k+1, 5*k+2, 5*k+3, 5*k+4)]
    z_ini = Z_fp.reshape((-1, 1), order="F") + S_full[:, pert_cols] @ rng.normal(0.0, 0.5, size=(len(pert_cols), 1))
    iq_ini = evaluate_IQ(z_ini.reshape((25, len(x_f)), order="F"), comp.ops)
    U, z_cmp, stk, sat = comp.solve_batch(z_ini)
    iq_cmp = evaluate_IQ(z_cmp.reshape((25, len(x_f)), order="F"), comp.ops)
    cause = comp.classify_failure(z_cmp.reshape((25, len(x_f)), order="F"), iq_cmp, bool(sat[0]))
    print("=== Subtask 2 Unit Test: Single Perturbed Sample (0.5um/0.5urad, CaseB 7/5) ===")
    print(f"  IQ_ini : NCE={iq_ini['NCE_nm']:.1f}nm, IPD={iq_ini['IPD_nm']:.1f}nm, RMS={iq_ini['RMS_nm']:.2f}nm, AST={iq_ini['AST_nm']:.1f}nm")
    print(f"  IQ_comp: NCE={iq_cmp['NCE_nm']:.2f}nm, IPD={iq_cmp['IPD_nm']:.2f}nm, RMS={iq_cmp['RMS_nm']:.2f}nm, AST={iq_cmp['AST_nm']:.2f}nm | Q={iq_cmp['Q_max']:.3f} ({cause})")
    print(f"  MaxStroke={stk[0]*100:.1f}%, Sat={bool(sat[0])}")
