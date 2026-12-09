"""Step 5: Zemax ZOS-API Paired Nonlinear Verification (SA_5Z_5XY vs SA_4Z_4XY at G1 & G2)."""
import json, math, os, sys, time, winreg
import numpy as np
import pandas as pd
import clr
from System import Int32, Double

DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(DIR)
sys.path.extend([ROOT, DIR])
from mc_step1_nominal_fp import fringe_zernike_matrix
from mc_step2_pilot_zemax import LENS_SURFS_ORIG, N_OPT, LAM0, K_TILT, RAD2DEG
from iq_metrics import DEFAULT_IQ_SPEC, STRICT_IQ_SPEC, evaluate_IQ
from comp_solver import BoundedCompensator

def run_3iter(comp, pert, Z_ini, apply_fn, eval_fn):
    u_tot = np.zeros(comp.n_dof, dtype=np.float64)
    Z_cur = Z_ini.copy()
    xy_r = 0.0
    for _ in range(3):
        du_arr, _, _, _ = comp.solve_batch(Z_cur.reshape((-1, 1), order="F"))
        u_tot = np.clip(u_tot + du_arr[:, 0], -comp.ub, comp.ub)
        u_tot, xy_r = comp._check_xy_disk(u_tot)
        apply_fn(pert, comp, u_tot)
        Z_cur = eval_fn()
    iq_c = evaluate_IQ(Z_cur, comp.ops, DEFAULT_IQ_SPEC)
    iq_s = evaluate_IQ(Z_cur, comp.ops, STRICT_IQ_SPEC)
    _, z_lin, _, _ = comp.solve_batch(Z_ini.reshape((-1, 1), order="F"))
    iq_l = evaluate_IQ(z_lin.reshape((25, comp.Nf), order="F"), comp.ops, DEFAULT_IQ_SPEC)
    stk = max(float(np.max(np.abs(u_tot) / comp.ub)), xy_r)
    return {"nce": iq_c["NCE_nm"], "ipd": iq_c["IPD_nm"], "rms": iq_c["RMS_nm"], "ast": iq_c["AST_nm"],
            "lin_nce": iq_l["NCE_nm"], "lin_ipd": iq_l["IPD_nm"], "lin_rms": iq_l["RMS_nm"], "lin_ast": iq_l["AST_nm"],
            "stk_pct": 100.0 * stk, "pass_bal": bool(iq_c["pass"]), "pass_str": bool(iq_s["pass"])}

def main():
    t0 = time.time()
    fp = np.load(os.path.join(ROOT, "mc_nominal_fp.npz"))
    x_f, y_f = fp["x_f"], fp["y_f"]
    Nf = len(x_f)
    S_full = pd.read_csv(os.path.join(ROOT, "sensitivity_matrix.csv")).iloc[:, 7:].to_numpy(dtype=np.float64)
    with open(os.path.join(DIR, "selected_semiactive_combos.json")) as f:
        cmap = {c["name"]: c for c in json.load(f)}
    comps = {k: BoundedCompensator(S_full, x_f, y_f, cmap[k]["z_lenses"], cmap[k]["xy_lenses"], iq_spec=DEFAULT_IQ_SPEC)
             for k in ("SA_4Z_4XY", "SA_5Z_5XY")}

    g1d = np.linspace(-0.98, 0.98, 15)
    PXg, PYg = np.meshgrid(g1d, g1d); msk = (PXg**2 + PYg**2) <= 0.985**2
    px_p, py_p = PXg[msk], PYg[msk]; ci = int(np.argmin(px_p**2 + py_p**2))
    px_p[0], px_p[ci] = px_p[ci], px_p[0]; py_p[0], py_p[ci] = py_p[ci], py_p[0]
    nPupil = len(px_p); Z_pinv = np.linalg.pinv(fringe_zernike_matrix(px_p, py_p))
    max_r = math.sqrt((4.0 * 13.0)**2 + (4.0 * 3.0)**2)
    hx_all, hy_all = np.repeat(-4.0 * x_f / max_r, nPupil), np.repeat(-4.0 * y_f / max_r, nPupil)
    px_all, py_all = np.tile(px_p, Nf), np.tile(py_p, Nf); total_rays = Nf * nPupil

    aKey = winreg.OpenKey(winreg.ConnectRegistry(None, winreg.HKEY_CURRENT_USER), r"Software\Zemax", 0, winreg.KEY_READ)
    zroot = winreg.QueryValueEx(aKey, "ZemaxRoot")[0]; winreg.CloseKey(aKey)
    clr.AddReference(os.path.join(zroot, r"ZOS-API\Libraries\ZOSAPI_NetHelper.dll"))
    import ZOSAPI_NetHelper; ZOSAPI_NetHelper.ZOSAPI_Initializer.Initialize()
    zdir = ZOSAPI_NetHelper.ZOSAPI_Initializer.GetZemaxDirectory()
    clr.AddReference(os.path.join(zdir, "ZOSAPI.dll")); clr.AddReference(os.path.join(zdir, "ZOSAPI_Interfaces.dll"))
    import ZOSAPI
    app = ZOSAPI.ZOSAPI_Connection().CreateNewApplication()
    try:
        zsys = app.PrimarySystem
        zsys.LoadFile(os.path.abspath(os.path.join(ROOT, "US6788387_Table3.zmx")), False)
        zsys.SystemData.RayAiming.RayAiming = ZOSAPI.SystemData.RayAimingMethod.Paraxial
        flds = zsys.SystemData.Fields; flds.SetFieldType(ZOSAPI.SystemData.FieldType.ObjectHeight)
        while flds.NumberOfFields > 2: flds.RemoveField(flds.NumberOfFields)
        flds.GetField(1).X = 0.0; flds.GetField(1).Y = 0.0; flds.GetField(2).X = -52.0; flds.GetField(2).Y = -12.0
        lde = zsys.LDE; cb_t = ZOSAPI.Editors.LDE.SurfaceType.CoordinateBreak; SC = ZOSAPI.Editors.LDE.SurfaceColumn
        opd_m = ZOSAPI.Tools.RayTrace.OPDMode.CurrentAndChief; rt_t = ZOSAPI.Tools.RayTrace.RaysType.Real
        for idx in range(N_OPT - 1, -1, -1):
            s1, s2 = LENS_SURFS_ORIG[idx]
            cb1 = lde.InsertNewSurfaceAt(s1); cb1.ChangeType(cb1.GetSurfaceTypeSettings(cb_t))
            cb2 = lde.InsertNewSurfaceAt(s2 + 2); cb2.ChangeType(cb2.GetSurfaceTypeSettings(cb_t))
            sn = lde.GetSurfaceAt(s2 + 1); cb2.Thickness = sn.Thickness; sn.Thickness = 0.0
        lens_lde = [(s1 + 2*i, s1 + 2*i + 1, s2 + 2*i + 1, s2 + 2*i + 2) for i, (s1, s2) in enumerate(LENS_SURFS_ORIG)]
        rs_i, ws_i = 0, lde.NumberOfSurfaces - 2
        nom_rs, nom_ws = lde.GetSurfaceAt(rs_i).Thickness, lde.GetSurfaceAt(ws_i).Thickness
        nom_l = [{"tp": lde.GetSurfaceAt(ci - 1).Thickness, "tl": lde.GetSurfaceAt(s1).Thickness,
                  "to": lde.GetSurfaceAt(co).Thickness, "r1": lde.GetSurfaceAt(s1).Radius,
                  "r2": lde.GetSurfaceAt(s2).Radius, "sd1": lde.GetSurfaceAt(s1).SemiDiameter,
                  "sd2": lde.GetSurfaceAt(s2).SemiDiameter} for ci, s1, s2, co in lens_lde]

        def eval_z():
            rt = zsys.Tools.OpenBatchRayTrace(); data = rt.CreateNormUnpol(total_rays, rt_t, lde.NumberOfSurfaces - 1)
            for i in range(total_rays): data.AddRay(1, float(hx_all[i]), float(hy_all[i]), float(px_all[i]), float(py_all[i]), opd_m)
            rt.RunAndWaitForCompletion(); data.StartReadingResults()
            opd = np.zeros(total_rays); rx, ry = np.zeros(Nf), np.zeros(Nf); si, sd = Int32(0), Double(0.0)
            while True:
                out = data.ReadNextResult(si, si, si, sd, sd, sd, sd, sd, sd, sd, sd, sd, sd, sd)
                if not out[0]: break
                ix = out[1] - 1; opd[ix] = out[13]
                if ix % nPupil == 0: rx[ix // nPupil], ry[ix // nPupil] = out[4], out[5]
            rt.Close(); Z = Z_pinv @ opd.reshape((Nf, nPupil)).T
            Z[1, :] -= K_TILT * (rx - x_f); Z[2, :] -= K_TILT * (ry - y_f); return Z

        def apply_s(pert, comp=None, u_vec=None):
            rs_dz = ws_dz = lam = 0.0
            dx, dy, dz = pert["dx"] * 1e-3, pert["dy"] * 1e-3, pert["dz"] * 1e-3
            rx, ry = pert["rx"] * 1e-6 * RAD2DEG, pert["ry"] * 1e-6 * RAD2DEG
            if comp is not None and u_vec is not None:
                for v, (k, l) in zip(u_vec, comp.tags):
                    if k == "RS_Z": rs_dz += v * 1e-3
                    elif k == "WS_Z": ws_dz += v * 1e-3
                    elif k == "LAM": lam += v
                    elif k == "Z": dz[l - 1] += v * 1e-3
                    elif k == "X": dx[l - 1] += v * 1e-3
                    elif k == "Y": dy[l - 1] += v * 1e-3
            lde.GetSurfaceAt(ws_i).Thickness = nom_ws + ws_dz
            zsys.SystemData.Wavelengths.GetWavelength(1).Wavelength = LAM0 + lam * 1e-6
            for i, (ci, s1, s2, co) in enumerate(lens_lde):
                nl = nom_l[i]; lde.GetSurfaceAt(ci - 1).Thickness = nl["tp"]
                lde.GetSurfaceAt(s1).Thickness = nl["tl"] + pert["dt"][i] * 1e-3; lde.GetSurfaceAt(co).Thickness = nl["to"]
            lde.GetSurfaceAt(rs_i).Thickness = nom_rs - rs_dz
            for i, (ci, s1, s2, co) in enumerate(lens_lde):
                nl = nom_l[i]; lde.GetSurfaceAt(ci - 1).Thickness += dz[i]; lde.GetSurfaceAt(co).Thickness -= dz[i]
                sci, sco = lde.GetSurfaceAt(ci), lde.GetSurfaceAt(co)
                sci.GetSurfaceCell(SC.Par1).DoubleValue = float(dx[i]); sco.GetSurfaceCell(SC.Par1).DoubleValue = float(-dx[i])
                sci.GetSurfaceCell(SC.Par2).DoubleValue = float(dy[i]); sco.GetSurfaceCell(SC.Par2).DoubleValue = float(-dy[i])
                sci.GetSurfaceCell(SC.Par3).DoubleValue = float(rx[i]); sco.GetSurfaceCell(SC.Par3).DoubleValue = float(-rx[i])
                sci.GetSurfaceCell(SC.Par4).DoubleValue = float(ry[i]); sco.GetSurfaceCell(SC.Par4).DoubleValue = float(-ry[i])
                for si_i, rn, sd_v, ds in [(s1, nl["r1"], nl["sd1"], pert["ds1"][i]), (s2, nl["r2"], nl["sd2"], pert["ds2"][i])]:
                    cn = (0.0 if rn == 0 else 1.0 / rn) + 2.0 * (ds * 1e-6) / (sd_v**2)
                    lde.GetSurfaceAt(si_i).Radius = 0.0 if abs(cn) < 1e-12 else 1.0 / cn

        rng = np.random.default_rng(2040)
        out_all = {}
        for gkey, s_a, s_t, s_s in [("G1_0.5um", 0.5, 1.0, 1.5), ("G2_1.0um", 1.0, 2.0, 2.0)]:
            print(f"\n=== Zemax Paired Check [{gkey}] (N=6) ===", flush=True)
            out_all[gkey] = {"SA_4Z_4XY": [], "SA_5Z_5XY": []}
            for s in range(1, 7):
                pert = {k: rng.normal(0, v, N_OPT) for k, v in [("dx", s_a), ("dy", s_a), ("dz", s_a), ("rx", s_a),
                        ("ry", s_a), ("dt", s_t), ("ds1", s_s), ("ds2", s_s)]}
                apply_s(pert); Z_ini = eval_z()
                iqi = evaluate_IQ(Z_ini, comps["SA_5Z_5XY"].ops, DEFAULT_IQ_SPEC)
                r4 = run_3iter(comps["SA_4Z_4XY"], pert, Z_ini, apply_s, eval_z)
                r5 = run_3iter(comps["SA_5Z_5XY"], pert, Z_ini, apply_s, eval_z)
                out_all[gkey]["SA_4Z_4XY"].append(r4); out_all[gkey]["SA_5Z_5XY"].append(r5)
                print(f"  #{s} Ini({iqi['NCE_nm']:.0f}/{iqi['IPD_nm']:.0f}/{iqi['RMS_nm']:.1f}) | "
                      f"4Z4XY:({r4['nce']:.2f}/{r4['ipd']:.1f}/{r4['rms']:.2f},Stk={r4['stk_pct']:.1f}%,{'P' if r4['pass_bal'] else 'F'}) | "
                      f"5Z5XY:({r5['nce']:.2f}/{r5['ipd']:.1f}/{r5['rms']:.2f},Stk={r5['stk_pct']:.1f}%,{'P' if r5['pass_bal'] else 'F'})", flush=True)
        with open(os.path.join(DIR, "step5_zemax_limit_verify.json"), "w") as f:
            json.dump(out_all, f, indent=2)
        print(f"\nStep 5 done in {time.time() - t0:.1f}s -> saved step5_zemax_limit_verify.json", flush=True)
    finally:
        app.CloseApplication()

if __name__ == "__main__":
    main()
