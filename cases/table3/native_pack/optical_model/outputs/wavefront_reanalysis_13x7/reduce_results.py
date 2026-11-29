"""Reduce native Zemax Fringe coefficients and pupil samples. All optical traces are in OpticStudio."""
import csv
import json
from functools import lru_cache
from math import comb
from pathlib import Path

import numpy as np


OUT = Path(__file__).resolve().parent
V1 = OUT.parent


def read(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write(name, rows):
    with (OUT/name).open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def fringe_basis(x, y):
    r, angle = np.hypot(x, y), np.arctan2(y, x)
    ids = [(2*k-m, m) for k in range(6) for m in range(k,-1,-1)] + [(12,0)]
    terms = []
    for n,m in ids:
        p = sum((-1)**j * comb(n-j,j) * comb(n-2*j,(n-m)//2-j) * r**(n-2*j)
                for j in range((n-m)//2+1))
        if m:
            terms.extend([p*np.cos(m*angle),p*np.sin(m*angle)])
        else:
            terms.append(p)
    assert len(terms)==37
    return np.array(terms).T


axis = (np.arange(256)-128)/127
xx,yy = np.meshgrid(axis,axis)


@lru_cache(maxsize=16)
def gram(packed):
    select = np.unpackbits(np.frombuffer(packed, dtype="u1")).astype(bool).reshape(256,256)
    b = fringe_basis(xx[select], yy[select])[:,4:]
    b -= np.mean(b,axis=0)
    return b.T@b/len(b)


def grouped(rows):
    out = {}
    for r in rows:
        out.setdefault(r["field"],[]).append(r)
    return out


def scan(rows):
    rows = sorted(rows,key=lambda r:float(r["z_nm"]))
    z = np.array([float(r["z_nm"]) for r in rows])
    a = np.array([[float(r[f"a{k}"]) for k in range(1,38)] for r in rows])
    assert np.all(np.diff(z)>0) and np.isfinite(a).all()
    return z,a


def coefficients_at(z,a,position):
    assert z[0]<=position<=z[-1]
    return np.array([np.interp(position,z,c) for c in a.T])


def roots(z,a):
    # H lines run along X and vary along Y. Fringe Z5 = rho^2 cos(2 theta).
    answer=[]
    for v in (a[:,3],a[:,3]-.5*a[:,4],a[:,3]+.5*a[:,4]):
        assert (np.diff(v)>0).all() or (np.diff(v)<0).all()
        hits = np.flatnonzero(v[:-1]*v[1:]<=0)
        if len(hits)==0: raise ValueError("Focus outside sampled heights")
        k=hits[0]
        answer.append(z[k]-v[k]*(z[k+1]-z[k])/(v[k+1]-v[k]))
    return np.array(answer)


def fit(fields):
    template=read(V1/"distortion_13x7/ihopc_coefficients.csv")
    pars=[dict(parameter=r["parameter"],component=r["component"],monomial=r["monomial"],
               x_exponent=int(r["x_exponent"]),y_exponent=int(r["y_exponent"]),unit=r["unit"],
               old_chief=float(r["distortion_coefficient"])) for r in template]
    x=np.array([r["x_mm"] for r in fields]); y=np.array([r["y_mm"] for r in fields])
    fits={}
    for key,column in (("native","vertex_"),("sine",""),("v1","old_")):
        d=np.array([[r[column+"dx_nm"],r[column+"dy_nm"]] for r in fields])
        pred=np.zeros_like(d)
        for j in (0,1):
            group=pars[j::2]
            p=np.array([r["x_exponent"] for r in group])
            q=np.array([r["y_exponent"] for r in group])
            matrix=(x[:,None]/13)**p*(y[:,None]/4)**q
            scaled,_,rank,_=np.linalg.lstsq(matrix,d[:,j],rcond=None)
            assert rank==10
            coeff=scaled/(13.**p*4.**q)
            pred[:,j]=(x[:,None]**p*y[:,None]**q)@coeff
            if key=="v1":
                assert np.allclose(coeff,[r["old_chief"] for r in group],atol=1e-12)
            else:
                for r,c in zip(group,coeff):
                    r[key+"_coefficient"]=c
                    r[key+"_minus_v1"]=c-r["old_chief"]
        err=d-pred
        mag=np.linalg.norm(d,axis=1)
        residual=np.linalg.norm(err,axis=1)
        fits[key]=dict(rms_nm=np.sqrt(np.mean(mag**2)),max_nm=mag.max(),
                       max_field=fields[mag.argmax()]["field"],fit_rms_nm=np.sqrt(np.mean(residual**2)),
                       fit_max_nm=residual.max(),fit_max_field=fields[residual.argmax()]["field"])
        if key!="v1":
            for row,(dx,dy),(ex,ey) in zip(fields,pred,err):
                row[key+"_fit_dx_nm"],row[key+"_fit_dy_nm"]=dx,dy
                row[key+"_resid_dx_nm"],row[key+"_resid_dy_nm"]=ex,ey
    write("ihopc20.csv",pars)
    return fits


def reduce():
    meta=json.loads((OUT/"metadata.json").read_text(encoding="utf-8-sig"))
    qf=float(meta["quick_focus_converged_nm"])
    old=read(V1/"distortion_13x7/zemax_image_points.csv")
    geo={r["field"]:r for r in read(V1/"focal_surfaces_13x7/focal_surfaces.csv")}
    cal={r["field"]:r for r in read(OUT/"calibration.csv")}
    samples=grouped(read(OUT/"sweep.csv"))
    cv=grouped(read(OUT/"convergence.csv"))
    valid=np.load(OUT/"pupil_masks.npz")
    checks=grouped(read(OUT/"native_wavefront_checks.csv"))
    old_maps=read(V1/"wavefront_5x3/field_summary.csv")
    ref_maps={(round(float(p["nominal_image_x_mm"]),6),round(float(p["nominal_image_y_mm"]),6)):
              float(p["rms_mlambda"]) for p in old_maps}
    rows=[]; conv=[]
    assert len(cal)==len(samples)==len(old)==len(checks)==91
    for o in old:
        name=o["field"]; g=geo[name]; c=cal[name]
        x=float(o["nominal_x_mm"]); y=float(o["nominal_y_mm"])
        z,a=scan(samples[name])
        z4,zh,zv=roots(z,a)
        a0=coefficients_at(z,a,0)
        ref=gram(valid[name].tobytes())
        def rms(position):
            k=coefficients_at(z,a,position)[4:]
            return 1000*np.sqrt(k@ref@k)
        chiefx=float(o["dx_nm"]); chiefy=float(o["dy_nm"])
        # Positive reference-plane offsets produced a positive change in local
        # vertex-referenced Zemax OPD tilt. A tilt-nulling image shift is negative.
        assert float(c["da2_dx_waves_per_nm"])>0 and float(c["da3_dy_waves_per_nm"])>0
        vx=float(c["wave_dx_nm"]); vy=float(c["wave_dy_nm"])
        dx=chiefx-a0[1]*248.338/.8; dy=chiefy-a0[2]*248.338/.8
        sm={int(float(v["z_nm"])):v for v in checks[name]}
        rows.append(dict(field=name,x_mm=x,y_mm=y,object_x_mm=float(o["object_x_mm"]),
             object_y_mm=float(o["object_y_mm"]),dx_nm=dx,dy_nm=dy,actual_x_mm=x+1e-6*dx,
             actual_y_mm=y+1e-6*dy,old_dx_nm=chiefx,old_dy_nm=chiefy,
             vertex_dx_nm=vx,vertex_dy_nm=vy,
             z4_nm=z4,zh_nm=zh,zv_nm=zv,zh_minus_zv_nm=zh-zv,
             rms_z4_mwaves=rms(z4),rms_z4_opd_nm=rms(z4)*.248338,
             rms_s52_mwaves=rms(0),rms_quickfocus_mwaves=rms(qf),
             native_raw_opd_rms_s52_mwaves=float(sm[0]["native_raw_opd_rms_mwaves"]),
             v1_raw_5x3_s52_mwaves=ref_maps.get((round(x,6),round(y,6)),""),
             fringe37_fit_error_s52_mwaves=float(next(r for r in samples[name] if float(r["z_nm"])==0)["fit_rms_waves"])*1000,
             valid_pupil_samples=int(sm[0]["valid_pupil_samples"]),
             old_geom_z_nm=1000*float(g["best_z_um"]),old_t_nm=1000*float(g["tangential_z_um"]),
             old_s_nm=1000*float(g["sagittal_z_um"]),old_spot_rms_best_nm=float(g["spot_rms_best_nm"])))
        if name in cv:
            zhi,ahi=scan(cv[name]); higher=roots(zhi,ahi)
            coeff=coefficients_at(zhi,ahi,higher[0])[4:]
            hi_rms=1000*np.sqrt(coeff@ref@coeff)
            conv.append(dict(field=name,delta_z4_nm=higher[0]-z4,delta_h_nm=higher[1]-zh,
                             delta_v_nm=higher[2]-zv,delta_residual_rms_mwaves=hi_rms-rms(z4)))
    fits=fit(rows)
    write("fields.csv",rows); write("focus_convergence.csv",conv)
    def val(k):return np.array([r[k] for r in rows])
    def desc(k):
        v=val(k)
        return dict(mean=v.mean(),min=v.min(),max=v.max(),pv=np.ptp(v),
                    min_field=rows[v.argmin()]["field"],max_field=rows[v.argmax()]["field"])
    h,v=val("zh_nm"),val("zv_nm")
    hv=np.stack([h,v],axis=1)
    def hv_point(idx):
        i,j=np.unravel_index(idx,hv.shape)
        return [rows[i]["field"],"HV"[j],hv[i,j]]
    ast_i=np.abs(h-v).argmax()
    diff=val("z4_nm")-val("old_geom_z_nm")
    ts=np.stack([val("old_t_nm"),val("old_s_nm")],axis=1)
    metrics=dict(quick_focus_nm=qf,quick_focus_first_nm=meta["quick_focus_nm"],distortion=fits,focus=desc("z4_nm"),h=desc("zh_nm"),v=desc("zv_nm"),
        ast_nm=abs(h[ast_i]-v[ast_i]),ast_field=rows[ast_i]["field"],ast_signed_nm=h[ast_i]-v[ast_i],
        ipd_nm=np.ptp(hv),ipd_lower=hv_point(hv.argmin()),ipd_upper=hv_point(hv.argmax()),
        rms_z4=desc("rms_z4_mwaves"),rms_s52=desc("rms_s52_mwaves"),rms_qf=desc("rms_quickfocus_mwaves"),
        raw_wavefront_s52=desc("native_raw_opd_rms_s52_mwaves"),fit_error=desc("fringe37_fit_error_s52_mwaves"),
        old_geom=desc("old_geom_z_nm"),old_ts_sep=np.max(np.abs(ts[:,0]-ts[:,1])),old_ts_span=np.ptp(ts),
        z4_vs_geom_rms=np.sqrt(np.mean(diff**2)),z4_vs_geom_max=np.max(np.abs(diff)),
        displacement_native_vs_sine_max=np.max(np.hypot(val("vertex_dx_nm")-val("dx_nm"),val("vertex_dy_nm")-val("dy_nm"))),
        mask_check_max=max(int(r["mask_changed_vs_z0_samples"]) for check in checks.values() for r in check),
        raw_map_common15_delta_max_mwaves=max(abs(r["native_raw_opd_rms_s52_mwaves"]-r["v1_raw_5x3_s52_mwaves"])
                 for r in rows if r["v1_raw_5x3_s52_mwaves"]!=""),
        convergence_max={k:max(abs(r[k]) for r in conv) for k in conv[0] if k!="field"})
    assert metrics["ast_nm"]<=metrics["ipd_nm"]+1e-9
    (OUT/"metrics.json").write_text(json.dumps(metrics,indent=2),encoding="utf-8")
    return metrics


if __name__=="__main__":
    print(json.dumps(reduce(),indent=2))
