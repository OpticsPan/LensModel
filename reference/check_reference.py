"""Independently reconstruct Table 3 field metrics from the recorded physical commands."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np

from optical_model import GATES,Model


def table3_model(bench, legacy):
    files=bench/"kernel_inputs"
    with np.load(files/"s37.npz") as data:
        labels=data["dof_names"].tolist()
        s,fp=data["S"],data["fp"]
    with np.load(files/"pupil_factors.npz") as pupils:
        g=pupils["G"]
    cfg=json.loads((files/"selection_config.json").read_text(encoding="utf-8"))
    lam,na=248.338,.8
    if legacy:
        strokes=dict(cfg["absolute_strokes"])
        strokes["lens_X_um"]=strokes["lens_Y_um"]=strokes["lens_XY_radius_um"]
        cfg["xy_constraint"]="elliptical"
    else:
        protocol=json.loads((bench/"offline_v2/protocol.json").read_text(encoding="utf-8"))
        strokes=protocol["independent_absolute_limits"]
        cfg["limits_nm"]=protocol["gates_nm"]
    lenses={f"L{i}":{axis:f"L{i}-{axis.upper()}" for axis in ("x","y","z")} for i in range(1,26)}
    cfg.update(wavelength_nm=lam,image_NA=na,signed_nm_per_wave=[-lam/na,-4*lam/na**2,4*lam/na**2],
               lenses=lenses, reticle_z="L0-Z",wafer_z="L26-Z",wavelength="lambda",
               candidate_z=list(lenses),candidate_xy=list(lenses),
               field_origin_mm=[0,0],field_scale_mm=[13,3],polynomial_degree=3,wafer_rigid_registration=True,
               calibration_modes={"z":[[2,1,0],[4,2,0],[2,3,0],[5,2,0],[7,1,0],[9,0,0]],
                                  "x":[[7,0,0],[4,1,0],[2,2,0]],"y":[[8,0,0],[4,0,1],[3,0,2]]})
    lim={l[a]:strokes[f"lens_{a.upper()}_um"] for l in lenses.values() for a in l}
    cfg["absolute_limits"]={**lim,"L0-Z":strokes["RS_Z_um"],"L26-Z":strokes["WS_Z_um"],"lambda":strokes["wavelength_pm"]}
    x,y=np.meshgrid(np.linspace(-13,13,13),np.linspace(-3,3,7))
    return Model(cfg,s,fp,np.c_[x.ravel(),y.ravel()],np.array(labels),g)


def archived_states(model, run):
    folder=run/"confirmation"
    with np.load(run/"cases_500.npz") as panel:
        ids=panel["ids"]; initial=panel["initial_wave"]; drift=panel["drift_wave"]
    with np.load(folder/"offline_commands.npz") as off, np.load(folder/"online_commands.npz") as on:
        np.testing.assert_array_equal(ids,off["ids"])
        np.testing.assert_array_equal(ids,on["ids"])
        do,dc=off["cols"],on["cols"]
        base=initial+np.einsum("fza,na->nfz",model.s[:,:,do],off["commands"],optimize=True)
        operating=base+drift
        end=operating+np.einsum("fza,na->nfz",model.s[:,:,dc],on["delta"],optimize=True)
        opm=off["commands"][:,do.tolist().index(model.lam)]
        epm=on["final"][:,dc.tolist().index(model.lam)]
    return folder,ids,(("initial",initial,np.zeros(len(ids))),("offline",base,opm),
                       ("pre_online",operating,opm),("online",end,epm))


def offline_states(model, run):
    with np.load(run/"fingerprints.npz", allow_pickle=False) as data:
        ids,cols,commands=(data[k] for k in ("ids","cols","commands"))
        np.testing.assert_array_equal(ids,np.arange(8001,8501))
        np.testing.assert_array_equal(data["field_ids"],np.arange(1,92))
        np.testing.assert_array_equal(data["design_wave"],model.fp)
        aliases={"RS-Z":"L0-Z","WS-Z":"L26-Z"}
        names=[aliases.get(n,n) for n in data["dof_names"].tolist()]
        np.testing.assert_array_equal(names,[model.labels[i] for i in cols])
        assert np.max(np.abs(commands)/model.travel[cols]) <= 1+1e-8
        opm=commands[:,names.index("lambda")]
        # Reconstruct from the original signed poses and OPD, independently of the saved wavefronts.
        perturbations=data["mechanical"][:,1:26].reshape(len(ids),125)
        initial=model.fp[None]+np.einsum("fza,na->nfz",model.s[:,:,5:130],perturbations,optimize=True)
        initial+=data["surface_proxy_opd_nm"][:,None,:]/model.lambda0
        as_built=initial+np.einsum("fza,na->nfz",model.s[:,:,cols],commands,optimize=True)
        np.testing.assert_allclose(initial,data["initial_wave"],atol=1e-10,rtol=0)
        np.testing.assert_allclose(as_built,data["as_built_wave"],atol=1e-10,rtol=0)
    return run,ids,(("initial",initial,np.zeros(len(ids))),("offline",as_built,opm))


def check(bench, run, legacy=False):
    model=table3_model(bench,legacy)
    folder,ids,phases=archived_states(model,run) if legacy else offline_states(model,run)
    with (folder/"samples.csv").open(encoding="utf-8-sig",newline="") as f:
        csv_rows=list(csv.DictReader(f))
    assert [int(r["sample_id"]) for r in csv_rows]==ids.tolist()
    max_error={}
    for phase,states,wavelength in phases:
        expected=np.array([[float(row[f"{phase}_{k}_nm"]) for k in GATES] for row in csv_rows])
        measured=np.array([model.metrics(a,b) for a,b in zip(states,wavelength)])
        max_error[phase]=np.max(abs(expected-measured),axis=0).tolist()
        np.testing.assert_allclose(measured,expected,atol=1e-8,rtol=0)
    return dict(samples=len(ids),fields=len(model.fp),gates=GATES,max_error_nm=max_error)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("bench",type=Path)
    p.add_argument("--run",type=Path,required=True,help="Output directory of the frozen Table 3 run")
    p.add_argument("--legacy-v1",action="store_true",help="Read all four phases from an archived v1 result")
    args=p.parse_args()
    print(json.dumps(check(args.bench,args.run,args.legacy_v1),indent=2))
