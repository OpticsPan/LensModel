"""Cross-check four physical gates against saved Table 3 bench-v1 commands and MC samples."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np

from optical_model import GATES,Model,Mount


def check(bench, run=None):
    files=bench/"kernel_inputs"
    with np.load(files/"s37.npz") as data:
        labels=data["dof_names"].tolist()
        s,fp=data["S"],data["fp"]
    g=np.load(files/"pupil_factors.npz")["G"]
    cfg=json.loads((files/"selection_config.json").read_text(encoding="utf-8"))
    lam,na=248.338,.8
    strokes=cfg["absolute_strokes"]
    lenses={f"L{i}":{axis:f"L{i}-{axis.upper()}" for axis in ("x","y","z")} for i in range(1,26)}
    cfg.update(wavelength_nm=lam,image_NA=na,signed_nm_per_wave=[-lam/na,-4*lam/na**2,4*lam/na**2],
               lenses=lenses, reticle_z="L0-Z",wafer_z="L26-Z",wavelength="lambda",
               candidate_z=list(lenses),candidate_xy=list(lenses),online_z_count=4,
               field_origin_mm=[0,0],field_scale_mm=[13,3],polynomial_degree=3,wafer_rigid_registration=True,
               calibration_modes={"z":[[2,1,0],[4,2,0],[2,3,0],[5,2,0],[7,1,0],[9,0,0]],
                                  "x":[[7,0,0],[4,1,0],[2,2,0]],"y":[[8,0,0],[4,0,1],[3,0,2]]})
    lim={l[a]:strokes["lens_Z_um" if a=="z" else "lens_XY_radius_um"] for l in lenses.values() for a in l}
    cfg["absolute_limits"]={**lim,"L0-Z":strokes["RS_Z_um"],"L26-Z":strokes["WS_Z_um"],"lambda":strokes["wavelength_pm"]}
    x,y=np.meshgrid(np.linspace(-13,13,13),np.linspace(-3,3,7))
    model=Model(cfg,s,fp,np.c_[x.ravel(),y.ravel()],np.array(labels),g)
    folder=(run/"confirmation" if run else bench/"results/z5-9-12-17_xy4-6-13-15_active5-9-12-17")
    with np.load((run or bench)/"cases_500.npz") as panel:
        ids=panel["ids"]; initial=panel["initial_wave"]; drift=panel["drift_wave"]
    with np.load(folder/"offline_commands.npz") as off, np.load(folder/"online_commands.npz") as on:
        np.testing.assert_array_equal(ids,off["ids"])
        np.testing.assert_array_equal(ids,on["ids"])
        do,dc=off["cols"],on["cols"]
        base=initial+np.einsum("fza,na->nfz",s[:,:,do],off["commands"],optimize=True)
        operating=base+drift
        end=operating+np.einsum("fza,na->nfz",s[:,:,dc],on["delta"],optimize=True)
        opm=off["commands"][:,do.tolist().index(model.lam)]
        epm=on["final"][:,dc.tolist().index(model.lam)]
    csv_rows=list(csv.DictReader((folder/"samples.csv").open(encoding="utf-8-sig")))
    assert [int(r["sample_id"]) for r in csv_rows]==ids.tolist()
    max_error={}
    for phase,states,wavelength in (("initial",initial,np.zeros(len(ids))),("offline",base,opm),
                                    ("pre_online",operating,opm),("online",end,epm)):
        expected=np.array([[float(row[f"{phase}_{k}_nm"]) for k in GATES] for row in csv_rows])
        measured=np.array([model.metrics(a,b) for a,b in zip(states,wavelength)])
        max_error[phase]=np.max(abs(expected-measured),axis=0).tolist()
        np.testing.assert_allclose(measured,expected,atol=1e-8,rtol=0)
    active=tuple(f"L{i}" for i in [5,9,12,17])
    model.validate_mount(Mount(active,tuple(f"L{i}" for i in [4,6,13,15]),active))
    return dict(samples=len(ids),fields=len(x.ravel()),gates=GATES,max_error_nm=max_error)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("bench_v1",type=Path)
    p.add_argument("--run",type=Path,help="Output directory of the Table 3 replay or full selection")
    args=p.parse_args()
    print(json.dumps(check(args.bench_v1,args.run),indent=2))
