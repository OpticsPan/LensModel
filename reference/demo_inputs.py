"""Generate tiny synthetic fixtures for testing file interfaces, signs, and selection logic."""
import argparse
import json
from pathlib import Path
import numpy as np

from optical_model import pupil_factor


def generate(out):
    out.mkdir(parents=True,exist_ok=False)
    names=[f"L{i}-{a}" for i in range(6) for a in ("X","Y","Z","Rx","Ry")]+["lambda"]
    col={n:i for i,n in enumerate(names)}
    lenses={f"L{i}":{a:f"L{i}-{a.upper()}" for a in ("x","y","z")} for i in range(1,5)}
    limits={n:(2. if n=="lambda" else 4.) for n in names}
    cfg=dict(evaluation_scope="offline",xy_constraint="independent",
        limits_basis="Synthetic software fixture; physical capacities are unverified.",
        wavelength_nm=248.338,image_NA=.8,
        signed_nm_per_wave=[-248.338/.8,-4*248.338/.8**2,4*248.338/.8**2],
        field_origin_mm=[0.,0.],field_scale_mm=[10.,3.],polynomial_degree=2,
        absolute_limits=limits,reticle_z="L0-Z",wafer_z="L5-Z",wavelength="lambda",
        lenses=lenses,candidate_z=list(lenses),candidate_xy=list(lenses),
        forbidden_pairs=[[["L1","z"],["L2","xy"]]],
        calibration_modes={"z":[[2,1,0],[4,2,0],[9,0,0]],"x":[[7,0,0]],"y":[[8,0,0]]},
        limits_nm={"NCE":4.,"IPD":15.,"RMS":2.5,"AST":9.},
        wafer_rigid_registration=True, target_yield=.65, rank_rtol=1e-8,
        search={"max_z":2,"max_xy":1,"beam_width":0,"pair_quota":0},solver_iterations=80)
    x,y=map(np.ravel,np.meshgrid(np.linspace(-1.,1.,5),np.linspace(-1.,1.,3)))
    nf=len(x)
    s=np.zeros((nf,37,len(names)))
    s[:,1,col["L0-Z"]]=.004*x
    s[:,2,col["L0-Z"]]=.004*.3*y
    s[:,3,col["L5-Z"]]=.65
    s[:,8,col["lambda"]]=.008
    for i in range(1,5):
        axis=col[f"L{i}-Z"]
        s[:,3,axis]=.015+.007*i*x**2
        s[:,4,axis]=.0004*i*(x*x-.09*y*y)
        s[:,6,col[f"L{i}-X"]]=.004*i
        s[:,7,col[f"L{i}-Y"]]=.004*i
        s[:,2,col[f"L{i}-Y"]]=.0007*i*y*y
        s[:,1,col[f"L{i}-X"]]=.001*i*x*x
        s[:,5,col[f"L{i}-Rx"]]=.0003*x*y
        s[:,4,col[f"L{i}-Ry"]]=.0007*x
    fp=np.zeros((nf,37))
    fp[:,4]=.0003*x*x
    fp[:,8]=.001
    # This synthetic factor exercises centered-pupil integration. Use an actual
    # per-field Fringe basis and a traced pupil mask for any optical evaluation.
    rng=np.random.default_rng(7321)
    dummy_basis=rng.normal(0,.32,(96,33))
    G=pupil_factor(dummy_basis,np.ones(96))
    np.savez(out/"model.npz",S=s,fingerprint=fp,field_xy_mm=np.c_[10*x,3*y],
             dof_names=np.array(names),pupil_G=np.tile(G,(nf,1,1)))
    (out/"config.json").write_text(json.dumps(cfg,indent=2),encoding="utf-8")
    for start,n,title in ((100,8,"design"),(500,9,"holdout")):
        delta=[]
        for sample in range(start,start+n):
            rng=np.random.default_rng([94,sample])
            perturb=rng.normal(0,.55,len(names))
            perturb[[col["L0-Z"],col["L5-Z"],col["lambda"]]]=0
            optic=s@perturb
            optic[:,11:17]+=rng.normal(0,.00035,6)
            delta.append(optic)
        np.savez(out/(title+".npz"),sample_ids=np.arange(start,start+n),
                 manufacturing_delta_wave=delta)


if __name__=="__main__":
    arg=argparse.ArgumentParser(description=__doc__)
    arg.add_argument("directory",type=Path)
    generate(arg.parse_args().directory)
