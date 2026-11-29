"""Evaluate fixed mounts against the frozen Table 3 v1 measured initial states in OpticStudio."""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
from statistics import NormalDist
import sys

for var in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"):
    os.environ[var]="1"
import numpy as np

HERE=Path(__file__).resolve().parent
PACK=HERE/"native_pack"
OPTICS=PACK/"optical_model"
SCENARIOS={"system_opd":list(range(2001,2009)),"surface_sag":[2001,2002]}


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def verify_files():
    for manifest_path in (HERE/"kernel_manifest.json",HERE/"native_manifest.json"):
        manifest=read_json(manifest_path)
        for name,expected in manifest["files"].items():
            if digest(HERE/name)!=expected:
                raise ValueError(f"Frozen v1 file failed its hash check: {name}")
    return read_json(HERE/"native_manifest.json")


def load(path):
    with np.load(path,allow_pickle=False) as file:
        return {k:file[k] for k in file.files}


def same_control(reading, z, xy, command):
    return (np.array_equal(reading["z_lenses"],z) and np.array_equal(reading["xy_lenses"],xy)
            and np.allclose(reading["command"],command,rtol=0,atol=1.e-10))


def raw_path(out,scenario,sample):
    return out/"states"/scenario/f"S{sample}.npz"


def trace_block(task):
    import clr
    import winreg
    scenario,items,z,xy,out,solver_id=task
    with winreg.OpenKey(winreg.HKEY_CURRENT_USER,r"Software\Zemax") as key:
        install_info=Path(winreg.QueryValueEx(key,"ZemaxRoot")[0])
    clr.AddReference(str(install_info/"ZOS-API/Libraries/ZOSAPI_NetHelper.dll"))
    import ZOSAPI_NetHelper
    if not ZOSAPI_NetHelper.ZOSAPI_Initializer.Initialize():
        raise RuntimeError("Cannot locate the OpticStudio ZOS-API installation")
    install=Path(ZOSAPI_NetHelper.ZOSAPI_Initializer.GetZemaxDirectory())
    for name,expected in read_json(HERE/"native_manifest.json")["runtime_binaries"].items():
        if digest(install/name)!=expected:
            raise RuntimeError(f"Installed {name} differs from v1's frozen OpticStudio build")
    sys.path.insert(0,str(OPTICS/"work/mc_yield_study"))
    from measure_mc import MCReader
    from poses import PhysicalState
    from zemax_sweep import configure_fields,launch
    job=out/"jobs"/f"{scenario}_{items[0][0]}_{os.getpid()}"
    job.mkdir(parents=True,exist_ok=True)
    os.environ["TEMP"]=os.environ["TMP"]=str(job)
    os.chdir(job)
    model=job/"Table3.zos"
    shutil.copyfile(OPTICS/"outputs/US6788387_Table3_M1652a.zos",model)
    zos,connection,app=launch();reader=None
    try:
        system=app.PrimarySystem
        assert system.LoadFile(str(model),False)
        fields=[dict(field=f"F{i+1:02d}",object_x_mm=-4*x,object_y_mm=-4*y)
                for i,(y,x) in enumerate((y,x) for y in np.linspace(-3,3,7) for x in np.linspace(-13,13,13))]
        configure_fields(system,fields,zos)
        plant=PhysicalState(system,zos)
        reader=MCReader(system,zos,plant.reference_cb,sampling=2,pupil_n=64)
        for sample,command in items:
            initial=load(PACK/"initial"/scenario/f"S{sample}.npz")
            m=np.array(initial["mechanical"],copy=True)
            n=len(z)
            m[0,2]+=command[0];m[z,2]+=command[1:1+n]
            m[xy,:2]+=command[1+n:-2].reshape(-1,2);m[26,2]+=command[-2]
            plant.apply(m,initial.get("surface_figure_nm",np.zeros((3,4))),command[-1])
            reading=reader.read(added_opd_nm=initial["added_opd_nm"])
            assert abs(float(reading["wave_nm"])-(248.338+command[-1]/1000.))<1.e-7
            path=raw_path(out,scenario,sample)
            path.parent.mkdir(exist_ok=True,parents=True)
            temp=path.with_suffix(f".{os.getpid()}.tmp.npz")
            np.savez_compressed(temp,**reading,command=command,z_lenses=z,xy_lenses=xy,
                                frozen_run=solver_id,initial_sha256=digest(PACK/"initial"/scenario/f"S{sample}.npz"))
            temp.replace(path)
    finally:
        if reader is not None:reader.close()
        app.CloseApplication()


def table(path,rows):
    with path.open("w",newline="",encoding="utf-8-sig") as stream:
        writer=csv.DictWriter(stream,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)


def bound(k,n):
    p=k/n;z=NormalDist().inv_cdf(.95)
    return (p+z*z/(2*n)-z*np.sqrt(p*(1-p)/n+z*z/(4*n*n)))/(1+z*z/n)


def evaluate(mount,out,workers=3):
    manifest=verify_files()
    from benchmark_kernel import Model,CONFIG,DELIVERY_KEYS,LIMITS,evaluate as grade,feasible,stroke
    m=read_json(mount);w=m["winner"]
    z,xy,online=[list(map(int,w[k])) for k in ("z","xy","z4")]
    if m["spec_nm"]!=CONFIG["limits_nm"] or not feasible(z,xy):
        raise ValueError("Mount specification or mechanical constraints disagree with v1")
    if len(online)!=4 or len(set(online))!=4 or not set(online)<=set(z):
        raise ValueError("Exactly four distinct online Z mounts from the offline Z mounts are required")
    model=Model()
    if model.ranks(z,xy)!=(6,3,3) or model.ranks(online,xy)[0]!=6:
        raise ValueError("Offline/online compensator rank fails the frozen v1 specification")
    out=out.resolve();out.mkdir(parents=True,exist_ok=True)
    reference=read_json(PACK/"reference_cache/reference_run.json")
    eligible=np.array_equal(z,reference["offline_z"]) and np.array_equal(xy,reference["offline_xy"])
    provenance=dict(native_pack=digest(HERE/"native_manifest.json"),kernel=digest(HERE/"kernel_manifest.json"),
                    z=z,xy=xy,control="absolute one-step command from measured initial coefficients")
    solver_id=sha256(json.dumps(provenance,sort_keys=True).encode()).hexdigest()
    loc=out/"native_cache"/solver_id[:16]
    final_sources={};cmds={};pred={};fractions={};tasks=[]
    for scenario,ids in SCENARIOS.items():
        initial=np.array([load(PACK/"initial"/scenario/f"S{i}.npz")["coeff_wave"] for i in ids])
        u,post,scores=model.control(initial,z,xy)
        fractions[scenario]=stroke(u,z,xy).max(axis=1)
        if np.max(fractions[scenario])>1+1.e-8:
            raise ValueError("Frozen controller exceeded physical travel")
        cmds[scenario],pred[scenario]=u,scores
        missing=[]
        for i,command in zip(ids,u):
            ref_file=PACK/"reference_cache"/scenario/f"S{i}.npz"
            local=raw_path(loc,scenario,i)
            if eligible and same_control(load(ref_file),z,xy,command):
                final_sources[scenario,i]=("frozen native reference replay",ref_file)
            elif local.exists():
                old=load(local)
                if (str(old["frozen_run"])!=solver_id or not same_control(old,z,xy,command)
                        or str(old["initial_sha256"])!=digest(PACK/"initial"/scenario/f"S{i}.npz")):
                    raise ValueError(f"Cached native state failed provenance or absolute command check: {local}")
                final_sources[scenario,i]=("validated prior native rerun",local)
            else:
                missing.append((i,command))
                final_sources[scenario,i]=("new OpticStudio trace",local)
        split=max(1,(len(missing)+1)//2) if scenario=="system_opd" else max(1,len(missing))
        tasks.extend((scenario,missing[j:j+split],z,xy,loc,solver_id) for j in range(0,len(missing),split))
    if tasks:
        with ProcessPoolExecutor(max_workers=min(workers,len(tasks))) as pool:
            list(pool.map(trace_block,tasks))
    summary=dict(protocol="Table3-KrF-91F-MC-v1",native_scope="offline one-step confirmation",
                 key=w.get("key"),offline_z=z,offline_xy=xy,online_z=online,limits_nm=CONFIG["limits_nm"],
                 solver_id=solver_id,source_manifest_sha=provenance["native_pack"],
                 runtime=manifest["runtime_version"],groups={})
    rows=[];acts=[]
    for scenario,ids in SCENARIOS.items():
        actual=[];inival=[]
        names=model.cfg_for(z,xy)[3];strokes=model.cfg_for(z,xy)[1]
        for j,i in enumerate(ids):
            base=load(PACK/"initial"/scenario/f"S{i}.npz")
            source,final=final_sources[scenario,i]
            reading=load(final)
            assert same_control(reading,z,xy,cmds[scenario][j])
            before=grade(base,allow_wafer_registration=True)
            after=grade(reading,allow_wafer_registration=True)
            values=np.array([after[k] for k in DELIVERY_KEYS]); nominal=[before[k] for k in DELIVERY_KEYS]
            actual.append(values);inival.append(nominal)
            rows.append(dict(scenario=scenario,sample_id=i,
                             **{f"initial_{k}":v for k,v in zip(DELIVERY_KEYS,nominal)},
                             **{f"final_{k}":v for k,v in zip(DELIVERY_KEYS,values)},
                             **{f"predicted_{k}":v for k,v in zip(DELIVERY_KEYS,pred[scenario][j])},
                             initially_pass=bool(np.all(nominal<=LIMITS)),pass_all=bool(np.all(values<=LIMITS)),
                             max_stroke_fraction=fractions[scenario][j],native_source=source,
                             state_sha256=digest(final),state_file=str(final)))
            vec=cmds[scenario][j];start=1+len(z)
            xyfrac=np.linalg.norm(vec[start:-2].reshape(-1,2),axis=1)/CONFIG["absolute_strokes"]["lens_XY_radius_um"]
            for a,name in enumerate(names):
                frac=xyfrac[(a-start)//2] if start<=a<len(vec)-2 else abs(vec[a])/strokes[a]
                acts.append(dict(scenario=scenario,sample_id=i,actuator=name,absolute_command=vec[a],
                                 unit="pm" if name=="lambda" else "um",bound=strokes[a],stroke_fraction=frac))
        actual=np.array(actual);n=len(ids);count=int(np.all(actual<=LIMITS,axis=1).sum())
        summary["groups"][scenario]=dict(ids=ids,n=n,initial_pass=int(np.all(np.array(inival)<=LIMITS,axis=1).sum()),
                passed=count,one_sided_Wilson_95_lower=bound(count,n),p95_nm=np.percentile(actual,95,axis=0).tolist(),
                max_nm=actual.max(axis=0).tolist(),max_stroke_fraction=float(fractions[scenario].max()),
                maximum_proxy_gap_nm=np.max(abs(actual-pred[scenario]),axis=0).tolist())
    table(out/"paired_native_iq.csv",rows);table(out/"native_actuators.csv",acts)
    (out/"summary.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    return summary


if __name__=="__main__":
    par=argparse.ArgumentParser(description=__doc__)
    par.add_argument("--mount",type=Path,required=True)
    par.add_argument("--out",type=Path,required=True)
    par.add_argument("--workers",type=int,choices=(1,2,3),default=3)
    a=par.parse_args()
    print(json.dumps(evaluate(a.mount,a.out,a.workers),indent=2))
