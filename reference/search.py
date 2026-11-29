"""Select mounts on a design panel, or independently score one frozen mount on a different panel."""
import argparse
from dataclasses import asdict
import hashlib
from itertools import combinations
import json
from pathlib import Path
from statistics import NormalDist

import numpy as np
from optical_model import Controller, GATES, Model, Mount


def load_panel(filename, model):
    with np.load(filename, allow_pickle=False) as data:
        ids, initial, drift=(data[n] for n in ("sample_ids","manufacturing_delta_wave","drift_wave"))
    if (ids.ndim!=1 or not len(ids) or len(set(ids.tolist()))!=len(ids)
            or not np.issubdtype(ids.dtype,np.integer)
            or initial.shape!=(len(ids),*model.fp.shape) or drift.shape!=initial.shape
            or not np.isfinite(initial).all() or not np.isfinite(drift).all()):
        raise ValueError("Invalid panel IDs or signed wavefront perturbations")
    return ids,initial+model.fp,drift


def lower95(k,n):
    if not n:
        return 0.
    z=NormalDist().inv_cdf(.95)
    p=k/n
    return float((p+z*z/(2*n)-z*np.sqrt(p*(1-p)/n+z*z/(4*n*n)))/(1+z*z/n))


def evaluate(model, mount, panel, save=None):
    model.validate_mount(mount)
    offline=Controller(model,mount.z,mount.xy)
    online=Controller(model,mount.online_z,())
    ids,initial,drift=panel
    n=len(ids)
    metrics=np.empty((n,4,4))
    positions=np.empty((n,2,len(model.labels)))
    focus=np.empty((n,2),bool)
    converged=np.empty_like(focus)
    for i in range(n):
        zero=np.zeros(len(model.labels))
        as_built,u,focus[i,0],converged[i,0]=offline.solve(initial[i],zero)
        operating=as_built+drift[i]
        final,end,focus[i,1],converged[i,1]=online.solve(operating,u)
        positions[i]=[u,end]
        metrics[i]=[model.metrics(initial[i]),model.metrics(as_built,u[model.lam]),
                    model.metrics(operating,u[model.lam]),model.metrics(final,end[model.lam])]
    offpass=np.all(metrics[:,1]<=model.limits,axis=1)&focus[:,0]
    chain=offpass & np.all(metrics[:,3]<=model.limits,axis=1)&focus[:,1]
    before_drift_control=offpass & np.all(metrics[:,2]<=model.limits,axis=1)
    use=np.abs(positions[:,:,offline.cols]/offline.strokes)
    for i,j in offline.disks:
        use[:,:,i]=np.hypot(use[:,:,i],use[:,:,j])
    stroke=use.max(axis=2)
    assert stroke.max()<=1+1e-8
    if save is not None:
        np.savez_compressed(save, sample_ids=ids, dof_names=np.array(model.labels), metrics_nm=metrics,
                            absolute_commands=positions, common_focus_reached=focus, solver_converged=converged,
                            offline_pass=offpass, chain_pass=chain, peak_stroke_fraction=stroke)
    a,b=int(offpass.sum()),int(chain.sum())
    result=dict(mount=asdict(mount),frames=len(mount.z)+len(mount.xy),n=n,
                offline_pass=a, drifted_uncorrected_pass=int(before_drift_control.sum()),
                chain_pass=b, offline_lower95=lower95(a,n), online_given_offline_lower95=lower95(b,a),
                chain_lower95=lower95(b,n), gates_nm=dict(zip(GATES,model.limits.tolist())),
                phase_names=["initial","offline","drifted","online"],
                phase_p95_nm=np.percentile(metrics,95,axis=0).tolist(),
                final_worst_gate_fraction_p95=float(np.percentile((metrics[:,3]/model.limits).max(axis=1),95)),
                stroke_fraction_p95=np.percentile(stroke,95,axis=0).tolist(),
                focus_misses=(~focus).sum(axis=0).tolist(), solver_nonconvergences=(~converged).sum(axis=0).tolist())
    target=model.cfg["target_yield"]
    if not 0<target<=1:
        raise ValueError("Invalid target_yield")
    result["qualified"]=min(result["chain_lower95"],result["online_given_offline_lower95"])>=target
    return result


def groups(model,role,max_size,width):
    pool=sorted(model.cfg["candidate_"+role])
    previous=[()]
    levels={0:previous}
    for k in range(1,max_size+1):
        choices={tuple(sorted((*s,i))) for s in previous for i in pool if i not in s}
        channels=("z",) if role=="z" else ("x","y")
        ranked=[]
        for s in choices:
            if not model.feasible(s if role=="z" else (),s if role=="xy" else ()):
                continue
            checks=[model.controllability(c,s) for c in channels]
            ranked.append(((-sum(c[0] for c in checks),-min(c[1] for c in checks),-sum(c[2] for c in checks),s),s))
        ranked.sort()
        if width:
            ranked=ranked[:width]
        previous=[s for _,s in ranked]
        levels[k]=[s for s in previous if all(model.controllability(c,s)[0]==len(model.lm[c]) for c in channels)]
        if not previous:
            break
    return levels


def choose(model,panel):
    cfg=model.cfg["search"]
    zmin,xymin=model.lower_bounds()
    mz,mxy,width,limit=[cfg[k] for k in ("max_z","max_xy","beam_width","pair_quota")]
    if any(type(v) is not int or v<0 for v in (mz,mxy,width,limit)):
        raise ValueError("Invalid nonnegative integer search budget")
    zsets=groups(model,"z",mz,width)
    xysets=groups(model,"xy",mxy,width)
    summaries=[]
    best=None
    counts={}
    for size in range(zmin+xymin,mz+mxy+1):
        level=[]
        for kz in range(zmin,mz+1):
            kxy=size-kz
            if kxy<xymin:
                continue
            eligible=[]
            for z in zsets.get(kz,[]):
                for xy in xysets.get(kxy,[]):
                    if not model.feasible(z,xy):
                        continue
                    strengths=[model.controllability(c,g)[1] for c,g in (("z",z),("x",xy),("y",xy))]
                    eligible.append((-min(strengths),-sum(strengths),z,xy))
            eligible.sort()
            retained=eligible[:limit] if limit else eligible
            counts[f"{kz}Z+{kxy}XY"]={"joined":len(eligible),"screened":len(retained)}
            for _,__,z,xy in retained:
                for active in combinations(z,model.cfg["online_z_count"]):
                    if model.controllability("z",active)[0]!=len(model.lm["z"]):
                        continue
                    result=evaluate(model,Mount(z,xy,active),panel)
                    level.append(result)
        def order(r):
            return (not r["qualified"],-r["chain_pass"],-r["online_given_offline_lower95"],
                    r["final_worst_gate_fraction_p95"],max(r["stroke_fraction_p95"]),r["frames"],
                    r["mount"]["z"],r["mount"]["xy"],r["mount"]["online_z"])
        if level:
            first=min(level,key=order)
            summaries.append({"frames":size,"architectures_scored":len(level),"best":first})
            if best is None or order(first)<order(best):
                best=first
            if first["qualified"]:
                break
    if best is None:
        raise ValueError("No configuration passed the optical rank and mechanical checks within the search budget")
    return dict(selected=best, by_frame_count=summaries, search_counts=counts,
                lower_bound_z_xy=[zmin,xymin], exhaustive_within_scored_sizes=not(width or limit))


def read_mount(raw):
    return Mount(*(tuple(raw[k]) for k in ("z","xy","online_z")))


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation",choices=("select","evaluate"))
    parser.add_argument("--config",type=Path,required=True)
    parser.add_argument("--model",type=Path,required=True)
    parser.add_argument("--panel",type=Path,required=True)
    parser.add_argument("--mount",type=Path,help="Frozen selection JSON or an external mount declaration")
    parser.add_argument("--out",type=Path,required=True,help="New run directory")
    args=parser.parse_args()
    model=Model.load(args.config,args.model)
    panel=load_panel(args.panel,model)
    record={"config_sha256":sha(args.config),"model_sha256":sha(args.model),
            "panel_sha256":sha(args.panel),"sample_ids":panel[0].tolist(),
            "controller_sha256":sha(Path(__file__).with_name("optical_model.py")),
            "search_code_sha256":sha(Path(__file__))}
    args.out.mkdir(parents=True,exist_ok=False)
    if args.operation=="select":
        if args.mount:
            parser.error("--mount only applies to evaluate")
        result=choose(model,panel)
        result["mount"]=result["selected"]["mount"]
    else:
        if args.mount is None:
            parser.error("evaluate requires --mount")
        spec=json.loads(args.mount.read_text(encoding="utf-8-sig"))
        for k in ("config_sha256","model_sha256","controller_sha256"):
            if k in spec and spec[k]!=record[k]:
                raise ValueError(f"Frozen selection mismatch in {k}")
        if set(spec.get("sample_ids",[])) & set(record["sample_ids"]):
            raise ValueError("Evaluation panel overlaps the selection samples")
        result=evaluate(model,read_mount(spec.get("mount",spec)),panel,args.out/"samples.npz")
    record.update(result)
    (args.out/"result.json").write_text(json.dumps(record,indent=2,ensure_ascii=False,allow_nan=False),encoding="utf-8")
    print(json.dumps(result["mount"],ensure_ascii=False),flush=True)


if __name__=="__main__":
    main()
