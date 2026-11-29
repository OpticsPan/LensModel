"""Reproduce v6 candidate screening on the published Table 3 optical inputs."""
import csv
import itertools
import json
import os
from pathlib import Path
from statistics import NormalDist

import numpy as np
from benchmark_kernel import Bounded, CONFIG, GAPS, LIMITS, Model, STROKE, feasible, stroke

HERE = Path(__file__).resolve().parent
OUTPUT = Path(os.environ.get("TABLE3_RUN_DIR", str(HERE/"run"))).resolve()/"offline"
GOAL = CONFIG["target_yield"]

def key(z,xy):
    return "z"+"-".join(map(str,z))+"_xy"+"-".join(map(str,xy))

def wilson(k,n):
    z=NormalDist().inv_cdf(.95)
    p=k/n
    return (p+z*z/(2*n)-z*np.sqrt(p*(1-p)/n+z*z/(4*n*n)))/(1+z*z/n)

def read_old():
    source=HERE/"reference/warm_starts.csv"
    with source.open(encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            parse=lambda s:tuple(int(a.strip("L")) for a in s.split(","))
            yield parse(r["Z_lenses"]),parse(r["XY_lenses"])

def joint_rank(model,z,xy):
    return feasible(z,xy) and model.ranks(z,xy)==(6,3,3)

def generate(model,ids):
    batch=model.initial(ids)
    b,_=model.prep(batch)
    # Use matched marginal design errors for axial and lateral scores; scalar objective residual includes a stroke regularizer.
    A=model.design
    scale=np.ones(136)*STROKE["lens_XY_radius_um"]
    scale[2]=STROKE["RS_Z_um"]
    scale[7:130:5]=STROKE["lens_Z_um"]
    scale[132]=STROKE["WS_Z_um"]
    scale[135]=STROKE["wavelength_pm"]
    As=A*scale
    gram=As.T@As+np.eye(136)
    cross=As.T@b
    cache={}
    def scored(pool,k,kind):
        lens=np.array(list(itertools.combinations(pool,k)))
        lens=np.array([l for l in lens if feasible(tuple(l),())] if kind=="Z" else [l for l in lens if feasible((),tuple(l))])
        if kind=="Z":
            cols=np.column_stack([np.tile([2,135],(len(lens),1)),lens*5+2])
        else:
            cols=np.stack([lens*5,lens*5+1],axis=2).reshape(len(lens),-1)
        result=[]
        for p in range(0,len(lens),160):
            indices=cols[p:p+160]
            H=gram[indices[:,:,None],indices[:,None,:]]
            rhs=cross[indices]
            L=np.linalg.cholesky(H)
            sol=np.linalg.solve(L,rhs)
            value=np.sum(sol*sol,axis=(1,2))
            result.extend((float(v),tuple(map(int,l))) for v,l in zip(value,lens[p:p+160]))
        result.sort(reverse=True)
        return result
    for k in range(4,8):
        cache["Z",k]=scored(model.z_pool,k,"Z")
    for k in range(3,6):
        cache["XY",k]=scored(model.xy_pool,k,"XY")
    combos=set(read_old())
    counts={}
    for kz,kxy in itertools.product(range(4,8),range(3,6)):
        # Inspect candidates in both Z-first and XY-first order to handle tight mechanical spacings.
        zp,xp=cache["Z",kz],cache["XY",kxy]
        top=[]
        for swap in (False,True):
            first,second=(xp,zp) if swap else (zp,xp)
            for av,aa in first[:140 if kz+kxy==8 else 45]:
                accepted=0
                for bv,bb in second:
                    z,xy=(bb,aa) if swap else (aa,bb)
                    if joint_rank(model,z,xy):
                        top.append((av+bv,z,xy))
                        # Preserve the first compatible counterpart for each seed without reserving
                        # any slots for a particular lens or role. Use the four-gate screen below.
                        if accepted==0 and (kz+kxy==8 or len(top)<17):
                            combos.add((z,xy))
                        accepted+=1
                        if accepted>=3:
                            break
        tmp=sorted(set(top),reverse=True)
        combos.update((z,xy) for _,z,xy in tmp[:(36 if kz+kxy==8 else 15)])
        counts[f"{kz}Z{kxy}XY"]=[len(zp),len(xp)]
        if (kz,kxy)==(4,3):
            viable_z=[z for _,z in zp if model.ranks(z,())[0]==6]
            viable_xy=[xy for _,xy in xp if model.ranks((),xy)[1:]==(3,3)]
            bit=lambda indices:sum(1<<i for i in indices)
            lateral=np.array([bit(xy) for xy in viable_xy],dtype=np.int64)
            legal_pairs=0
            for z in viable_z:
                forbidden=set(z)
                for i in z:
                    if i>1 and GAPS[i-2]<5:
                        forbidden.add(i-1)
                    if GAPS[i-1]<5:
                        forbidden.add(i+1)
                legal_pairs+=int(np.count_nonzero((lateral&bit(forbidden))==0))
            counts["seven_legal_pairs"]=legal_pairs
            # At the strict cardinality lower bound cover every legal three-XY group;
            # the best compatible axial group is picked from the full sorted list.
            for _,xy in xp:
                for _,z in zp:
                    if joint_rank(model,z,xy):
                        combos.add((z,xy))
                        break
    return sorted((z,xy) for z,xy in combos if joint_rank(model,z,xy)),counts

def summarize(z,xy,metrics,u):
    score=(metrics/LIMITS).max(axis=1)
    n=len(u); k=int((score<=1).sum())
    return dict(key=key(z,xy),z=list(map(int,z)),xy=list(map(int,xy)),frames=len(z)+len(xy),
                n=n,passed=k,yield_fraction=k/n,lower95=wilson(k,n),
                p95_nm=np.percentile(metrics,95,axis=0).tolist(),eta95=float(np.percentile(score,95)),
                stroke95=float(np.percentile(stroke(u,z,xy).max(axis=1),95)),rank=[6,3,3])

def save_state(folder,model,ids,z,xy,batch,*,cached=None,rescue=True):
    folder.mkdir(parents=True,exist_ok=True)
    u,post,metrics=model.control(batch,z,xy,cached=cached,rescue=rescue)
    result=summarize(z,xy,metrics,u)
    cols=model.cfg_for(z,xy)[0]
    out=folder/(result["key"]+".npz")
    temp=out.with_suffix(".tmp")
    with temp.open("wb") as f:
        np.savez_compressed(f,z=z,xy=xy,ids=ids,cols=cols,u=u,post=post,metrics=metrics)
    temp.replace(out)
    return result

def dump(name,value):
    OUTPUT.mkdir(parents=True,exist_ok=True)
    out=OUTPUT/name
    tmp=out.with_suffix(".tmp")
    tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding="utf-8")
    tmp.replace(out)

def select():
    m=Model()
    suffix=""
    ids=np.arange(3001,3065)
    combos,counts=generate(m,ids)
    dump("screen_counts"+suffix+".json",counts)
    batch=m.initial(ids)
    cached=m.prep(batch)
    short_ids=np.arange(0,64,4)
    small=batch[short_ids]
    small_cache=m.prep(small)
    seven=[]
    for z,xy in combos:
        if len(z)+len(xy)==7:
            u,_,metrics=m.control(small,z,xy,cached=small_cache,rescue=False)
            seven.append(summarize(z,xy,metrics,u))
    records=sorted(seven,key=lambda r:(-r["passed"],r["eta95"],r["stroke95"],r["key"]))
    focus={r["key"] for r in records[:36]}
    dump("seven_screen"+suffix+".json",seven)
    from deep7 import refine
    strong=refine(m,seven,ids,batch,cached,suffix)
    dump("seven_search_coverage"+suffix+".json",dict(
        legal_pairs=counts["seven_legal_pairs"],XY_groups=counts["4Z3XY"][1],Z_groups=counts["4Z3XY"][0],
        groups_with_any_feasible_match=len(set(tuple(r["xy"]) for r in seven)),
        directly_checked=len(strong),total_search_is_exhaustive=False))
    focus.update(r["key"] for r in strong[:25])
    combos=sorted(set(combos)|{(tuple(r["z"]),tuple(r["xy"])) for r in strong[:25]})
    design=[]
    for z,xy in combos:
        if len(z)+len(xy)==7 and key(z,xy) not in focus:
            continue
        u,_,metrics=m.control(batch,z,xy,cached=cached,rescue=(len(z)+len(xy)==7))
        design.append(summarize(z,xy,metrics,u))
    design.sort(key=lambda r:(r["frames"],-r["passed"],r["eta95"],r["stroke95"]))
    dump("design_all"+suffix+".json",design)
    shortlist=[]
    for kz,kxy in itertools.product(range(4,8),range(3,6)):
        row=[r for r in design if len(r["z"])==kz and len(r["xy"])==kxy]
        if not row:
            continue
        shortlist.extend(row[:12 if kz+kxy==8 else 5])
    selected={r["key"]:r for r in shortlist}
    dump("shortlist"+suffix+".json",list(selected.values()))
    print("search",m.n_input,len(combos),len(selected),"leading",design[:2],flush=True)
    for r in selected.values():
        z,xy=r["z"],r["xy"]
        save_state(OUTPUT/"candidates/design",m,ids,z,xy,batch,cached=cached,rescue=True)
    dump("design_done.json",list(selected))

if __name__=="__main__":
    select()
