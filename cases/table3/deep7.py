"""Targeted bounded four-gate search at the theoretical seven-frame lower bound."""
import itertools
import multiprocessing as mp
from pathlib import Path
import json
import numpy as np

def start(ids):
    global MODEL, BATCH, CACHE
    from selector import Model
    MODEL=Model()
    BATCH=MODEL.initial(ids); CACHE=MODEL.prep(BATCH)

def test(pair):
    from selector import LIMITS,GOAL,Bounded,key
    z,xy=pair
    u,post,raw=MODEL.control(BATCH,z,xy,cached=CACHE,rescue=False)
    ratios=raw/LIMITS
    difficult=np.flatnonzero(ratios.max(axis=1)>1)
    difficult=difficult[np.argsort(-ratios[difficult].max(axis=1))]
    attempted=failed=0
    if difficult.size:
        solver=Bounded(MODEL,z,xy)
        for j in difficult:
            _,opt,ok=solver.solve(BATCH[j],warm=u[j],iters=90)
            attempted+=1
            if np.max(opt)<ratios[j].max():
                ratios[j]=opt
            failed+=int(ratios[j].max()>1)
            if failed>len(u)*(1-GOAL):
                break  # Already impossible to pass this finite design set with these computed commands.
    return dict(key=key(z,xy),z=z,xy=xy,pass_lower=int(np.sum(ratios.max(axis=1)<=1)),fail_observed=failed,
                rescued_attempts=attempted,remaining=int(len(difficult)-attempted),
                eta95=float(np.percentile(ratios.max(axis=1),95)))

def refine(model,seven,ids,batch,cached,suffix):
    from selector import OUTPUT,GOAL,joint_rank
    # Multiple workers use one BLAS thread apiece. All choices see exactly the same error draws.
    inputs=[(tuple(r["z"]),tuple(r["xy"])) for r in seven]
    def order(rows):
        return sorted(rows,key=lambda r:(-r["pass_lower"],r["eta95"]))
    with mp.get_context("spawn").Pool(4,initializer=start,initargs=(ids,)) as pool:
        rows=list(pool.imap_unordered(test,inputs,chunksize=4))
        leaders=order(rows)[:25]
        tested=set(inputs)
        rng=np.random.default_rng(410641)
        for old in leaders:
            xy,z=tuple(old["xy"]),tuple(old["z"])
            for zz in list(z):
                swaps=[tuple(sorted((set(z)-{zz})|{i})) for i in model.z_pool if i not in z]
                valid=[a for a in swaps if joint_rank(model,a,xy)]
                rng.shuffle(valid)
                for alt in valid[:2]:
                    tested.add((alt,xy))
        extra=list(tested-set(inputs))
        rows.extend(pool.imap_unordered(test,extra,chunksize=4))
    rows=order(rows)
    (OUTPUT/("seven_bounded"+suffix+".json")).write_text(json.dumps(rows,indent=2),encoding="utf-8")
    print("bounded seven",len(inputs),"+",len(extra),"best",rows[:2],flush=True)
    return rows
