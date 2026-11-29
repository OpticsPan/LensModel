"""Review independent candidates, or confirm fixed candidates on fresh manufacturing trials."""
import argparse
import json
import multiprocessing as mp
from pathlib import Path
import numpy as np
from selector import Model,OUTPUT,GOAL,save_state

def start(stage,ids):
    global M,BATCH,CACHED,IDS,DEST
    M=Model(); IDS=ids; BATCH=M.initial(ids); CACHED=M.prep(BATCH)
    DEST=OUTPUT/"candidates"/stage

def verify(r):
    return save_state(DEST,M,IDS,r["z"],r["xy"],BATCH,cached=CACHED,rescue=True)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--stage",choices=("review","confirm"),required=True)
    p.add_argument("--keys",nargs="+")
    p.add_argument("--max-frames",type=int,default=9,help="Review minimum-cardinality shortlist first; increase if online validation requires more frames.")
    a=p.parse_args()
    if a.stage=="confirm" and not a.keys:
        p.error("Freeze candidate keys before confirmation")
    selected=json.loads((OUTPUT/"shortlist.json").read_text(encoding="utf-8"))
    if a.keys:
        indexed={r["key"]:r for r in json.loads((OUTPUT/"design_all.json").read_text(encoding="utf-8"))}
        if set(a.keys)-set(indexed):
            raise ValueError(set(a.keys)-set(indexed))
        rows=[indexed[k] for k in a.keys]
    else:
        rows=[r for r in selected if r["frames"]<=a.max_frames]
    ids=np.arange(4001,4501) if a.stage=="review" else np.arange(8001,8501)
    print(a.stage,len(rows),"candidates; samples",ids[0],ids[-1],flush=True)
    with mp.get_context("spawn").Pool(3,initializer=start,initargs=(a.stage,ids)) as pool:
        done=[]
        for r in pool.imap_unordered(verify,rows,chunksize=1):
            done.append(r)
            done.sort(key=lambda item:(item["frames"],-item["passed"],item["eta95"],item["stroke95"]))
            final=OUTPUT/(a.stage+".json")
            tmp=final.with_suffix(".tmp")
            tmp.write_text(json.dumps(done,indent=2),encoding="utf-8")
            tmp.replace(final)
            print(r["key"],r["passed"],"of",r["n"],"p95 ratio",r["eta95"],flush=True)
        (OUTPUT/(a.stage+"_done.json")).write_text(json.dumps([r["key"] for r in done],indent=2),encoding="utf-8")
if __name__=="__main__":
    main()
