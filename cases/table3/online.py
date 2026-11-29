"""Rank online quartets and evaluate them after offline frames lock."""
import csv
import json
from itertools import combinations
from pathlib import Path
import numpy as np
from benchmark_kernel import DRIFT_CONFIG, Model, OnlineCase, SPECS

def rank(row):
    return (-row["offline_and_online_pass"],row["ratio_p95"],row["stroke_ratio_p95"],row["z4"])


def run_file(path, model, G, specs, output, fixed_z4=None):
    with np.load(path) as f:
        case=OnlineCase(f,model,G,specs)
    opts = [fixed_z4] if fixed_z4 else combinations(case.z,4)
    rows = sorted((case.record(z) for z in opts if case.axial_rank(z)[0]==6),key=rank)
    if not rows:
        raise ValueError("Offline set must include four online Z frames")
    output.mkdir(parents=True,exist_ok=True)
    data=dict(source=path.name,z=case.z,xy=case.xy,specs_nm=specs.tolist(),subset_count=len(rows),
              drift_model=DRIFT_CONFIG,winner=rows[0],ranking=rows)
    tag=path.stem
    case.record(rows[0]["z4"],output/(tag+"_commands.npz"))
    (output/(tag+".json")).write_text(json.dumps(data,indent=2),encoding="utf-8")
    with (output/(tag+".csv")).open("w",newline="",encoding="utf-8") as stream:
        writer=csv.DictWriter(stream,fieldnames=rows[0].keys());writer.writeheader();writer.writerows(rows)
    return data


def batch(source, destination, reference=None, names=None):
    baseline=Model()
    S=baseline.s
    if S.shape!=(91,37,136) or not np.any(S[:,25:]):
        raise ValueError("The forecast requires all Z1–Z37 sensitivities")
    G=baseline.G
    if not names or len(names)!=len(set(names)):
        raise ValueError("Specify the nonempty, unique architecture keys frozen for this stage")
    files=[source/(name+".npz") for name in names]
    if not files:
        raise RuntimeError(f"No archived architectures in {source}")
    destination.mkdir(parents=True,exist_ok=True)
    rows=[]
    totals=0
    for path in files:
        z4=None
        if reference:
            ref=json.loads((reference/(path.stem+".json")).read_text(encoding="utf-8"))
            z4=ref["winner"]["z4"]
            design_archive=reference/(path.stem+"_commands.npz")
            with np.load(design_archive) as seed, np.load(path) as next_data:
                if len(np.intersect1d(seed["ids"],next_data["ids"])):
                    raise ValueError("Confirmation sample IDs overlap model-selection sample IDs")
        candidate=run_file(path,S,G,SPECS,destination,z4)
        result=candidate["winner"]
        row=dict(key=path.stem,frames=len(candidate["z"])+len(candidate["xy"]),
                 z=candidate["z"],xy=candidate["xy"],**result)
        rows.append(row)
        totals+=candidate["subset_count"]
        print(path.stem,"4Z",result["z4"],"offline+online",result["offline_and_online_pass"],
              "/",result["n"],"eta95",round(result["ratio_p95"],3),flush=True)
    rows.sort(key=lambda r:(r["frames"],-r["offline_and_online_pass"],r["ratio_p95"],r["stroke_ratio_p95"]))
    (destination/"architectures.json").write_text(json.dumps(rows,indent=2),encoding="utf-8")
    with (destination/"architectures.csv").open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
    print(len(rows),"architectures;",totals,"quartets.",flush=True)
    return rows
