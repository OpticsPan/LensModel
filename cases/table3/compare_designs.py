"""Compare two v2 offline mount evaluations on the same 500 manufacturing samples."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from paired_statistics import paired_difference

REFERENCE = Path(__file__).resolve().parent/"offline_v2"/"baseline"/"summary.json"


def load_run(folder, reference):
    summary = json.loads((folder/"summary.json").read_text(encoding="utf-8-sig"))
    for key in ("protocol_id", "protocol_sha256", "source_sha256", "panel_sha256", "gate_order", "gates_nm", "limits"):
        if summary.get(key) != reference[key]:
            raise ValueError(f"{folder}: {key} differs from the frozen offline benchmark")
    gates = summary["gate_order"]
    limits = np.array([summary["gates_nm"][name] for name in gates])
    with (folder/"samples.csv").open(encoding="utf-8-sig",newline="") as stream:
        rows = sorted(csv.DictReader(stream),key=lambda row:int(row["sample_id"]))
    if [int(row["sample_id"]) for row in rows] != list(range(8001,8501)):
        raise ValueError(f"{folder}: expected distinct assembly IDs 8001 through 8500")
    def measurements(stage):
        values = np.array([[float(row[f"{stage}_{g}_nm"]) for g in gates] for row in rows])
        if not np.isfinite(values).all() or (values < 0).any():
            raise ValueError(f"{folder}: invalid {stage} measurement")
        return values
    initial, offline = measurements("initial"), measurements("offline")
    passed = np.all(offline <= limits, axis=1)
    stored = [str(row["offline_pass"]).lower() for row in rows]
    if any(flag not in ({"1","true"} if ok else {"0","false"}) for flag,ok in zip(stored,passed)):
        raise ValueError(f"{folder}: pass flags disagree with individual optical gates")
    strokes = np.array([float(row["max_travel_fraction"]) for row in rows])
    if not np.isfinite(strokes).all() or np.any((strokes < 0) | (strokes > 1+1e-8)):
        raise ValueError(f"{folder}: invalid actuator travel")
    return (dict(lenses=summary["lenses"], passed=int(passed.sum()), n=len(rows),
                 p95_nm=dict(zip(gates,np.percentile(offline,95,axis=0).tolist())),
                 p95_max_travel_fraction=float(np.percentile(strokes,95))), initial, passed)


def compare(first, second):
    reference = json.loads(REFERENCE.read_text(encoding="utf-8"))
    a, initial_a, passed_a = load_run(first,reference)
    b, initial_b, passed_b = load_run(second,reference)
    if not np.allclose(initial_a,initial_b,rtol=1e-9,atol=1e-8):
        raise ValueError("The paired samples have different uncompensated image quality")
    return dict(protocol_id=reference["protocol_id"],A=a,B=b,
                paired_offline=paired_difference(passed_a,passed_b))


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result_a",type=Path)
    parser.add_argument("result_b",type=Path)
    parser.add_argument("--output",type=Path)
    options=parser.parse_args()
    try:
        result=compare(options.result_a,options.result_b)
    except (KeyError,ValueError,OSError) as err:
        parser.exit(2,f"Incompatible offline results: {err}\n")
    rendered=json.dumps(result,indent=2,allow_nan=False)
    if options.output:
        options.output.parent.mkdir(parents=True,exist_ok=True)
        options.output.write_text(rendered+"\n",encoding="utf-8")
    else:
        print(rendered)
