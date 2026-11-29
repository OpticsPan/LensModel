"""Compare two completed Table 3 evaluations on the exact same 500 MC draws."""
import argparse
import csv
import json
import math
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paired_statistics import paired_difference


PROTOCOL = "Table3-KrF-91F-MC-v1"
N_SAMPLES = 500
MEASURES = ("online_NCE_nm", "online_IPD_nm", "online_RMS_nm", "online_AST_nm", "online_stroke_ratio")


def flag(text):
    token = str(text).strip().lower()
    if token in ("true","1","1.0"):
        return True
    if token in ("false","0","0.0"):
        return False
    raise ValueError(f"Invalid pass flag {text!r}")


def mounts(record):
    groups = {}
    for label in ("offline_z","offline_xy","online_z"):
        lenses = record[label]
        if not isinstance(lenses,list) or not all(type(k) is int and 1<=k<=25 for k in lenses):
            raise ValueError(f"Invalid {label} lens numbers")
        if len(set(lenses))!=len(lenses):
            raise ValueError(f"Duplicate lens in {label}")
        groups[label]=set(lenses)
    if groups["offline_z"] & groups["offline_xy"] or not groups["online_z"]<=groups["offline_z"]:
        raise ValueError("Inconsistent offline and online frame assignments")
    frames = len(groups["offline_z"])+len(groups["offline_xy"])
    return dict(offline_z=sorted(groups["offline_z"]),offline_xy=sorted(groups["offline_xy"]),
                online_z=sorted(groups["online_z"]),physical_frame_count=frames,
                locked_after_offline=frames-len(groups["online_z"]))


def read_result(folder):
    with (folder/"summary.json").open(encoding="utf-8-sig") as stream:
        summary=json.load(stream)
    digest=summary.get("benchmark_sha256")
    if not isinstance(digest,str) or not re.fullmatch(r"[a-fA-F0-9]{64}",digest):
        raise ValueError(f"{folder}: missing or invalid benchmark_sha256")
    if summary.get("protocol_id")!=PROTOCOL or summary.get("n")!=N_SAMPLES:
        raise ValueError(f"{folder}: expected {PROTOCOL} and {N_SAMPLES} fixed trials")
    rows={}
    with (folder/"samples.csv").open(newline="",encoding="utf-8-sig") as stream:
        reader=csv.DictReader(stream)
        required={"sample_id","offline_pass","chain_pass",*MEASURES}
        if not required<=set(reader.fieldnames or ()):
            raise ValueError(f"{folder}: missing CSV fields {sorted(required-set(reader.fieldnames or ()))}")
        for line,r in enumerate(reader,2):
            sid=str(r["sample_id"] or "").strip()
            if not sid or sid in rows:
                raise ValueError(f"{folder}, row {line}: empty or duplicate sample ID")
            off,chain=flag(r["offline_pass"]),flag(r["chain_pass"])
            if chain and not off:
                raise ValueError(f"{folder}, sample {sid}: a chain pass requires an offline pass")
            values=tuple(float(r[k]) for k in MEASURES)
            if not all(math.isfinite(v) and v>=0 for v in values):
                raise ValueError(f"{folder}, sample {sid}: online gate or stroke is missing, negative or nonfinite")
            rows[sid]=(off,chain,values)
    if len(rows)!=N_SAMPLES:
        raise ValueError(f"{folder}: expected {N_SAMPLES} distinct sample IDs, got {len(rows)}")
    return dict(protocol_id=summary["protocol_id"],digest=digest.lower(),mounts=mounts(summary),rows=rows)


def summarize(result,ids):
    off,chain,measurements=zip(*(result["rows"][i] for i in ids))
    n_off,n_chain=sum(off),sum(chain)
    p95=np.percentile(np.asarray(measurements),95,axis=0,method="linear")
    return dict(**result["mounts"],offline_pass=n_off,chain_pass=n_chain,
                conditional_online_pass_pct=n_chain*100./n_off if n_off else None,
                p95_all_trials={k:float(v) for k,v in zip(MEASURES,p95)}),chain


def compare(folder_a,folder_b,*,protocol_directory=Path(__file__).resolve().parent):
    a,b=read_result(folder_a),read_result(folder_b)
    if a["protocol_id"]!=b["protocol_id"] or a["digest"]!=b["digest"]:
        raise ValueError("The two result sets use different protocols or benchmark SHA-256 fingerprints")
    if set(a["rows"])!=set(b["rows"]):
        raise ValueError("The two result sets use different sample IDs")
    with (protocol_directory/"protocol.json").open(encoding="utf-8-sig") as f:
        protocol=json.load(f)
    first,last=protocol["sampling"]["independent_assembly_ids"]
    canonical={str(i) for i in range(first,last+1)}
    if protocol.get("id")!=PROTOCOL or set(a["rows"])!=canonical or len(canonical)!=N_SAMPLES:
        raise ValueError("Result IDs do not match the frozen protocol's physical assembly draws")
    from prepare_cases import stamp
    for folder in (folder_a,folder_b):
        with (folder/"benchmark_lock.json").open(encoding="utf-8") as f:
            lock=json.load(f)
        if (lock.get("protocol_id")!=PROTOCOL or a["digest"]!=lock.get("benchmark_sha256")
                or stamp(lock["file_sha256"])!=a["digest"]):
            raise ValueError("The results differ from the saved benchmark lock's SHA-256")
    # Canonical order makes results independent of how a solver wrote its CSV.
    ids=sorted(a["rows"])
    ma,pa=summarize(a,ids)
    mb,pb=summarize(b,ids)
    interval=paired_difference(pa,pb)
    for side in ("A","B"):
        interval[f"{side}_chain_yield_pct"]=interval.pop(f"{side}_yield_pct")
    return dict(protocol_id=a["protocol_id"],benchmark_sha256=a["digest"],fixed_sample_range=[first,last],
                assessment="500 paired linear Monte Carlo assemblies, each with its paired online drift draw.",
                A=dict(result_directory=str(folder_a.resolve()),**ma),
                B=dict(result_directory=str(folder_b.resolve()),**mb),
                paired_chain=interval,
                quantiles="P95 over all 500 fixed trials. Stroke is the fraction of absolute physical travel.",
                interval_note="Intervals are in percentage points for A minus B. Resampling is by matched sample ID. With no discordant samples the empirical bootstrap collapses to zero; the conservative interval retains uncertainty.")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result_a",type=Path)
    parser.add_argument("result_b",type=Path)
    parser.add_argument("--output",type=Path,help="Optional JSON output; output is otherwise printed")
    args=parser.parse_args()
    try:
        result=compare(args.result_a,args.result_b)
    except (FileNotFoundError,KeyError,ValueError,TypeError) as e:
        parser.exit(2,f"Incompatible comparison inputs: {e}\n")
    rendered=json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)
    if args.output:
        args.output.parent.mkdir(parents=True,exist_ok=True)
        args.output.write_text(rendered+"\n",encoding="utf-8")
    else:
        print(rendered)


if __name__=="__main__":
    main()
