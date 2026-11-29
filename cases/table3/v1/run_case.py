"""Table 3 v6 candidate selection, or independent reproduction of the released result."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

for var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[var] = "1"

ARCHIVE = Path(__file__).resolve().parent
HERE = ARCHIVE.parent
sys.path.insert(0, str(HERE))


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def choose(rows, target):
    """Review stage selection. Confirmation samples never enter this ordering."""
    if not rows or len({row["n"] for row in rows}) != 1:
        raise ValueError("Candidate scores must refer to a common review panel")

    def order(row):
        eligible = min(row["chain_L95"], row["conditional_L95"]) >= target
        return (not eligible, row["frames"] if eligible else -row["chain_L95"],
                -row["chain_L95"] if eligible else row["frames"],
                row["ratio_p95"], row["stroke_ratio_p95"], row["key"])

    return min(rows, key=order)


def save_mount(out, winner):
    spec = read(HERE/"kernel_inputs/selection_config.json")["limits_nm"]
    mount = {"spec_nm":spec, "winner":{k:winner[k] for k in ("key","z","xy","z4")}}
    file = out/"frozen_selection.json"
    file.write_text(json.dumps(mount, indent=2), encoding="utf-8")
    return file


def search(out):
    from online import batch
    from selector import GOAL, OUTPUT

    subprocess.run([sys.executable,"-B",str(HERE/"selector.py")], check=True)
    keys = read(OUTPUT/"design_done.json")
    batch(OUTPUT/"candidates/design", out/"online/design", names=keys)
    for maximum in (9,12):
        subprocess.run([sys.executable,"-B",str(HERE/"assess_candidates.py"),
                        "--stage","review","--max-frames",str(maximum)], check=True)
        keys = read(OUTPUT/"review_done.json")
        rows = batch(OUTPUT/"candidates/review", out/"online/review", out/"online/design", keys)
        best = choose(rows,GOAL)
        if min(best["chain_L95"],best["conditional_L95"]) >= GOAL:
            break
    return save_mount(out,best)


def verify_baseline(summary):
    import numpy as np
    reference = read(HERE/"reference/confirmed_500.json")
    for key in ("offline_z","offline_xy","online_z","n","offline_pass",
                "after_drift_without_control_pass","offline_and_online_pass"):
        if summary[key] != reference[key]:
            raise AssertionError(f"Baseline mismatch in {key}")
    for stage in ("initial","offline","pre_online","online"):
        np.testing.assert_allclose(summary["phase"][stage]["p95_nm"],
                                   reference["phase"][stage]["p95_nm"],atol=1e-5,rtol=1e-6)
    np.testing.assert_allclose(summary["chain_L95"],reference["chain_L95"],atol=1e-12)
    if summary["native_status"]=="completed":
        if summary["native_counts"] != {"system_opd":[8,8],"surface_sag":[2,2]}:
            raise AssertionError("Reference native counts differ")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("replay","select"))
    parser.add_argument("--out",type=Path,default=HERE/"run"/"historical-v1")
    parser.add_argument("--linear-only",action="store_true")
    options=parser.parse_args()
    out=options.out.resolve()
    out.mkdir(parents=True,exist_ok=True)
    os.environ["TABLE3_RUN_DIR"]=str(out)
    os.environ["PYTHONDONTWRITEBYTECODE"]="1"
    os.environ["PYTHONPATH"]=os.pathsep.join(filter(None,(str(HERE),os.environ.get("PYTHONPATH"))))
    os.environ["TEMP"]=os.environ["TMP"]=str(out)
    if options.stage=="select":
        mount=search(out)
    else:
        rows=read(HERE/"reference/review_scores.json")
        target=read(HERE/"kernel_inputs/selection_config.json")["target_yield"]
        mount=save_mount(out,choose(rows,target))
    cmd=[sys.executable,"-B",str(ARCHIVE/"evaluate_frames.py"),"--mount",str(mount),
         "--out",str(out/"confirmation")]
    if options.linear_only:
        cmd.append("--linear-only")
    subprocess.run(cmd,check=True)
    result=read(out/"confirmation/summary.json")
    verify_baseline(result)
    print(f'{options.stage}: {result["offline_z"]} Z, {result["offline_xy"]} XY; '
          f'{result["offline_and_online_pass"]}/{result["n"]} joint passes, '
          f'one-sided Wilson lower bound {100*result["chain_L95"]:.4f}%')


if __name__=="__main__":
    main()
