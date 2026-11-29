"""Evaluate offline manufacturing compensation using the common 500-unit Table 3 panel."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
from statistics import NormalDist
from tempfile import TemporaryDirectory

for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
from controller import CASE, HERE, PROTOCOL, OfflineModel, optical


def sha(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def panel(model):
    first, last = PROTOCOL["sample_id_range"]
    ids = np.arange(first, last + 1, dtype=np.int64)
    if PROTOCOL["assembly_sigma"] != optical.CONFIG["assembly_sigma"] or (
        PROTOCOL["surface_proxy"]["rms_wave"] != optical.CONFIG["surface_equivalent_wave_rms"]
    ):
        raise ValueError("Manufacturing draws must match the frozen physical sample set")
    poses, opd = map(np.asarray, zip(*(optical.draw(int(i)) for i in ids)))
    expected = json.loads((CASE/"reference/panel_digests.json").read_text(encoding="utf-8"))
    hashes = {}
    for name, array in (("ids", ids), ("mechanical", poses), ("surface_proxy_opd_nm", opd)):
        data = np.asarray(array, dtype="<i8" if name == "ids" else "<f8")
        hashes[name] = hashlib.sha256(data.tobytes(order="C")).hexdigest()
        if list(data.shape) != expected[name]["shape"] or hashes[name] != expected[name]["sha256"]:
            raise ValueError(f"Original manufacturing sample mismatch: {name}")
    # Match the established contiguous column order and optical multiplication for the v1 panel.
    perturbations = poses[:,1:26].reshape(len(ids), 125)
    response = (model.s[:,:,5:130].reshape(-1,125) @ perturbations.T).reshape(91,37,-1)
    initial = np.moveaxis(model.fp[:,:,None] + response + opd.T[None,:,:]/optical.WAVE0, -1, 0)
    return ids, poses, opd, initial, hashes


def wilson_lower(count, n):
    if count == 0:
        return 0.0
    p = count/n
    z = NormalDist().inv_cdf(.95)
    return float((p+z*z/(2*n)-z*np.sqrt(p*(1-p)/n+z*z/(4*n*n)))/(1+z*z/n))


def summarize_metrics(metrics):
    count = int((metrics<=optical.LIMITS).all(axis=1).sum())
    stats = {f"p{p}_nm": np.percentile(metrics, p, axis=0).tolist() for p in (50,95,99)}
    return dict(n=len(metrics), passed=count, pass_rate=count/len(metrics),
                one_sided_Wilson_95_lower=wilson_lower(count, len(metrics)), **stats,
                max_nm=metrics.max(axis=0).tolist(), fails_per_gate=(metrics>optical.LIMITS).sum(axis=0).tolist())


def physical_sources():
    manifest = json.loads((CASE/"kernel_manifest.json").read_text(encoding="utf-8"))
    filenames = ["benchmark_kernel.py","kernel_inputs/s37.npz","kernel_inputs/pupil_factors.npz",
                 "kernel_inputs/selection_config.json"]
    for name in filenames:
        if sha(CASE/name) != manifest["files"][name]:
            raise ValueError(f"Frozen optical/physical input hash changed: {name}")
    return {name:manifest["files"][name] for name in filenames}


def make_rows(ids, initial, offline, u, names, utilization):
    rows = []
    for i, sample in enumerate(ids):
        row = {"sample_id":int(sample)}
        for stage, values in (("initial", initial[i]), ("offline", offline[i])):
            row.update({f"{stage}_{name}_nm":float(value) for name, value in zip(optical.GATES, values)})
            row[f"{stage}_pass"] = int(np.all(values<=optical.LIMITS))
        row["max_travel_fraction"] = float(np.max(utilization[i]))
        for axis, value in zip(names, u[i]):
            row[f"command_{axis}_{'pm' if axis=='lambda' else 'um'}"] = float(value)
        rows.append(row)
    return rows


def verify_baseline(summary, rows):
    baseline = HERE/"baseline"
    expected = json.loads((baseline/"summary.json").read_text(encoding="utf-8"))
    for key in ("protocol_id","protocol_sha256","panel_sha256","source_sha256","lenses","limits","online","gate_order"):
        if summary[key] != expected[key]:
            raise ValueError(f"Published v2 protocol or layout mismatch: {key}")
    for key in ("initial","offline"):
        for stat, values in expected[key].items():
            np.testing.assert_allclose(summary[key][stat], values, atol=1e-7, rtol=1e-7, err_msg=f"{key} {stat}")
    with (baseline/"samples.csv").open(encoding="utf-8", newline="") as stream:
        reference = list(csv.DictReader(stream))
    if len(rows)!=len(reference) or list(rows[0])!=list(reference[0]):
        raise ValueError("Frozen 500-sample table schema or count changed")
    for field in rows[0]:
        actual = np.array([r[field] for r in rows])
        expected_column = np.array([float(r[field]) for r in reference])
        np.testing.assert_allclose(actual, expected_column, rtol=1e-7, atol=1e-7, err_msg=field)


def evaluate(z, xy, out, verify=False):
    if len(set(z))!=len(z) or len(set(xy))!=len(xy):
        raise ValueError("Lens lists must contain unique entries")
    z, xy = sorted(z), sorted(xy)
    lenses = dict(z=z, xy=xy)
    if verify and lenses != PROTOCOL["selected_lenses"]:
        raise ValueError("Reference verification requires the published layout")
    inputs = physical_sources()
    model = OfflineModel()
    ids, poses, opd, initial, hashes = panel(model)
    u, post, offline_iq = model.control(initial, z, xy)
    initial_iq = model.grade(initial, np.zeros(len(ids))) * optical.LIMITS
    cols, travel, _, names = model.cfg_for(z, xy)
    utilization = np.abs(u)/travel
    offline = summarize_metrics(offline_iq)
    summary = dict(protocol_id=PROTOCOL["id"], protocol_sha256=sha(HERE/"protocol.json"),
                   source_sha256={**inputs,"offline_v2/controller.py":sha(HERE/"controller.py"),
                                  "offline_v2/evaluate.py":sha(HERE/"evaluate.py")},
                   panel_sha256=hashes, lenses=lenses, offline_ranks=model.ranks(z, xy),
                   limits=model.bounds, limits_status=PROTOCOL["input_status"], gate_order=list(optical.GATES),
                   gates_nm=PROTOCOL["gates_nm"], initial=summarize_metrics(initial_iq), offline=offline,
                   qualified=offline["one_sided_Wilson_95_lower"]>=PROTOCOL["decision"]["minimum_one_sided_95pct_Wilson_lower"],
                   per_axis_max_abs=dict(zip(names, np.abs(u).max(axis=0).tolist())),
                   per_axis_hit_count=dict(zip(names, (utilization>=1.-1e-8).sum(axis=0).tolist())),
                   max_travel_fraction=float(utilization.max()),
                   p95_max_travel_fraction=float(np.percentile(utilization.max(axis=1),95)),
                   online=PROTOCOL["online"])
    rows = make_rows(ids,initial_iq,offline_iq,u,names,utilization)
    if verify:
        verify_baseline(summary, rows)
    out = Path(out).resolve()
    if out == HERE or HERE in out.parents:
        raise ValueError("Use a run directory outside the frozen offline_v2 source/baseline tree")
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        if not (out/"summary.json").is_file():
            raise ValueError("Use a dedicated new output directory")
        previous = json.loads((out/"summary.json").read_text(encoding="utf-8"))
        if any(previous.get(k)!=summary[k] for k in ("protocol_id","protocol_sha256","lenses","source_sha256")):
            raise ValueError("Output directory belongs to a different configuration; choose another --out")
    with TemporaryDirectory(dir=out) as stage_name:
        stage = Path(stage_name)
        with (stage/"samples.csv").open("w",encoding="utf-8",newline="") as stream:
            writer = csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        np.savez_compressed(stage/"fingerprints.npz", ids=ids, field_ids=np.arange(1,92),
                            mechanical=poses, surface_proxy_opd_nm=opd, design_wave=model.fp,
                            initial_wave=initial, as_built_wave=post, cols=cols, dof_names=names, commands=u,
                            initial_iq_nm=initial_iq, offline_iq_nm=offline_iq)
        (stage/"summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n",encoding="utf-8")
        for name in ("samples.csv","fingerprints.npz","summary.json"):
            (stage/name).replace(out/name)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True,help="Dedicated numerical output directory")
    parser.add_argument("--z",nargs="+",type=int,default=PROTOCOL["selected_lenses"]["z"],help="Fixed Z lenses")
    parser.add_argument("--xy",nargs="+",type=int,default=PROTOCOL["selected_lenses"]["xy"],help="Fixed XY lenses")
    parser.add_argument("--verify",action="store_true",help="Check all 500 units against the published offline baseline")
    args = parser.parse_args()
    summary = evaluate(args.z, args.xy, args.out, args.verify)
    offline = summary["offline"]
    print(f'{summary["protocol_id"]}: {offline["passed"]}/{offline["n"]} offline; '
          f'P95 [NCE, IPD, RMS, AST] nm = {np.round(offline["p95_nm"], 6)}')


if __name__ == "__main__":
    main()
