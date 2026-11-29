"""Convert signed one-DOF Zemax Fringe endpoint readings into a portable model.npz."""
import argparse
import hashlib
import json
import math
import os
import tempfile
from pathlib import Path

import numpy as np

from optical_model import pupil_factor


UNITS = {
    "translation": ("um", {"nm": .001, "um": 1., "mm": 1000.}),
    "rotation": ("urad", {"urad": 1., "mrad": 1e3, "rad": 1e6, "deg": math.pi*1e6/180}),
    "wavelength": ("pm", {"pm": 1., "nm": 1000., "um": 1e6}),
}


def load(path):
    with np.load(path, allow_pickle=False) as source:
        return {name:source[name] for name in source.files}


def distinct_text(values, label):
    a = np.asarray(values)
    if a.ndim != 1 or a.dtype.kind != "U" or not len(a) or len(set(a.tolist())) != len(a) or any(not x.strip() for x in a):
        raise ValueError(f"{label} must be a nonempty vector of distinct Unicode labels")
    return a


def finite(values, shape, label):
    a = np.asarray(values)
    if a.shape != shape or a.dtype.kind not in "ifu" or not np.isfinite(a).all():
        raise ValueError(f"{label} must contain finite real values with shape {shape}")
    return a.astype(float)


def pupil_matrix(nominal, fields):
    given = None
    if "pupil_G" in nominal:
        given = finite(nominal["pupil_G"],(fields,33,33),"pupil_G")
    if "pupil_weights" in nominal or "pupil_basis" in nominal:
        weights = np.asarray(nominal["pupil_weights"])
        basis = np.asarray(nominal["pupil_basis"])
        if weights.ndim != 2 or weights.shape[0] != fields:
            raise ValueError("pupil_weights must be fields by pupil pixels")
        if basis.shape == (weights.shape[1],33):
            basis = np.broadcast_to(basis,(fields,*basis.shape))
        if basis.shape != (*weights.shape,33):
            raise ValueError("Expected pupil basis for Z5-Z37, shared or field-specific")
        calculated = np.stack([pupil_factor(b,w) for b,w in zip(basis,weights)])
        if given is not None and not np.allclose(given.transpose(0,2,1)@given,
                calculated.transpose(0,2,1)@calculated, rtol=1e-8,atol=1e-12):
            raise ValueError("pupil_G disagrees with the effective-pupil weights and basis")
        given = calculated
    if given is None or np.any(np.linalg.matrix_rank(given) < 33):
        raise ValueError("Each field requires an effective pupil that resolves all 33 RMS terms")
    return given


def build(manifest, output):
    manifest, output = Path(manifest), Path(output)
    cfg = json.loads(manifest.read_text(encoding="utf-8"))
    columns = cfg["columns"]
    names = distinct_text([c["name"] for c in columns],"columns")
    all_sources = [manifest, manifest.parent/cfg["nominal"]]
    all_sources += [manifest.parent/c[side] for c in columns for side in ("plus","minus")]
    all_sources += [manifest.parent/file for file in cfg.get("checks",[])]
    if output.resolve() in {file.resolve() for file in all_sources}:
        raise ValueError("Output model path would overwrite an optical input")
    norm = []
    source_units = []
    for column in columns:
        canonical, allowed = UNITS[column["kind"]]
        unit = column["unit"].replace("µ","u").replace("μ","u")
        if unit not in allowed or not np.isfinite(column["step"]) or column["step"]<=0:
            raise ValueError(f"Invalid unit or positive half-step for {column['name']}")
        norm.append((canonical,allowed[unit],float(column["step"])))
        source_units.append(unit)
    scales = np.array([x[1] for x in norm])
    nominal = load(manifest.parent/cfg["nominal"])
    field_ids = distinct_text(nominal["field_ids"],"field_ids")
    nf, nd = len(field_ids), len(names)
    xy = finite(nominal["field_xy_mm"],(nf,2),"field_xy_mm")
    if len(np.unique(xy,axis=0)) != nf:
        raise ValueError("Physical nominal wafer marks must be distinct")
    setup = cfg["setup_id"]
    if not isinstance(setup,str) or not setup.strip():
        raise ValueError("Supply an immutable design, field, plane, OPD-reference and basis setup ID")

    def read(r, subset=False):
        if r["setup_id"].shape!=() or str(r["setup_id"].item())!=setup:
            raise ValueError("Endpoint uses a different optical setup")
        if str(r["basis"].item())!="zemax_fringe_waves" or not np.array_equal(r["fringe_terms"],np.arange(1,38)):
            raise ValueError("Expected native signed Fringe Z1 through Z37 in waves in ascending order")
        if not np.array_equal(r["dof_names"],names):
            raise ValueError("Unexpected actual-perturbation column order")
        u = np.asarray(r["dof_units"])
        if u.shape!=(nd,) or u.dtype.kind!="U" or [t.replace("µ","u").replace("μ","u") for t in u] != source_units:
            raise ValueError("Actual-perturbation units disagree with the manifest")
        reported = distinct_text(r["field_ids"],"field_ids")
        if subset:
            rows = np.flatnonzero(np.isin(field_ids,reported))
        else:
            rows = np.arange(nf)
        if not np.array_equal(field_ids[rows],reported):
            raise ValueError("Unknown, repeated or reordered field IDs")
        if not np.array_equal(finite(r["field_xy_mm"],(len(rows),2),"field_xy_mm"),xy[rows]):
            raise ValueError("The nominal wafer marks changed within a sample")
        return (rows,finite(r["delta"],(nd,),"actual displacement"),
                finite(r["coeff_wave"],(len(rows),37),"signed coefficients"))

    _, zero, fingerprint = read(nominal)
    if np.any(zero):
        raise ValueError("The design fingerprint must have zero errors and zero compensator commands")
    G = pupil_matrix(nominal,nf)
    S = np.empty((nf,37,nd))
    used = [zero]
    audit = {"setup_id":setup,"fields":field_ids.tolist(),"columns":[],"checks":[]}
    for j,c in enumerate(columns):
        half = norm[j][2]
        sides = []
        for sign,key in ((1,"plus"),(-1,"minus")):
            _, pose, wave = read(load(manifest.parent/c[key]))
            if np.any(pose[np.arange(nd)!=j]!=0) or not np.isclose(pose[j],sign*half,rtol=1e-10,atol=0):
                raise ValueError(f"{c['name']} {key} was not an isolated signed half-step")
            sides.append(wave)
            used.append(pose)
        plus,minus = sides
        S[:,:,j] = (plus-minus)/(2*half*scales[j])
        audit["columns"].append({"name":c["name"],"canonical_unit":norm[j][0],
                "canonical_half_step":half*scales[j],"max_even_response_waves":
                float(np.max(abs((plus+minus)/2-fingerprint)))})
    for filename in cfg.get("checks",[]):
        rows,pose,measured = read(load(manifest.parent/filename),subset=True)
        if any(np.allclose(pose,p,rtol=1e-10,atol=0) for p in used):
            raise ValueError("Independent checks require an unused physical pose")
        used.append(pose)
        truth = measured-fingerprint[rows]
        error = S[rows]@(pose*scales)-truth
        amplitude = float(np.linalg.norm(truth))
        audit["checks"].append({"file":filename,"fields":len(rows),"max_abs_waves":float(abs(error).max()),
                "relative_l2":float(np.linalg.norm(error)/amplitude) if amplitude else None})
    if not np.isfinite(S).all():
        raise ValueError("Non-finite central differences")
    audit["independent_status"] = "measured" if audit["checks"] else "not supplied"
    output.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=output.parent,delete=False) as stream:
        staging = Path(stream.name)
        np.savez_compressed(stream,S=S,fingerprint=fingerprint,field_xy_mm=xy,dof_names=names,pupil_G=G)
    os.replace(staging,output)
    with output.open("rb") as stream:
        audit["model_sha256"] = hashlib.file_digest(stream,"sha256").hexdigest()
    output.with_suffix(".audit.json").write_text(json.dumps(audit,indent=2,allow_nan=False),encoding="utf-8")
    return audit


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("manifest",type=Path)
    p.add_argument("output",type=Path)
    args=p.parse_args()
    build(args.manifest,args.output)
