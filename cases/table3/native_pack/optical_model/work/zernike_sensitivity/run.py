"""Acquire the 26 x 6 mm Table 3 fingerprint and central differences in OpticStudio."""
import argparse
import hashlib
import json
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
SOURCE = PROJECT / "outputs" / "US6788387_Table3_M1652a.zos"
sys.path.insert(0, str(PROJECT / "outputs" / "wavefront_reanalysis_13x7"))
from zemax_sweep import configure_fields, launch
from measure import FringeReader

AXES = ("X", "Y", "Z", "Rx", "Ry")


def grid():
    xx, yy = np.meshgrid(np.linspace(-13, 13, 13), np.linspace(-3, 3, 7))
    return [dict(field=f"F{i:02d}", x_mm=x, y_mm=y, object_x_mm=x / -.25, object_y_mm=y / -.25)
            for i, (x, y) in enumerate(zip(xx.flat, yy.flat), 1)]


def file_ok(path, n):
    if not path.is_file():
        return False
    value = np.load(path, allow_pickle=False)
    return value.shape == (n, 25) and np.isfinite(value).all()


def record_settings(out, indices, sampling, step):
    """Prevent a resumed collection from mixing different fields, steps or pupil densities."""
    out.mkdir(parents=True, exist_ok=True)
    manifest = dict(source_sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
                    wafer_span_mm=[26, 6], fields_one_based=list(indices),
                    sampling_per_axis=2**(sampling+4), step_in_column_units=step,
                    z_reference="S52", opd_reference="local wafer nominal point", fit_terms=37)
    path = out/"acquisition.json"
    proposed = out/f".acquisition.{os.getpid()}.tmp"
    proposed.write_text(json.dumps(manifest, indent=2)+"\n", encoding="utf-8")
    try:
        try:
            os.link(proposed, path)
        except FileExistsError:
            if json.loads(path.read_text(encoding="utf-8")) != manifest:
                raise ValueError(f"Existing Zemax results at {out} use different acquisition settings; select a new --raw path.")
    finally:
        proposed.unlink(missing_ok=True)


def take(path, reader, points):
    begin = time.perf_counter()
    if file_ok(path, len(points)):
        return
    value = reader.read(points)
    if value.shape != (len(points), 25) or not np.isfinite(value).all():
        raise ValueError(f"Invalid shape or values {path.name}")
    tmp = path.with_suffix(f".{os.getpid()}.partial")
    with tmp.open("wb") as handle:
        np.save(handle, value, allow_pickle=False)
    tmp.replace(path)
    print(f"{path.stem} {len(points)} fields {time.perf_counter()-begin:.2f}s", flush=True)


def run_groups(args):
    from mechanics import Mechanics
    groups = args.groups.split(",")
    indices = list(range(1, 92)) if args.fields == "all" else [int(t) for t in args.fields.split(",")]
    if len(set(indices))!=len(indices) or not indices or min(indices)<1 or max(indices)>91:
        raise ValueError("Field numbers must be distinct integers between 1 and 91.")
    record_settings(args.raw, indices, args.sampling, args.step)
    if "lambda" in groups:
        if args.fields != "all" or args.step != 1:
            raise ValueError("The material-dispersion runner uses ±1 pm and performs its own fine-grid field checks.")
        from dispersion import run as acquire_dispersive_wavelength
        acquire_dispersive_wavelength(args.raw, args.chromatic_check_dir, args.sampling)
        groups = [group for group in groups if group != "lambda"]
    if not groups:
        return
    fields = grid()
    points = [(j, fields[j-1]["x_mm"], fields[j-1]["y_mm"]) for j in indices]
    out = args.raw
    out.mkdir(parents=True, exist_ok=True)
    scratch = HERE / "sessions"
    scratch.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="optic_", dir=scratch, ignore_cleanup_errors=True) as session:
        os.environ["TEMP"] = os.environ["TMP"] = session
        model = Path(session) / SOURCE.name
        shutil.copyfile(SOURCE, model)
        zos, connection, app = launch()
        try:
            system = app.PrimarySystem
            assert system.LoadFile(str(model), False)
            assert system.LDE.NumberOfSurfaces == 53 and system.LDE.StopSurface == 35
            configure_fields(system, fields, zos)
            mech = Mechanics(system, zos, fields)
            reader = FringeReader(system, zos, mech.reference_cb, sampling=args.sampling)
            print("OpticStudio", app.ZOSMajorVersion, app.ZOSMinorVersion, "native grid", 2**(args.sampling+4),
                  "fields", len(points), "groups", groups, flush=True)
            for label in groups:
                if label == "fingerprint":
                    mech.select("WS")
                    mech.set_state("Z", 0.)
                    take(out/"fingerprint.npy", reader, points)
                    continue
                group_name = label.split("-")[0]
                group = {"L0": "RS", "L26": "WS"}.get(group_name, group_name)
                axes = (label.split("-")[1],) if "-" in label else AXES
                mech.select(group)
                for axis in axes:
                    base = f"{group_name}-{axis}"
                    for name, sign in (("plus", 1.), ("minus", -1.)):
                        path = out / f"{base}.{name}.npy"
                        if file_ok(path, len(points)):
                            continue
                        mech.set_state(axis, sign * args.step)
                        take(path, reader, points)
                    mech.set_state(axis, 0.)
        finally:
            app.CloseApplication()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--groups", required=True, help="comma-separated fingerprint,L0,L1-Z,...,L26,lambda")
    parser.add_argument("--raw", type=Path, default=HERE/"raw")
    parser.add_argument("--fields", default="all", help="all or comma-separated 1-based field indices")
    parser.add_argument("--step", type=float, default=1.)
    parser.add_argument("--sampling", type=int, default=2)
    parser.add_argument("--chromatic-check-dir", type=Path, default=HERE/"pilot128")
    run_groups(parser.parse_args())
