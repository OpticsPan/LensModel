"""Regression for signed differences, source units, pupil weights and unused poses."""
import argparse
import json
import tempfile
from pathlib import Path

import numpy as np

from build_model import build


def run(folder):
    rng = np.random.default_rng(813)
    nfields = 4
    names = ["L1-Z", "L1-Rx", "lambda"]
    kinds = ["translation", "rotation", "wavelength"]
    units = ["mm", "rad", "nm"]
    half = np.array([0.0025, 0.000003, 0.0015])
    scales = np.array([1000., 1e6, 1000.])
    fp = rng.normal(scale=0.08, size=(nfields, 37))
    jac = rng.normal(scale=0.002, size=(nfields, 37, len(names)))
    fields = np.array(["F01", "F02", "F03", "F04"])
    xy = np.array([[-1., -1.], [1., -1.], [-1., 1.], [1., 1.]])
    base = dict(setup_id="synthetic-regression", basis="zemax_fringe_waves",
                dof_names=names, dof_units=units, fringe_terms=np.arange(1, 38))
    basis = rng.normal(size=(80, 33))
    weights = rng.uniform(size=(nfields, len(basis)))
    weights[:, 0:20] = 0.
    curvature = 0.002

    def packet(file, delta, rows=np.arange(nfields), **extra):
        u = delta * scales
        wave = fp[rows] + jac[rows] @ u
        wave[:, 6] += curvature * u[0]**2
        np.savez(folder / file, **base, coeff_wave=wave, field_ids=fields[rows],
                 field_xy_mm=xy[rows], delta=delta, **extra)

    zero = np.zeros(len(names))
    packet("nominal.npz", zero, pupil_basis=basis, pupil_weights=weights)
    columns = []
    for j, name in enumerate(names):
        p, m = f"plus{j}.npz", f"minus{j}.npz"
        columns.append(dict(name=name, kind=kinds[j], unit=units[j], step=half[j], plus=p, minus=m))
        u = zero.copy()
        u[j] = half[j]
        packet(p, u)
        packet(m, -u)
    mixed = np.array([.0003, -.0000007, .0002])
    packet("check.npz", mixed, np.array([0, 3]))
    spec = dict(setup_id=base["setup_id"], nominal="nominal.npz", columns=columns, checks=["check.npz"])
    manifest = folder / "endpoints.json"
    manifest.write_text(json.dumps(spec), encoding="utf-8")
    out = folder / "model.npz"
    audit = build(manifest, out)
    with np.load(out, allow_pickle=False) as model:
        np.testing.assert_allclose(model["S"], jac, atol=2e-16, rtol=0)
        np.testing.assert_array_equal(model["fingerprint"], fp)
        z = fp[:, 4:]
        for i in range(nfields):
            opd = basis @ z[i]
            mean = np.average(opd, weights=weights[i])
            direct = np.sqrt(np.average((opd - mean)**2, weights=weights[i]))
            np.testing.assert_allclose(np.linalg.norm(model["pupil_G"][i] @ z[i]), direct)
    assert [c["canonical_unit"] for c in audit["columns"]] == ["um", "urad", "pm"]
    np.testing.assert_allclose(audit["columns"][0]["max_even_response_waves"], curvature*(half[0]*scales[0])**2)
    np.testing.assert_allclose(audit["checks"][0]["max_abs_waves"], curvature*(mixed[0]*scales[0])**2)
    assert audit["checks"][0]["fields"] == 2 and audit["checks"][0]["relative_l2"] > 0

    def rejects(fragment):
        try:
            build(manifest, out)
        except ValueError as exc:
            assert fragment in str(exc), str(exc)
        else:
            raise AssertionError(f"Expected rejection: {fragment}")

    u = np.array([half[0], 0., 0.])
    packet("plus0.npz", -u)
    rejects("signed half-step")
    packet("plus0.npz", u + [0., 1e-7, 0.])
    rejects("signed half-step")
    packet("plus0.npz", u, np.array([1, 0, 2, 3]))
    rejects("reordered field IDs")
    packet("plus0.npz", u)
    base["dof_units"] = ["um", "rad", "nm"]
    packet("check.npz", mixed)
    rejects("units disagree")
    base["dof_units"] = units
    packet("check.npz", u)
    rejects("unused physical pose")
    print("PASS: signed S, three unit conversions, pupil RMS, held-out mixed pose and five invalid packets")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scratch_dir", type=Path, help="parent directory for disposable test data")
    args = parser.parse_args()
    args.scratch_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.scratch_dir) as scratch:
        run(Path(scratch))
