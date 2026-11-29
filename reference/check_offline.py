"""Verify two independent X/Y end stops and the two-phase generic demo output."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from optical_model import Controller, Model
from search import load_panel


def check(directory):
    model = Model.load(directory/"config.json", directory/"model.npz")
    assert model.xy_constraint == "independent"
    controller = Controller(model, (), ("L4",))
    cx, cy = [model.col["L4-"+axis] for axis in ("X", "Y")]
    caps = model.travel[[cx, cy]]
    for sign in (1, -1):
        corner = caps * [1, sign]
        input_wave = -(model.s[:, :, [cx, cy]] @ corner)
        wave, command, focus, _ = controller.solve(input_wave, np.zeros(len(model.labels)))
        np.testing.assert_allclose(command[[cx, cy]], corner, rtol=0, atol=2e-6)
        assert np.max(model.metrics(wave, command[model.lam])) < 1e-6 and focus

    ids, initial = load_panel(directory/"holdout.npz", model)
    with np.load(directory/"holdout.npz", allow_pickle=False) as clean:
        assert set(clean.files) == {"sample_ids", "manufacturing_delta_wave"}
        # An archived file may have other phases. Pickled data would raise on read.
        with TemporaryDirectory(dir=directory) as temp:
            old = Path(temp)/"archived.npz"
            np.savez(old, **dict(clean), drift_wave=np.array([None], dtype=object))
            ids_old, initial_old = load_panel(old, model)
            np.testing.assert_array_equal(ids_old, ids)
            np.testing.assert_array_equal(initial_old, initial)
    with np.load(directory/"confirmation/samples.npz", allow_pickle=False) as result:
        assert result["phase_names"].tolist() == ["initial", "offline"]
        assert result["metrics_nm"].shape == (len(ids), 2, 4)
        assert result["absolute_commands"].shape == (len(ids), len(model.labels))
        np.testing.assert_array_equal(result["offline_pass"], (result["metrics_nm"][:,1] <= model.limits).all(axis=1))
        assert "chain_pass" not in result
    summary = json.loads((directory/"confirmation/result.json").read_text(encoding="utf-8"))
    assert "online_z" not in summary["mount"] and "chain_pass" not in summary
    assert summary["online_status"] == "deferred_pending_thermal_data"
    print("Verified independent X/Y corner commands, manufacturing-only panel and two-phase output")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("demo_directory", type=Path)
    check(parser.parse_args().demo_directory)
