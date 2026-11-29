"""Independent-axis offline controller for the Table 3 manufacturing panel."""
from pathlib import Path
import json
import sys

import numpy as np


HERE = Path(__file__).resolve().parent
CASE = HERE.parent
sys.path.insert(0, str(CASE))
import benchmark_kernel as optical

PROTOCOL = json.loads((HERE / "protocol.json").read_text(encoding="utf-8"))


def first_box_boundary(target, anchor, limits):
    """Shorten each segment from a physically reachable anchor to its first axis limit."""
    delta = target - anchor
    distance = np.where(delta > 0, limits - anchor, -limits - anchor)
    fractions = np.full_like(delta, np.inf)
    np.divide(distance, delta, out=fractions, where=delta != 0)
    scale = np.minimum(1., np.min(fractions, axis=1))
    return anchor + np.clip(scale, 0., 1.)[:, None] * delta


class OfflineModel(optical.Model):
    """Reuse frozen optical response, gate evaluation and constrained minimax numerics."""
    def __init__(self):
        super().__init__()
        self.bounds = PROTOCOL["independent_absolute_limits"]
        if PROTOCOL["xy_geometry"] != "independent_axis_box":
            raise ValueError("v2 requires independent X/Y actuator bounds")
        if not all(np.isfinite(v) and v > 0 for v in self.bounds.values()):
            raise ValueError("All absolute actuator limits must be finite and positive")
        if PROTOCOL["gates_nm"] != optical.CONFIG["limits_nm"]:
            raise ValueError("The frozen Table 3 optical scaling uses the published v1 IQ gates")

    def cfg_for(self, z, xy):
        cols, _, _, names = optical.Base.cfg_for(self, z, xy)
        bounds = self.bounds
        travel = np.r_[bounds["RS_Z_um"], np.full(len(z), bounds["lens_Z_um"]),
                       np.tile([bounds["lens_X_um"], bounds["lens_Y_um"]], len(xy)),
                       bounds["WS_Z_um"], bounds["wavelength_pm"]]
        # The minimax solver constrains every column as a box. Supply no additional disks.
        return cols, travel, np.empty((0, 2), dtype=int), names

    def ranks(self, z, xy):
        cols, limits, _, _ = self.cfg_for(z, xy)
        iz = np.r_[0:1 + len(z), len(cols) - 1]
        ix = np.arange(1 + len(z), len(cols) - 2, 2)
        groups = ((slice(0, 6), iz), (slice(6, 9), ix), (slice(9, 12), ix+1))
        ranks = []
        for rows, positions in groups:
            matrix = self.cal[rows, cols[positions]] * limits[positions]
            singular = np.linalg.svd(matrix, compute_uv=False)
            ranks.append(int(np.count_nonzero(singular > singular[0] * 1e-8)) if singular.size else 0)
        return tuple(ranks)

    def control(self, batch, z, xy, *, rescue=True):
        if not optical.feasible(z, xy) or self.ranks(z, xy) != (6, 3, 3):
            raise ValueError("Invalid mechanical layout or insufficient offline calibration rank")
        cols, travel, _, _ = self.cfg_for(z, xy)
        free = np.r_[0:len(cols)-2, len(cols)-1]
        features, ws_zero = self.prep(batch)
        left, singular, right = np.linalg.svd(self.design[:, cols[free]] * travel[free], full_matrices=False)
        fraction = -(right.T * (singular / (singular**2 + 1.))) @ (left.T @ features)
        proposed = np.zeros((len(batch),len(cols)))
        proposed[:,free] = fraction.T * travel[free]
        proposed[:,-2] = ws_zero - proposed[:,free] @ self.focus[cols[free]] / self.focus[132]
        anchor = np.zeros_like(proposed)
        anchor[:,-2] = np.clip(ws_zero, -travel[-2], travel[-2])
        u = first_box_boundary(proposed, anchor, travel)

        response = self.s[:,:,cols].reshape(-1, len(cols))
        post = batch + (response @ u.T).T.reshape(batch.shape)
        grades = self.grade(post, u[:,-1])
        candidates = np.flatnonzero(grades.max(axis=1) > 1) if rescue else []
        if len(candidates):
            solver = optical.Bounded(self, z, xy)
            for j in candidates:
                command, predicted, _ = solver.solve(batch[j], warm=u[j], iters=65)
                if predicted.max() < grades[j].max() and np.all(abs(command) <= travel * (1 + 1e-9)):
                    u[j] = command
                    post[j] = batch[j] + (response @ command).reshape(self.fp.shape)
                    grades[j] = self.grade(post[j:j+1], u[j:j+1,-1])[0]
        if not np.all(np.isfinite(grades)) or not np.all(abs(u) <= travel * (1 + 1e-9)):
            raise RuntimeError("Nonfinite IQ or a physical axis limit was exceeded")
        return u, post, grades * optical.LIMITS
