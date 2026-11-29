"""Targeted tests for independent X/Y travel in both paths of the Table 3 controller."""
import os

for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[var] = "1"

import numpy as np
from controller import OfflineModel, PROTOCOL, first_box_boundary, optical


def main():
    model = OfflineModel()
    z, xy = PROTOCOL["selected_lenses"]["z"], PROTOCOL["selected_lenses"]["xy"]
    cols, bounds, disks, names = model.cfg_for(z, xy)
    assert not disks.size and model.ranks(z, xy) == (6, 3, 3)
    ix, iy = names.index("L4-X"), names.index("L4-Y")
    assert (bounds[ix], bounds[iy]) == (50., 50.)
    # Test all signed corners and both individual-axis boundary crossings.
    proposed = np.array([[50.,50.],[-50.,50.],[50.,-50.],[-50.,-50.],[80.,40.],[25.,-100.]])
    expected = np.array([[50.,50.],[-50.,50.],[50.,-50.],[-50.,-50.],[50.,25.],[12.5,-50.]])
    np.testing.assert_allclose(first_box_boundary(proposed,np.zeros_like(proposed),bounds[[ix,iy]]), expected)

    # This stress state is deliberately outside the MC panel. Both X and Y of
    # L4 reach their permitted positive commands. A radial 50 um limit fails this check.
    stress_command = np.zeros(len(cols))
    stress_command[[ix,iy]] = 75.
    state = (model.fp - model.s[:,:,cols] @ stress_command)[None]
    normal, _, before_rescue = model.control(state,z,xy,rescue=False)
    rescued, _, after_rescue = model.control(state,z,xy,rescue=True)
    for command in (normal[0], rescued[0]):
        assert np.all(command[[ix,iy]] > .98*bounds[[ix,iy]])
        assert np.all(np.abs(command) <= bounds+1e-8)
    assert (before_rescue/optical.LIMITS).max()>1
    assert (after_rescue/optical.LIMITS).max() < .9*(before_rescue/optical.LIMITS).max()
    print("Independent X/Y corners, first-axis clipping and full-field bounded minimax rescue passed.")


if __name__ == "__main__":
    main()
