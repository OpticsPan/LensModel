"""Native Fringe sensitivities referenced to marks on the local wafer.

The caller supplies a system with its physical mechanical state and a zero-thickness
Coordinate Break immediately before Image, after the WS rigid transform.
"""
from time import perf_counter

import numpy as np


class InvalidFringeRead(ValueError):
    """The native fit returned a non-finite coefficient or invalid fit/trace diagnostics."""


class FringeReader:
    """Use consecutive ZERN rows to perform one Fringe-37 fit per field."""

    def __init__(self, system, zos, reference_cb, sampling=3):
        self.system = system
        self.zos = zos
        self.sampling = sampling
        self.x = reference_cb.GetSurfaceCell(zos.Editors.LDE.SurfaceColumn.Par1)
        self.y = reference_cb.GetSurfaceCell(zos.Editors.LDE.SurfaceColumn.Par2)
        self.merit = system.MFE
        if self.merit.NumberOfOperands > 1:
            self.merit.RemoveOperandsAt(2, self.merit.NumberOfOperands - 1)
        self.rows = []
        self.field_cells = []
        self.field_number = 1
        cols = zos.Editors.MFE.MeritColumn
        # The adjacent highest term determines the maximum order of the native fit.
        # -1 and -7 are quality guards: RMS fit error and chief-referenced pupil PV.
        for term in (*range(1, 26), 37, -1, -7):
            row = self.merit.AddOperand() if self.rows else self.merit.GetOperandAt(1)
            row.ChangeType(zos.Editors.MFE.MeritOperandType.ZERN)
            for col, value in ((cols.Param1, term), (cols.Param2, 1),
                               (cols.Param3, sampling), (cols.Param4, 1),
                               (cols.Param5, 0), (cols.Param7, 1)):
                row.GetOperandCell(col).IntegerValue = value
            row.Weight = 1.0
            self.rows.append(row)
            self.field_cells.append(row.GetOperandCell(cols.Param4))

    def set_field(self, number, x_mm, y_mm):
        """Keep this nominal mark and these 28 field selectors fixed for a sequence of poses."""
        self.x.DoubleValue = float(x_mm)
        self.y.DoubleValue = float(y_mm)
        if self.field_number != number:
            for cell in self.field_cells:
                cell.IntegerValue = int(number)
            self.field_number = int(number)

    def read_current(self):
        """One native fit at the fixed mark, after the caller updates the mechanical pose."""
        self.merit.CalculateMeritFunction()
        values = np.fromiter((row.Value for row in self.rows), dtype=float, count=len(self.rows))
        if (not np.isfinite(values).all() or values[-1] <= 0 or values[-2] < 0
                or np.max(abs(values)) > 1e8):
            raise InvalidFringeRead(f"Field {self.field_number} returned invalid native data: {values}")
        return values[:25]

    def read(self, points):
        """Return n×25 waves for (1-based field, nominal wafer x_mm, y_mm)."""
        points = list(points)
        result = np.empty((len(points), 25))
        self.fit_error = np.empty(len(points))
        self.pupil_pv = np.empty(len(points))
        start = perf_counter()
        try:
            for i, (number, x, y) in enumerate(points):
                self.x.DoubleValue = float(x)
                self.y.DoubleValue = float(y)
                if number != self.field_number:
                    for cell in self.field_cells:
                        cell.IntegerValue = int(number)
                    self.field_number = number
                self.merit.CalculateMeritFunction()
                values = np.array([row.Value for row in self.rows], dtype=float)
                if (not np.isfinite(values).all() or values[-1] <= 0 or values[-2] < 0
                        or max(abs(values)) > 1e8):
                    raise RuntimeError(f"Invalid native Fringe fit for field {number}: {values}")
                result[i] = values[:25]
                self.fit_error[i], self.pupil_pv[i] = values[-2:]
        finally:
            self.x.DoubleValue = 0.
            self.y.DoubleValue = 0.
        self.elapsed = perf_counter() - start
        return result
