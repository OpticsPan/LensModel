"""Single-DOF rigid-body perturbations of the Table 3 sequential Zemax model.

Lens motion is about its first optical vertex, with right-hand rotation about the
nominal X or Y axis. Reticle and wafer rotations use their central vertices.
set_state takes micrometres, microradians, or picometres according to its axis.
The caller has already configured object-height fields and the nominal image z.
"""

import math


AXES = ("X", "Y", "Z", "Rx", "Ry")
FRONTS = tuple(range(1, 35, 2)) + tuple(range(36, 51, 2))
GROUPS = ("RS",) + tuple(f"L{n}" for n in range(1, len(FRONTS)+1)) + ("WS", "lambda")


class Mechanics:
    def __init__(self, system, Z, fields=None):
        self.system = system
        self.Z = Z
        self.lde = system.LDE
        self.fields = fields
        assert self.lde.NumberOfSurfaces == 53 and self.lde.StopSurface == 35
        self.surfaces = [self.lde.GetSurfaceAt(i) for i in range(52)]
        actual = tuple(i for i, surface in enumerate(self.surfaces) if surface.Material == "US6788_SIO2")
        assert actual == FRONTS, actual
        assert all(self.surfaces[i+1].Material == "US6788_L710" for i in FRONTS)
        self.ws_cb = self._make_cb(52, "Wafer rigid body about center")
        self.reference_cb = self._make_cb(53, "OPD reference in wafer coordinates")
        self.wave = system.SystemData.Wavelengths.GetWavelength(1)
        self.wave0 = self.wave.Wavelength
        self.group = None
        self.undo = []
        self.reference_cells = [self.reference_cb.GetSurfaceCell(getattr(Z.Editors.LDE.SurfaceColumn, col))
                                for col in ("Par1", "Par2")]
        assert self.lde.NumberOfSurfaces == 55 and self.lde.StopSurface == 35

    def _make_cb(self, number, comment):
        s = self.lde.InsertNewSurfaceAt(number)
        s.ChangeType(s.GetSurfaceTypeSettings(self.Z.Editors.LDE.SurfaceType.CoordinateBreak))
        s.Comment = comment
        s.Thickness = 0.0
        return s

    def _change(self, obj, prop, value):
        self.undo.append((obj, prop, getattr(obj, prop)))
        setattr(obj, prop, value)

    def reset(self):
        for obj, prop, value in reversed(self.undo):
            setattr(obj, prop, value)
        self.undo.clear()

    def select(self, group):
        self.reset()
        if group not in GROUPS:
            raise ValueError(f"Unknown Table 3 perturbation group: {group}")
        self.group = group

    def set_reference(self, x_mm, y_mm):
        self.reference_cells[0].DoubleValue = x_mm
        self.reference_cells[1].DoubleValue = y_mm

    def set_state(self, axis, amount):
        """Replace the active perturbation. An amount of zero restores all affected native cells."""
        self.reset()
        if self.group is None:
            raise RuntimeError("Use select(group) before set_state(axis, amount).")
        if not math.isfinite(amount):
            raise ValueError(amount)
        if self.group == "lambda":
            if axis != "lambda":
                raise ValueError(axis)
            if amount:
                self._change(self.wave, "Wavelength", self.wave0 + amount*1e-6)
            return
        if axis not in AXES:
            raise ValueError((axis, amount))
        if not amount:
            return
        if self.group == "RS":
            self._reticle(axis, amount)
        elif self.group == "WS":
            self._wafer(axis, amount)
        else:
            self._lens(FRONTS[int(self.group[1:])-1], axis, amount)

    def _lens(self, front, axis, amount):
        before = self.surfaces[front-1]
        first = self.surfaces[front]
        last = self.surfaces[front+1]
        entry, exit_td = first.TiltDecenterData, last.TiltDecenterData
        if axis == "Z":
            delta = amount*1e-3
            self._change(before, "Thickness", before.Thickness+delta)
            self._change(last, "Thickness", last.Thickness-delta)
        elif axis in ("X", "Y"):
            delta = amount*1e-3
            self._change(entry, "BeforeSurfaceDecenter"+axis, delta)
            self._change(exit_td, "AfterSurfaceDecenter"+axis, -delta)
        else:
            theta = amount*1e-6
            deg = math.degrees(theta)
            self._change(entry, "BeforeSurfaceTilt"+axis[1].upper(), deg)
            self._change(exit_td, "AfterSurfaceOrder", self.Z.Editors.LDE.TiltDecenterOrderType.Tilt_Decenter)
            self._change(exit_td, "AfterSurfaceTilt"+axis[1].upper(), -deg)
            # After undoing the rotation, the rear vertex still lies at R*[0,0,t].
            # Subtract its transverse drift; add t*(1-cos(theta)) to the rear gap.
            t = first.Thickness
            transverse = t*math.sin(theta)
            prop, val = ("AfterSurfaceDecenterY", transverse) if axis == "Rx" else ("AfterSurfaceDecenterX", -transverse)
            self._change(exit_td, prop, val)
            self._change(last, "Thickness", last.Thickness+2*t*math.sin(theta/2)**2)

    def _reticle(self, axis, amount):
        # Zemax Object Height fields remain the fixed physical marks on the reticle.
        # Express all subsequent optics in the moved reticle frame via T_RS^-1.
        # The transform is applied at S1 with the RS-to-S1 lever arm included.
        obj, first = self.surfaces[:2]
        entry = first.TiltDecenterData
        d = obj.Thickness
        if axis == "Z":
            self._change(obj, "Thickness", d-amount*1e-3)
        elif axis in ("X", "Y"):
            self._change(entry, "BeforeSurfaceDecenter"+axis, -amount*1e-3)
        else:
            theta = -amount*1e-6
            self._change(entry, "BeforeSurfaceOrder", self.Z.Editors.LDE.TiltDecenterOrderType.Decenter_Tilt)
            self._change(entry, "BeforeSurfaceTilt"+axis[1].upper(), math.degrees(theta))
            cross = d*math.sin(theta)
            prop,val = ("BeforeSurfaceDecenterY",-cross) if axis == "Rx" else ("BeforeSurfaceDecenterX",cross)
            self._change(entry, prop, val)
            self._change(obj, "Thickness", d-2*d*math.sin(theta/2)**2)

    def _wafer(self, axis, amount):
        if axis == "Z":
            last = self.surfaces[51]
            self._change(last, "Thickness", last.Thickness+amount*1e-3)
        else:
            parameter = {"X":"Par1","Y":"Par2","Rx":"Par3","Ry":"Par4"}[axis]
            value = math.degrees(amount*1e-6) if axis.startswith("R") else amount*1e-3
            cell = self.ws_cb.GetSurfaceCell(getattr(self.Z.Editors.LDE.SurfaceColumn, parameter))
            self._change(cell, "DoubleValue", value)
