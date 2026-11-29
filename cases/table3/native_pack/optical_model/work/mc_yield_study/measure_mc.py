"""Measure each Table 3 MC state on its common physical wafer plane."""
import ctypes
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "outputs" / "wavefront_reanalysis_13x7"))
from reduce_results import fringe_basis
from zemax_sweep import merit_block


class MCReader:
    """Owns the analysis and temporary merit function in a dedicated MC system.

    Reference CB is a zero-thickness Coordinate Break directly upstream of the
    image and downstream of the physical wafer transform. The error generator
    owns all other surfaces and configuration updates. sampling=2/3 means a
    native Fringe fit on 64/128 samples per side, respectively.
    """

    def __init__(self, system, zos, reference_cb, sampling=2, pupil_n=64):
        from System.Runtime.InteropServices import GCHandle, GCHandleType

        self.system = system
        self.gc_handle = GCHandle
        self.pin_type = GCHandleType.Pinned
        self.pupil_n = pupil_n
        if system.SystemData.Fields.NumberOfFields != 91:
            raise ValueError("Expected 91 fields in a 13x7 Table 3 grid.")
        if pupil_n not in (64, 128, 256, 512):
            raise ValueError("Choose a native pupil sampling of 64, 128, 256 or 512.")
        self.xref = reference_cb.GetSurfaceCell(zos.Editors.LDE.SurfaceColumn.Par1)
        self.yref = reference_cb.GetSurfaceCell(zos.Editors.LDE.SurfaceColumn.Par2)
        self.merit = system.MFE
        self.ops = merit_block(system, zos, [(1, "current")], sampling)[0][1]
        col = zos.Editors.MFE.MeritColumn
        for row in self.ops:
            row.GetOperandCell(col.Param7).IntegerValue = 1
        self.selectors = [op.GetOperandCell(col.Param4) for op in self.ops]
        self.last_field = 1
        self.analysis = system.Analyses.New_Analysis_SettingsFirst(zos.Analysis.AnalysisIDM.WavefrontMap)
        self.cfg = zos.Analysis.Settings.IAS_WavefrontMap(self.analysis.GetSettings())
        self.cfg.Wavelength.SetWavelengthNumber(1)
        self.cfg.Surface.UseImageSurface()
        self.cfg.Sampling = getattr(zos.Analysis.SampleSizes, f"S_{pupil_n}x{pupil_n}")
        self.cfg.ReferenceToPrimary = self.cfg.RemoveTilt = self.cfg.UseExitPupil = False
        self.cfg.Rotation = zos.Analysis.Settings.Rotations.Rotate_0
        self.cfg.Polarization = getattr(zos.Analysis.Settings.Polarizations, "None")
        self.cfg.Subaperture_X = self.cfg.Subaperture_Y = 0
        self.cfg.Subaperture_R = 1
        axis = (np.arange(pupil_n)-pupil_n//2)/(pupil_n//2-1)
        xx, yy = np.meshgrid(axis, axis)
        self.basis = np.ascontiguousarray(fringe_basis(xx.ravel(), yy.ravel())[:,4:])

    def close(self):
        if self.analysis is not None:
            self.analysis.Close()
            self.analysis = None

    def read(self, indices=None, added_opd_nm=None):
        """Return native field coefficients, measured pupil counts and residual RMS.

        indices are one-based and ordered as the physical wafer grid, x first.
        RMS is computed independently on the valid pupil of each actual field
        and state, without pulling off any excess common focus in the lens.
        """
        ids = list(range(1,92)) if indices is None else list(indices)
        if not ids or len(set(ids))!=len(ids) or min(ids)<1 or max(ids)>91:
            raise ValueError("Field numbers must be distinct and in [1,91].")
        wave_nm = float(self.system.SystemData.Wavelengths.GetWavelength(1).Wavelength)*1000
        if added_opd_nm is not None:
            added_opd_nm = np.asarray(added_opd_nm, dtype=float)
            if added_opd_nm.shape != (37,) or np.any(added_opd_nm[:4]) or not np.isfinite(added_opd_nm).all():
                raise ValueError("Supply 37 finite field-common coefficients in nm OPD, with Z1–Z4 zero.")
            added_waves = added_opd_nm / wave_nm
        n = self.pupil_n
        co = np.empty((len(ids),37)); rms = np.empty(len(ids))
        counts = np.empty(len(ids),dtype=int); fit = np.empty(len(ids))
        try:
            for i,k in enumerate(ids):
                self.xref.DoubleValue = ((k-1)%13-6)*(13.0/6)
                self.yref.DoubleValue = float((k-1)//13-3)
                if self.last_field != k:
                    for selector in self.selectors:
                        selector.IntegerValue = k
                    self.last_field = k
                self.merit.CalculateMeritFunction()
                v = np.fromiter((r.Value for r in self.ops),float,len(self.ops))
                if not np.isfinite(v).all() or v[37]<0 or v[38]<=0 or np.max(abs(v))>1e8:
                    raise RuntimeError(f"Invalid native Fringe fit/trace at F{k:02}.")
                co[i] = v[:37]
                fit[i] = v[37]
                self.cfg.Field.SetFieldNumber(k)
                self.analysis.ApplyAndWaitForCompletion()
                grid = self.analysis.GetResults().GetDataGrid(0).Values
                if grid.GetLength(0)!=n or grid.GetLength(1)!=n:
                    raise RuntimeError(f"No valid {n}x{n} native pupil grid at F{k:02}.")
                pin = self.gc_handle.Alloc(grid,self.pin_type)
                try:
                    buf = ctypes.string_at(pin.AddrOfPinnedObject().ToInt64(),n*n*8)
                finally:
                    pin.Free()
                valid = np.isfinite(np.frombuffer(buf,dtype="<f8"))
                counts[i] = np.count_nonzero(valid)
                if counts[i]<37:
                    raise RuntimeError(f"Effective pupil at F{k:02} has only {counts[i]} samples.")
                terms = co[i,4:] if added_opd_nm is None else co[i,4:] + added_waves[4:]
                opd = np.einsum("ij,j->i", self.basis, terms)[valid]
                rms[i] = np.std(opd)
        finally:
            self.xref.DoubleValue = self.yref.DoubleValue = 0.
        result = dict(coeff_wave=co, wavefront_rms_nm=rms*wave_nm, wavefront_rms_mlambda=rms*1000,
                      valid_pupil_count=counts, fit_error_wave=fit, wave_nm=wave_nm,
                      field_index=np.array(ids), pupil_n=n)
        if added_opd_nm is not None:
            result.update(native_coeff_wave=co, coeff_wave=co+added_waves, added_opd_nm=added_opd_nm)
        return result
