"""Evaluate the wavelength column with endpoint-specific indices on a temporary Table 3 copy."""
import argparse
import hashlib
import json
import math
import os
import shutil
import tempfile
from pathlib import Path

import numpy as np

from mechanics import Mechanics
from measure import FringeReader
from run import HERE, SOURCE, configure_fields, grid, launch


LAMBDA0_UM = 0.248338
SILICA = "US6788_SIO2"
GAS = "US6788_L710"
INDICES0 = {SILICA: 1.50839641, GAS: 0.999982}
PILOT_FIELDS = (1, 14, 32, 46, 49, 71, 91)
SOURCES = {
    "silica": "https://doi.org/10.1364/JOSA.55.001205",
    "dry_air_dispersion": "https://doi.org/10.1088/0026-1394/2/2/002",
    "dry_air_density_and_wavelength_conversion": "https://pmc.ncbi.nlm.nih.gov/articles/PMC6756266/",
    "Zemax_refractive_index": "https://ansyshelp.ansys.com/public/Views/Secured/Zemax/v251/en/OpticStudio_User_Guide/OpticStudio_Help/topics/Index_of_Refraction_Computation.html",
}


def malitson(wavelength_um):
    """Malitson (1965), equation 1, 20 °C fused silica."""
    wavelength2 = wavelength_um**2
    terms = ((0.6961663, 0.0684043), (0.4079426, 0.1162414), (0.8974794, 9.896161))
    return math.sqrt(1 + sum(b * wavelength2 / (wavelength2 - c*c) for b, c in terms))


def dry_air_refractivity(wavelength_air_um, temperature_c, pressure_atm):
    """Edlén (1966) dry air, converting the relative air wavelength to vacuum iteratively."""
    p = pressure_atm * 760.0
    density_factor = (p / 720.775) * (1 + p * (0.817 - 0.0133*temperature_c)*1e-6) / (1 + 0.0036610*temperature_c)
    wavelength_vac_um = wavelength_air_um
    for _ in range(5):
        sigma2 = 1 / wavelength_vac_um**2
        standard = 1e-8 * (8342.13 + 2406030 / (130 - sigma2) + 15997 / (38.9 - sigma2))
        refractivity = density_factor * standard
        wavelength_vac_um = wavelength_air_um * (1 + refractivity)
    return refractivity


def target_indices(delta_pm, temperature_c=20.0, pressure_atm=1.0):
    """OpticStudio-relative n, anchored to the patent prescription at the central wavelength."""
    wavelength = LAMBDA0_UM + delta_pm*1e-6
    r0 = dry_air_refractivity(LAMBDA0_UM, temperature_c, pressure_atm)
    r = dry_air_refractivity(wavelength, temperature_c, pressure_atm)
    # For a fixed gas-to-ambient density ratio, n_gas/n_ambient - 1 is proportional to r/(1+r).
    shape_ratio = (r / (1+r)) / (r0 / (1+r0))
    return {
        SILICA: INDICES0[SILICA] + (malitson(wavelength) - malitson(LAMBDA0_UM)),
        GAS: 1 + (INDICES0[GAS] - 1) * shape_ratio,
    }


def read_index(system, zos, surface):
    return system.MFE.GetOperandValue(zos.Editors.MFE.MeritOperandType.INDX, surface, 1, 0., 0., 0., 0., 0., 0.)


class EndpointMaterials:
    def __init__(self, system, zos, mechanics):
        self.system, self.zos = system, zos
        self.surfaces = [(i, s, s.Material) for i, s in enumerate(mechanics.surfaces) if s.Material in INDICES0]
        counts = {k: sum(material == k for _, _, material in self.surfaces) for k in INDICES0}
        assert counts == {SILICA: 25, GAS: 27}, counts
        self.env = system.SystemData.Environment
        self.stored_solves = [surface.MaterialCell.GetSolveData() for _, surface, _ in self.surfaces]
        self.source_indices = {i: read_index(system, zos, i) for i, _, _ in self.surfaces}
        for i, _, name in self.surfaces:
            assert abs(self.source_indices[i] - INDICES0[name]) < 1e-12

    def restore(self):
        for (_, surface, _), saved in zip(self.surfaces, self.stored_solves):
            if str(surface.MaterialCell.SetSolveData(saved)) != "Success":
                raise ValueError("Unable to restore material solve")

    def apply(self, delta_pm):
        self.restore()
        expect_wave = LAMBDA0_UM + delta_pm*1e-6
        assert abs(self.system.SystemData.Wavelengths.GetWavelength(1).Wavelength - expect_wave) < 5e-15
        targets = target_indices(delta_pm, self.env.Temperature, self.env.Pressure)
        readings = {k: [] for k in INDICES0}
        for i, surface, material in self.surfaces:
            current = read_index(self.system, self.zos, i)
            cell = surface.MaterialCell
            solve = cell.CreateSolveType(self.zos.Editors.SolveType.MaterialOffset)
            solve._S_MaterialOffset.NdOffset = targets[material] - current
            solve._S_MaterialOffset.VdOffset = 0.
            if str(cell.SetSolveData(solve)) != "Success":
                raise ValueError(f"Failed to set material offset at surface {i}")
        for i, _, material in self.surfaces:
            readings[material].append(read_index(self.system, self.zos, i))
        for material, observed in readings.items():
            if max(abs(v - targets[material]) for v in observed) > 2e-12:
                raise ValueError(f"Native INDX mismatch for {material}: {min(observed)}, {max(observed)}, {targets[material]}")
        return {name: {"target": targets[name], "native_min": min(v), "native_max": max(v), "surfaces": len(v)}
                for name, v in readings.items()}


def save_array(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".partial")
    with partial.open("wb") as stream:
        np.save(stream, data, allow_pickle=False)
    partial.replace(path)


def endpoint_checks(output, pilot):
    hashes = {s: hashlib.sha256((output / f"lambda.{s}.npy").read_bytes()).hexdigest()
              for s in ("plus", "minus")}
    def difference(folder):
        return (np.load(folder / "lambda.plus.npy") - np.load(folder / "lambda.minus.npy")) / 2
    column = difference(output)
    column128 = difference(pilot)
    difference_check = column[np.array(PILOT_FIELDS)-1] - column128
    return {
        "sha256_native_endpoint_files": hashes,
        "sampling_check_max_abs_waves_per_pm": float(np.max(abs(difference_check))),
        "sampling_check_relative_L2": float(np.linalg.norm(difference_check) / np.linalg.norm(column128)),
    }


def run(output, pilot, sampling):
    scratch = HERE / "sessions"
    scratch.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="wavelength_", dir=scratch, ignore_cleanup_errors=True) as s:
        os.environ["TEMP"] = os.environ["TMP"] = s
        model = Path(s) / SOURCE.name
        shutil.copyfile(SOURCE, model)
        zos, conn, app = launch()
        try:
            system = app.PrimarySystem
            assert system.LoadFile(str(model), False)
            fields = grid()
            configure_fields(system, fields, zos)
            mechanics = Mechanics(system, zos, fields)
            materials = EndpointMaterials(system, zos, mechanics)
            mechanics.select("lambda")
            points = [(i, f["x_mm"], f["y_mm"]) for i, f in enumerate(fields, 1)]
            metadata = {
                "lambda0_um": LAMBDA0_UM, "step_pm": 1.0, "source_centre_indices": INDICES0,
                "silica_model": "n0 + Malitson(lambda)-Malitson(lambda0); wavelength parameter is the Zemax wavelength in micrometres",
                "L710_model": "Dry Edlen air at constant relative density, n_rel=1+(n_rel0-1)*(r/(1+r))/(r0/(1+r0)); r is dry ambient-air refractivity. Convert system-air wavelength to vacuum iteratively for the Edlen dispersion.",
                "temperature_C": materials.env.Temperature, "pressure_atm": materials.env.Pressure,
                "sources": SOURCES, "index_check_tolerance": 2e-12,
                "sampling": 2**(sampling+4), "check_fields": list(PILOT_FIELDS), "native_INDICES": {},
            }
            for name, sign in (("plus", 1), ("minus", -1)):
                mechanics.set_state("lambda", sign)
                metadata["native_INDICES"][name] = materials.apply(sign)
                reader = FringeReader(system, zos, mechanics.reference_cb, sampling=sampling)
                raw = reader.read(points)
                save_array(output / f"lambda.{name}.npy", raw)
                fine = FringeReader(system, zos, mechanics.reference_cb, sampling=3) if sampling != 3 else reader
                selected = [points[n-1] for n in PILOT_FIELDS]
                checked = fine.read(selected) if sampling != 3 else raw[np.array(PILOT_FIELDS)-1]
                save_array(pilot / f"lambda.{name}.npy", checked)
                print(name, metadata["native_INDICES"][name], raw.shape, flush=True)
            metadata["dn_per_pm_central"] = {
                mat: (metadata["native_INDICES"]["plus"][mat]["target"] -
                      metadata["native_INDICES"]["minus"][mat]["target"]) / 2 for mat in INDICES0}
            metadata.update(endpoint_checks(output, pilot))
            with (output / "dispersion.json").open("w", encoding="utf-8") as f:
                json.dump(metadata, f, indent=2)
                f.write("\n")
            materials.restore()
        finally:
            app.CloseApplication()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=HERE/"raw")
    parser.add_argument("--pilot", type=Path, default=HERE/"pilot128")
    parser.add_argument("--sampling", type=int, default=2)
    args = parser.parse_args()
    run(args.raw, args.pilot, args.sampling)
