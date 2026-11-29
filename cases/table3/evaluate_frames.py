"""Evaluate the default or a supplied fixed mount under Table 3 offline protocol v2."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent


def lens_ids(group):
    if not isinstance(group, list):
        raise ValueError("Each mount group must be an array of lens IDs")
    ids = []
    for lens in group:
        if isinstance(lens, str) and lens.startswith("L") and lens[1:].isdecimal():
            lens = int(lens[1:])
        if type(lens) is not int or not 1 <= lens <= 25:
            raise ValueError(f"Invalid Table 3 lens ID: {lens!r}")
        ids.append(lens)
    return ids


def main(args=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE/"run"/"offline-v2")
    parser.add_argument("--z", nargs="+", type=int, help="Axial lens IDs")
    parser.add_argument("--xy", nargs="+", type=int, help="XY mount IDs (independent X and Y travel)")
    parser.add_argument("--mount", type=Path, help="JSON with z/xy, lenses.z/xy, or offline_z/offline_xy")
    parser.add_argument("--verify", action="store_true", help="Compare against the released v2 reference mount")
    opt = parser.parse_args(args)
    z, xy = opt.z, opt.xy
    if opt.mount is not None:
        if z is not None or xy is not None:
            parser.error("Pass either --mount or both --z and --xy")
        raw = json.loads(opt.mount.read_text(encoding="utf-8-sig"))
        entry = raw.get("lenses", raw.get("winner", raw.get("mount", raw)))
        try:
            z = lens_ids(entry.get("z", entry.get("offline_z")))
            xy = lens_ids(entry.get("xy", entry.get("offline_xy")))
        except (AttributeError, ValueError) as err:
            parser.error(str(err))
    if (z is None) != (xy is None):
        parser.error("Supply both --z and --xy")
    cmd = [sys.executable, "-B", str(HERE/"offline_v2"/"evaluate.py"), "--out", str(opt.out)]
    if z is not None:
        cmd += ["--z", *map(str,z), "--xy", *map(str,xy)]
    if opt.verify:
        cmd.append("--verify")
    return subprocess.call(cmd)


if __name__ == "__main__":
    raise SystemExit(main())
