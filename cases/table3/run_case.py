"""Run the current Table 3 offline MC benchmark on the frozen 500 assemblies."""
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main(args):
    if args[:1] == ["legacy-v1"]:
        # Explicit reproduction of the historical synthetic scenario.
        return subprocess.call([sys.executable, "-B", str(HERE/"v1"/"run_case.py"), *args[1:]])
    if args[:1] == ["select"]:
        # Selection uses a design panel; keep the 500 confirmation units out of that stage.
        return subprocess.call([sys.executable, "-B", str(HERE.parents[1]/"reference"/"search.py"), *args])
    from evaluate_frames import main as evaluate
    replay = not args or args[0] == "replay"
    if args[:1] in (["replay"], ["evaluate"]):
        args = args[1:]
    # v2 MC is linear; keep the original replay flag as a compatible spelling.
    args = [arg for arg in args if arg != "--linear-only"]
    if replay and "--verify" not in args:
        args.append("--verify")
    return evaluate(args)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
