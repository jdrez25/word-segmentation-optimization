"""Rebuild the study from the original local inputs, then verify the results."""

import argparse
import hashlib
import json
import subprocess
import sys
from importlib.util import find_spec
from pathlib import Path

from verify import verify


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path, help="Directory containing en/ and de/")
    parser.add_argument("--out", type=Path, default=Path("rerun"))
    args = parser.parse_args()
    if not __debug__:
        parser.error("Run without -O to keep checks enabled.")
    if find_spec("numpy") is None:
        parser.error("The shuffle controls require NumPy. See README.md.")
    here = Path(__file__).resolve().parent
    saved = json.loads((here / "results/fixed_budget.json").read_text(encoding="utf-8"))
    for code, name in [("en", "English"), ("de", "German")]:
        path = args.raw / code / f"{name}-syl.txt"
        if not path.is_file():
            parser.error(f"Missing {code}/{path.name}.")
        if hashlib.sha256(path.read_bytes()).hexdigest() != saved[name]["sha256"]:
            parser.error(f"{path.name} differs from the study input.")
    if args.out.exists():
        parser.error("Choose a new output directory to preserve previous runs.")
    args.out.mkdir(parents=True)

    def run(script, *options):
        subprocess.run([sys.executable, "-B", here / script, args.raw, *options], check=True)

    fixed = args.out / "fixed_budget.json"
    run("fixed_budget.py", "--output", fixed)
    run("diagnose.py", "--check", fixed, "--out", args.out / "diagnostics")
    run("unseen.py", "--check", fixed, "--output", args.out / "unseen.json")
    run("segment.py", "--out", args.out / "order")
    verify(args.out)


if __name__ == "__main__":
    main()
