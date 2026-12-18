"""Recreate the study from the supplied numerical records, with no external services."""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
STAGES = ("check_inputs", "workload", "scoring", "calibration", "simulate", "sensitivity",
          "task_distributions", "review_rate", "review_scenarios", "figures")


def verify_manifest():
    manifest = ROOT / "SHA256SUMS"
    if not manifest.is_file():
        raise ValueError("Missing release checksums")
    for line in manifest.read_text().splitlines():
        digest, name = line.split("  ", 1)
        f = ROOT / name
        if hashlib.sha256(f.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Release file changed: {name}")


def build(folder):
    work = folder / "run"
    for name in ("data", "analysis"):
        shutil.copytree(ROOT / name, work / name)
    for name in ("data/manuscript_values", "data/simulation", "figures"):
        (work / name).mkdir()
    env = dict(os.environ, MPLCONFIGDIR=str(folder / "mpl"), MPLBACKEND="Agg",
               OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", PYTHONUTF8="1")
    env.pop("PYTHONOPTIMIZE", None)
    for stage in STAGES:
        print("Running", stage, flush=True)
        subprocess.run([sys.executable, "-B", str(work / "analysis" / (stage + ".py"))],
                       cwd=work, env=env, check=True)
    result = folder / "result"
    for path in sorted((work / "data").rglob("*")):
        if not path.is_file() or (ROOT / path.relative_to(work)).exists():
            continue
        relative = path.relative_to(work / "data")
        if relative.parts[0] == "manuscript_values":
            relative = Path("tables") / path.name
        (result / relative.parent).mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, result / relative)
    shutil.copytree(work / "figures", result / "figures")
    return result


def close(a, b):
    if a == b:
        return True
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(close(x, y) for x, y in zip(a, b))
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(close(a[k], b[k]) for k in a)
    try:
        return math.isclose(float(a), float(b), rel_tol=1e-8, abs_tol=1e-9)
    except (TypeError, ValueError):
        return False


def load(path):
    if path.suffix == ".csv":
        with path.open(newline="", encoding="utf8") as f:
            return list(csv.reader(f))
    if path.suffix == ".json":
        return json.loads(path.read_text())
    if path.suffix == ".pdf":
        data = path.read_bytes()
        if not data.startswith(b"%PDF-") or not data.rstrip().endswith(b"%%EOF"):
            raise ValueError(f"Invalid PDF: {path}")
        return "PDF"  # Rendering details depend on the local fonts and platform.
    return path.read_text(encoding="utf8")


def compare(result, reference):
    def files(folder):
        return {p.relative_to(folder) for p in folder.rglob("*") if p.is_file() and not p.name.startswith(".")}
    changed = files(result) ^ files(reference)
    if changed:
        raise ValueError(f"Output list differs: {changed}")
    for name in sorted(files(reference)):
        if not close(load(result / name), load(reference / name)):
            raise ValueError(f"Output differs: {name}")
    print("Numerical checks passed. Table text matches and all five PDFs were generated.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Save the regenerated files to a new directory")
    args = parser.parse_args()
    if args.output and args.output.exists():
        parser.error("Please specify a new output directory")
    verify_manifest()
    with tempfile.TemporaryDirectory() as tmp:
        result = build(Path(tmp))
        compare(result, ROOT / "results")
        if args.output:
            shutil.copytree(result, args.output)


if __name__ == "__main__":
    main()
