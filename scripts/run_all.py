"""Run numbered portfolio scripts in isolation with interactive plots disabled."""
import argparse
import os
from pathlib import Path
import runpy
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
PROJECTS = ("Advertising", "Auto-MPG", "Cardiovascular-Disease", "Census", "Credit-Data", "Titanic")


def run_script(path):
    os.environ["MPLBACKEND"] = "Agg"
    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    import matplotlib.pyplot as plt
    from plotly.basedatatypes import BaseFigure

    plt.show = lambda *args, **kwargs: plt.close("all")
    BaseFigure.show = lambda *args, **kwargs: None
    sys.path.insert(0, str(path.parent))
    sys.argv = [str(path)]
    runpy.run_path(str(path), run_name="__main__")


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--script":
        run_script(Path(sys.argv[2]).resolve())
    else:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("project", nargs="?", choices=PROJECTS)
        args = parser.parse_args()
        failures = []
        for project in (args.project,) if args.project else PROJECTS:
            for script in sorted((ROOT / project).glob("[0-9]*.py")):
                print(f"Running {project}/{script.name}", flush=True)
                try:
                    subprocess.run(
                        [sys.executable, str(__file__), "--script", str(script)],
                        cwd=ROOT, check=True, timeout=300,
                        env={**os.environ, "OMP_NUM_THREADS": "2",
                             "OPENBLAS_NUM_THREADS": "2", "MKL_NUM_THREADS": "2"},
                    )
                except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
                    failures.append(f"{project}/{script.name}")
        if failures:
            raise SystemExit("Failed: " + ", ".join(failures))
        print("All selected scripts completed.")
