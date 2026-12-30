"""Run the whole analysis from the tables in data/ and compare it with the paper.

usage: python run_all.py        (about one minute)
"""

import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

# several scripts run at once, so each may use only one thread for linear algebra
for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "1")

HERE = Path(__file__).resolve().parent
FIRST = [
    "01_main_model",
    "02_other_explanations",
    "03_timing",
    "04_station_records",
    "05_own_baseline",
    "06_station_pairs",
    "07_distance",
    "09_earlier_temperatures",
]
THEN = ["08_size_and_heat_budget", "11_other_figures"]  # use results of the first group


def run(name):
    start = time.time()
    p = subprocess.run([sys.executable, "-B", f"analysis/{name}.py"], cwd=HERE, capture_output=True, text=True)
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results" / f"{name}.txt").write_text(p.stdout)
    print(f"{name}: {'done' if p.returncode == 0 else 'FAILED'} in {time.time() - start:.0f} s", flush=True)
    if p.returncode:
        print(p.stderr)
    return p.returncode


for group in (FIRST, THEN):
    with ThreadPoolExecutor(3) as pool:
        if any(pool.map(run, group)):
            sys.exit("A script failed; see the message above.")
sys.exit(subprocess.run([sys.executable, "-B", "check_against_paper.py"], cwd=HERE).returncode)
