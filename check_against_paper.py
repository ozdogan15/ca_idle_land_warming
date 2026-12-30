"""Compare the results with every number listed in paper_numbers.txt.

A number passes if it rounds to the printed value; one unit in the last printed digit is
allowed for rounding of values that fall close to a half. Lines that begin with ~ depend on
random draws (resampled intervals, shuffled p-values) and may differ by two units.
"""

import re
import sys

import pandas as pd

from cvidle.paths import RESULTS, ROOT

tables = {}
for f in RESULTS.glob("[0-9][0-9]_*.csv"):
    tables[f.name[:2]] = pd.read_csv(f).set_index("key")
wind = pd.read_csv(RESULTS / "daily_wind_test.csv").set_index("test")
tables["wind"] = wind.rename(columns={"slope": "value"})

NUMBER = r"-?\d+\.?\d*"
exact = near = 0
wrong = []
for line in (ROOT / "paper_numbers.txt").read_text().splitlines():
    if not line.strip() or line.startswith("#"):
        continue
    allowed = 2.0 if line.startswith("~") else 1.0
    where, source, printed, *factor = [x.strip() for x in line.lstrip("~ ").split("|")]
    table, key = [x.strip() for x in source.split(" : ")]
    factor = float(factor[0]) if factor else 1.0
    row = tables[table].loc[key]
    names = ["value"] + (["se"] if "±" in printed else []) + (["lo", "hi"] if "[" in printed else [])
    values = re.findall(NUMBER, printed)
    assert len(names) == len(values), line
    worst = 0
    for name, text in zip(names, values):
        unit = 10.0 ** -(len(text.split(".")[1]) if "." in text else 0)
        worst = max(worst, abs(factor * row[name] - float(text)) / unit)
    exact += worst <= 0.5 + 1e-6
    near += 0.5 + 1e-6 < worst <= allowed
    if worst > allowed:
        found = ", ".join(f"{factor * row[n]:.4g}" for n in names)
        wrong.append(f"  {where}: paper {printed}; code gives {found}")
    elif worst > 0.5 + 1e-6 and "-v" in sys.argv:
        print(f"  rounding: {where}: paper {printed}; code gives", ", ".join(f"{factor * row[n]:.5g}" for n in names))
print(
    f"{exact} entries match as printed, {near} within the allowance for rounding or random draws, {len(wrong)} differ"
)
print("\n".join(wrong))
sys.exit(len(wrong) > 0)
