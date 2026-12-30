"""Collects results so that check_against_paper.py can compare them with the paper."""

import pandas as pd

from .paths import RESULTS


class Report:
    def __init__(self, name):
        self.name, self.rows = name, []

    def add(self, key, value, se=None, lo=None, hi=None, n=None, stations=None):
        self.rows.append(dict(key=key, value=value, se=se, lo=lo, hi=hi, n=n, stations=stations))
        t = f"{key:58s}{value:10.3f}"
        t += f" +- {se:.3f}" if se is not None else ""
        t += f" [{lo:.3f}, {hi:.3f}]" if lo is not None else ""
        t += f"  n={n}" if n is not None else ""
        t += f", {stations} stations" if stations is not None else ""
        print(t, flush=True)

    def fit(self, key, f, i=0, scale=1.0):
        lo, hi = f.ci(i)
        self.add(key, scale * f.b[i], abs(scale) * f.se[i], scale * lo, scale * hi, f.n, f.stations)

    def save(self):
        RESULTS.mkdir(exist_ok=True)
        pd.DataFrame(self.rows).to_csv(RESULTS / f"{self.name}.csv", index=False)
