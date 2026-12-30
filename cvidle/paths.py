"""Folder locations, all relative to the repository."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
MAPS = DATA / "idle_maps"
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
YEARS = list(range(2008, 2025))
