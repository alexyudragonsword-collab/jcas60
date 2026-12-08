"""Row A: fmcw_radar's 60 GHz sensing radar on the table's LO, as fmcw_radar reports it.

Nothing is recomputed: every number is read out of the budget report that
``tools/upstream_report.py`` regenerated from the pinned commit for its
``configs/radar_60g_subarray_g36_x10lo.yaml`` (``data/upstream/fmcw_radar_budget.json``,
fmcw_radar#50): its radar with 10 dBi antennas, 36 dB of receive gain and the
noise figure off the receiver's figure at that gain, on mmw60_trx's x10 LO
file, which is the file every row of the table reads (``frontend.LO``).  The
two engines' difference is out of its example 00 as printed (vendored): since
0.2.39 (fmcw_radar#53) it prints a line for row A's config, read by the
config's name, beside its default config's (since 0.2.37 a 3.5 dBi element at
40 dB on its own ADPLL).  A test holds every
cell of the table's row A equal to the report, item by item.

Tags: the report's ``inputs`` carry their own (its ``config`` reads as this
table's ``assumed``: fmcw_radar's design choice); the limits of its
regulatory check are ``spec``; a design number of its config is ``assumed``;
anything its engines computed is ``derived`` on that basis.
"""
from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path

from .sources import Num
from .vendor.fmcw_radar import EXAMPLE_00

RECORD = Path(__file__).resolve().parent / "data" / "upstream" / "fmcw_radar_budget.json"


@lru_cache(maxsize=1)
def _loaded() -> dict:
    return json.loads(RECORD.read_text(encoding="utf-8"))


@lru_cache(maxsize=4)
def variant(name: str) -> dict:
    """The report of another config of the same pinned commit (``tools/upstream_report.py``'s VARIANTS: ``adpll``,
    row A's radar on its own ADPLL, and ``leakage``, row A's with the leakage model on), for the studies and for row A's
    leakage; row A itself is never read from one."""
    return json.loads(RECORD.with_name(f"fmcw_radar_budget_{name}.json").read_text(encoding="utf-8"))


def provenance() -> dict:
    return dict(_loaded()["_provenance"])


def report() -> dict:
    return _loaded()["report"]


def get(path: str):
    """A value of the report by dotted path (``radar.max_range_m``)."""
    v = report()
    for part in path.split("."):
        v = v[int(part)] if isinstance(v, list) else v[part]
    return v


def rep(path: str, tag: str = "derived", unit: str = "") -> Num:
    """A scalar of the report as a Num.  ``derived`` numbers rest on fmcw_radar's own design choices."""
    return Num(float(get(path)), tag, f"fmcw_radar report: {path}", unit, "assumed" if tag == "derived" else "")


def rep_input(name: str, unit: str = "") -> Num:
    e = get(f"inputs.{name}")
    tag = "assumed" if e["source"] == "config" else e["source"]
    return Num(float(e["value"]), tag, f"fmcw_radar report: inputs.{name}", unit, "spec" if tag == "derived" else "")


def budget_term(term: str) -> Num:
    """A row of the report's radar-equation table, by its label."""
    for row in get("budget"):
        if row["term"] == term:
            return Num(float(row["value"]), "derived", f"fmcw_radar report: budget[{term}]", row["unit"], "assumed")
    raise KeyError(term)


def governing_tier() -> dict:
    return next(t for t in get("compliance.tiers") if t["tier"] == get("compliance.governing"))


def engines_difference_db(config: str | None = None) -> Num:
    """The time engine's cell SNR minus the statistical engine's on ``config`` (row A's, the report's, by default), as
    fmcw_radar's example 00 prints it.  Since 0.2.39 (fmcw_radar#53) it prints a line per bundled config after its default
    config's; the line is found by the config's name, never by its place.  ``config="default"`` reads the default
    config's line, the one without a name."""
    text = EXAMPLE_00.read_text(encoding="utf-8")
    config = config or provenance()["config"]
    pattern = (r"^\s+measured cell SNR ([-\d.]+) dB vs statistical ([-\d.]+) dB expected on the grid.*?difference ([-+\d.]+) dB$"
               if config == "default" else
               rf"^\s+{re.escape(config)}: measured cell SNR ([-\d.]+) dB vs statistical ([-\d.]+) dB expected on the grid.*?difference ([-+\d.]+) dB$")
    m = re.search(pattern, text, flags=re.M)
    if not m:
        raise ValueError(f"fmcw_radar's example 00 prints no two engines' difference for {config} in the form read here")
    what = "its default config" if config == "default" else config
    return Num(float(m.group(3)), "derived", f"fmcw_radar examples/expected/00_single_target_rd_map.txt ({what}): time engine - statistical engine",
               "dB", "assumed")
