#!/usr/bin/env python3
"""Example 04 section 12 at other step counts and wall distances.

Section 12 slides the grid in 4 steps a side (16 places) and, at 0.5 m, in 8
(64 places).  What the wall costs with the target anywhere in its cell moves
with that step count on row A, so the conclusion page gives a range; this is
where the ends of the range come from.  It is not part of the example: at 32
steps a side the two rows take about six minutes.

    python tools/in_cell_steps.py 4 8 16             # the wall 0.5 m aside, 16 / 64 / 256 places, both rows
    python tools/in_cell_steps.py --aside 0.3 8 16   # another wall distance
    python tools/in_cell_steps.py --count 16         # the second road as well, where every place gets its trials
    python tools/in_cell_steps.py --count --tag 56 101 102 103 104 105 106 107 108 109 -- 4   # the count on ten seeds: its real spread

Everything is jcas60.in_cell's own: the paths, the phases turning together,
the sums (``sweep``) and the count (``counted``).  The one thing done here is
how the count's places are taken as one: each place weighs the same, as the
sums have it.  (The section pools the trials, which is the same thing while
every place has as many -- 1089 to 1092 at 16 places -- and is not at 256,
where a place has 31 to 95.)
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

TAG = 56            # the seed tag of this tool's counts: not one of the section's


def along(steps: int) -> list:
    """``steps`` places a side, the unslid grid among them when ``steps`` is even (as section 12's own steps are)."""
    return [k / steps - 0.5 for k in range(steps)]


def _equal(run: dict) -> tuple:
    """A count's places taken as one, each weighing the same -> (Pd at each level, one sigma at each level)."""
    n = len(run["trials"])
    got, sig = [], []
    for hits in run["hits"]:
        p = [h / t for h, t in zip(hits, run["trials"])]
        got.append(sum(p) / n)
        sig.append(math.sqrt(sum(x * (1.0 - x) / t for x, t in zip(p, run["trials"]))) / n)
    return got, sig


def figures(aside_m: float, steps: int, count: bool = False, tag: int = TAG) -> list:
    """Both rows, the wall ``aside_m`` aside, the grid slid in ``steps`` steps a side, the paths' phases turning
    together -> one dict a row: what Pd needs more than the lone target by the sums, and by the count if asked
    (``tag``: which noise maps and phases the count has)."""
    from jcas60 import config
    from jcas60 import in_cell as IC
    from jcas60 import table as T
    s = config.setup()
    pfa, pd = T.row_a()["pfa"].value, s.pd.value
    turn = {IC.TOGETHER: IC.turns()[IC.TOGETHER]}
    step = float(IC.cfg("bracket_db"))
    out = []
    for n_row, (name, grid, stats, guard, train, as_map) in enumerate(IC.maps(s, pfa)):
        pts = as_map(IC.wall_paths(s, aside_m))
        sw = IC.sweep(grid, stats, guard, train, pts, turn, along(steps), pd)
        q = sw[IC.TOGETHER]
        row = {"row": name, "aside_m": aside_m, "steps": steps, "places": steps * steps, "alone_db": q["any"]["alone_db"], "with_db": q["any"]["with_db"],
               "more_db": q["any"]["more_db"], "never": q["never"], "span_db": q["span_db"], "straddle_db": q["straddle_db"], "counted": None}
        if count and q["any"]["with_db"] is not None:
            runs = [(label, n, True, [level - step, level, level + step]) for label, n, level in (("alone", 1, q["any"]["alone_db"]), (IC.TOGETHER, len(pts), q["any"]["with_db"]))]
            need = {}
            for run in IC.counted(grid, guard, train, pfa, IC.noise(s, name), pts, sw["along"], sw["_cells"], runs, (n_row, tag)):
                got, sig = _equal(run)
                need[run["label"]] = {**IC._crossing(run["levels_db"], got, pd, sig[1]), "pd_at_the_sums_level": got[1], "trials_a_place": [min(run["trials"]), max(run["trials"])]}
            a, w = need["alone"], need[IC.TOGETHER]
            row["counted"] = {"alone_db": a["counted_db"], "with_db": w["counted_db"], "more_db": w["counted_db"] - a["counted_db"], "more_sigma_db": math.hypot(a["sigma_db"], w["sigma_db"]),
                              "pd_at_the_sums_level": w["pd_at_the_sums_level"], "trials_a_place": w["trials_a_place"], "inside": bool(a["inside"] and w["inside"])}
        out.append(row)
    return out


def line(r: dict) -> str:
    text = (f"  row {r['row']}  wall {r['aside_m']:.2f} m  {r['places']:5d} places ({r['steps']} a side)  sums: the wall {r['more_db']:+.2f} dB"
            f" (the lone target at {r['alone_db']:.2f} dB, {r['straddle_db']:+.2f} over on a cell; place by place {r['span_db'][0]:+.2f} .. {r['span_db'][1]:+.2f} dB, never at {r['never']})")
    c = r["counted"]
    if c is not None:
        text += (f"; counted: the wall {c['more_db']:+.2f} dB (+-{c['more_sigma_db']:.2f}; the lone target at {c['alone_db']:.2f} dB;"
                 f" {c['trials_a_place'][0]} .. {c['trials_a_place'][1]} times a place{'' if c['inside'] else '; past the three levels counted'})")
    return text


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("steps", type=int, nargs="+", help="steps a side (section 12 has 4, and 8 at 0.5 m)")
    ap.add_argument("--aside", type=float, default=None, help="the wall's distance from the line of sight, m (default: section 12's)")
    ap.add_argument("--count", action="store_true", help="the second road as well (refused where a place would get no trial)")
    ap.add_argument("--tag", type=int, nargs="+", default=[TAG], help="the count's seed tags; more than one: the count on each and their mean and spread")
    a = ap.parse_args(argv)
    from jcas60 import multipath
    aside = float(multipath.cfg("near_aside_m")) if a.aside is None else a.aside
    print("the wall's cost with the target anywhere in its cell, the paths' phases turning together (example 04 section 12's reading at other step counts)")
    for steps in a.steps:
        every = [figures(aside, steps, a.count, tag) for tag in (a.tag if a.count else a.tag[:1])]
        for rows in every:
            for r in rows:
                print(line(r), flush=True)
        if len(every) > 1:
            for k, r in enumerate(every[0]):
                got = [rows[k]["counted"]["more_db"] for rows in every]
                mean = sum(got) / len(got)
                sd = math.sqrt(sum((x - mean) ** 2 for x in got) / (len(got) - 1))
                print(f"    row {r['row']}: the wall by the count on {len(got)} seeds {mean:+.2f} dB (one seed's spread {sd:.2f}, the mean's {sd / math.sqrt(len(got)):.2f}); the sums {r['more_db']:+.2f} dB", flush=True)
        b, r_a = every[0]
        print(f"    A needs {abs(b['more_db'] - r_a['more_db']):.2f} dB {'less' if b['more_db'] >= r_a['more_db'] else 'more'} than B by the sums"
              + ("" if b["counted"] is None or r_a["counted"] is None else
                 f", {abs(b['counted']['more_db'] - r_a['counted']['more_db']):.2f} dB {'less' if b['counted']['more_db'] >= r_a['counted']['more_db'] else 'more'} by the count"
                 f" (+-{math.hypot(b['counted']['more_sigma_db'], r_a['counted']['more_sigma_db']):.2f})"), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
