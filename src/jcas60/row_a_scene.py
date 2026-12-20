"""Row A on the scenes (milestone 2, step 5; example 04 section 11).

fmcw_radar's report takes a list of targets from outside (its 0.2.40, fmcw_radar#55).  The scenes of sections 8-10
are written out as such lists -- every point a steady target where it is in the middle of the frame, with the RCS
that gives it, by the report's own R^-4, the echo this library gives it -- and the reports on them are recorded
like row A's own (``tools/upstream_report.py``; the lists are kept beside them, and a test holds each to what this
module writes).

What a report says of every target of a list: its own budget (the SNR of its cell, were it alone), where it reads
on the map, and the strongest other target's skirt in its cell -- the range and Doppler windows' envelopes within
half a bin of the offset, or the interferer's phase-noise sideband, whichever is higher -- with a flag where that
skirt is over the target itself.  What it does not say: a CA-CFAR threshold with the others in the training cells.
So this section sets this library's map of row A (:func:`jcas60.body.grid_a`: the report's own cells, windows and
padding) beside the reports on the three things they have; the thresholds of sections 8-10 (row A's own parts, the
image, the fan in its training cells) still have the closed form only, and the section says so.

Nothing of a report is recomputed: its figures are read.  This library's side is the map's: a point's value in
another's cell with the windows as they are (the walk within the frame in), and -- to compare like with like --
the same offset read as the report reads it, the windows' largest value within half a bin.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from . import body, clutter, multipath
from . import budget as B
from . import fmcw_row as A
from . import sources as S
from .physconst import C0, db

KEY = "jcas60.row_a_scene"
DIR = Path(__file__).resolve().parent / "data" / "upstream"
WINDOW, NOISE = "window", "phase noise"      # the report's two kinds of skirt


def cfg(name: str):
    return S.raw(f"{KEY}#{name}")


def table_file(name: str) -> Path:
    return DIR / f"scene_{name}.yaml"


def record_file(name: str) -> Path:
    return DIR / f"fmcw_radar_budget_scene_{name}.json"


# ----------------------------------------------------------------------------- the scenes as lists of points
def scenes(s) -> dict:
    """name -> (what it is, the points as :class:`body.Placed` on row A's frame, the primary's index).  The primary is
    the target the report's budget lines are about: the torso, the direct path, the table's target."""
    g, grid = B.geometry(s, "monostatic"), body.grid_a()
    v = s.velocity_mps.value
    person = body.place(g, body.points(str(cfg("body_instant"))), float(body.cfg("radar_height_m")))
    near = float(multipath.cfg("near_aside_m"))
    wall = multipath.paths(g, v, multipath.Layout(near, near, g.r_tx_m), multipath.wall(), *multipath.exponents())
    rm, f = clutter.room(g), clutter.fan(s)
    step = float(clutter.cfg(clutter.STEPS))
    blades = clutter.angles(f)[int(round(float(clutter.cfg("fan")["angle_deg"]) / step))]
    fan = [dataclasses.replace(p, name=f"{k * step:g} deg, {n + 1}") for k in blades for n, p in enumerate(clutter.blade(grid, g, rm, f, math.radians(k * step), multipath.exponents()))]
    return {"body": (f"section 8's person, {cfg('body_instant')}: eight points, the torso first", person, body.TORSO),
            "wall": (f"section 9's wall {near:g} m beside the line of sight: the direct path first, then the path over the wall on one leg and on both", wall, multipath.DIRECT),
            "fan": (f"section 10's fan with a blade at {float(clutter.cfg('fan')['angle_deg']):g} deg, every point at its mid-frame velocity: the table's target first, then "
                    f"{f.blades} blades of {f.points} points", [clutter.target(g, v)] + fan, 0)}


def _mid(grid: body.Grid, p: body.Placed) -> tuple:
    """(range [m], radial velocity [m/s]) of a point in the middle of the frame."""
    t = (grid.window.size - 1) / 2.0 * grid.interval_s
    return (C0 * p.delay_s + (p.path_rate_mps + p.path_accel_mps2 * t / 2.0) * t) / 2.0, (p.path_rate_mps + p.path_accel_mps2 * t) / 2.0


def targets(s, placed: list, primary: int) -> list:
    """The points as the report's targets, the primary first: range and velocity in the middle of the frame, and the
    RCS that -- by R^-4 at that range -- gives the point this library's echo for it (its weight is against the table's
    target at the table's range)."""
    grid, digits = body.grid_a(), int(cfg("decimals"))
    order = [primary] + [i for i in range(len(placed)) if i != primary]
    out = []
    for i in order:
        r, v = _mid(grid, placed[i])
        out.append({"kind": "custom", "range_m": round(r, digits), "velocity_mps": round(v, digits),
                    "rcs_dbsm": round(s.rcs_dbsm.value + db(placed[i].weight) + 4.0 * db(r / s.range_m.value), digits)})
    return out


def _entry(t: dict) -> str:
    return "{" + ", ".join(f"{k}: {t[k]}" for k in ("kind", "range_m", "velocity_mps", "rcs_dbsm")) + "}"


def table_text(s, name: str) -> str:
    """The scene's target table as the file kept for fmcw_radar's ``--targets``: a mapping with ``target`` and
    ``extra_targets``, nothing else."""
    what, placed, primary = scenes(s)[name]
    rows = targets(s, placed, primary)
    head = [f"# {what}.", "# Written by jcas60 (python tools/upstream_report.py scenes) for fmcw_radar's tools/budget_report.py --targets; not edited by hand.",
            "# Every point is a steady target where it is in the middle of row A's frame; its RCS is the one that gives it,",
            "# by R^-4 at that range, the echo jcas60 gives it (jcas60.row_a_scene)."]
    return "\n".join(head + [f"target: {_entry(rows[0])}", "extra_targets:"] + [f"  - {_entry(t)}" for t in rows[1:]]) + "\n"


def write(s) -> list:
    """Write every scene's table; the files written."""
    out = []
    for name in cfg("scenes"):
        table_file(name).write_text(table_text(s, name), encoding="utf-8")
        out.append(table_file(name))
    return out


def record(name: str) -> dict:
    return json.loads(record_file(name).read_text(encoding="utf-8"))


# ----------------------------------------------------------------------------- this library's map against the report
def _doppler(grid: body.Grid, rows: np.ndarray) -> np.ndarray:
    """The Doppler window's response that many rows off a steady point (1 at 0)."""
    m = grid.window.size
    k = np.arange(m)
    return np.abs((grid.window[None, :] * np.exp(-2j * np.pi * np.asarray(rows, dtype=float)[:, None] * k[None, :] / m)).sum(axis=1)) / grid.window.sum()


def _envelope_db(grid: body.Grid, d_rows: float, d_cells: float) -> float:
    """The offset as the report reads it: the largest value of either window within half a bin of the offset, on a grid
    of so many steps a bin; the Doppler offset on the map (modulo the frame's rows, the nearer way round)."""
    half, per = float(cfg("envelope_half_bin")), int(cfg("envelope_steps_a_bin"))
    m = grid.window.size
    d_rows = min(abs(d_rows) % m, m - abs(d_rows) % m)

    def near(x: float) -> np.ndarray:                                                   # the report's grid: whole steps from zero
        return np.arange(math.ceil((x - half) * per), math.floor((x + half) * per) + 1) / per
    return db(float(np.abs(grid.pulse(near(abs(d_cells)))).max()) ** 2) + db(float(_doppler(grid, near(d_rows)).max()) ** 2)


def compare(s, name: str) -> dict:
    """One scene: every point by this library's map of row A and by the report on the scene's table."""
    what, placed, primary = scenes(s)[name]
    rec = record(name)
    rep = rec["report"]
    order = [primary] + [i for i in range(len(placed)) if i != primary]
    pts, rows_rep = [placed[i] for i in order], rep["targets"]
    if len(rows_rep) != len(pts):
        raise ValueError(f"scene {name}: the recorded report has {len(rows_rep)} targets, the scene {len(pts)}")
    grid = body.grid_a()
    m = grid.window.size
    cell_mps = grid.wavelength_m / (2.0 * m * grid.interval_s)
    at = [body.where(grid, p) for p in pts]
    snr_one = A.rep("detection.snr_cell_db", unit="dB").value                           # row A's own: the table's target at the table's range
    # every point's power in every point's cell, the windows as they are and the walk in: (in whose cell, whose)
    here = np.array([[p.weight * abs(body.response(grid, p, [r], [c])[0, 0]) ** 2 for p in pts] for r, c in at])
    out = []
    for i, (p, q) in enumerate(zip(pts, rows_rep)):
        own = float(here[i, i])
        others = [(db(float(here[i, j]) / own), j) for j in range(len(pts)) if j != i]
        exact_db, exact_j = max(others)
        j = q["interferer"]
        row = {"name": p.name, "primary": i == 0, "weight_db": db(p.weight),
               "snr_db": snr_one + db(p.weight), "snr_report_db": q["snr_cell_db"],
               "velocity_mps": _mid(grid, p)[1], "velocity_report_mps": q["velocity_map_mps"], "folds_report": q["doppler_folds"],
               "rows_from_primary": at[0][0] - at[i][0], "rows_from_primary_report": (q["velocity_map_mps"] - rows_rep[0]["velocity_map_mps"]) / cell_mps,
               "cells_from_primary": at[i][1] - at[0][1], "cells_from_primary_report": (q["range_m"] - rows_rep[0]["range_m"]) / A.get("radar.range_res_rect_m"),
               "walk_cells_report": q["range_walk_cells"],
               "strongest_other": pts[exact_j].name, "strongest_other_index": exact_j, "strongest_other_db": exact_db, "under_another": exact_db > 0.0,
               "interferer_report": None if j is None else pts[j].name, "interferer_report_index": j, "kind_report": q["interference_kind"],
               "skirt_report_db": q["interference_dbc"], "masked_report": bool(q["masked"]),
               "same_interferer_db": None, "envelope_db": None}
        if j is not None:
            row["same_interferer_db"] = db(float(here[i, j]) / own)                     # the report's interferer, by the map as it is
            row["envelope_db"] = db(pts[j].weight / p.weight) + _envelope_db(grid, at[j][0] - at[i][0], at[j][1] - at[i][1])       # and read as the report reads it
        out.append(row)
    by_window = [r for r in out if r["kind_report"] == WINDOW]
    by_noise = [r for r in out if r["kind_report"] == NOISE]
    return {"name": name, "what": what, "file": table_file(name).name, "sha256": hashlib.sha256(table_file(name).read_bytes()).hexdigest(),
            "scene_report": rep["scene"], "sha": rec["_provenance"]["sha"], "points": out, "n": len(out),
            "snr_diff_db": max(abs(r["snr_report_db"] - r["snr_db"]) for r in out),
            "rows_diff": max(abs(r["rows_from_primary_report"] - r["rows_from_primary"]) for r in out),
            "cells_diff": max(abs(r["cells_from_primary_report"] - r["cells_from_primary"]) for r in out),
            "walk_cells_max": max(abs(r["walk_cells_report"]) for r in out),
            "folded_report": sum(r["folds_report"] != 0 for r in out), "velocity_diff_mps": max(abs(r["velocity_report_mps"] - r["velocity_mps"]) for r in out),
            "masked_report": sum(r["masked_report"] for r in out), "under_another": sum(r["under_another"] for r in out),
            "by_window": len(by_window), "by_noise": len(by_noise),
            "envelope_diff_db": max((abs(r["skirt_report_db"] - r["envelope_db"]) for r in by_window), default=None),
            "envelope_over_exact_db": [min((r["skirt_report_db"] - r["same_interferer_db"] for r in by_window), default=None),
                                       max((r["skirt_report_db"] - r["same_interferer_db"] for r in by_window), default=None)],
            "noise_db": [min((r["skirt_report_db"] + r["weight_db"] - out[r["interferer_report_index"]]["weight_db"] for r in by_noise), default=None),
                         max((r["skirt_report_db"] + r["weight_db"] - out[r["interferer_report_index"]]["weight_db"] for r in by_noise), default=None)]}


def _flat(node, at: str = "") -> dict:
    if isinstance(node, dict):
        return {k: v for name, x in node.items() for k, v in _flat(x, f"{at}.{name}" if at else str(name)).items()}
    if isinstance(node, list):
        return {k: v for n, x in enumerate(node) for k, v in _flat(x, f"{at}[{n}]").items()}
    return {at: node}


def same_first(names: list) -> list:
    """Reports whose lists start with the same target, two by two: what of a report the rest of the list moves.  The
    nodes outside the list's own (``scene``, ``targets``) that differ, and the fields of the first target's row that do."""
    reps = {n: record(n)["report"] for n in names}
    given = ("kind", "range_m", "velocity_mps", "angle_deg", "rcs_dbsm")
    out = []
    for a, x in enumerate(names):
        for y in names[a + 1:]:
            if all(reps[x]["targets"][0][k] == reps[y]["targets"][0][k] for k in given):
                fx, fy = ({k: v for k, v in _flat(reps[n]).items() if k.split(".")[0].split("[")[0] not in ("scene", "targets")} for n in (x, y))
                out.append({"scenes": [x, y], "n": [len(reps[x]["targets"]), len(reps[y]["targets"])], "values": len(fx),
                            "moved": sorted(k for k in set(fx) | set(fy) if fx.get(k) != fy.get(k)),
                            "moved_in_first_row": sorted(k for k in reps[x]["targets"][0] if reps[x]["targets"][0][k] != reps[y]["targets"][0][k]),
                            "pd_first": [reps[x]["targets"][0]["pd"], reps[y]["targets"][0]["pd"]]})
    return out


def build(s) -> dict:
    grid = body.grid_a()
    names = [str(n) for n in cfg("scenes")]
    return {"scenes": [compare(s, n) for n in names], "same_first": same_first(names), "snr_one_db": A.rep("detection.snr_cell_db", unit="dB").value,
            "velocity_cell_mps": grid.wavelength_m / (2.0 * grid.window.size * grid.interval_s), "range_cell_m": A.get("radar.range_res_rect_m"),
            "half_bin": float(cfg("envelope_half_bin"))}


# ----------------------------------------------------------------------------- the section
def _opt(x, fmt: str, unit: str = "") -> str:
    return " " * len(format(0.0, fmt) + unit) if x is None else format(x, fmt) + unit


def render(b: dict) -> list:
    L: list = []
    w = L.append
    w(f"== 11. row A on the same scenes: what its report says of a list of targets, and what it does not (fmcw_radar's tools/budget_report.py --targets; {KEY}) ==")
    w(f"  the scenes of sections 8-10 written out as lists of steady targets (each where it is in the middle of row A's frame, with the RCS that gives it, by the report's R^-4, this library's echo); "
      f"the reports on them are recorded like row A's own, at the same pin ({b['scenes'][0]['sha'][:7]})")
    w("  of every target a report says: its own cell's SNR were it alone; where it reads on the map; the strongest other target's skirt in its cell -- the two windows' largest value within "
      f"{b['half_bin']:g} of a bin of the offset, or the other's phase noise -- and 'masked' where that is over the target itself")
    w("  it does not say what the CA-CFAR's threshold is with the others in the training cells: sections 8-10's figures for row A (its own head and legs, the image, the fan) keep the closed form only")
    w(f"  this library's side is its map of row A (the report's cells: {b['velocity_cell_mps']:.3f} m/s x {b['range_cell_m'] * 100:.2f} cm; windows and padding as it says): a point's value in another's cell as the windows are, "
      "and the same offset read the report's way")
    every = int(cfg("print_every"))
    for c in b["scenes"]:
        w(f"  -- {c['what']} ({c['file']}, {c['n']} targets; the report names the file and its SHA-256 {c['scene_report']['sha256'][:12]}...) --")
        w(f"    {'point':>26s} {'echo':>10s} {'cell SNR: here':>15s} {'report':>9s} {'rows from the first':>20s} {'report':>7s} {'cells':>7s} {'report':>7s}  {'strongest other in its cell, by the report':>46s} {'masked':>7s} "
          f"{'that one, read its way':>23s} {'as the windows are':>19s} {'strongest by the map':>42s}")
        show = [r for k, r in enumerate(c["points"]) if c["n"] <= 2 * every or k % every == 0 or r["masked_report"]]
        for r in show:
            w(f"    {r['name']:>26s} {r['weight_db']:7.2f} dB {r['snr_db']:12.2f} dB {r['snr_report_db']:6.2f} dB {r['rows_from_primary']:+20.2f} {r['rows_from_primary_report']:+7.2f} {r['cells_from_primary']:+7.2f} "
              f"{r['cells_from_primary_report']:+7.2f}  {_opt(r['skirt_report_db'], '+7.2f', ' dB')} {'' if r['interferer_report'] is None else 'of ' + r['interferer_report'] + ', ' + r['kind_report']:>35s} "
              f"{'yes' if r['masked_report'] else 'no':>7s} {_opt(r['envelope_db'], '+20.2f', ' dB')} {_opt(r['same_interferer_db'], '+16.2f', ' dB')} {r['strongest_other_db']:+9.2f} dB of {r['strongest_other']:>26s}")
        if len(show) < c["n"]:
            w(f"    (every {every}th of the {c['n']} points, and every one the report flags)")
        lo, hi = c["envelope_over_exact_db"]
        w(f"    all {c['n']}: cell SNR within {c['snr_diff_db']:.3f} dB of the report's; rows within {c['rows_diff']:.3f}, cells within {c['cells_diff']:.3f} (the report's cells are this library's; it folds {c['folded_report']} of the points); "
          f"a point walks up to {c['walk_cells_max']:.2f} cells in the frame (the report says so; its SNR leaves that out)")
        w(f"    skirts: the report's strongest is a window's for {c['by_window']} points and phase noise for {c['by_noise']}; this library's windows read the report's way are within "
          f"{_opt(c['envelope_diff_db'], '.3f', ' dB').strip() or 'n/a'} of it" + ("" if lo is None else f"; read as the windows are they are {lo:.2f} .. {hi:.2f} dB lower (an envelope is never under)"))
        if c["by_noise"]:
            w(f"    where it is phase noise: {c['noise_db'][0]:.1f} .. {c['noise_db'][1]:.1f} dB against the interferer's own cell -- this library's map of row A has no phase noise: the report's alone")
        flagged = [f"{r['name']} ({r['skirt_report_db']:+.2f} dB; as the windows are {r['same_interferer_db']:+.2f})" for r in c["points"] if r["masked_report"]]
        under = [f"{r['name']} ({r['strongest_other_db']:+.2f} dB of {r['strongest_other']})" for r in c["points"] if r["under_another"]]
        w(f"    masked by the report: {c['masked_report']} of {c['n']}" + (": " + "; ".join(flagged) if flagged else ""))
        w(f"    under another point by the map as the windows are: {c['under_another']}" + (": " + "; ".join(under) if under else ""))
    for q in b["same_first"]:
        w(f"  the lists of {q['scenes'][0]} ({q['n'][0]} targets) and {q['scenes'][1]} ({q['n'][1]}) start with the same target: of the {q['values']} values of a report outside the list's own rows, "
          f"{len(q['moved'])} differ" + (" (" + ", ".join(q["moved"]) + ")" if q["moved"] else " -- its CFAR node and its detection node are the lone target's, whatever else is in the list"))
        w(f"    in the first target's own row the rest of the list moves {', '.join(q['moved_in_first_row']) or 'nothing'}; its Pd reads {q['pd_first'][0]:.4f} and {q['pd_first'][1]:.4f}")
    w("  the report's 'masked' reads envelopes: a warning that a stronger point is within a bin or two, not what the windows leave in the cell, and not a detection")
    w("  one road only, still: every threshold of row A with a scene in its training cells (sections 8-10); a second road needs fmcw_radar's time engine run on the list with its CFAR -- asked for upstream")
    return [x.rstrip() for x in L]
