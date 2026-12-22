"""Row A on the scenes (milestone 2, step 5; example 04 section 11).

fmcw_radar's report takes a list of targets from outside (its 0.2.40, fmcw_radar#55), and since 0.2.41 every target
of the list moves during the frame: its ``range_m`` is where it is at the first chirp.  The scenes of sections 8-10
are written out as such lists -- every point a target of one velocity, the one it has in the middle of the frame,
starting where that puts it at the first chirp, with the RCS that gives it, by the report's own R^-4, the echo this
library gives it -- and so are the fast targets of section 2; the reports on them are recorded like row A's own
(``tools/upstream_report.py``; the lists are kept beside them, and a test holds each to what this module writes).

What a report says of every target of a list: its own budget (the SNR of its cell, were it alone and at rest);
where its peak reads on the map (the mid-frame range plus the Doppler's share of the beat frequency, ``v f_end /
S``: the range-Doppler coupling of a chirp) and what walking through range cells takes from that peak; and the
strongest other target's skirt at its place -- that target's own response as it moves, the largest value within
half a bin either way, or its phase-noise sideband, whichever is higher -- with a flag where that skirt is over the
target itself.  What it does not say: a CA-CFAR threshold with the others in the training cells.  So this section
sets this library's map of row A (:func:`jcas60.body.grid_a`: the report's own cells, windows and padding) beside
the reports on the things they have; the thresholds of sections 8-10 (row A's own parts, the image, the fan in its
training cells) still have the closed form only, and the section says so.

Nothing of a report is recomputed: its figures are read.  This library's side is the map's: a point's value at
another's place with the windows as they are (the walk within the frame in), and -- to compare like with like --
the same response put at the report's places and read as the report reads it.  This library's map of row A has no
coupling term (a chirp's range window sits at that chirp's delay, whatever the Doppler): the section measures what
that leaves, and does not put it in.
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
FAST = "jcas60.scene"                        # section 2's velocities are that key's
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
    fast = [dataclasses.replace(clutter.target(g, float(u)), name=f"{float(u):g} m/s") for u in S.raw(f"{FAST}#fast_velocities_mps")]
    return {"body": (f"section 8's person, {cfg('body_instant')}: eight points, the torso first", person, body.TORSO),
            "wall": (f"section 9's wall {near:g} m beside the line of sight: the direct path first, then the path over the wall on one leg and on both", wall, multipath.DIRECT),
            "fan": (f"section 10's fan with a blade at {float(clutter.cfg('fan')['angle_deg']):g} deg, every point at its mid-frame velocity: the table's target first, then "
                    f"{f.blades} blades of {f.points} points", [clutter.target(g, v)] + fan, 0),
            "fast": ("section 2's fast targets, each where the table's target is at the first chirp: the table's target first", [clutter.target(g, v)] + fast, 0)}


def _mid(grid: body.Grid, p: body.Placed) -> tuple:
    """(range [m], radial velocity [m/s]) of a point in the middle of the frame."""
    t = (grid.window.size - 1) / 2.0 * grid.interval_s
    return (C0 * p.delay_s + (p.path_rate_mps + p.path_accel_mps2 * t / 2.0) * t) / 2.0, (p.path_rate_mps + p.path_accel_mps2 * t) / 2.0


def steady(grid: body.Grid, p: body.Placed) -> body.Placed:
    """The point as the report can take it: of one velocity, the one it has in the middle of the frame, and there at
    that moment.  A point whose rate does not change is itself."""
    if not p.path_accel_mps2:
        return p
    r, v = _mid(grid, p)
    t = (grid.window.size - 1) / 2.0 * grid.interval_s
    return dataclasses.replace(p, delay_s=2.0 * (r - v * t) / C0, path_rate_mps=2.0 * v, path_accel_mps2=0.0)


def targets(s, placed: list, primary: int) -> list:
    """The points as the report's targets, the primary first: the range at the frame's first chirp and the velocity
    (the report moves a target from the one at the other), and the RCS that -- by R^-4 at that range, which is where
    the report takes it -- gives the point this library's echo for it (its weight is against the table's target at the
    table's range)."""
    grid, digits = body.grid_a(), int(cfg("decimals"))
    order = [primary] + [i for i in range(len(placed)) if i != primary]
    out = []
    for i in order:
        c = steady(grid, placed[i])
        r = C0 * c.delay_s / 2.0
        out.append({"kind": "custom", "range_m": round(r, digits), "velocity_mps": round(c.path_rate_mps / 2.0, digits),
                    "rcs_dbsm": round(s.rcs_dbsm.value + db(c.weight) + 4.0 * db(r / s.range_m.value), digits)})
    return out


def _entry(t: dict) -> str:
    return "{" + ", ".join(f"{k}: {t[k]}" for k in ("kind", "range_m", "velocity_mps", "rcs_dbsm")) + "}"


def table_text(s, name: str) -> str:
    """The scene's target table as the file kept for fmcw_radar's ``--targets``: a mapping with ``target`` and
    ``extra_targets``, nothing else."""
    what, placed, primary = scenes(s)[name]
    rows = targets(s, placed, primary)
    head = [f"# {what}.", "# Written by jcas60 (python tools/upstream_report.py scenes) for fmcw_radar's tools/budget_report.py --targets; not edited by hand.",
            "# Every point has the velocity it has in the middle of row A's frame and starts where that puts it at the first chirp",
            "# (fmcw_radar 0.2.41 moves a target during the frame); its RCS is the one that gives it, by R^-4 at that range,",
            "# the echo jcas60 gives it (jcas60.row_a_scene)."]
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
def _box() -> np.ndarray:
    """The report's neighbourhood of a place: so many steps a bin, half a bin either way."""
    half, per = float(cfg("envelope_half_bin")), int(cfg("envelope_steps_a_bin"))
    return np.arange(-int(round(half * per)), int(round(half * per)) + 1) / per


def _vertex(y) -> tuple:
    """The top of the parabola through three equally spaced values and its offset from the middle one, in steps."""
    den = y[0] - 2.0 * y[1] + y[2]
    if den >= 0.0:
        return float(y[1]), 0.0
    off = 0.5 * (y[0] - y[2]) / den
    return float(y[1] - (y[0] - y[2]) * off / 4.0), float(off)


def peak(grid: body.Grid, c: body.Placed) -> tuple:
    """(power, range cell) of a steady point's peak on this library's map, a unit point at rest on a cell reading 1:
    the highest value along range on its Doppler row, searched a cell either side of its mid-frame place."""
    per = int(cfg("envelope_steps_a_bin"))
    row, cell = body.where(grid, c)
    cells = cell + np.arange(-per, per + 1) / per
    y = 20.0 * np.log10(np.abs(body.response(grid, c, [row], cells)[0]))
    n = int(np.argmax(y))
    top, off = _vertex(y[n - 1:n + 2]) if 0 < n < y.size - 1 else (float(y[n]), 0.0)
    return min(10.0 ** (top / 10.0), 1.0), float(cells[n] + off / per)                  # a point at rest on a cell is the most there is


def coupling_m_per_mps() -> float:
    """What the Doppler adds to a chirp's beat frequency, as range: ``f_end / S`` metres for every m/s, by the report's
    own figures (the sweep's end, because the delay goes on growing during the chirp)."""
    g = A.get
    return (g("radar.center_ghz") + g("radar.sweep_ghz") / 2.0) * 1e9 / (g("radar.slope_mhz_per_us") * 1e12)


def coupled(grid: body.Grid, p: body.Placed) -> body.Placed:
    """The point where a chirp's beat frequency puts it: further by the Doppler's share, ``v f_end / S``, at the
    velocity it has in the middle of the frame."""
    return dataclasses.replace(p, delay_s=p.delay_s + 2.0 * _mid(grid, p)[1] * coupling_m_per_mps() / C0)


def with_the_coupling(s) -> dict:
    """What the term this library's map of row A leaves out would move of sections 8-10's figures for row A: their own
    closed forms run twice, on the points as the map has them and with every point's delay further by ``v f_end / S``.
    The first of each pair is the section's own figure (a test holds it to that); nothing is put into the map."""
    from . import table as T
    g, grid, pd = B.geometry(s, "monostatic"), body.grid_a(), s.pd.value
    stats, guard, train = body.cfar_a(T.row_a()["pfa"].value)
    both = (("as the map is", lambda p: p), ("with the coupling", lambda p: coupled(grid, p)))

    def pick(d: dict) -> dict:
        return {k: d[k] for k in ("threshold_up_db", "more_db")}
    person = []
    for name in (str(cfg("body_instant")),):                                            # the instant the table is of; a detection takes 13 s
        placed = body.place(g, body.points(name), float(body.cfg("radar_height_m")))
        person.append({"instant": name, "rows": [pick(body.detection(grid, stats, guard, train, [f(p) for p in placed], body.phases(len(placed)), pd, per_draw=True)) for _, f in both]})
    near = float(multipath.cfg("near_aside_m"))
    paths = multipath.paths(g, s.velocity_mps.value, multipath.Layout(near, near, g.r_tx_m), multipath.wall(), *multipath.exponents())
    wall = {"aside_m": near, "rows": [pick(multipath.on_grid(grid, stats, guard, train, [f(p) for p in paths], multipath.turns(), pd, image=False)["target"]) for _, f in both],
            "velocities_mps": [p.path_rate_mps / 2.0 for p in paths]}
    rm, f_, ex = clutter.room(g), clutter.fan(s), multipath.exponents()
    offsets = sorted({0.0, *(float(x) for x in clutter.cfg("rcs_offsets_db"))})
    snr = A.rep("detection.snr_cell_db", unit="dB").value
    fan = []
    for _, f in both:
        win = clutter.window(grid, guard, train, f(clutter.target(g, s.velocity_mps.value)), rm, f_)
        d, one = clutter.draws(win, clutter.Blades(win, g, rm, f_, ex, f), clutter.angles(f_), offsets, 0), clutter.alone(win, stats, pd)
        fan.append([{k: q[k] for k in ("offset_db", "more_db", "pd_here")} for q in (clutter.beside(d, o, stats, pd, one, snr) for o in offsets)])
    return {"labels": [label for label, _ in both], "person": person, "wall": wall, "fan": [{"offset_db": a["offset_db"], "rows": [{"more_db": q["more_db"], "pd_here": q["pd_here"]} for q in (a, b)]} for a, b in zip(*fan)],
            "fan_rcs_dbsm": s.rcs_dbsm.value + clutter.fan(s).over_target_db}


def _wrap(x: float, m: int) -> float:
    """A difference of Doppler rows on the map: the nearer way round."""
    return float((x + m / 2.0) % m - m / 2.0)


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
    n = len(pts)
    cell_m = A.get("radar.range_res_rect_m")
    cell_mps = grid.wavelength_m / (2.0 * m * grid.interval_s)
    couple = coupling_m_per_mps() / cell_m                                              # cells for every m/s
    at = [body.where(grid, p) for p in pts]
    snr_one = A.rep("detection.snr_cell_db", unit="dB").value                           # row A's own: the table's target at the table's range
    # (1) the map as this library has it: every point's power in every point's mid-frame cell, the windows as they are,
    # the walk and a changing rate in: (in whose cell, whose)
    here = np.array([[p.weight * abs(body.response(grid, p, [r], [c])[0, 0]) ** 2 for p in pts] for r, c in at])
    # (2) the points as the report takes them -- one velocity each -- on the same map: where each one peaks and how high
    still = [steady(grid, p) for p in pts]
    tops = [peak(grid, c) for c in still]
    own = np.array([c.weight * top for c, (top, _) in zip(still, tops)])                # every point's own peak, the walk in
    place = np.array([q["range_map_m"] for q in rows_rep]) / cell_m                     # where the report reads each one, in cells
    # ... and every point's value at every other's place as the report has the places: its own peak moved to where
    # the report reads it, the victim's row its own
    there = np.array([[still[j].weight * abs(body.response(grid, still[j], [at[i][0]], [tops[j][1] + place[i] - place[j]])[0, 0]) ** 2 for j in range(n)] for i in range(n)])
    box = _box()
    out = []
    for i, (p, q) in enumerate(zip(pts, rows_rep)):
        others = [(db(float(here[i, j]) / float(here[i, i])), j) for j in range(n) if j != i]
        exact_db, exact_j = max(others)
        others_there = [(db(float(there[i, j]) / float(own[i])), j) for j in range(n) if j != i]
        there_db, there_j = max(others_there)
        j = q["interferer"]
        v = still[i].path_rate_mps / 2.0
        loss = db(1.0 / tops[i][0])
        row = {"name": p.name, "primary": i == 0, "weight_db": db(p.weight), "velocity_mps": v,
               "snr_db": snr_one + db(p.weight), "snr_report_db": q["snr_cell_db"],
               "velocity_map_mps": v - q["doppler_folds"] * 2.0 * A.get("radar.max_velocity_mps"), "velocity_report_mps": q["velocity_map_mps"], "folds_report": q["doppler_folds"],
               "rows_from_primary": _wrap(at[0][0] - at[i][0], m), "rows_from_primary_report": (q["velocity_map_mps"] - rows_rep[0]["velocity_map_mps"]) / cell_mps,
               "cells_from_primary": tops[i][1] - tops[0][1], "cells_from_primary_report": float(place[i] - place[0]),
               "place_off_cells": float(place[i]) - tops[i][1], "coupling_cells": v * couple,
               "walk_cells_report": q["range_walk_cells"], "walk_loss_db": loss, "walk_loss_report_db": q["range_walk_loss_db"],
               "own_loss_db": -db(float(here[i, i]) / p.weight),                        # as this library has the point (a changing rate in), at its mid-frame place
               "snr_moving_db": snr_one + db(p.weight) - loss, "snr_moving_report_db": q["snr_cell_moving_db"], "pd_moving_report": q["pd_moving"],
               "strongest_other": pts[exact_j].name, "strongest_other_index": exact_j, "strongest_other_db": exact_db, "under_another": exact_db > 0.0,
               "strongest_there": pts[there_j].name, "strongest_there_db": there_db, "under_another_there": there_db > 0.0,
               "interferer_report": None if j is None else pts[j].name, "interferer_report_index": j, "kind_report": q["interference_kind"],
               "skirt_report_db": q["interference_dbc"], "masked_report": bool(q["masked"]),
               "same_interferer_db": None, "same_interferer_there_db": None, "envelope_db": None}
        if j is not None:
            row["same_interferer_db"] = db(float(here[i, j]) / float(here[i, i]))       # the report's interferer, by the map as this library has it
            row["same_interferer_there_db"] = db(float(there[i, j]) / float(own[i]))    # the same, the places the report's
            near = np.abs(body.response(grid, still[j], at[i][0] + box, tops[j][1] + place[i] - place[j] + box)) ** 2
            row["envelope_db"] = db(still[j].weight * float(near.max()) / float(own[i]))   # and read as the report reads it
        out.append(row)
    by_window = [r for r in out if r["kind_report"] == WINDOW]
    by_noise = [r for r in out if r["kind_report"] == NOISE]
    left = [r["place_off_cells"] - r["coupling_cells"] for r in out]
    half = [tops[i][1] - body.where(grid, c)[1] - c.path_rate_mps / 2.0 * grid.interval_s / 2.0 / cell_m for i, c in enumerate(still)]
    worst = max(by_window, key=lambda r: abs(r["skirt_report_db"] - r["envelope_db"]), default=None)

    def span(f, rows=None) -> list:
        vals = [f(r) for r in (by_window if rows is None else rows)]
        return [min(vals, default=None), max(vals, default=None)]
    return {"name": name, "what": what, "file": table_file(name).name, "sha256": hashlib.sha256(table_file(name).read_bytes()).hexdigest(),
            "scene_report": rep["scene"], "sha": rec["_provenance"]["sha"], "points": out, "n": len(out),
            "snr_diff_db": max(abs(r["snr_report_db"] - r["snr_db"]) for r in out),
            "snr_moving_diff_db": max(abs(r["snr_moving_report_db"] - r["snr_moving_db"]) for r in out),
            "rows_diff": max(abs(_wrap(r["rows_from_primary_report"] - r["rows_from_primary"], m)) for r in out),
            "cells_diff": max(abs(r["cells_from_primary_report"] - r["cells_from_primary"] - (r["coupling_cells"] - out[0]["coupling_cells"])) for r in out),
            "place_off_cells": [min(r["place_off_cells"] for r in out), max(r["place_off_cells"] for r in out)],
            "place_left_cells": float(max(abs(x) for x in left)), "peak_past_where_cells": float(max(abs(x) for x in half)),
            "walk_cells_max": max(abs(r["walk_cells_report"]) for r in out),
            "walk_loss_report_db": max(r["walk_loss_report_db"] for r in out), "walk_loss_diff_db": max(abs(r["walk_loss_report_db"] - r["walk_loss_db"]) for r in out),
            "own_loss_db": max(r["own_loss_db"] for r in out), "changing_rate": sum(bool(p.path_accel_mps2) for p in pts),
            "folded_report": sum(r["folds_report"] != 0 for r in out), "velocity_diff_mps": max(abs(r["velocity_report_mps"] - r["velocity_map_mps"]) for r in out),
            "masked_report": sum(r["masked_report"] for r in out), "under_another": sum(r["under_another"] for r in out),
            "under_another_there": sum(r["under_another_there"] for r in out),
            "by_window": len(by_window), "by_noise": len(by_noise),
            "envelope_diff_db": max((abs(r["skirt_report_db"] - r["envelope_db"]) for r in by_window), default=None),
            "envelope_diff_at": None if worst is None else {"name": worst["name"], "interferer": worst["interferer_report"], "report_db": worst["skirt_report_db"], "here_db": worst["envelope_db"],
                                                            "inside_a_chirp_m": abs(out[worst["interferer_report_index"]]["velocity_mps"]) * A.get("radar.chirp_us") / 1e6},
            "envelope_over_exact_db": span(lambda r: r["skirt_report_db"] - r["same_interferer_there_db"]),
            "coupling_moves_db": span(lambda r: r["same_interferer_there_db"] - r["same_interferer_db"]),
            "noise_db": span(lambda r: r["skirt_report_db"] + r["weight_db"] - out[r["interferer_report_index"]]["weight_db"], by_noise)}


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
            "half_bin": float(cfg("envelope_half_bin")), "pd": s.pd.value, "half_interval_s": grid.interval_s / 2.0, "coupling_m_per_mps": coupling_m_per_mps(), "max_velocity_mps": A.get("radar.max_velocity_mps"),
            "coupling": with_the_coupling(s),
            "own": {k: A.get(k) for k in ("target.range_m", "target.velocity_mps", "target.range_map_m", "detection.range_walk_loss_db", "detection.snr_cell_moving_db")}}


# ----------------------------------------------------------------------------- the section
def _opt(x, fmt: str, unit: str = "") -> str:
    return " " * len(format(0.0, fmt) + unit) if x is None else format(x, fmt) + unit


def render(b: dict, row_b: dict | None = None) -> list:
    """``row_b``: section 2's rows of row B by velocity (the walk in chips and what it costs), set beside row A's."""
    L: list = []
    w = L.append
    cell = b["range_cell_m"]
    w(f"== 11. row A on the same scenes: what its report says of a list of targets, and what it does not (fmcw_radar's tools/budget_report.py --targets; {KEY}) ==")
    w(f"  the scenes of sections 8-10 and the fast targets of section 2 written out as lists of targets (each with its mid-frame velocity, starting where that puts it at the first chirp, with the RCS that gives it, "
      f"by the report's R^-4, this library's echo); the reports on them are recorded like row A's own, at the same pin ({b['scenes'][0]['sha'][:7]})")
    w("  of every target a report says: its own cell's SNR were it alone and at rest; where its peak reads and what its walk through range cells takes from it; the strongest other target's skirt at its place -- "
      f"that target's own response as it moves, the largest value within {b['half_bin']:g} of a bin either way, or its phase noise -- and 'masked' where that is over the target itself")
    w("  it does not say what the CA-CFAR's threshold is with the others in the training cells: sections 8-10's figures for row A (its own head and legs, the image, the fan) keep the closed form only")
    w(f"  this library's side is its map of row A (the report's cells: {b['velocity_cell_mps']:.3f} m/s x {cell * 100:.2f} cm; windows and padding as it says): a point's value at another's place as the windows are, "
      "and the same response put at the report's places and read the report's way")
    w(f"  the report reads a moving target's peak beyond its mid-frame range by the Doppler's share of the beat, v f_end / S: {b['coupling_m_per_mps'] * 1e3:.2f} mm = {b['coupling_m_per_mps'] / cell:.4f} cells for every m/s "
      f"(its own target, {b['own']['target.velocity_mps']:g} m/s from {b['own']['target.range_m']:g} m: {b['own']['target.range_map_m']:.4f} m). This library's map of row A does not have that term: 'left' below is what remains once it is taken off")
    w(f"  'the middle of the frame' is the Doppler window's centre, chirp m/2: this library's peaks sit there too, half a chirp interval's walk ({b['half_interval_s'] * 1e3:.2f} mm for every m/s) past the place its map gives a point "
      f"(the middle of the first and last chirps' starts; body.where) -- within {max(c['peak_past_where_cells'] for c in b['scenes']):.4f} cells for all {sum(c['n'] for c in b['scenes'])} points")
    every = int(cfg("print_every"))
    for c in b["scenes"]:
        w(f"  -- {c['what']} ({c['file']}, {c['n']} targets; the report names the file and its SHA-256 {c['scene_report']['sha256'][:12]}...) --")
        w(f"    {'point':>26s} {'echo':>10s} {'cell SNR: here':>15s} {'report':>9s} {'rows from the first':>20s} {'report':>7s} {'cells':>7s} {'report':>7s} {'walk loss':>10s} {'report':>8s}  "
          f"{'strongest other at its place, by the report':>47s} {'masked':>7s} {'that one, read its way':>23s} {'its value there':>16s} {'by the map as it is':>20s} {'strongest by the map as it is':>42s}")
        show = [r for k, r in enumerate(c["points"]) if c["n"] <= 2 * every or k % every == 0 or r["masked_report"]]
        for r in show:
            w(f"    {r['name']:>26s} {r['weight_db']:7.2f} dB {r['snr_db']:12.2f} dB {r['snr_report_db']:6.2f} dB {r['rows_from_primary']:+20.2f} {r['rows_from_primary_report']:+7.2f} {r['cells_from_primary']:+7.2f} "
              f"{r['cells_from_primary_report']:+7.2f} {r['walk_loss_db']:7.2f} dB {r['walk_loss_report_db']:5.2f} dB  {_opt(r['skirt_report_db'], '+7.2f', ' dB')} "
              f"{'' if r['interferer_report'] is None else 'of ' + r['interferer_report'] + ', ' + r['kind_report']:>36s} "
              f"{'yes' if r['masked_report'] else 'no':>7s} {_opt(r['envelope_db'], '+20.2f', ' dB')} {_opt(r['same_interferer_there_db'], '+13.2f', ' dB')} {_opt(r['same_interferer_db'], '+17.2f', ' dB')} "
              f"{r['strongest_other_db']:+9.2f} dB of {r['strongest_other']:>26s}")
        if len(show) < c["n"]:
            w(f"    (every {every}th of the {c['n']} points, and every one the report flags)")
        lo, hi = c["envelope_over_exact_db"]
        w(f"    all {c['n']}: cell SNR within {c['snr_diff_db']:.3f} dB of the report's, and with the walk in within {c['snr_moving_diff_db']:.3f} dB; rows within {c['rows_diff']:.3f} (it folds {c['folded_report']} of the points)")
        w(f"    places: the report reads the points {c['place_off_cells'][0]:+.3f} .. {c['place_off_cells'][1]:+.3f} cells from where this library's map has their peaks; with v f_end / S taken off, {c['place_left_cells']:.3f} cells are left; "
          f"from the first point, cells within {c['cells_diff']:.3f} once it is")
        w(f"    the walk: a point walks up to {c['walk_cells_max']:.2f} cells in the frame and loses up to {c['walk_loss_report_db']:.2f} dB by the report; this library's map gives the same within {c['walk_loss_diff_db']:.3f} dB"
          + ("" if not c["changing_rate"] else f" for a point of one velocity -- {c['changing_rate']} of these change theirs within the frame, and as this library has them they lose up to {c['own_loss_db']:.2f} dB at their mid-frame place"))
        w(f"    skirts: the report's strongest is a moving response's for {c['by_window']} points and phase noise for {c['by_noise']}; this library's response at the report's places, read the report's way, is within "
          f"{_opt(c['envelope_diff_db'], '.3f', ' dB').strip() or 'n/a'} of it" + ("" if lo is None else f"; its value there is {lo:.2f} .. {hi:.2f} dB lower (the largest within half a bin is never under)"))
        q = c["envelope_diff_at"]
        if q is not None:
            w(f"      the largest difference: {q['interferer']} at the place of {q['name']}, {q['report_db']:+.2f} dB by the report and {q['here_db']:+.2f} dB here "
              f"(the report's sum moves a target inside a chirp as well, this library's map from chirp to chirp only: that interferer moves {q['inside_a_chirp_m'] * 1e3:.2f} mm inside one)")
        if c["coupling_moves_db"][0] is not None:
            w(f"    the places: by the map as this library has it (no coupling; a changing rate in) the same interferers read {c['coupling_moves_db'][0]:+.2f} .. {c['coupling_moves_db'][1]:+.2f} dB from their value at the report's places")
        if c["by_noise"]:
            w(f"    where it is phase noise: {c['noise_db'][0]:.1f} .. {c['noise_db'][1]:.1f} dB against the interferer's own cell -- this library's map of row A has no phase noise: the report's alone")
        flagged = [f"{r['name']} ({r['skirt_report_db']:+.2f} dB; its value there {r['same_interferer_there_db']:+.2f}, by the map as it is {r['same_interferer_db']:+.2f})" for r in c["points"] if r["masked_report"]]
        there = [f"{r['name']} ({r['strongest_there_db']:+.2f} dB of {r['strongest_there']})" for r in c["points"] if r["under_another_there"]]
        under = [f"{r['name']} ({r['strongest_other_db']:+.2f} dB of {r['strongest_other']})" for r in c["points"] if r["under_another"]]
        w(f"    masked by the report: {c['masked_report']} of {c['n']}" + (": " + "; ".join(flagged) if flagged else ""))
        w(f"    under another point's value at the report's places: {c['under_another_there']}" + (": " + "; ".join(there) if there else ""))
        w(f"    under another point by the map as this library has it: {c['under_another']}" + (": " + "; ".join(under) if under else ""))
    fast = next((c for c in b["scenes"] if c["name"] == "fast"), None)
    if fast is not None:
        w(f"  -- the walk of a fast target, row A beside row B (a target that starts at the table's range; row A's velocity folds {2.0 * b['max_velocity_mps']:.2f} m/s apart) --")
        w(f"    {'velocity':>10s} {'row A reads':>14s} {'folds':>6s} {'peak beyond mid-frame':>22s} {'walks':>12s} {'loses: report':>14s} {'this map':>9s} {'cell SNR with the walk':>23s} {'Pd':>7s}"
          + ("" if row_b is None else f"   {'row B walks':>14s} {'loses':>9s} {'row A loses more':>17s}"))
        for r in fast["points"]:
            q = None if row_b is None else row_b.get(round(r["velocity_mps"], int(cfg("decimals"))))
            w(f"    {r['velocity_mps']:6.2f} m/s {r['velocity_report_mps']:+10.2f} m/s {r['folds_report']:+6d} {r['coupling_cells'] * cell * 100:9.2f} cm = {r['coupling_cells']:4.2f} cells {r['walk_cells_report']:6.2f} cells "
              f"{r['walk_loss_report_db']:11.2f} dB {r['walk_loss_db']:6.2f} dB {r['snr_moving_report_db']:20.2f} dB {r['pd_moving_report']:7.4f}"
              + ("" if q is None else f"   {q['walk_chips']:8.2f} chips {-q['walk_db']:6.2f} dB {r['walk_loss_report_db'] + q['walk_db']:+14.2f} dB"))
        w(f"    row A's cell is {cell * 100:.2f} cm, so the same velocity walks it through more cells than row B's chip; and its peak reads beyond where the target is in the middle of the frame, which a row of packets does not do"
          + ("" if row_b is None else " (row B: section 2's 'the walk in range', closed form)"))
        w("    two roads for row A's walk: the report's (its statistical engine's own sum, the delay moving inside a chirp too) and this library's map (each chirp's range window at that chirp's delay)")
    k = b["coupling"]

    def pair(rows, key, fmt=".2f", unit=" dB"):
        return " -> ".join("never" if r[key] is None else format(r[key], fmt) for r in rows) + unit

    def more(rows):
        return "it never gets there, either way" if all(r["more_db"] is None for r in rows) else f"it needs {pair(rows, 'more_db')} more"
    w("  -- what the term the map leaves out would move of sections 8-10's figures for row A (their own closed forms, run again with every point's delay further by v f_end / S) --")
    for q in k["person"]:
        w(f"    the person, {q['instant']}: the threshold up {pair(q['rows'], 'threshold_up_db')}, Pd {b['pd']:g} needs {pair(q['rows'], 'more_db')} more")
    q = k["wall"]
    w(f"    the wall {q['aside_m']:g} m beside the line of sight: the threshold up {pair(q['rows'], 'threshold_up_db')}, needs {pair(q['rows'], 'more_db')} more "
      f"(the three paths move at {min(q['velocities_mps']):.2f} .. {max(q['velocities_mps']):.2f} m/s: the term moves them together)")
    w("    the fan beside the target: " + "; ".join(f"at {k['fan_rcs_dbsm'] + q['offset_db']:g} dBsm {more(q['rows'])}" + ("" if all(r["pd_here"] > 1.0 - 1e-3 for r in q["rows"]) else f" (Pd at the table's range {pair(q['rows'], 'pd_here', '.3f', '')})")
                                                    for q in k["fan"]))
    w("    the first of each pair is the section's own figure; the term is not put into the map")
    for q in b["same_first"]:
        w(f"  the lists of {q['scenes'][0]} ({q['n'][0]} targets) and {q['scenes'][1]} ({q['n'][1]}) start with the same target: of the {q['values']} values of a report outside the list's own rows, "
          f"{len(q['moved'])} differ" + (" (" + ", ".join(q["moved"]) + ")" if q["moved"] else " -- its CFAR node and its detection node are the lone target's, whatever else is in the list"))
        w(f"    in the first target's own row the rest of the list moves {', '.join(q['moved_in_first_row']) or 'nothing'}; its Pd reads {q['pd_first'][0]:.4f} and {q['pd_first'][1]:.4f}")
    w("  the report's 'masked' reads the largest value within half a bin: a warning that a stronger point is within a bin or two, not what is left at the target's place, and not a detection")
    w("  one road only, still: every threshold of row A with a scene in its training cells (sections 8-10); a second road needs fmcw_radar's time engine run on the list with its CFAR -- asked for upstream")
    return [x.rstrip() for x in L]
