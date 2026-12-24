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
target itself.  Since 0.2.42 (fmcw_radar#58) it also says what the map's CA-CFAR makes of every target with the
whole list on the map: each one read at its own strongest cell of the grid as it is, the others' responses summed
in that cell and in its training cells -- at any carrier phase (so many sets of a fixed sequence, each other target's
phase its own) and at the phases the list's ranges give.  So this section sets this library's map of row A
(:func:`jcas60.body.grid_a`: the report's own cells, windows and padding) beside the reports on the things they
have, the CA-CFAR among them: the same sums made on this library's map and read the report's way, and from there,
step by step, to the figures sections 8-10 give for row A -- which put the target on a cell, weigh the person
against the whole RCS, turn the wall's paths together, and take the fan over a whole turn.  fmcw_radar's own count
of its closed form (frames of the list plus noise through its processing and its CFAR) is not in a report: it is
run at the same pin and recorded beside them (``tools/upstream_report.py``).

Nothing of a report is recomputed: its figures are read.  This library's side is the map's: a point's value at
another's place with the windows as they are (the walk within the frame in), and -- to compare like with like --
the same response put at the report's places and read as the report reads it.  This library's map of row A has no
coupling term (a chirp's range window sits at that chirp's delay, whatever the Doppler): the section measures what
that leaves, and does not put it in (the CA-CFAR's sums are made with every point moved by it, to read like with
like; the map itself is as it was).  The map leaves the carrier phase at the frame's start out, so the report's
figures at the phases the list's ranges give have no counterpart here: they are printed as the report's.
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
from .physconst import C0, db, undb
from .vendor.fmcw_radar.processing import cfarstats as _cfarstats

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


def counted_file(name: str) -> Path:
    return DIR / f"fmcw_radar_counted_scene_{name}.json"


def stronger() -> dict:
    """name -> dB: the fan's list written again with the fan that much stronger (the CA-CFAR's part reads them)."""
    return {f"fan{float(o):g}": float(o) for o in cfg("stronger_fans_db")}


def names() -> list:
    """Every list that is written out and reported on: the scenes, then the stronger fans."""
    return [str(n) for n in cfg("scenes")] + list(stronger())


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
    out = {"body": (f"section 8's person, {cfg('body_instant')}: eight points, the torso first", person, body.TORSO),
           "wall": (f"section 9's wall {near:g} m beside the line of sight: the direct path first, then the path over the wall on one leg and on both", wall, multipath.DIRECT),
           "fan": (f"section 10's fan with a blade at {float(clutter.cfg('fan')['angle_deg']):g} deg, every point at its mid-frame velocity: the table's target first, then "
                   f"{f.blades} blades of {f.points} points", [clutter.target(g, v)] + fan, 0),
           "fast": ("section 2's fast targets, each where the table's target is at the first chirp: the table's target first", [clutter.target(g, v)] + fast, 0)}
    what, pts, _ = out["fan"]
    for name, o in stronger().items():
        out[name] = (f"{what}; the fan {o:g} dB stronger", [pts[0]] + [dataclasses.replace(p, weight=p.weight * undb(o)) for p in pts[1:]], 0)
    return out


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
    for name in names():
        table_file(name).write_text(table_text(s, name), encoding="utf-8")
        out.append(table_file(name))
    return out


def record(name: str) -> dict:
    return json.loads(record_file(name).read_text(encoding="utf-8"))


def counted(name: str) -> dict:
    return json.loads(counted_file(name).read_text(encoding="utf-8"))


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
        person.append({"instant": name, "rows": [pick(body.detection(grid, stats, guard, train, [f(p) for p in placed], body.phases(len(placed)), pd)) for _, f in both]})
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
        d, one = clutter.draws(win, stats, clutter.Blades(win, g, rm, f_, ex, f), clutter.angles(f_), offsets, 0), clutter.alone(win, stats, pd)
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


# ----------------------------------------------------------------------------- the report's CA-CFAR on a list
CFAR = ("snr_db", "snr_pd90_alone_db", "snr_pd90_scene_db", "scene_loss_db", "pd_scene", "pd_scene_limit", "cell_others_dbc", "training_own_dbc", "training_others_dbc",
        "snr_pd90_scene_geometric_db", "scene_loss_geometric_db", "pd_scene_geometric_limit", "threshold_rise_db", "phase_draws")
PARTS = (("others_cell_dbc", "cell_others_dbc"), ("own_ring_dbc", "training_own_dbc"), ("others_ring_dbc", "training_others_dbc"))


def any_phase(n: int, own: int, draws: int) -> np.ndarray:
    """(draws, points) turns: the report's carrier-phase sets -- point ``own`` at zero, every other one along its own
    equidistributed sequence ``frac((k + 1/2) sqrt(p_j))``, ``p_j`` the j-th prime.  The rule is fmcw_radar's
    (``processing/scenecfar.py``, which is not vendored); it is written again here to read like with like."""
    primes, k = [], 2
    while len(primes) < n:
        if all(k % q for q in primes if q * q <= k):
            primes.append(k)
        k += 1
    turn = np.exp(2j * np.pi * np.mod((np.arange(draws)[:, None] + 0.5) * np.sqrt(np.array(primes, dtype=float))[None, :], 1.0))
    turn[:, own] = 1.0
    return turn


def shortest_sets() -> int:
    """How many of those sets the recorded reports begin with: the fewest any row of any list has.  Since fmcw_radar
    0.2.44 a row's sequence is carried on (four times as long each time) while a probability the row quotes has a
    sampling error above the report's target, so a list's rows no longer have one length; each row's own is its
    ``phase_draws``.  What this library works out beside a report's row takes that row's length; what it works out on
    its own (other places in the cell, other angles of the fan, the longer sequence) takes this one."""
    return min(int(q["cfar"]["phase_draws"]) for name in names() for q in record(name)["report"]["targets"])


def _order(placed: list, primary: int) -> list:
    return [primary] + [i for i in range(len(placed)) if i != primary]


def listed(s, name: str) -> list:
    """The list's points as this library has them, the primary first."""
    _, placed, primary = scenes(s)[name]
    return [placed[i] for i in _order(placed, primary)]


def as_reported(grid: body.Grid, pts: list) -> list:
    """The points as the report has them: of one velocity each, where a chirp's beat frequency puts them."""
    return [coupled(grid, steady(grid, p)) for p in pts]


def fields(grid: body.Grid, guard: int, train: int, pts: list, which, slide: tuple | None = None, where: list | None = None) -> list:
    """For every point of ``which``: (sources,) and (sources, training cells) complex -- every point's response in that
    point's cell and in its training cells, in the amplitude the point has standing on a cell.  The cell is the
    strongest of the point's own response on the map's cells (the padding in): the report's rule.  The training
    cells' values are turned as the row's decision form reads them (:func:`jcas60.body.turned`: their powers are
    what they were).

    ``slide`` (Doppler rows, padded range cells): the grid slid until the first point's place is that far from a cell
    (None: the grid as it is).  ``where``: a list that is handed every point's cell, as (rows, padded cells) from the
    cell the first point's place is counted from."""
    m, pad, h = grid.window.size, grid.pad, guard + train
    mask = _cfarstats.training_mask(guard, train)
    turned = body.turned(grid, mask)
    at = [body.where(grid, p) for p in pts]
    row0, k0 = (0.0, 0.0) if slide is None else ((at[0][0] - slide[0]) % 1.0, (at[0][1] * pad - slide[1]) % 1.0)
    lo, hi = int(math.floor(min(c for _, c in at) * pad)) - h - 2, int(math.ceil(max(c for _, c in at) * pad)) + h + 2
    rows, cells = row0 + np.arange(m), (np.arange(lo, hi + 1) + k0) / pad
    amp = body.responses(grid, pts, rows, cells)                                        # (points, rows, cells)
    out = []
    for i in which:
        own = np.abs(amp[i]) ** 2
        r, c = (int(x) for x in np.unravel_index(int(np.argmax(own)), own.shape))
        if not h <= c < cells.size - h:
            raise ValueError(f"point {i}: its strongest cell is at the edge of the cells looked at")
        patch = amp[:, (r + np.arange(-h, h + 1)) % m][:, :, c - h:c + h + 1] / math.sqrt(pts[i].weight)
        out.append((patch[:, h, h], patch[:, mask] * turned[None, :]))
        if where is not None:
            base = (0.0, 0.0) if slide is None else slide                               # the cell the first point is that far from (none: the one nearest it)
            where.append(((r - int(round(at[0][0] - base[0] - row0)) + m // 2) % m - m // 2, c - (int(round(at[0][1] * pad - base[1] - k0)) - lo)))
    return out


def sums(f0: np.ndarray, ftr: np.ndarray, i: int, turn: np.ndarray, stats: dict) -> dict:
    """Point ``i`` among the others at the carrier phases ``turn`` (draws, points): its own cell and its own skirts'
    mean in the training cells; the others' power sums in both; and, draw by draw, the summed field's power in the
    cell, its mean over the training cells, and the four numbers of that field the CA-CFAR's decision needs
    (``stats["form"]``; ``own_coords``: the point's own field alone).  All against the point standing on a cell."""
    form = stats["form"]
    total = turn @ np.column_stack([f0, ftr])                                            # (draws, 1 + training cells)
    return {"own": float(abs(f0[i]) ** 2), "own_ring": float(np.mean(np.abs(ftr[i]) ** 2)), "own_coords": form.coords(np.concatenate([f0[i:i + 1], ftr[i]])[None, :]),
            "others_cell": float(np.sum(np.abs(np.delete(f0, i)) ** 2)), "others_ring": float(np.sum(np.mean(np.abs(np.delete(ftr, i, axis=0)) ** 2, axis=1))),
            "cell": np.abs(total[:, 0]) ** 2, "ring": np.mean(np.abs(total[:, 1:]) ** 2, axis=1), "coords": form.coords(total)}


def pooled(parts: list) -> dict:
    """Several sets of draws of the same point taken as one (the fan over its angles)."""
    return {**parts[0], **{k: np.concatenate([q[k] for q in parts]) for k in ("cell", "ring", "coords")},
            "others_cell": float(np.mean([q["others_cell"] for q in parts])), "others_ring": float(np.mean([q["others_ring"] for q in parts]))}


def over(q: dict, stats: dict) -> float:
    """The ceiling no SNR lifts: the share of the draws at which, with no noise at all, the cell is over its threshold."""
    return float(np.mean(q["cell"] > stats["threshold_factor"] * q["ring"]))


def _pd(coords: np.ndarray, stats: dict, level_db: float) -> float:
    """The CA-CFAR's decision over the draws (``budget.cfar_pd_fields``), every echo that far over the noise."""
    return float(B.cfar_pd_fields(coords, stats, undb(level_db)).mean())


def _level(coords: np.ndarray, ceiling: float, stats: dict, pd: float) -> float | None:
    """How far over the noise [dB] a point standing on a cell has to be for ``pd``, every echo rising with it; None when
    no level gets there (``ceiling``, :func:`over`: with the noise gone a draw's cell is over its threshold or it is
    not).  The search climbs in steps from below, as the report's does: the first level that gets there."""
    if ceiling < pd:
        return None
    lo = -20.0
    for hi in (20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0):
        if _pd(coords, stats, hi) >= pd:
            break
        lo = hi
    else:
        return None
    for _ in range(30):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if _pd(coords, stats, mid) < pd else (lo, mid)
    return 0.5 * (lo + hi)


def pd_at(q: dict, stats: dict, snr_db: float, alone: bool = False) -> float:
    """The detection probability with the point's own cell reading ``snr_db`` alone (``alone``: the others left out)."""
    return _pd(q["own_coords"] if alone else q["coords"], stats, snr_db - db(q["own"]))


def figures(q: dict, stats: dict, pd: float, needs: bool = True) -> dict:
    """The report's figures of a point from its sums: the SNR its own cell reads alone when ``pd`` is reached, alone
    and among the others; the difference; the ceiling no SNR lifts; the three parts against its standing peak."""
    out = {"grid_loss_db": -db(q["own"]), "own_ring_dbc": db(q["own_ring"]),
           "others_cell_dbc": db(q["others_cell"]) if q["others_cell"] > 0.0 else None, "others_ring_dbc": db(q["others_ring"]) if q["others_ring"] > 0.0 else None,
           "limit": over(q, stats), "alone_db": None, "scene_db": None, "more_db": None}
    if needs:
        alone = _level(q["own_coords"], 1.0, stats, pd)
        scene = _level(q["coords"], out["limit"], stats, pd)
        out.update(alone_db=alone + db(q["own"]), scene_db=None if scene is None else scene + db(q["own"]), more_db=None if scene is None else scene - alone)
    return out


def cfar_scene(s, name: str, stats: dict, guard: int, train: int) -> dict:
    """One list under the map's CA-CFAR: the report's ``cfar`` of every target, and the same sums on this library's map
    read the same way (the points of one velocity each and moved by the coupling, the grid as it is, each point at its
    own strongest cell, each point at as many of the report's phase sets as its row of the report has).  The needs are
    worked out for the first point only."""
    grid, pd = body.grid_a(), s.pd.value
    raw = listed(s, name)
    pts, rep = as_reported(grid, raw), record(name)["report"]["targets"]
    if len(rep) != len(pts) or any(q.get("cfar") is None for q in rep):
        raise ValueError(f"scene {name}: the recorded report has no CA-CFAR figures for every one of its {len(pts)} targets")
    n, floor = len(pts), float(cfg("cfar_floor_dbc"))
    draws, longer = int(rep[0]["cfar"]["phase_draws"]), shortest_sets() * int(cfg("cfar_more_sets"))
    longer = max(longer, draws)                                                         # never shorter than the row's own
    at = body.where(grid, pts[0])
    out = []
    for i, ((f0, ftr), q) in enumerate(zip(fields(grid, guard, train, pts, range(n)), rep)):
        c = q["cfar"]
        x = sums(f0, ftr, i, any_phase(n, i, int(c["phase_draws"])), stats)
        row = {"name": raw[i].name, **figures(x, stats, pd, needs=i == 0), "report": {k: c[k] for k in CFAR}, "grid_loss_report_db": q["grid_loss_db"], "masked_report": bool(q["masked"])}
        if i == 0:
            row["pd_at_reports_alone"] = pd_at(x, stats, c["snr_pd90_alone_db"], alone=True)
            row["pd_at_reports_scene"] = None if c["snr_pd90_scene_db"] is None else pd_at(x, stats, c["snr_pd90_scene_db"])
            row["pd_table"] = pd_at(x, stats, c["snr_db"])
            more = sums(f0, ftr, i, any_phase(n, i, longer), stats)                            # the same sequence, carried on
            row["limit_more_sets"] = figures(more, stats, pd, needs=False)["limit"]
            row["pd_table_more_sets"] = pd_at(more, stats, c["snr_db"])
        out.append(row)
    count = None
    if name in [str(x) for x in cfg("counted")]:
        count = counts(name)
        for q in count["runs"]:                                                         # this library's sums at the count's SNRs, the longer sequence
            q["here"] = pd_at(more, stats, q["snr_db"], alone=q["alone"])
            q["sigmas_here"] = _sigmas(q["pd"], q["here"], q["trials"])
        count["worst_sigmas_here"] = max(abs(q["sigmas_here"]) for q in count["runs"])
    compared = [(k, r) for r in out for k, kr in PARTS if r["report"][kr] is not None and r["report"][kr] > floor and r[k] is not None]
    return {"name": name, "n": n, "draws": draws, "more_sets": longer, "points": out, "counted": count,
            "off_a_cell": [float((at[0] + 0.5) % 1.0 - 0.5), float((at[1] * grid.pad + 0.5) % 1.0 - 0.5)],
            "parts_diff_db": {k: max((abs(r[k] - r["report"][kr]) for r in out if r["report"][kr] is not None and r["report"][kr] > floor and r[k] is not None), default=None) for k, kr in PARTS},
            "parts_compared": len(compared), "grid_loss_diff_db": max(abs(r["grid_loss_db"] - r["grid_loss_report_db"]) for r in out),
            "limit_diff": max(abs(r["limit"] - r["report"]["pd_scene_limit"]) for r in out),
            "reach": sum(r["limit"] >= pd for r in out), "reach_report": sum(r["report"]["pd_scene_limit"] >= pd for r in out),
            "reach_given_report": sum(r["report"]["pd_scene_geometric_limit"] >= pd for r in out)}


def _step(what: str, f: dict | None = None, more_db: float | None = None, pd: float | None = None, limit: float | None = None) -> dict:
    f = f or {}
    return {"what": what, "more_db": f.get("more_db", more_db), "pd": pd, "limit": f.get("limit", limit)}


def ledger_person(s, stats: dict, guard: int, train: int, section: list, c: dict) -> list:
    """From section 8's figure for row A to the report's, a step at a time (``section``: its closed form as the map is
    and with the coupling; ``c``: the list read the report's way)."""
    grid, pd = body.grid_a(), s.pd.value
    _, placed, primary = scenes(s)["body"]
    raw = listed(s, "body")
    w, n = db(raw[0].weight), len(raw)
    f0, ftr = fields(grid, guard, train, as_reported(grid, raw), [0], (0.0, 0.0))[0]
    own = body.phases(n)[:, _order(placed, primary)]
    first, off = c["points"][0], c["off_a_cell"]
    return [_step("section 8's figure: over one point of the whole RCS on a cell", more_db=section[0]["more_db"]),
            _step(f"over the torso alone on a cell, which holds {-w:.2f} dB less than the whole RCS", more_db=section[0]["more_db"] + w),
            _step("with the coupling term (the section's closed form run again)", more_db=section[1]["more_db"] + w),
            _step("this section's sums on that basis: every point of one velocity, the torso on a cell, the section's phase draws", figures(sums(f0, ftr, 0, own, stats), stats, pd)),
            _step(f"the report's {c['draws']} phase sets in the place of the section's {own.shape[0]} random draws", figures(sums(f0, ftr, 0, any_phase(n, 0, c["draws"]), stats), stats, pd)),
            _step(f"the grid as it is: the torso {off[0]:+.2f} rows and {off[1]:+.2f} padded cells from a cell, read at its strongest cell", first),
            _step("the report", more_db=first["report"]["scene_loss_db"], limit=first["report"]["pd_scene_limit"])]


def ledger_wall(s, stats: dict, guard: int, train: int, section: list, c: dict) -> list:
    """From section 9's figure for row A to the report's (the direct path is the table's target: no change of units)."""
    grid, pd = body.grid_a(), s.pd.value
    _, placed, primary = scenes(s)["wall"]
    raw = listed(s, "wall")
    n = len(raw)
    f0, ftr = fields(grid, guard, train, as_reported(grid, raw), [0], (0.0, 0.0))[0]
    locked = multipath.turns()[:, _order(placed, primary)]
    first, off = c["points"][0], c["off_a_cell"]
    return [_step("section 9's figure: the target on a cell, the three paths' phases turning together (one phase, taken 1, 0 and 2 times)", more_db=section[0]["more_db"] + db(raw[0].weight)),
            _step("with the coupling term (the section's closed form run again)", more_db=section[1]["more_db"] + db(raw[0].weight)),
            _step("this section's sums on that basis: the target on a cell, the section's turning phases", figures(sums(f0, ftr, 0, locked, stats), stats, pd)),
            _step(f"each path's phase its own (the report's {c['draws']} sets): a list of targets does not say the image's phase follows the target's", figures(sums(f0, ftr, 0, any_phase(n, 0, c["draws"]), stats), stats, pd)),
            _step(f"the grid as it is: the target {off[0]:+.2f} rows and {off[1]:+.2f} padded cells from a cell, read at its strongest cell", first),
            _step("the report", more_db=first["report"]["scene_loss_db"], limit=first["report"]["pd_scene_limit"])]


def ledger_fan(s, stats: dict, guard: int, train: int, section: list, lists: dict) -> list:
    """From section 10's figures for row A to the reports', the fan as the choice has it and stronger: one ledger for
    every strength (``section``: the section's rows by offset, as the map is and with the coupling)."""
    g, grid, pd = B.geometry(s, "monostatic"), body.grid_a(), s.pd.value
    rm, f, ex = clutter.room(g), clutter.fan(s), multipath.exponents()
    step = float(clutter.cfg(clutter.STEPS))
    target = clutter.target(g, s.velocity_mps.value)
    every = clutter.angles(f)
    at = int(round(float(clutter.cfg("fan")["angle_deg"]) / step))
    draws = shortest_sets()
    parts = []
    for blades in every:                                                                # every place the fan may be in: the target on a cell, the fan as the choice has it
        pts = as_reported(grid, [target] + [p for k in blades for p in clutter.blade(grid, g, rm, f, math.radians(k * step), ex)])
        parts.append(fields(grid, guard, train, pts, [0], (0.0, 0.0))[0])
    turn = any_phase(parts[0][0].size, 0, draws)
    snr = A.rep("detection.snr_cell_db", unit="dB").value
    out = []
    for name, o in (("fan", 0.0), *stronger().items()):
        up = math.sqrt(undb(o))
        each = [sums(np.concatenate([f0[:1], up * f0[1:]]), np.concatenate([ftr[:1], up * ftr[1:]]), 0, turn, stats) for f0, ftr in parts]
        sec = next(q for q in section if q["offset_db"] == o)["rows"]
        c = lists[name]
        first = c["points"][0]
        out.append({"name": name, "offset_db": o, "angles": len(every), "steps": [
            _step("section 10's figure: the target on a cell, the blades turning within the frame, every angle of a turn, its own random phase draws", more_db=sec[0]["more_db"], pd=sec[0]["pd_here"]),
            _step("with the coupling term (the section's closed form run again)", more_db=sec[1]["more_db"], pd=sec[1]["pd_here"]),
            _step(f"this section's sums: every angle a list of points of one velocity each, {draws} of the report's phase sets at each", figures(pooled(each), stats, pd), pd=pd_at(pooled(each), stats, snr)),
            _step(f"the one angle the list is of ({at * step:g} deg)", figures(each[at], stats, pd), pd=pd_at(each[at], stats, snr)),
            _step(f"the grid as it is: the target {c['off_a_cell'][0]:+.2f} rows and {c['off_a_cell'][1]:+.2f} padded cells from a cell, read at its strongest cell", first, pd=first["pd_table"]),
            _step("the report", more_db=first["report"]["scene_loss_db"], pd=first["report"]["pd_scene"], limit=first["report"]["pd_scene_limit"])]})
    return out


def across(s, name: str, stats: dict, guard: int, train: int, turns: dict) -> dict:
    """Where in a cell the first point lies: the list read the report's way with the grid slid, for every pair of the
    choice's slides (Doppler rows x padded range cells), under each of ``turns`` (label -> carrier phases)."""
    grid, pd = body.grid_a(), s.pd.value
    pts = as_reported(grid, listed(s, name))
    slides = [float(x) for x in cfg("cfar_slides")]
    out = {"name": name, "slides": slides, "places": len(slides) ** 2}
    grids = {(a, b): fields(grid, guard, train, pts, [0], (a, b))[0] for a in slides for b in slides}
    for label, turn in turns.items():
        f = {k: figures(sums(f0, ftr, 0, turn, stats), stats, pd) for k, (f0, ftr) in grids.items()}
        got = [q["more_db"] for q in f.values() if q["more_db"] is not None]
        out[label] = {"more_db": [[f[(a, b)]["more_db"] for b in slides] for a in slides], "limit": [[f[(a, b)]["limit"] for b in slides] for a in slides],
                      "span_db": [min(got, default=None), max(got, default=None)], "never": len(f) - len(got), "limit_min": min(q["limit"] for q in f.values()),
                      "others_cell_dbc": [min(q["others_cell_dbc"] for q in f.values()), max(q["others_cell_dbc"] for q in f.values())]}
    return out


def _sigmas(counted_pd: float, expected: float, trials: int) -> float:
    """A count's distance from a probability, in standard deviations of such a count."""
    sd = math.sqrt(expected * (1.0 - expected) / trials)
    return (counted_pd - expected) / sd if sd > 0.0 else 0.0


def counts(name: str) -> dict:
    """fmcw_radar's own count of its closed form on a list, as recorded: of so many frames, how many detect the first
    target; beside its closed form at the same SNR."""
    rec = counted(name)
    runs = [{**q, "sigmas": _sigmas(q["pd"], q["closed"], q["trials"])} for q in rec["counted"]]
    return {"name": name, "sha": rec["_provenance"]["sha"], "trials": rec["_provenance"]["trials"], "seed": rec["_provenance"]["seed"], "runs": runs,
            "worst_sigmas": max(abs(q["sigmas"]) for q in runs)}


def cfar_block(s, coupling: dict) -> dict:
    """The CA-CFAR with a list on the map: the reports' figures, this library's map read the same way, the ledgers from
    sections 8-10's figures for row A to the reports', where in the cell the target lies, and fmcw_radar's own count."""
    from . import table as T
    stats, guard, train = body.cfar_a(T.row_a()["pfa"].value)
    grid = body.grid_a()
    lists = {n: cfar_scene(s, n, stats, guard, train) for n in names()}
    _, wall, direct = scenes(s)["wall"]
    return {"lists": list(lists.values()), "floor_dbc": float(cfg("cfar_floor_dbc")), "guard": guard, "train": train, "pad": grid.pad,
            "person": ledger_person(s, stats, guard, train, coupling["person"][0]["rows"], lists["body"]),
            "wall": ledger_wall(s, stats, guard, train, coupling["wall"]["rows"], lists["wall"]),
            "fan": ledger_fan(s, stats, guard, train, coupling["fan"], lists),
            "across": [across(s, "body", stats, guard, train, {"any": any_phase(lists["body"]["n"], 0, shortest_sets())}),
                       across(s, "wall", stats, guard, train, {"any": any_phase(lists["wall"]["n"], 0, shortest_sets()), "together": multipath.turns()[:, _order(wall, direct)]})],
            "counted": [lists[str(n)]["counted"] for n in cfg("counted")]}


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
    which = [str(n) for n in cfg("scenes")]
    coupling = with_the_coupling(s)
    return {"scenes": [compare(s, n) for n in which], "same_first": same_first(which), "cfar": cfar_block(s, coupling), "snr_one_db": A.rep("detection.snr_cell_db", unit="dB").value,
            "velocity_cell_mps": grid.wavelength_m / (2.0 * grid.window.size * grid.interval_s), "range_cell_m": A.get("radar.range_res_rect_m"),
            "half_bin": float(cfg("envelope_half_bin")), "pd": s.pd.value, "half_interval_s": grid.interval_s / 2.0, "coupling_m_per_mps": coupling_m_per_mps(), "max_velocity_mps": A.get("radar.max_velocity_mps"),
            "coupling": coupling,
            "own": {k: A.get(k) for k in ("target.range_m", "target.velocity_mps", "target.range_map_m", "detection.range_walk_loss_db", "detection.snr_cell_moving_db")}}


# ----------------------------------------------------------------------------- the section
def _opt(x, fmt: str, unit: str = "") -> str:
    return " " * len(format(0.0, fmt) + unit) if x is None else format(x, fmt) + unit


def _more(x, fmt: str = "+.2f") -> str:
    return "never" if x is None else format(x, fmt) + " dB"


def _render_cfar(b: dict) -> list:
    """The CA-CFAR with a list on the map: the part of the section that reads the reports' ``cfar``."""
    L: list = []
    w = L.append
    k, pd = b["cfar"], b["pd"]
    draws = shortest_sets()
    each = ", ".join(f"{c['name']} {c['draws']}" for c in k["lists"])
    needs, mine = "Pd here at the report's two needs", "this library's sums"
    w(f"  -- the CA-CFAR with a list on the map (guard {k['guard']}, training {k['train']} padded cells either way): the report's figures of every list's first target, and this library's map read the report's way -- "
      f"every point of one velocity and moved by the coupling, the grid as it is, each at its own strongest cell, each other point's phase its own: as many of the report's phase sets as the row has "
      f"(the first targets': {each}; "
      f"the report begins with {draws} and carries the sequence on while a probability it quotes has a sampling error above its target) --")
    w(f"    {'list':>6s} {'targets':>8s} {'Pd ' + format(pd, 'g') + ' alone: report':>22s} {'here':>9s} {'among the others: report':>25s} {'here':>9s} {'that costs: report':>19s} {'here':>9s} {'ceiling: report':>16s} {'here':>6s} "
      f"{needs:>35s} {'in its cell, the others: report':>32s} {'here':>10s} {'its skirts in the training cells':>33s} {'here':>10s} {'the others there':>17s} {'here':>10s}")
    for c in k["lists"]:
        p = c["points"][0]
        r = p["report"]
        w(f"    {c['name']:>6s} {c['n']:8d} {r['snr_pd90_alone_db']:19.2f} dB {p['alone_db']:6.2f} dB {_more(r['snr_pd90_scene_db'], '.2f'):>25s} {_more(p['scene_db'], '.2f'):>9s} {_more(r['scene_loss_db']):>19s} {_more(p['more_db']):>9s} "
          f"{r['pd_scene_limit']:16.3f} {p['limit']:6.3f} {p['pd_at_reports_alone']:17.4f} {_opt(p['pd_at_reports_scene'], '17.4f')} {r['cell_others_dbc']:+28.2f} dBc {p['others_cell_dbc']:+6.2f} dBc "
          f"{r['training_own_dbc']:+29.2f} dBc {p['own_ring_dbc']:+6.2f} dBc {r['training_others_dbc']:+13.2f} dBc {p['others_ring_dbc']:+6.2f} dBc")
    w("    (SNRs are what the target's own cell reads alone; 'costs' is among the others minus alone; the ceiling is the Pd with no noise at all -- the share of the phase sets at which the cell is over its threshold; "
      "the three parts are against the target standing on a cell)")
    for c in k["lists"]:
        d = c["parts_diff_db"]
        w(f"    {c['name']}, all {c['n']} points: the three parts over {k['floor_dbc']:g} dBc within {_opt(d['others_cell_dbc'], '.3f').strip() or 'n/a'} / {d['own_ring_dbc']:.3f} / {_opt(d['others_ring_dbc'], '.3f').strip() or 'n/a'} dB of the report's "
          f"({c['parts_compared']} compared), the loss to the grid within {c['grid_loss_diff_db']:.3f} dB, the ceilings within {c['limit_diff']:.3f}; points whose ceiling is {pd:g} or more: {c['reach_report']} of {c['n']} by the report, "
          f"{c['reach']} here (at the phases the list gives, by the report: {c['reach_given_report']})")
        if c["n"] <= 2 * int(cfg("print_every")) and c["n"] > 1:
            w("      ceilings, report / here: " + "; ".join(f"{r['name']} {r['report']['pd_scene_limit']:.3f} / {r['limit']:.3f}" for r in c["points"]))
    w(f"    the first targets' ceilings with the same sequence carried on to {k['lists'][0]['more_sets'] // draws} times the {draws} sets a row begins with, here: "
      + "; ".join(f"{c['name']} {c['points'][0]['limit_more_sets']:.3f} at {c['more_sets']} (report {c['points'][0]['report']['pd_scene_limit']:.3f}, here {c['points'][0]['limit']:.3f}, both at {c['draws']})"
                  for c in k["lists"] if c["points"][0]["report"]["pd_scene_limit"] < 1.0)
      + f" -- until fmcw_radar 0.2.44 every row had {draws} sets, which among a fan's 64 points left the second digit of a ceiling open; the report now carries such a row on itself")
    w("    at the phases the list's ranges give (the report's alone: this library's map leaves the carrier phase at the frame's start out): "
      + "; ".join(f"{c['name']} costs {_more(c['points'][0]['report']['scene_loss_geometric_db'])}" for c in k["lists"]))

    def ledger(title: str, steps: list, with_pd: bool = False):
        w(f"  -- {title} --")
        for q in steps:
            w(f"    {_more(q['more_db']):>10s}" + (f"  Pd at the table's range {_opt(q['pd'], '.3f')}" if with_pd else "") + f"   {q['what']}")
    ledger(f"the person: from section 8's figure for row A to the report's (what Pd {pd:g} needs more than alone)", k["person"])
    ledger("the wall: from section 9's figure for row A to the report's", k["wall"])
    for q in k["fan"]:
        tag = "" if not q["offset_db"] else f", {q['offset_db']:g} dB stronger"
        ledger(f"the fan{tag}: from section 10's figure for row A to the report's ({q['name']}; {q['angles']} angles)", q["steps"], with_pd=any(x["more_db"] is None for x in q["steps"]))
    a0 = k["across"][0]
    w(f"  -- where in its cell the target lies: the grid slid until the first point is {min(a0['slides']):+g} .. {max(a0['slides']):+g} rows x {min(a0['slides']):+g} .. {max(a0['slides']):+g} padded cells from a cell "
      f"({a0['places']} places), read the report's way --")
    labels = {"any": "each other point's phase its own", "together": "the paths' phases turning together (section 9's)"}
    for a in k["across"]:
        for label, said in labels.items():
            if label not in a:
                continue
            q = a[label]
            w(f"    {a['name']}, {said}: " + ("never anywhere" if q["span_db"][0] is None else f"{q['span_db'][0]:+.2f} .. {q['span_db'][1]:+.2f} dB") + f"; never at {q['never']} of {a['places']} places (the ceiling down to {q['limit_min']:.3f}); "
              f"the others in its cell {q['others_cell_dbc'][0]:+.2f} .. {q['others_cell_dbc'][1]:+.2f} dBc")
            if q["never"]:
                for dr, row in zip(a["slides"], q["more_db"]):
                    w(f"      {dr:+.2f} rows: " + "  ".join(f"{_more(x):>9s} at {dc:+.2f}" for dc, x in zip(a["slides"], row)))
    c0 = k["counted"][0]
    w(f"  -- fmcw_radar's own count of its closed form, run at the same pin ({c0['sha'][:7]}): {c0['trials']} frames of the list plus white noise through its range-Doppler processing and its CA-CFAR on the whole map, "
      f"every carrier phase drawn afresh (seed {c0['seed']}) --")
    w(f"    {'list':>6s} {'the first target':>18s} {'its cell alone reads':>21s} {'detected':>12s} {'its closed form':>16s} {'sigmas':>7s} {mine:>20s} {'sigmas':>7s}")
    for c in k["counted"]:
        for q in c["runs"]:
            w(f"    {c['name']:>6s} {'alone' if q['alone'] else 'among the others':>18s} {q['snr_db']:18.2f} dB {q['detections']:5d} / {q['trials']:d} {q['closed']:16.4f} {q['sigmas']:+7.2f} {q['here']:20.4f} {q['sigmas_here']:+7.2f}")
    w("    (its closed form is the report's, at the row's own phase sets; this library's sums are the longer sequence's, on this library's map, through the same form of the detection probability -- the CFAR's decision itself; "
      "a sigma is the spread of such a count about the figure beside it)")
    return L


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
    w("  since its 0.2.42 (fmcw_radar#58) it also says what the map's CA-CFAR makes of every target with the whole list on the map -- each read at its own strongest cell of the grid as it is, the others summed in that cell and "
      "in its training cells, at any carrier phase and at the phases the list's ranges give: set beside this library's sums further down, and from there a step at a time to sections 8-10's figures for row A")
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
    L.extend(_render_cfar(b))
    for q in b["same_first"]:
        w(f"  the lists of {q['scenes'][0]} ({q['n'][0]} targets) and {q['scenes'][1]} ({q['n'][1]}) start with the same target: of the {q['values']} values of a report outside the list's own rows, "
          f"{len(q['moved'])} differ" + (" (" + ", ".join(q["moved"]) + ")" if q["moved"] else " -- its CFAR node and its detection node are the lone target's, whatever else is in the list"))
        w(f"    in the first target's own row the rest of the list moves {', '.join(q['moved_in_first_row']) or 'nothing'}; its Pd reads {q['pd_first'][0]:.4f} and {q['pd_first'][1]:.4f}")
    w("  the report's 'masked' reads the largest value within half a bin: a warning that a stronger point is within a bin or two, not what is left at the target's place, and not a detection")
    first = b["cfar"]["lists"][0]["points"][0]
    w(f"  the report and this library's sums share one form of the detection probability, the CFAR's decision itself (fmcw_radar's CfarForm; the fields are each side's own map's) -- "
      f"the first list's lone target, where the list has it, needs {first['report']['snr_pd90_alone_db']:.2f} dB by the report and {first['alone_db']:.2f} dB here ({first['alone_db'] - first['report']['snr_pd90_alone_db']:+.2f})")
    w("  two roads now for row A's CA-CFAR with a list on the map: the report's closed form and this library's sums on its own map, read the same way; and fmcw_radar's count of frames beside both. "
      "Sections 8-10's own figures for row A are as they were (the target on a cell; 'closed only' there): the ledgers above are how they reach the report's")
    w("  not done: fmcw_radar's time engine on a list (its frame with the LO's phase noise, the leakage and the ADC in; the count above is white noise on the summed frames); the figures at the phases a list gives; "
      "where in its cell the target lies, for rows B and C (sections 8-10 put it on a cell for every row)")
    return [x.rstrip() for x in L]
