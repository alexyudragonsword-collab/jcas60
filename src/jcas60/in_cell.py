"""Where in its cell the target lies: the wall beside it, rows B and A read one way (example 04 section 12).

Sections 8-10 put the target on a cell for every row, as the table's criterion
does.  Section 11 found what that is worth on row A next to a wall: its report
reads every target on the grid as it is, and the figure moves by many dB with
the target's place in its cell.  Row B's figure in section 9 is of the target
on a cell as well, so the difference between the two rows -- what the wider
band buys next to a wall -- was a difference of two such figures.

Here both rows are read by one function, section 11's
(:func:`jcas60.row_a_scene.fields`, ``sums``, ``figures``: the report's rule --
the target at its own strongest cell of the grid as it is, the other paths
summed as fields in that cell and in its training cells), on each row's own
map and under its own CA-CFAR, with the grid slid over a cell.  The paths'
carrier phases are taken both ways: turning together, as the mirror has them
(section 9), and each its own, as a list of targets is read.

At every place: what Pd needs more with the wall than without, the target
left where it is.  And one figure for a target that may be anywhere in its
cell: all the places taken as one, against the lone target taken the same way
(a lone target off its cell needs more too: the table's criterion leaves that
out for every row alike).  SNRs are the cell SNR of a point at rest on a cell.

Two roads (law 4), on both rows: these sums, and the CA-CFAR itself run on
noise maps of the row's own shape with the three paths put in at every place
(:func:`counted`).  Row A's noise maps are made here the way its own check
makes them (fmcw_radar's ``noise_map``: white noise through its range window,
its padded transform and its Doppler window): its report reads a list at the
one place the list has (section 11), and can neither slide the grid nor turn
the paths' phases together.  Every wall distance is counted at the level the
sums say Pd is reached at.  Nothing here changes a number of sections 1-11.
"""
from __future__ import annotations

import math
from functools import lru_cache

import numpy as np
from scipy.optimize import brentq

from . import body
from . import budget as B
from . import config
from . import fmcw_row as A
from . import multipath
from . import row_a_scene as RS
from . import sources as S
from .physconst import db, undb
from .vendor.fmcw_radar.processing import cfar as _cfar
from .vendor.fmcw_radar.processing.windows import range_window as _range_window

KEY = "jcas60.in_cell"
ORDER = (multipath.DIRECT, multipath.ONCE, multipath.TWICE)        # the target first, as a list of targets has it
ROWS = ("B", "A")
TOGETHER, OWN = "together", "own"
LABELS = {TOGETHER: "the paths' phases turning together (section 9's)", OWN: "each path's phase its own (a list of targets read as the report reads it)"}


def cfg(name: str):
    return S.raw(f"{KEY}#{name}")


def slides() -> list:
    """The places looked at along either axis: section 11's (how far the target is from a cell)."""
    return [float(x) for x in RS.cfg("cfar_slides")]


def finer() -> list:
    """The same span in more steps (how fine is fine enough)."""
    n = int(cfg("finer_steps"))
    return [k / n - 0.5 for k in range(n)]


def wall_paths(s, aside_m: float) -> list:
    """Section 9's three paths with the wall that far beside the line of sight, the direct one first."""
    g = B.geometry(s, "monostatic")
    p = multipath.paths(g, s.velocity_mps.value, multipath.Layout(aside_m, aside_m, g.r_tx_m), multipath.wall(), *multipath.exponents())
    return [p[i] for i in ORDER]


def turns() -> dict:
    """label -> (draws, paths) carrier phases: section 9's one phase taken 0, 1 and 2 times, and the report's sets
    (as many as a row of a report begins with: ``row_a_scene.shortest_sets``)."""
    return {TOGETHER: multipath.turns()[:, list(ORDER)], OWN: RS.any_phase(len(ORDER), 0, RS.shortest_sets())}


def maps(s, pfa: float) -> list:
    """The two rows' maps and their CA-CFARs: (name, grid, statistics, guard, training, the points as the map has them)."""
    grid_a = body.grid_a()
    st_a, guard_a, train_a = body.cfar_a(pfa)
    return [(ROWS[0], body.grid_ay(s), B.cfar_statistics(s, pfa), int(s.sim["cfar_guard"]), int(s.sim["cfar_train"]), lambda pts: list(pts)),
            (ROWS[1], grid_a, st_a, guard_a, train_a, lambda pts: RS.as_reported(grid_a, pts))]


def noise(s, name: str) -> tuple:
    """A row's noise maps: (the window the white noise goes through along range, the length of the transform that
    makes its range cells, how many maps, the sample the transform is taken about -- none: its first).  Row B's are
    ``table.cfar_check``'s (the pulse's spectrum under the range window, as many cells as that check has, the same
    number of maps); row A's are its own check's (its range window over a chirp's samples, the transform padded as its
    CFAR has it), taken about the chirp's middle as :func:`jcas60.body.grid_a`'s pulse is: a point's echo and the noise
    go through one transform, and how the noise of neighbouring cells hangs together has to be in the phases the
    point's own skirt has there."""
    if name == ROWS[0]:
        key = "jcas60.cfar_monte_carlo"
        n_maps, nr = (int(S.num(f"{key}#{k}").value) for k in ("maps", "range_cells"))
        return B.range_cells(s.rolloff.value, s.range_window, nr)[0], nr, n_maps, None
    w = _range_window(A.get("radar.range_window"), body._samples_a(), 0)
    return w, w.size * int(A.get("cfar.range_pad")), int(cfg("row_a_maps")), (w.size - 1) / 2.0


# ----------------------------------------------------------------------------- closed form
def _levels(q: dict, stats: dict, pd: float) -> dict:
    """One place: what a point at rest on a cell has to read for ``pd`` -- with the target alone there and among the
    other paths -- and the ceiling no SNR lifts."""
    f = RS.figures(q, stats, pd)
    return {"grid_loss_db": f["grid_loss_db"], "alone_db": f["alone_db"] + f["grid_loss_db"], "with_db": None if f["scene_db"] is None else f["scene_db"] + f["grid_loss_db"],
            "more_db": f["more_db"], "limit": f["limit"]}


def _any(parts: list, stats: dict, pd: float) -> dict:
    """The places taken as one (the target anywhere in its cell): the need alone, the need among the other paths."""
    cell, ring = np.concatenate([q["cell"] for q in parts]), np.concatenate([q["ring"] for q in parts])
    own, own_ring = np.array([q["own"] for q in parts]), np.array([q["own_ring"] for q in parts])
    alone, among = RS._level(own, own_ring, stats, pd), RS._level(cell, ring, stats, pd)
    return {"alone_db": alone, "with_db": among, "more_db": None if among is None else among - alone, "limit": float(np.mean(cell > stats["threshold_factor"] * ring)),
            "_work": {"cell": cell, "ring": ring, "own": own, "own_ring": own_ring}}


def sweep(grid: body.Grid, stats: dict, guard: int, train: int, pts: list, turn: dict, along: list, pd: float) -> dict:
    """The paths ``pts`` (the target first) on one row's map, the grid slid over every pair of ``along`` (Doppler rows x
    CFAR cells), under each of ``turn``'s carrier phases."""
    places, cells = [(a, b) for a in along for b in along], []
    read = {k: RS.fields(grid, guard, train, pts, [0], k, cells)[0] for k in places}
    on = RS.sums(*RS.fields(grid, guard, train, pts[:1], [0], (0.0, 0.0))[0], 0, np.ones((1, 1), dtype=complex))
    on_db = _levels(on, stats, pd)["alone_db"]
    out = {"along": along, "places": len(places), "on_a_cell_db": on_db, "grid_loss_db": [[-db(abs(read[(a, b)][0][0]) ** 2) for b in along] for a in along],
           "_cells": dict(zip(places, cells))}
    for label, t in turn.items():
        parts = {k: RS.sums(f0, ftr, 0, t) for k, (f0, ftr) in read.items()}
        f = {k: _levels(q, stats, pd) for k, q in parts.items()}
        got = [q["more_db"] for q in f.values() if q["more_db"] is not None]
        anywhere = _any(list(parts.values()), stats, pd)
        out[label] = {"more_db": [[f[(a, b)]["more_db"] for b in along] for a in along], "limit": [[f[(a, b)]["limit"] for b in along] for a in along],
                      "with_db": [[f[(a, b)]["with_db"] for b in along] for a in along], "alone_db": [[f[(a, b)]["alone_db"] for b in along] for a in along],
                      "span_db": [min(got, default=None), max(got, default=None)], "never": len(f) - len(got), "limit_min": min(q["limit"] for q in f.values()),
                      "on_a_cell": f.get((0.0, 0.0)), "any": {k: v for k, v in anywhere.items() if not k.startswith("_")},
                      "straddle_db": anywhere["alone_db"] - on_db, "total_db": None if anywhere["with_db"] is None else anywhere["with_db"] - on_db,
                      "_parts": parts, "_any": anywhere["_work"]}
    return out


def _public(node):
    if isinstance(node, dict):
        return {k: _public(v) for k, v in node.items() if not k.startswith("_")}
    return node


def pd_closed(work: dict, stats: dict, level_db: float, alone: bool = False) -> float:
    """The detection probability with a point at rest on a cell reading ``level_db``: one place's sums, or the places'
    taken as one (``alone``: the other paths left out)."""
    if alone:
        return RS._pd(np.atleast_1d(work["own"]), np.atleast_1d(work["own_ring"]), stats, level_db)
    return RS._pd(work["cell"], work["ring"], stats, level_db)


# ----------------------------------------------------------------------------- the second road
def counted(grid: body.Grid, guard: int, train: int, pfa: float, noise_of: tuple, pts: list, along: list, cells: dict, runs: list, tag: tuple = ()) -> list:
    """The CA-CFAR itself (fmcw_radar's ``ca_cfar_2d``) on noise maps of the row's own shape (:func:`noise`), the
    paths put in many times a map -- every one as it is in every packet or chirp, the target at one of the places of
    ``along`` x ``along`` from a cell (the places taken in turn), the carrier phases drawn anew every time -- and
    counted in the cell the sums read the target in (``cells``: place -> (rows, cells) from the cell the place is
    counted from).  One target's paths end four range cells clear of the next one's training cells.

    ``runs``: (label, how many of the paths, phases turning together or not, the levels [dB] a point at rest on a cell
    reads).  ``tag``: which count this is (its own noise maps and phases; none: row B at section 9's wall).  Returns,
    per run: per level, the detections and trials of every place."""
    key = "jcas60.cfar_monte_carlo"
    wn, nr, n_maps, about = noise_of
    middle = None if about is None else np.exp(2j * np.pi * about * np.arange(nr) / nr)
    m, h, pad = grid.window.size, guard + train, grid.pad
    wd = grid.window
    places = [(a, b) for a in along for b in along]
    at = [body.where(grid, p) for p in pts]
    reach = int(math.ceil(max((c - at[0][1]) * pad for _, c in at))) + pad
    lo, hi = -(h + 2), reach + h + 2
    t = np.arange(m)
    slow, cell = [], [cells[k] for k in places]
    for a, b in places:                                             # the paths about the cell the target is (a, b) from, that cell's Doppler turned back to row 0
        st = body.slow_times(grid, [p.delay_s for p in pts], [body.moved(grid, p) for p in pts], (at[0][1] * pad - b + np.arange(lo, hi + 1)) / pad) * np.sqrt([p.weight for p in pts])[:, None, None]
        slow.append(st * np.exp(-2j * np.pi * (at[0][0] - a - m // 2) * t / m)[None, None, :])
    kd, kr = body._positions(m, -1, 1, h), np.arange(h + pad + 1, nr - h - reach - 1, reach + h + 4 * pad)
    put = np.exp(2j * np.pi * kd[:, None] * t[None, :] / m)
    scale = math.sqrt(float(np.sum(wd ** 2)) * float(np.sum(wn ** 2))) / float(np.sum(wd))
    which = np.arange(kd.size * kr.size).reshape(kd.size, kr.size)
    seed = int(S.num(f"{key}#seed").value)
    rng = np.random.default_rng([seed, *tag] if tag else seed)
    rng_p = [np.random.default_rng([int(cfg("seed")), n, *tag]) for n in range(len(runs))]
    hits = [np.zeros((len(levels), len(places)), dtype=int) for _, _, _, levels in runs]
    trials = np.zeros(len(places), dtype=int)
    for k in range(n_maps):
        x = np.fft.fft((rng.standard_normal((m, wn.size)) + 1j * rng.standard_normal((m, wn.size))) / math.sqrt(2.0) * wn[None, :], nr, axis=1)
        if middle is not None:
            x = x * middle[None, :]
        place = (which + k) % len(places)
        np.add.at(trials, place.ravel(), 1)
        for n, (_, n_paths, together, levels) in enumerate(runs):
            u = rng_p[n].uniform(size=(kd.size, kr.size, 1 if together else len(pts)))
            ph = np.exp(2j * np.pi * u * (np.arange(len(pts), dtype=float) if together else 1.0))
            frame = np.zeros((m, nr), dtype=complex)
            for i in range(kd.size):
                for j, c in enumerate(kr):
                    frame[:, c + lo: c + hi + 1] += (np.tensordot(ph[i, j, :n_paths], slow[place[i, j]][:n_paths], axes=1) * put[i][None, :]).T
            for q, level in enumerate(levels):
                det = _cfar.ca_cfar_2d(np.abs(np.fft.fft((x + math.sqrt(undb(level)) * scale * frame) * wd[:, None], axis=0)) ** 2, guard, train, pfa)[1]
                for i in range(kd.size):
                    for j, c in enumerate(kr):
                        e = cell[place[i, j]]
                        hits[n][q, place[i, j]] += int(det[(kd[i] + e[0]) % m, c + e[1]])
    if not trials.all():
        raise ValueError(f"{len(places)} places, {int(kd.size * kr.size)} times a map on {n_maps} maps: some place is never counted")
    return [{"label": label, "levels_db": [float(x) for x in levels], "hits": hits[n].tolist(), "trials": trials.tolist(), "maps": n_maps, "times_a_map": int(kd.size * kr.size)}
            for n, (label, _, _, levels) in enumerate(runs)]


def _sigma(p: float, n: int) -> float:
    return math.sqrt(max(p * (1.0 - p), 0.0) / n)


def every_run(sw: dict, n_paths: int) -> list:
    """What section 9's wall is counted at: the lone target at its own need; the paths, under either kind of phases, at
    the lone target's need, at their own, and between.  (label, how many of the paths, phases turning together or
    not, the levels, which of them is the need the sums give -- none when they say Pd is never reached)."""
    extra = int(cfg("levels_between"))
    runs = [("alone", 1, True, [sw[TOGETHER]["any"]["alone_db"]], 0)]
    for label in (TOGETHER, OWN):
        lo, hi = sw[label]["any"]["alone_db"], sw[label]["any"]["with_db"]
        never = hi is None
        hi = lo + float(cfg("span_when_never_db")) if never else hi
        runs.append((label, n_paths, label == TOGETHER, [lo + (hi - lo) * k / (extra + 1) for k in range(extra + 2)], None if never else extra + 1))
    return runs


def at_the_need(sw: dict, n_paths: int, alone: bool = False) -> list:
    """What any other sweep is counted at: the paths, their phases turning together, at the level the sums say Pd is
    reached at with the target anywhere in its cell (nothing when they say it never is); ``alone``: the lone target
    at its own as well (a sweep over other places than section 9's)."""
    need = sw[TOGETHER]["any"]["with_db"]
    return ([("alone", 1, True, [sw[TOGETHER]["any"]["alone_db"]], 0)] if alone else []) + ([] if need is None else [(TOGETHER, n_paths, True, [need], 0)])


def _crossing(levels: list, got: list, pd: float, sigma: float) -> dict:
    """The level at which the count reaches ``pd``, read off three levels (below, at and above the level the sums give)
    along the straight piece that holds it -- or the nearer piece carried on, when none does -- and what one sigma of
    the count at the middle level is worth along that piece."""
    k = 0 if got[1] >= pd else 1
    slope = (got[k + 1] - got[k]) / (levels[k + 1] - levels[k])
    if slope <= 0.0:
        return {"counted_db": None, "sigma_db": None, "slope_per_db": slope, "inside": False}
    return {"counted_db": levels[1] + (pd - got[1]) / slope, "sigma_db": sigma / slope, "slope_per_db": slope, "inside": bool(got[0] <= pd <= got[2])}


def second_road(grid: body.Grid, stats: dict, guard: int, train: int, pfa: float, noise_of: tuple, pts: list, sw: dict, runs: list, pd: float, tag: tuple = ()) -> list:
    """A row's sums against the count, place by place and with the places taken as one; and, where the sums give a
    level for ``pd``, the level the count reaches it at (counted a step below and above that level as well)."""
    out = []
    step = float(cfg("bracket_db"))
    places = [(a, b) for a in sw["along"] for b in sw["along"]]
    asked = [(label, n, tg, levels if at is None else levels + [levels[at] - step, levels[at] + step]) for label, n, tg, levels, at in runs]
    for run, (_, _, _, levels, at) in zip(counted(grid, guard, train, pfa, noise_of, pts, sw["along"], sw["_cells"], asked, tag) if runs else [], runs):
        label = run["label"]
        src = sw[TOGETHER if label == "alone" else label]
        rows = []
        for q, level in enumerate(run["levels_db"]):
            closed = [pd_closed(src["_parts"][k], stats, level, alone=label == "alone") for k in places]
            got = [hh / n for hh, n in zip(run["hits"][q], run["trials"])]
            sig = [(g - c) / max(_sigma(c, n), 1.0 / n) for g, c, n in zip(got, closed, run["trials"])]
            all_closed, all_got, n_all = pd_closed(src["_any"], stats, level, alone=label == "alone"), sum(run["hits"][q]) / sum(run["trials"]), sum(run["trials"])
            rows.append({"level_db": level, "closed": closed, "counted": got, "sigmas": sig, "worst_sigmas": max(abs(x) for x in sig), "worst_diff": max(abs(g - c) for g, c in zip(got, closed)),
                         "any_closed": all_closed, "any_counted": all_got, "any_sigma": _sigma(all_got, n_all), "trials": n_all})
        need = None
        if at is not None:
            three = [rows[len(levels)], rows[at], rows[len(levels) + 1]]
            need = {"closed_db": levels[at], "step_db": step, "counted_about": [q["any_counted"] for q in three], "closed_about": [q["any_closed"] for q in three],
                    **_crossing([q["level_db"] for q in three], [q["any_counted"] for q in three], pd, rows[at]["any_sigma"])}
        out.append({"label": label, "maps": run["maps"], "times_a_map": run["times_a_map"], "trials_a_place": [min(run["trials"]), max(run["trials"])], "rows": rows[:len(levels)], "need": need})
    return out


def _need(road: list, label: str) -> dict | None:
    return next((q["need"] for q in road if q["label"] == label), None)


def _more(road: list, alone: dict | None, label: str = TOGETHER) -> dict | None:
    """What the count says the wall costs: the level it reaches Pd at among the paths over the level it reaches it at
    alone (``alone``: that level's count, where it is another count's)."""
    among = _need(road, label)
    if among is None or alone is None or among["counted_db"] is None or alone["counted_db"] is None:
        return None
    q = next(q for q in road if q["label"] == label)["rows"][-1]
    return {"level_db": among["closed_db"], "pd_counted": q["any_counted"], "pd_closed": q["any_closed"], "pd_sigma": q["any_sigma"], "trials": q["trials"],
            "worst_sigmas": q["worst_sigmas"], "worst_diff": q["worst_diff"], "need_db": among["counted_db"], "need_sigma_db": among["sigma_db"], "inside": among["inside"],
            "alone_db": alone["counted_db"], "more_db": among["counted_db"] - alone["counted_db"], "more_sigma_db": math.hypot(among["sigma_db"], alone["sigma_db"])}


# ----------------------------------------------------------------------------- all of it
def build(s, pfa) -> dict:
    """The section.  For the one set-up every row has (law 2) it is built once and handed out again: example 04 and
    the tests of this section read the same one."""
    return _built(pfa.value) if s is config.setup() else _build(s, pfa.value)


@lru_cache(maxsize=1)
def _built(pfa: float) -> dict:
    return _build(config.setup(), pfa)


def _build(s, pfa: float) -> dict:
    pd, near = s.pd.value, float(multipath.cfg("near_aside_m"))
    turn, along = turns(), slides()
    asides = [float(x) for x in multipath.cfg("asides_m")]
    rows, by_aside = [], [{"aside_m": d_m} for d_m in asides]
    for n_row, (name, grid, stats, guard, train, as_map) in enumerate(maps(s, pfa)):
        noise_of = noise(s, name)
        pts = as_map(wall_paths(s, near))
        sw = sweep(grid, stats, guard, train, pts, turn, along, pd)
        road = second_road(grid, stats, guard, train, pfa, noise_of, pts, sw, every_run(sw, len(pts)), pd, (n_row,) if n_row else ())
        alone = _need(road, "alone")
        fine_sw = sweep(grid, stats, guard, train, pts, {TOGETHER: turn[TOGETHER]}, finer(), pd)
        fine = fine_sw[TOGETHER]
        fine_road = second_road(grid, stats, guard, train, pfa, noise_of, pts, fine_sw, at_the_need(fine_sw, len(pts), alone=True), pd, (n_row, len(asides)))
        rows.append({"row": name, "pad": grid.pad, "guard": guard, "train": train, **_public(sw), "counted": road,
                     "counted_more": {label: _more(road, alone, label) for label in (TOGETHER, OWN)},
                     "finer": {"steps": len(finer()), "any": fine["any"], "span_db": fine["span_db"], "never": fine["never"], "places": len(finer()) ** 2, "straddle_db": fine["straddle_db"],
                               "total_db": fine["total_db"], "counted_alone": _need(fine_road, "alone"), "counted_more": _more(fine_road, _need(fine_road, "alone"))}})
        for n_aside, (d_m, entry) in enumerate(zip(asides, by_aside)):
            if d_m == near:
                got, count = sw[TOGETHER], _more(road, alone)
            else:
                there = as_map(wall_paths(s, d_m))
                far = sweep(grid, stats, guard, train, there, {TOGETHER: turn[TOGETHER]}, along, pd)
                got, count = far[TOGETHER], _more(second_road(grid, stats, guard, train, pfa, noise_of, there, far, at_the_need(far, len(there)), pd, (n_row, n_aside)), alone)
            entry[name.lower()] = {"on_a_cell_db": None if got["on_a_cell"] is None else got["on_a_cell"]["more_db"], "any_db": got["any"]["more_db"], "span_db": got["span_db"], "never": got["never"],
                                   "limit_min": got["limit_min"], "any_limit": got["any"]["limit"], "counted": count}
    st_a, report = maps(s, pfa)[1][2], A.get("cfar.snr_pd90_db")
    forms = {"report_db": report, "first_order_db": float(brentq(lambda x: B.cfar_pd_on_a_steady_level(x, st_a) - pd, report - 3.0, report + 3.0))}   # one map's statistics, a target on a cell
    return {"aside_m": near, "pd": pd, "draws": {k: int(v.shape[0]) for k, v in turn.items()}, "rows": rows, "by_aside": by_aside, "forms": forms}


# ----------------------------------------------------------------------------- printing
def _db(x, fmt: str = "+6.2f", none: str = "never") -> str:
    return f"{none:>{len(format(0.0, fmt))}s}" if x is None else format(x, fmt)


def _grid(L: list, along: list, values: list, unit: str) -> None:
    for a, line in zip(along, values):
        L.append(f"      {a:+.2f} rows:  " + "  ".join(f"{_db(v)}{unit if v is not None else ' ' * len(unit)} at {b:+.2f}" for b, v in zip(along, line)))


def _less(gb, ga) -> str:
    if gb is None or ga is None:
        return "never on " + ("both rows" if gb is None and ga is None else "row B" if gb is None else "row A")
    return f"A needs {gb - ga:.2f} dB less" if gb >= ga else f"A needs {ga - gb:.2f} dB more"


def _pm(x, fmt: str = ".2f") -> str:
    return "?" if x is None else format(x, fmt)


def _counted_need(L: list, n: dict | None, pd: float) -> None:
    if n is None:
        return
    if n["counted_db"] is None:
        L.append(f"      Pd {pd:g} by the count: not read (the count does not rise over the three levels about {n['closed_db']:.2f} dB)")
        return
    L.append(f"      Pd {pd:g} by the count at {n['counted_db']:.2f} dB (+-{n['sigma_db']:.2f}; read off {n['step_db']:g} dB below, at and above the sums' level: "
             + " / ".join(f"{x:.4f}" for x in n["counted_about"]) + f"), by the sums at {n['closed_db']:.2f} dB: the count {n['counted_db'] - n['closed_db']:+.2f} dB"
             + ("" if n["inside"] else " (past the three levels counted: the curve is nearly flat there)"))


def _cost(c: dict | None) -> str:
    return "not read" if c is None else f"{c['more_db']:+.2f} dB (+-{c['more_sigma_db']:.2f})"


def render(b: dict) -> list:
    L = ["", f"== 12. where in its cell the target lies: section 9's wall {b['aside_m']:g} m beside the line of sight, rows B and A read one way (jcas60.in_cell) =="]
    w = L.append
    along = b["rows"][0]["along"]
    w(f"  sections 8-10 put the target on a cell for every row; here each row's grid is slid until the target is {along[0]:+g} .. {along[-1]:+g} Doppler rows x {along[0]:+g} .. {along[-1]:+g} CFAR cells from a cell, "
      "and it is read as section 11 reads row A: at the cell the target alone is strongest in, the other paths summed as fields there and in its training cells")
    w("  'more' is what Pd " + f"{b['pd']:g}" + " needs with the wall over what the target needs alone at the same place; 'anywhere' takes the places as one, against the lone target taken the same way; "
      "SNRs are the cell SNR of a point at rest on a cell")
    w("  two roads on both rows: these sums, and the CA-CFAR itself run on noise maps of the row's own shape with the paths put in at every place (row A's maps: white noise through its range window, "
      "its padded transform and its Doppler window, as its own check makes them); the count is read in Pd at the sums' levels and in dB (the level it reaches Pd at)")
    for r in b["rows"]:
        cells = "a CFAR cell is " + ("a range cell" if r["pad"] == 1 else f"1/{r['pad']} of a range cell")
        w(f"  -- row {r['row']} (two roads; {cells}; guard {r['guard']}, training {r['train']} cells; a lone target on a cell needs {r['on_a_cell_db']:.2f} dB) --")
        w("    the lone target's loss to the grid, at its strongest cell [dB]: " + "; ".join(f"{a:+.2f} rows: " + " ".join(f"{v:.2f}" for v in line) for a, line in zip(r["along"], r["grid_loss_db"]))
          + f"; anywhere in its cell it needs {r[TOGETHER]['straddle_db']:+.2f} dB more than on a cell")
        for label in (TOGETHER, OWN):
            q = r[label]
            on = q["on_a_cell"]
            w(f"    {LABELS[label]}: more {_db(q['span_db'][0]).strip()} .. {_db(q['span_db'][1]).strip()} dB; never at {q['never']} of {r['places']} places (the ceiling down to {q['limit_min']:.3f}); "
              f"on a cell {_db(None if on is None else on['more_db']).strip()} dB; anywhere {_db(q['any']['more_db']).strip()} dB (ceiling {q['any']['limit']:.3f})")
            _grid(L, r["along"], q["more_db"], " dB")
        for c in r["counted"]:
            what = "the lone target" if c["label"] == "alone" else LABELS[c["label"]]
            w(f"    row {r['row']}'s second road, {what}: the CA-CFAR run on {c['maps']} noise maps, the paths put in {c['times_a_map']} times in each, the places in turn "
              f"({c['trials_a_place'][0]} .. {c['trials_a_place'][1]} times a place), counted in the target's strongest cell")
            for q in c["rows"]:
                w(f"      at {q['level_db']:6.2f} dB: anywhere counted {q['any_counted']:.4f}, closed {q['any_closed']:.4f} ({q['any_counted'] - q['any_closed']:+.4f}; sigma {q['any_sigma']:.4f}); "
                  f"place by place within {q['worst_diff']:.3f}, {q['worst_sigmas']:.2f} sigma at the worst")
            _counted_need(L, c["need"], b["pd"])
        w(f"    what the wall costs by the count (the level it reaches Pd at over the lone target's): phases turning together {_cost(r['counted_more'][TOGETHER])}, the sums {_db(r[TOGETHER]['any']['more_db']).strip()} dB; "
          f"each phase its own {_cost(r['counted_more'][OWN])}, the sums {_db(r[OWN]['any']['more_db']).strip()} dB")
        f = r["finer"]
        fa, fm = f["counted_alone"], f["counted_more"]
        w(f"    {f['places']} places ({f['steps']} a side), phases turning together: anywhere {_db(f['any']['more_db']).strip()} dB, the lone target {f['straddle_db']:+.2f} dB over on a cell; "
          f"more {_db(f['span_db'][0]).strip()} .. {_db(f['span_db'][1]).strip()} dB, never at {f['never']}; by the count: the lone target at {_pm(None if fa is None else fa['counted_db'])} dB "
          f"(the sums {f['any']['alone_db']:.2f}), the wall {_cost(fm)}" + ("" if fm is None else f", Pd at the sums' level {fm['pd_counted']:.4f} (sigma {fm['pd_sigma']:.4f})"))
    rb, ra = b["rows"]
    w("  -- the two rows side by side: what the wall costs, and what the wider band is worth beside it --")
    for label in (TOGETHER, OWN):
        w(f"    {LABELS[label]}:")
        lines = [("on a cell (sections 9 and 11's place)", rb[label]["on_a_cell"]["more_db"], ra[label]["on_a_cell"]["more_db"]),
                 (f"anywhere in its cell ({rb['places']} places)", rb[label]["any"]["more_db"], ra[label]["any"]["more_db"])]
        counts = [(f"the same by the count ({rb['places']} places)", rb["counted_more"][label], ra["counted_more"][label])]
        if label == TOGETHER:
            lines.append((f"anywhere in its cell ({rb['finer']['places']} places)", rb["finer"]["any"]["more_db"], ra["finer"]["any"]["more_db"]))
            counts.append((f"the same by the count ({rb['finer']['places']} places)", rb["finer"]["counted_more"], ra["finer"]["counted_more"]))
        for what, gb, ga in lines:
            w(f"      {what:38s} row B {_db(gb)} dB, row A {_db(ga)} dB: {_less(gb, ga)}")
        for what, cb, ca in counts:
            gb, ga = (None if c is None else c["more_db"] for c in (cb, ca))
            w(f"      {what:38s} row B {_db(gb)} dB, row A {_db(ga)} dB: {_less(gb, ga)}" + ("" if cb is None or ca is None else f" (+-{math.hypot(cb['more_sigma_db'], ca['more_sigma_db']):.2f})"))
        lines = [(f"{rb['places']} places", rb[label]["total_db"], ra[label]["total_db"])] + ([(f"{rb['finer']['places']} places", rb["finer"]["total_db"], ra["finer"]["total_db"])] if label == TOGETHER else [])
        for what, gb, ga in lines:
            w(f"      over the lone target on a cell, the table's criterion ({what}): row B {_db(gb)} dB, row A {_db(ga)} dB: {_less(gb, ga)} "
              "(the lone target's own loss off its cell is in: row A's range cells are padded, row B's are not)")
    na, nb = (next(c["need"] for c in r["counted"] if c["label"] == "alone") for r in (ra, rb))
    w(f"    the lone target itself, anywhere in its cell: row B's count reaches Pd at {_pm(nb['counted_db'])} dB where its sums say {nb['closed_db']:.2f} ({nb['counted_db'] - nb['closed_db']:+.2f}); "
      f"row A's at {_pm(na['counted_db'])} dB where its sums -- the first-order form its report had until fmcw_radar 0.2.44 -- say {na['closed_db']:.2f} ({na['counted_db'] - na['closed_db']:+.2f}): "
      "row A's guard is half a range cell, the target's own main lobe lies in its training cells, and the noise it stands in there moves with the cell's own; the first-order form takes that leak as a steady rise of the threshold.  "
      f"The report's form is now the CFAR's decision itself and has this term: on the same statistics of row A's map, for a target on a cell, it asks {b['forms']['report_db']:.2f} dB "
      f"where the first-order form asks {b['forms']['first_order_db']:.2f} ({b['forms']['report_db'] - b['forms']['first_order_db']:+.2f})")
    w("  -- the wall's distance (the paths' phases turning together; what Pd " + f"{b['pd']:g}" + " needs more than the lone target, dB; 'counted': the level the count reaches Pd at over the lone target's, on the row's own noise maps) --")
    w("     aside   row B: on a cell   anywhere   over the places         never           counted   row A: on a cell   anywhere   over the places         never           counted   anywhere, A less than B: sums, counted")
    for e in b["by_aside"]:
        cols = []
        for k in ("b", "a"):
            q = e[k]
            c = q["counted"]
            count = f"{'not read':>15s}" if c is None else f"{c['more_db']:+7.2f} +-{c['more_sigma_db']:.2f}"
            cols.append(f"{_db(q['on_a_cell_db'], '+15.2f')}   {_db(q['any_db'], '+8.2f')}   {_db(q['span_db'][0], '+6.2f')} .. {_db(q['span_db'][1], '+6.2f')}   {q['never']:2d} of {len(b['rows'][0]['along']) ** 2}   {count:>15s}")
        less = "" if e["b"]["any_db"] is None or e["a"]["any_db"] is None else f"{e['b']['any_db'] - e['a']['any_db']:+.2f} dB"
        cb, ca = e["b"]["counted"], e["a"]["counted"]
        less_c = "" if cb is None or ca is None else f"{cb['more_db'] - ca['more_db']:+.2f} dB (+-{math.hypot(cb['more_sigma_db'], ca['more_sigma_db']):.2f})"
        w(f"    {e['aside_m']:.2f} m   {cols[0]}   {cols[1]}   {less:>10s}, {less_c}")
    w("  not done: row A's count is on this library's map of row A, not its report's (the report reads a list at the one place the list has: section 11); "
      "the person of section 8 and the fan of section 10 off their cells on row B; row C; a detection in the target's cell or the image's, whichever")
    return L
