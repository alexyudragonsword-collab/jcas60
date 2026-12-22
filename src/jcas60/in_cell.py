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

Two roads (law 4) for row B: these sums, and the CA-CFAR itself run on noise
maps of the ay map's shape with the three paths put in at every place
(:func:`counted`).  Row A has these sums only: at the place its list has they
are its report's figures (section 11), and its report cannot turn the paths'
phases together.  Nothing here changes a number of sections 1-11.
"""
from __future__ import annotations

import math

import numpy as np

from . import body
from . import budget as B
from . import multipath
from . import row_a_scene as RS
from . import sources as S
from .physconst import db, undb
from .vendor.fmcw_radar.processing import cfar as _cfar

KEY = "jcas60.in_cell"
ORDER = (multipath.DIRECT, multipath.ONCE, multipath.TWICE)        # the target first, as a list of targets has it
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
    """label -> (draws, paths) carrier phases: section 9's one phase taken 0, 1 and 2 times, and the report's sets."""
    return {TOGETHER: multipath.turns()[:, list(ORDER)], OWN: RS.any_phase(len(ORDER), 0, int(RS.record("wall")["report"]["targets"][0]["cfar"]["phase_draws"]))}


def maps(s, pfa: float) -> list:
    """The two rows' maps and their CA-CFARs: (name, grid, statistics, guard, training, the points as the map has them)."""
    grid_a = body.grid_a()
    st_a, guard_a, train_a = body.cfar_a(pfa)
    return [("B", body.grid_ay(s), B.cfar_statistics(s, pfa), int(s.sim["cfar_guard"]), int(s.sim["cfar_train"]), lambda pts: list(pts)),
            ("A", grid_a, st_a, guard_a, train_a, lambda pts: RS.as_reported(grid_a, pts))]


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


# ----------------------------------------------------------------------------- row B's second road
def counted(s, pfa: float, pts: list, along: list, cells: dict, runs: list) -> list:
    """The CA-CFAR itself (fmcw_radar's ``ca_cfar_2d``) on noise maps of the ay map's shape (``table.cfar_check``'s, the
    same number of them), the paths put in many times a map -- every one as it is in every packet, the target at one
    of the places of ``along`` x ``along`` from a cell (the places taken in turn), the carrier phases drawn anew every
    time -- and counted in the cell the sums read the target in (``cells``: place -> (rows, cells) from the cell the
    place is counted from).

    ``runs``: (label, how many of the paths, phases turning together or not, the levels [dB] a point at rest on a cell
    reads).  Returns, per run: per level, the detections and trials of every place."""
    key = "jcas60.cfar_monte_carlo"
    n_maps, nr = (int(S.num(f"{key}#{k}").value) for k in ("maps", "range_cells"))
    guard, train = int(s.sim["cfar_guard"]), int(s.sim["cfar_train"])
    grid, m, h = body.grid_ay(s), int(s.n_packets.value), guard + train
    wd = grid.window
    wn, _ = B.range_cells(s.rolloff.value, s.range_window, nr)
    places = [(a, b) for a in along for b in along]
    at = [body.where(grid, p) for p in pts]
    reach = int(math.ceil(max(c - at[0][1] for _, c in at))) + 1
    lo, hi = -(h + 2), reach + h + 2
    t = np.arange(m)
    slow, cell = [], [cells[k] for k in places]
    for a, b in places:                                             # the paths about the cell the target is (a, b) from, that cell's Doppler turned back to row 0
        st = body.slow_times(grid, [p.delay_s for p in pts], [body.moved(grid, p) for p in pts], at[0][1] - b + np.arange(lo, hi + 1)) * np.sqrt([p.weight for p in pts])[:, None, None]
        slow.append(st * np.exp(-2j * np.pi * (at[0][0] - a - m // 2) * t / m)[None, None, :])
    kd, kr = body._positions(m, -1, 1, h), body._positions(nr, -1, reach, h)
    put = np.exp(2j * np.pi * kd[:, None] * t[None, :] / m)
    scale = math.sqrt(float(np.sum(wd ** 2)) * float(np.sum(wn ** 2))) / float(np.sum(wd))
    which = np.arange(kd.size * kr.size).reshape(kd.size, kr.size)
    rng = np.random.default_rng(int(S.num(f"{key}#seed").value))
    rng_p = [np.random.default_rng([int(cfg("seed")), n]) for n in range(len(runs))]
    hits = [np.zeros((len(levels), len(places)), dtype=int) for _, _, _, levels in runs]
    trials = np.zeros(len(places), dtype=int)
    for k in range(n_maps):
        x = np.fft.fft((rng.standard_normal((m, nr)) + 1j * rng.standard_normal((m, nr))) / math.sqrt(2.0) * wn[None, :], axis=1)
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
    return [{"label": label, "levels_db": [float(x) for x in levels], "hits": hits[n].tolist(), "trials": trials.tolist(), "maps": n_maps, "times_a_map": int(kd.size * kr.size)}
            for n, (label, _, _, levels) in enumerate(runs)]


def _sigma(p: float, n: int) -> float:
    return math.sqrt(max(p * (1.0 - p), 0.0) / n)


def second_road(s, pfa: float, pts: list, stats: dict, sw: dict) -> list:
    """Row B's sums against the count, place by place and with the places taken as one: the lone target at its own
    need; the three paths, under either kind of phases, at the lone target's need, at their own, and between."""
    extra = int(cfg("levels_between"))
    runs = [("alone", 1, True, [sw[TOGETHER]["any"]["alone_db"]])]
    for label in (TOGETHER, OWN):
        lo, hi = sw[label]["any"]["alone_db"], sw[label]["any"]["with_db"]
        hi = lo + float(cfg("span_when_never_db")) if hi is None else hi
        runs.append((label, len(pts), label == TOGETHER, [lo + (hi - lo) * k / (extra + 1) for k in range(extra + 2)]))
    out = []
    places = [(a, b) for a in sw["along"] for b in sw["along"]]
    for run in counted(s, pfa, pts, sw["along"], sw["_cells"], runs):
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
        out.append({"label": label, "maps": run["maps"], "times_a_map": run["times_a_map"], "trials_a_place": [min(run["trials"]), max(run["trials"])], "rows": rows})
    return out


# ----------------------------------------------------------------------------- all of it
def build(s, pfa) -> dict:
    pd, near = s.pd.value, float(multipath.cfg("near_aside_m"))
    turn, along = turns(), slides()
    rows, by_aside, near_sweep = [], [], {}
    for name, grid, stats, guard, train, as_map in maps(s, pfa.value):
        pts = as_map(wall_paths(s, near))
        sw = sweep(grid, stats, guard, train, pts, turn, along, pd)
        fine = sweep(grid, stats, guard, train, pts, {TOGETHER: turn[TOGETHER]}, finer(), pd)[TOGETHER]
        row = {"row": name, "pad": grid.pad, "guard": guard, "train": train, **_public(sw), "finer": {"steps": len(finer()), "any": fine["any"], "span_db": fine["span_db"], "never": fine["never"],
                                                                                                    "places": len(finer()) ** 2, "straddle_db": fine["straddle_db"], "total_db": fine["total_db"]}}
        if name == "B":
            row["counted"] = second_road(s, pfa.value, wall_paths(s, near), stats, sw)
        rows.append(row)
        near_sweep[name] = sw[TOGETHER]
    for d_m in (float(x) for x in multipath.cfg("asides_m")):
        entry = {"aside_m": d_m}
        for name, grid, stats, guard, train, as_map in maps(s, pfa.value):
            got = near_sweep[name] if d_m == near else sweep(grid, stats, guard, train, as_map(wall_paths(s, d_m)), {TOGETHER: turn[TOGETHER]}, along, pd)[TOGETHER]
            entry[name.lower()] = {"on_a_cell_db": None if got["on_a_cell"] is None else got["on_a_cell"]["more_db"], "any_db": got["any"]["more_db"], "span_db": got["span_db"], "never": got["never"],
                                   "limit_min": got["limit_min"], "any_limit": got["any"]["limit"]}
        by_aside.append(entry)
    return {"aside_m": near, "pd": pd, "draws": {k: int(v.shape[0]) for k, v in turn.items()}, "rows": rows, "by_aside": by_aside}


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


def render(b: dict) -> list:
    L = ["", f"== 12. where in its cell the target lies: section 9's wall {b['aside_m']:g} m beside the line of sight, rows B and A read one way (jcas60.in_cell) =="]
    w = L.append
    along = b["rows"][0]["along"]
    w(f"  sections 8-10 put the target on a cell for every row; here each row's grid is slid until the target is {along[0]:+g} .. {along[-1]:+g} Doppler rows x {along[0]:+g} .. {along[-1]:+g} CFAR cells from a cell, "
      "and it is read as section 11 reads row A: at the cell the target alone is strongest in, the other paths summed as fields there and in its training cells")
    w("  'more' is what Pd " + f"{b['pd']:g}" + " needs with the wall over what the target needs alone at the same place; 'anywhere' takes the places as one, against the lone target taken the same way; "
      "SNRs are the cell SNR of a point at rest on a cell")
    for r in b["rows"]:
        cells = "a CFAR cell is " + ("a range cell" if r["pad"] == 1 else f"1/{r['pad']} of a range cell")
        w(f"  -- row {r['row']} ({'two roads' if r['row'] == 'B' else 'these sums only'}; {cells}; guard {r['guard']}, training {r['train']} cells; a lone target on a cell needs {r['on_a_cell_db']:.2f} dB) --")
        w("    the lone target's loss to the grid, at its strongest cell [dB]: " + "; ".join(f"{a:+.2f} rows: " + " ".join(f"{v:.2f}" for v in line) for a, line in zip(r["along"], r["grid_loss_db"]))
          + f"; anywhere in its cell it needs {r[TOGETHER]['straddle_db']:+.2f} dB more than on a cell")
        for label in (TOGETHER, OWN):
            q = r[label]
            on = q["on_a_cell"]
            w(f"    {LABELS[label]}: more {_db(q['span_db'][0]).strip()} .. {_db(q['span_db'][1]).strip()} dB; never at {q['never']} of {r['places']} places (the ceiling down to {q['limit_min']:.3f}); "
              f"on a cell {_db(None if on is None else on['more_db']).strip()} dB; anywhere {_db(q['any']['more_db']).strip()} dB (ceiling {q['any']['limit']:.3f})")
            _grid(L, r["along"], q["more_db"], " dB")
        f = r["finer"]
        w(f"    {f['places']} places ({f['steps']} a side), phases turning together: anywhere {_db(f['any']['more_db']).strip()} dB, the lone target {f['straddle_db']:+.2f} dB over on a cell; "
          f"more {_db(f['span_db'][0]).strip()} .. {_db(f['span_db'][1]).strip()} dB, never at {f['never']}")
        for c in r.get("counted", []):
            what = "the lone target" if c["label"] == "alone" else LABELS[c["label"]]
            w(f"    row B's second road, {what}: the CA-CFAR run on {c['maps']} noise maps, the paths put in {c['times_a_map']} times in each, the places in turn "
              f"({c['trials_a_place'][0]} .. {c['trials_a_place'][1]} times a place), counted in the target's strongest cell")
            for q in c["rows"]:
                w(f"      at {q['level_db']:6.2f} dB: anywhere counted {q['any_counted']:.4f}, closed {q['any_closed']:.4f} ({q['any_counted'] - q['any_closed']:+.4f}; sigma {q['any_sigma']:.4f}); "
                  f"place by place within {q['worst_diff']:.3f}, {q['worst_sigmas']:.2f} sigma at the worst")
    rb, ra = b["rows"]
    w("  -- the two rows side by side: what the wall costs, and what the wider band is worth beside it --")
    for label in (TOGETHER, OWN):
        w(f"    {LABELS[label]}:")
        lines = [("on a cell (sections 9 and 11's place)", rb[label]["on_a_cell"]["more_db"], ra[label]["on_a_cell"]["more_db"]),
                 (f"anywhere in its cell ({rb['places']} places)", rb[label]["any"]["more_db"], ra[label]["any"]["more_db"])]
        if label == TOGETHER:
            lines.append((f"anywhere in its cell ({rb['finer']['places']} places)", rb["finer"]["any"]["more_db"], ra["finer"]["any"]["more_db"]))
        for what, gb, ga in lines:
            w(f"      {what:38s} row B {_db(gb)} dB, row A {_db(ga)} dB: {_less(gb, ga)}")
        lines = [(f"{rb['places']} places", rb[label]["total_db"], ra[label]["total_db"])] + ([(f"{rb['finer']['places']} places", rb["finer"]["total_db"], ra["finer"]["total_db"])] if label == TOGETHER else [])
        for what, gb, ga in lines:
            w(f"      over the lone target on a cell, the table's criterion ({what}): row B {_db(gb)} dB, row A {_db(ga)} dB: {_less(gb, ga)} "
              "(the lone target's own loss off its cell is in: row A's range cells are padded, row B's are not)")
    w("  -- the wall's distance (the paths' phases turning together; row B at " + f"{b['aside_m']:g}" + " m has the count above, the rest are these sums only; what Pd " + f"{b['pd']:g}" + " needs more than the lone target, dB) --")
    w("     aside   row B: on a cell   anywhere   over the places         never   row A: on a cell   anywhere   over the places         never   anywhere, A less than B")
    for e in b["by_aside"]:
        cols = []
        for k in ("b", "a"):
            q = e[k]
            cols.append(f"{_db(q['on_a_cell_db'], '+15.2f')}   {_db(q['any_db'], '+8.2f')}   {_db(q['span_db'][0], '+6.2f')} .. {_db(q['span_db'][1], '+6.2f')}   {q['never']:2d} of {len(b['rows'][0]['along']) ** 2}")
        less = "" if e["b"]["any_db"] is None or e["a"]["any_db"] is None else f"{e['b']['any_db'] - e['a']['any_db']:+.2f} dB"
        w(f"    {e['aside_m']:.2f} m   {cols[0]}   {cols[1]}   {less:>10s}")
    w("  not done: row A across its cell on a second road (its report at the list's own place is section 11; the paths' phases turning together have none on row A); "
      "the person of section 8 and the fan of section 10 off their cells on row B; row C; a detection in the target's cell or the image's, whichever")
    return L
