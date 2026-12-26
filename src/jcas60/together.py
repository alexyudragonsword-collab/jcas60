"""The person, the wall and the fan in one scene (example 04 section 13).

Sections 8-10 take the table's target apart one way at a time: a person as
eight points, a wall beside a point, a fan over a point.  Each says what Pd
needs more than the table's one point.  A room has all three at once, and
the question here is whether those figures may be added.

The scene is made of the same parts, each as its own section has it: the
person of section 8 (:func:`jcas60.body.points`, the torso on a cell), every
one of its points with its two images in section 9's wall
(:func:`jcas60.multipath.images`), and section 10's fan over the line of
sight (:class:`jcas60.clutter.Blades`).  What is read is the cell section 8
reads the person in -- the strongest of the person alone, in the mean over
its points' carrier phases -- and, where the wall moves it, the strongest
cell of the person and its images together.  Beside every scene stands the
same scene with one point of the whole RCS in the torso's place: the parts
whose costs are added.

Carrier phases.  A point's place on the body is not known to a wavelength:
every point has a phase of its own (section 8).  Its images turn 1 and 2
times a phase phi as the person moves (section 9), and the points' phis are
not each its own: how much longer the path over the wall is than the direct
one changes little with the point's range, so the geometry gives every point
an offset from the torso's phi (:func:`offsets`).  That is the reading here;
'every point its own phi' and 'all one phi' stand beside it.  The fan's
points have phases of their own and the fan may be at any angle (section 10).

Two roads (law 4) on row B: the CA-CFAR's decision with the scene's field on
the cell and its training cells as the mean (``budget.cfar_pd_fields``),
averaged over the draws; and the CA-CFAR itself run on noise maps with the
scene put in (:func:`counted`).  Row A has the closed form only.  Nothing
here changes a number of sections 1-12.
"""
from __future__ import annotations

import math
from functools import lru_cache

import numpy as np
from scipy.optimize import brentq

from . import body, clutter, multipath
from . import budget as B
from . import config
from . import sources as S
from .physconst import C0, db, undb
from .sources import Num
from .vendor.fmcw_radar.processing import cfar as _cfar

KEY = "jcas60.together"
GEOMETRY, OWN, SAME = "geometry", "own", "same"
PHASES = {GEOMETRY: "every point's phi offset from the torso's as the geometry has it", OWN: "every point its own phi", SAME: "all points one phi"}
POINT, PERSON = "one point", "the person"
HIGH_DB = 80.0                      # where a scene that never reaches Pd is read (``body._need``'s upper end)
SLOPE_DB = 0.05                     # the step Pd's rise with the SNR is read over, either side of the need


def cfg(name: str):
    return S.raw(f"{KEY}#{name}")


# ----------------------------------------------------------------------------- the parts
def person(g: B.Geometry) -> list:
    """Section 8's eight points at the instant of the choice, seen from the radar."""
    return body.place(g, body.points(str(cfg("instant"))), float(body.cfg("radar_height_m")))


def whole(placed: list) -> body.Placed:
    """One point of the whole RCS in the torso's place, moving as the torso does."""
    torso = placed[body.TORSO]
    return body.Placed(POINT, torso.delay_s, torso.path_rate_mps, 1.0)


def layout(g: B.Geometry, p: body.Placed, aside_m: float) -> multipath.Layout:
    """Section 9's wall ``aside_m`` beside the line of sight, for a point at its own slant range."""
    return multipath.Layout(aside_m, aside_m, g.r_tx_m + (p.delay_s - g.delay_s) * C0 / 2.0)


def mirrored(g: B.Geometry, placed: list, aside_m: float) -> tuple:
    """(over the wall on one leg, on both legs): every point's two images, in the points' order."""
    surface, (m_tx, m_rx) = multipath.wall(), multipath.exponents()
    pairs = [multipath.images(p, layout(g, p, aside_m), surface, m_tx, m_rx, (f"{p.name}, one leg", f"{p.name}, both legs")) for p in placed]
    return [a for a, _ in pairs], [b for _, b in pairs]


def offsets(g: B.Geometry, placed: list, aside_m: float, wavelength_m: float, first: int = body.TORSO) -> np.ndarray:
    """(points,) rad: every point's phi less that of point ``first`` -- the one-leg path is longer than the direct one
    by the image's distance less the point's own, and that differs from point to point by a fraction of a wavelength."""
    extra = np.array([lay.image_m - lay.slant_m for lay in (layout(g, p, aside_m) for p in placed)])
    return -2.0 * np.pi * (extra - extra[first]) / wavelength_m


def fan_radius_m() -> float:
    return S.num(f"{clutter.SPANS}#radius_m@span_in={float(clutter.cfg('fan')['span_in']):g}").value


def fans() -> list:
    """The fan's RCS over the choice's, in the order printed [dB]."""
    return [float(x) for x in cfg("fans_db")]


def walls(with_fan: bool = False) -> list:
    """The wall's distances [m]; ``with_fan``: those a fan over the line of sight has room beside."""
    radius = fan_radius_m()
    return [float(x) for x in cfg("walls_m") if not with_fan or float(x) > radius]


# ----------------------------------------------------------------------------- a row's cells about the torso
def window(grid: body.Grid, guard: int, train: int, torso: body.Placed, parts: list, reach_m: float) -> clutter.Window:
    """Section 10's cells (every Doppler row, the torso on a cell) over the range cells that hold every point of
    ``parts``, the fan's blades ``reach_m`` either side of the torso, and the training cells of a cell at either end."""
    m, h = grid.window.size, guard + train
    r0, c0 = body.where(grid, torso)
    at = [(body.where(grid, p)[1] - c0) * grid.pad for p in parts] + [sign * 2.0 * reach_m / C0 * grid.cells_per_s * grid.pad for sign in (-1.0, 1.0)]
    lo, hi = int(math.floor(min(at))) - h - 2, int(math.ceil(max(at))) + h + 2
    rows, cells = r0 + np.arange(m) - m // 2, c0 + np.arange(lo, hi + 1) / grid.pad
    kernel = body._kernel(grid, rows)
    one = clutter._amps(kernel, body.slow_times(grid, [torso.delay_s], [body.moved(grid, torso)], cells))[0]
    return clutter.Window(grid, guard, train, rows, cells, m // 2, -lo, kernel, one, float(abs(one[m // 2, -lo]) ** 2))


def amps(win: clutter.Window, placed: list) -> np.ndarray:
    """(points, rows, cells): the points on the window's cells, each at its weight, against the one point's cell."""
    return clutter._amps(win.kernel, clutter._slow(win, placed)) / math.sqrt(win.unit)


def strongest(win: clutter.Window, *fields) -> tuple:
    """(row, cell) of the window's cell that is strongest in the mean over the carrier phases (the sum of the points'
    powers), among the cells whose training cells the window holds whole."""
    h = win.half
    mean = sum((np.abs(a) ** 2).sum(axis=0) for a in fields)[:, h:-h]
    i, j = np.unravel_index(int(np.argmax(mean)), mean.shape)
    return int(i), int(j) + h


# ----------------------------------------------------------------------------- the draws
def drawn(n_points: int, n_fan: int, n_angles: int) -> dict:
    """The carrier phases of every draw: the points' own (section 8's draws, so the person alone is section 8's
    figure), phi (one: in even steps round the circle, in any order, as section 9 takes it; and one a point), the
    fan's points', and which of the fan's angles the draw has (in turn)."""
    own = body.phases(n_points)
    n = own.shape[0]
    rng = np.random.default_rng(int(cfg("seed")))
    turn = lambda *shape: np.exp(2j * np.pi * rng.uniform(size=shape))      # noqa: E731
    return {"n": n, "points": own, "phi": np.exp(2j * np.pi * rng.permutation((np.arange(n) + 0.5) / n))[:, None], "phis": turn(n, n_points), "fan": turn(n, n_fan), "angle": np.arange(n) % n_angles}


def phi_of(d: dict, mode: str, delta: np.ndarray) -> np.ndarray:
    """(draws, points): every point's phi under one of :data:`PHASES`."""
    if mode == OWN:
        return d["phis"]
    return d["phi"] * (np.exp(1j * delta)[None, :] if mode == GEOMETRY else np.ones((1, delta.size)))


# ----------------------------------------------------------------------------- closed form
class Row:
    """One row's sums: the parts' values on a cell and its training cells, made when first asked for."""

    def __init__(self, s, g: B.Geometry, grid: body.Grid, stats: dict, guard: int, train: int):
        self.s, self.g, self.grid, self.stats = s, g, grid, stats
        self.placed = person(g)
        self.one = whole(self.placed)
        self.far = max(walls())
        self.fan = clutter.fan(s)
        self.room = clutter.room(g)
        images = [p for pair in mirrored(g, self.placed + [self.one], self.far) for p in pair]
        self.win = window(grid, guard, train, self.one, self.placed + images, self.fan.radius_m)
        self.cells = body.Cells(grid, stats, guard, train)
        self.blades = clutter.Blades(self.win, g, self.room, self.fan, multipath.exponents())
        self.steps = clutter.angles(self.fan)
        self.draws = drawn(len(self.placed), self.fan.blades * self.fan.points, len(self.steps))
        self._amps, self._fan = {}, {}

    # -- the parts on the window
    def direct(self, who: str) -> np.ndarray:
        return self._made((who, None, 0), lambda: self.placed if who == PERSON else [self.one])

    def image(self, who: str, aside_m: float, order: int) -> np.ndarray:
        return self._made((who, aside_m, order), lambda: mirrored(self.g, self.placed if who == PERSON else [self.one], aside_m)[order - 1])

    def _made(self, key: tuple, placed) -> np.ndarray:
        if key not in self._amps:
            self._amps[key] = amps(self.win, placed())
        return self._amps[key]

    def cell(self, who: str = PERSON, aside_m: float | None = None) -> tuple:
        """Where the scene is read: the strongest cell of the person (or the one point) alone, or with its images."""
        if aside_m is None:
            return strongest(self.win, self.direct(who))
        return strongest(self.win, self.direct(who), self.image(who, aside_m, 1), self.image(who, aside_m, 2))

    def delta(self, who: str, aside_m: float) -> np.ndarray:
        return offsets(self.g, self.placed, aside_m, self.grid.wavelength_m) if who == PERSON else np.zeros(1)

    # -- a scene's field on a cell and its training cells, draw by draw
    def field(self, at: tuple, who: str, aside_m: float | None = None, fan_db: float | None = None, mode: str = GEOMETRY) -> np.ndarray:
        """(draws, 1 + training cells), in units of the one point's cell."""
        d, patch = self.draws, lambda a: self.cells.patch(a, *at, around=True)      # noqa: E731
        own = d["points"] if who == PERSON else np.ones((d["n"], 1), dtype=complex)
        out = own @ patch(self.direct(who))
        if aside_m is not None:
            phi = phi_of(d, mode, self.delta(who, aside_m))
            out = out + (own * phi) @ patch(self.image(who, aside_m, 1)) + (own * phi ** 2) @ patch(self.image(who, aside_m, 2))
        if fan_db is not None:
            out = out + math.sqrt(undb(fan_db)) * self.fan_field(at)
        return out

    def fan_field(self, at: tuple) -> np.ndarray:
        """(draws, 1 + training cells): the fan at the choice's RCS on a cell's cells -- every draw at its angle."""
        if at not in self._fan:
            d = self.draws
            out = np.empty((d["n"], 1 + int(self.cells.mask.sum())), dtype=complex)
            for k, indices in enumerate(self.steps):
                patch = self.cells.patch(clutter._amps(self.win.kernel, self.blades.fan_at(indices)[1]), *at, around=True) / math.sqrt(self.win.unit)
                out[d["angle"] == k] = d["fan"][d["angle"] == k] @ patch
            self._fan[at] = out
        return self._fan[at]

    def read(self, field: np.ndarray, pd: float) -> dict:
        """What Pd needs of the table's SNR with that field on the cell and its training cells -- and how far the
        draws' being so many and no more leaves that figure open (``need_sigma_db``; ``_lean``: draw by draw)."""
        coords = self.cells.coords(field)
        cell, ring = np.abs(field[:, 0]) ** 2, np.mean(np.abs(field[:, 1:]) ** 2, axis=1)
        need, top = need_of(lambda snr: self.pd(coords, snr), pd), self.pds(coords, HIGH_DB)
        out = {"need_db": need, "need_sigma_db": None, "slope_per_db": None, "cell_db": db(float(cell.mean())), "cell_low_db": db(float(np.quantile(cell, 0.1))),
               "ring_db": db(float(ring.mean())), "ceiling": float(top.mean()), "ceiling_sigma": _spread(top), "_coords": coords, "_lean": None}
        if need is not None:
            slope = (self.pd(coords, need + SLOPE_DB) - self.pd(coords, need - SLOPE_DB)) / (2.0 * SLOPE_DB)
            out["_lean"] = -(self.pds(coords, need) - pd) / slope
            out["need_sigma_db"], out["slope_per_db"] = _spread(out["_lean"]), slope
        return out

    def pds(self, coords: np.ndarray, snr_db: float) -> np.ndarray:
        """(draws,): Pd of every draw at that table SNR."""
        return np.asarray(B.cfar_pd_fields(coords, self.stats, undb(snr_db)), dtype=float)

    def pd(self, coords: np.ndarray, snr_db: float) -> float:
        return float(self.pds(coords, snr_db).mean())


def _spread(per_draw: np.ndarray) -> float:
    """One sigma of a mean over the draws, taking them as drawn each on its own."""
    return float(np.std(per_draw) / math.sqrt(per_draw.size))


def need_of(pd_of, pd: float) -> float | None:
    """The SNR [dB] at which ``pd_of`` reaches ``pd`` (None: it never does)."""
    if pd_of(HIGH_DB) < pd:
        return None
    return float(brentq(lambda x: pd_of(x) - pd, -20.0, HIGH_DB, xtol=1e-10))


def scenes() -> list:
    """(wall [m] or None, fan [dB over the choice's] or None) of every scene, the bare one first."""
    out = [(None, None)] + [(w, None) for w in walls()] + [(None, f) for f in fans()]
    return out + [(w, f) for w in walls(with_fan=True) for f in fans()]


def label(wall_m: float | None, fan_db: float | None) -> str:
    parts = ([] if wall_m is None else [f"wall {wall_m:g} m"]) + ([] if fan_db is None else [f"fan {float(clutter.cfg('fan')['rcs_dbsm']) + fan_db:g} dBsm"])
    return " + ".join(parts) or "alone"


def closed(row: Row, pd: float) -> dict:
    """Every scene on one row: the one point's and the person's need, read in the cell the person alone is read in
    (the one point: its own); the parts' costs added against the scene's; and, where the wall moves it, the person
    read in the strongest cell of the person and its images.  ``*_sigma_db``: what the number of draws leaves open
    (the scenes share their draws, so a difference of two is known better than either)."""
    at = {POINT: row.cell(POINT), PERSON: row.cell(PERSON)}
    base = row.read(row.field(at[POINT], POINT), pd)
    out = {"one_point_db": base["need_db"], "cell": [at[PERSON][0] - row.win.i0, at[PERSON][1] - row.win.j0], "rows": []}
    more, lean = {}, {}

    def kept(q: dict) -> dict:
        return {**{k: v for k, v in q.items() if k != "_lean"}, "more_db": None if q["need_db"] is None else q["need_db"] - base["need_db"]}
    for wall_m, fan_db in scenes():
        entry = {"wall_m": wall_m, "fan_db": fan_db, "label": label(wall_m, fan_db)}
        for who in (POINT, PERSON):
            q = row.read(row.field(at[who], who, wall_m, fan_db), pd)
            entry[who] = kept(q)
            more[(who, wall_m, fan_db)], lean[(who, wall_m, fan_db)] = entry[who]["more_db"], q["_lean"]
        parts = [(PERSON, None, None)] + [(POINT, w, f) for w, f in ((wall_m, None), (None, fan_db)) if (w, f) != (None, None)]
        whole = (PERSON, wall_m, fan_db)
        entry["parts_db"] = entry["over_parts_db"] = entry["over_parts_sigma_db"] = None
        if all(more[k] is not None for k in parts):
            entry["parts_db"] = float(sum(more[k] for k in parts))
            if more[whole] is not None:
                entry["over_parts_db"], entry["over_parts_sigma_db"] = more[whole] - entry["parts_db"], _spread(lean[whole] - sum(lean[k] for k in parts))
        if wall_m is not None:
            there = row.cell(PERSON, wall_m)
            entry["strongest"] = {"cell": [there[0] - row.win.i0, there[1] - row.win.j0], "same": there == at[PERSON]}
            if there != at[PERSON]:
                entry["strongest"].update({k: v for k, v in kept(row.read(row.field(there, PERSON, wall_m, fan_db), pd)).items() if not k.startswith("_")})
        out["rows"].append(entry)
    out["phases"] = []
    for wall_m in walls():
        got = {mode: {k: v for k, v in kept(row.read(row.field(at[PERSON], PERSON, wall_m, None, mode), pd)).items() if k in ("need_db", "need_sigma_db", "more_db", "ceiling", "ceiling_sigma", "cell_low_db")}
               for mode in PHASES}
        out["phases"].append({"wall_m": wall_m, "offsets_deg": [float(x) for x in np.degrees(offsets(row.g, row.placed, wall_m, row.grid.wavelength_m))], **got})
    return out


# ----------------------------------------------------------------------------- the second road (row B)
def counted(s, pfa: float, row: Row, runs: list, maps: int | None = None) -> list:
    """The CA-CFAR itself (fmcw_radar's ``ca_cfar_2d``) on noise maps of the ay map's shape (``table.cfar_check``'s,
    the same number of them) with scenes put in side by side along range -- every point and every image as it is in
    every packet, the fan at an angle drawn anew, all carrier phases drawn anew for every scene (the points' phis offset
    as the geometry has them) -- and counted in the cell the sums read the person in.

    ``runs``: dicts of ``who``, ``wall_m``, ``fan_db`` and ``levels_db`` (the table's SNR).  All runs share the noise
    and the phases: what differs between two of them is the scene."""
    key = "jcas60.cfar_monte_carlo"
    nr = int(S.num(f"{key}#range_cells").value)
    maps = int(S.num(f"{key}#maps").value) if maps is None else int(maps)       # another number of them: to look into a difference, not for the section
    win, grid = row.win, row.grid
    m, width = grid.window.size, win.cells.size
    wd = grid.window
    wn, _ = B.range_cells(s.rolloff.value, s.range_window, nr)
    back = np.exp(-2j * np.pi * (win.rows[win.i0] - m // 2) * np.arange(m) / m)          # the torso's Doppler turned back to row 0

    def slow(placed):
        return clutter._slow(win, placed) * back[None, None, :]                          # (points, cells, packets)
    parts = {}
    for who in sorted({r["who"] for r in runs}):
        placed = row.placed if who == PERSON else [row.one]
        parts[(who, None, 0)] = slow(placed)
        for wall_m in sorted({r["wall_m"] for r in runs if r["who"] == who and r["wall_m"] is not None}):
            for order, images in zip((1, 2), mirrored(row.g, placed, wall_m)):
                parts[(who, wall_m, order)] = slow(images)
    fan_slow = [row.blades.fan_at(indices)[1] * back[None, None, :] for indices in row.steps]
    at = np.arange(0, nr - width + 1, width)
    cell = {who: row.cell(who) for who in (POINT, PERSON)}
    scale = math.sqrt(float(np.sum(wd ** 2)) * float(np.sum(wn ** 2)) / win.unit) / float(np.sum(wd))
    rng = np.random.default_rng([int(S.num(f"{key}#seed").value), int(cfg("seed"))])
    rng_p = np.random.default_rng([int(cfg("seed")), 1])
    n_points, n_fan = len(row.placed), fan_slow[0].shape[0]
    hits = [np.zeros(len(r["levels_db"]), dtype=int) for r in runs]
    for _ in range(maps):
        x = np.fft.fft((rng.standard_normal((m, nr)) + 1j * rng.standard_normal((m, nr))) / math.sqrt(2.0) * wn[None, :], axis=1)
        own = np.exp(2j * np.pi * rng_p.uniform(size=(at.size, n_points)))
        phi = np.exp(2j * np.pi * rng_p.uniform(size=at.size))
        psi = np.exp(2j * np.pi * rng_p.uniform(size=(at.size, n_fan)))
        angle = rng_p.integers(len(row.steps), size=at.size)
        fan_frame = np.zeros((m, nr), dtype=complex)
        for b, c in enumerate(at):
            fan_frame[:, c:c + width] = np.tensordot(psi[b], fan_slow[angle[b]], axes=1).T
        frames = {}
        for q, run in enumerate(runs):
            who, wall_m = run["who"], run["wall_m"]
            if (who, wall_m) not in frames:
                frame = np.zeros((m, nr), dtype=complex)
                delta = np.exp(1j * row.delta(who, wall_m)) if wall_m is not None else None
                for b, c in enumerate(at):
                    turn = own[b] if who == PERSON else np.ones(1, dtype=complex)
                    part = np.tensordot(turn, parts[(who, None, 0)], axes=1)
                    if wall_m is not None:
                        for order in (1, 2):
                            part = part + np.tensordot(turn * (phi[b] * delta) ** order, parts[(who, wall_m, order)], axes=1)
                    frame[:, c:c + width] = part.T
                frames[(who, wall_m)] = frame
            field = frames[(who, wall_m)] + (0.0 if run["fan_db"] is None else math.sqrt(undb(run["fan_db"])) * fan_frame)
            i, j = cell[who][0] - win.i0, cell[who][1]
            for k, level in enumerate(run["levels_db"]):
                det = _cfar.ca_cfar_2d(np.abs(np.fft.fft((x + math.sqrt(undb(level)) * scale * field) * wd[:, None], axis=0)) ** 2, win.guard, win.train, pfa)[1]
                hits[q][k] += int(det[i % m, at + j].sum())
    trials = maps * at.size
    return [{**run, "maps": maps, "scenes_a_map": int(at.size), "trials": trials, "pd": [float(h / trials) for h in hits[q]]} for q, run in enumerate(runs)]


def _sigma(p: float, n: int) -> float:
    """One sigma of a share counted in ``n`` trials."""
    return math.sqrt(max(p * (1.0 - p), 0.0) / n)


def second_road(s, pfa: float, row: Row, sums: dict, pd: float) -> list:
    """Row B's sums against the count.  Every scene the sums give a need for: at that level and a step either side (the
    level the count reaches Pd at is read off those three), and far above it, where Pd has stopped rising.  The scenes
    the sums say never reach Pd: at levels above the one point's need, to see the count stay under Pd as well."""
    step, high = float(cfg("bracket_db")), [sums["one_point_db"] + float(x) for x in cfg("over_one_point_db")]
    runs = [{"who": POINT, "wall_m": None, "fan_db": None, "need_db": sums["one_point_db"], "need_sigma_db": 0.0, "_coords": sums["_one"]}]
    runs += [{"who": PERSON, "wall_m": e["wall_m"], "fan_db": e["fan_db"], "need_db": e[PERSON]["need_db"], "need_sigma_db": e[PERSON]["need_sigma_db"], "_coords": e[PERSON]["_coords"]}
             for e in sums["rows"]]
    for run in runs:
        run["levels_db"] = high if run["need_db"] is None else [run["need_db"] + k * step for k in (-1, 0, 1)] + high[-1:]
    out = []
    for run, got in zip(runs, counted(s, pfa, row, runs)):
        per = [row.pds(run["_coords"], level) for level in run["levels_db"]]
        closed_pd = [float(x.mean()) for x in per]
        sigma = [math.hypot(_sigma(e, got["trials"]), _spread(x)) for e, x in zip(closed_pd, per)]
        entry = {"label": POINT if run["who"] == POINT else f"{PERSON}, {label(run['wall_m'], run['fan_db'])}", "who": run["who"], "wall_m": run["wall_m"], "fan_db": run["fan_db"],
                 "levels_db": run["levels_db"], "counted": got["pd"], "closed": closed_pd, "sigmas": [(c - e) / max(sg, 1.0 / got["trials"]) for c, e, sg in zip(got["pd"], closed_pd, sigma)],
                 "trials": got["trials"], "maps": got["maps"], "scenes_a_map": got["scenes_a_map"], "need_closed_db": run["need_db"], "need_counted_db": None, "need_sigma_db": None,
                 "slope_per_db": None}
        if run["need_db"] is not None:
            k = 0 if got["pd"][1] >= pd else 1
            slope = (got["pd"][k + 1] - got["pd"][k]) / step
            entry["slope_per_db"] = slope
            if slope > 0.0:
                entry["need_counted_db"] = run["levels_db"][1] + (pd - got["pd"][1]) / slope
                entry["need_sigma_db"] = math.hypot(_sigma(got["pd"][1], got["trials"]) / slope, run["need_sigma_db"])
        out.append(entry)
    return out


# ----------------------------------------------------------------------------- all of it
def _public(node):
    if isinstance(node, dict):
        return {k: _public(v) for k, v in node.items() if not k.startswith("_")}
    if isinstance(node, list):
        return [_public(v) for v in node]
    return node


def build(s, pfa: Num) -> dict:
    """The section.  For the one set-up every row has (law 2) it is built once and handed out again: example 04 and
    the tests of this section read the same one."""
    return _built(pfa.value) if s is config.setup() else _build(s, pfa.value)


@lru_cache(maxsize=1)
def _built(pfa: float) -> dict:
    return _build(config.setup(), pfa)


def _build(s, pfa: float) -> dict:
    g, pd = B.geometry(s, "monostatic"), s.pd.value
    st_a, guard_a, train_a = body.cfar_a(pfa)
    grids = (("b", body.grid_ay(s), B.cfar_statistics(s, pfa), int(s.sim["cfar_guard"]), int(s.sim["cfar_train"])), ("a", body.grid_a(), st_a, guard_a, train_a))
    out = {"pd": pd, "instant": str(cfg("instant")), "walls_m": walls(), "walls_with_fan_m": walls(with_fan=True), "fans_db": fans(), "fan_rcs_dbsm": float(clutter.cfg("fan")["rcs_dbsm"]),
           "fan_radius_m": fan_radius_m(), "phases": list(PHASES), "speed_mps": body.gait()["speed_mps"], "table_speed_mps": s.velocity_mps.value}
    for name, grid, stats, guard, train in grids:
        row = Row(s, g, grid, stats, guard, train)
        sums = closed(row, pd)
        sums["_one"] = row.read(row.field(row.cell(POINT), POINT), pd)["_coords"]
        sums["draws"], sums["angles"], sums["cells"] = row.draws["n"], len(row.steps), int(row.win.cells.size)
        if name == "b":
            sums["counted"] = second_road(s, pfa, row, sums, pd)
        out[name] = _public(sums)
    return out


# ----------------------------------------------------------------------------- printing
def _db(x, fmt: str = "+6.2f", none: str = "never") -> str:
    return none.rjust(len(format(0.0, fmt))) if x is None else format(x, fmt)


def _pm(x, sigma, fmt: str = "+.2f", none: str = "never") -> str:
    """A figure and what the draws leave open of it."""
    return none if x is None else f"{format(x, fmt)} +-{sigma:.2f}"


def _reach(q: dict) -> str:
    """A scene's cost and how high Pd gets at any SNR."""
    return f"{_pm(q['more_db'], q['need_sigma_db'])} dB (Pd to {q['ceiling']:.3f} +-{q['ceiling_sigma']:.3f})"


def render(b: dict) -> list:
    L: list = []
    w = L.append
    rows = (("B (1.76 GHz)", b["b"]), ("A (4 GHz), closed only", b["a"]))
    w(f"== 13. the person, the wall and the fan in one scene: may the costs of sections 8-10 be added? (section 8's person, {b['instant']}, the torso on a cell; {KEY}) ==")
    w("  the scene: section 8's eight points; every one with its two images in section 9's wall (over it on one leg, on both); section 10's fan over the line of sight, at any angle")
    w(f"  walls {', '.join(format(x, 'g') for x in b['walls_m'])} m beside the line of sight; fans of {', '.join(format(b['fan_rcs_dbsm'] + x, 'g') for x in b['fans_db'])} dBsm; "
      f"a fan of radius {b['fan_radius_m']:.2f} m has no room beside a wall nearer than that: those scenes are left out")
    w("  read in the cell section 8 reads the person in (the strongest of the person alone, in the mean over its points' phases); 'more': what Pd needs over the one point alone, in the table's SNR")
    w(f"  the parts: the person alone (section 8's figure), and one point of the whole RCS in the torso's place beside the same wall and under the same fan -- sections 9 and 10 at the torso's "
      f"{b['speed_mps']:g} m/s (theirs are at the table's {b['table_speed_mps']:g} m/s); 'added': their costs summed")
    w("  phases: every point its own; its images 1 and 2 times its phi; the points' phis offset from the torso's as the geometry has them (below: the two other readings)")
    w(f"  +-: one sigma of what the number of draws leaves open ({b['b']['draws']} of them, section 8's; all scenes on the same draws, so 'together less added' is known better than either of the two)")
    for name, r in rows:
        w(f"  -- row {name}: the one point alone needs {r['one_point_db']:.2f} dB; the person is read {r['cell'][0]:+d} rows, {r['cell'][1]:+d} CFAR cells from the torso's; {r['draws']} draws over {r['angles']} angles of the fan --")
        w(f"  {'scene':>28s} {'the one point: more':>20s} {'the person: cell, mean':>23s} {'one draw in ten under':>22s} {'training cells hold':>20s} {'Pd ' + format(b['pd'], 'g') + ' needs':>13s} {'more':>15s} "
          f"{'the parts added':>16s} {'together less added':>20s} {'Pd at any SNR up to':>20s}")
        for e in r["rows"]:
            p, q = e[POINT], e[PERSON]
            w(f"  {e['label']:>28s} {_db(p['more_db'], '+17.2f')} dB {q['cell_db']:20.2f} dB {q['cell_low_db']:19.2f} dB {q['ring_db']:17.2f} dB {_db(q['need_db'], '10.2f')} dB {_pm(q['more_db'], q['need_sigma_db']):>12s} dB "
              f"{_db(e['parts_db'], '+13.2f')} dB {_pm(e['over_parts_db'], e['over_parts_sigma_db'], none='—'):>17s} dB {q['ceiling']:12.3f} +-{q['ceiling_sigma']:.3f}")
        moved = [e for e in r["rows"] if e.get("strongest") and not e["strongest"]["same"]]
        if moved:
            w("  read instead in the strongest cell of the person and its images (where the wall moves it):")
            for e in moved:
                q = e["strongest"]
                w(f"  {e['label']:>28s} {'':>20s} {q['cell_db']:20.2f} dB {q['cell_low_db']:19.2f} dB {q['ring_db']:17.2f} dB {_db(q['need_db'], '10.2f')} dB {_pm(q['more_db'], q['need_sigma_db']):>12s} dB "
                  f"{'':>19s} {'':>20s} {q['ceiling']:12.3f} +-{q['ceiling_sigma']:.3f}   ({q['cell'][0] - r['cell'][0]:+d} rows, {q['cell'][1] - r['cell'][1]:+d} CFAR cells from the other)")
        else:
            w("  the strongest cell of the person and its images is that same cell at every wall")
        w("  the wall's phases read three ways (the person beside the wall, no fan; what Pd needs more than the one point, and how high Pd gets at any SNR):")
        w(f"  {'wall':>10s} {'phi from the torso: head, swing toe':>36s} " + " ".join(f"{PHASES[k]:>66s}" for k in b["phases"]))
        for e in r["phases"]:
            w(f"  {e['wall_m']:8g} m {e['offsets_deg'][0]:+18.0f} deg, {e['offsets_deg'][4]:+8.0f} deg " + " ".join(f"{_reach(e[k]):>66s}" for k in b["phases"]))
    c = b["b"]["counted"]
    w(f"  -- row B, the second road: the CA-CFAR run on {c[0]['maps']} noise maps, {c[0]['scenes_a_map']} scenes side by side along range in each ({c[0]['trials']} scenes), the fan's angle and all phases drawn anew; "
      "every scene on the same noise and the same phases --")
    w(f"  {'scene':>40s} {'counted at (the tables SNR)':>38s} {'Pd counted':>32s} {'the sums':>32s} {'apart, in sigmas':>30s} {'the sums need':>14s} {'the count needs':>20s} {'diff':>9s}")
    for e in c:
        at = " / ".join(format(x, ".2f") for x in e["levels_db"])
        got, exp = (" / ".join(format(x, ".3f") for x in e[k]) for k in ("counted", "closed"))
        sig = " / ".join(format(x, "+.1f") for x in e["sigmas"])
        need = "never" if e["need_closed_db"] is None else f"{e['need_closed_db']:.2f} dB"
        cnt = "—" if e["need_counted_db"] is None else f"{e['need_counted_db']:.2f} +-{e['need_sigma_db']:.2f} dB"
        diff = "—" if e["need_counted_db"] is None else f"{e['need_counted_db'] - e['need_closed_db']:+.2f} dB"
        w(f"  {e['label']:>40s} {at:>35s} dB {got:>32s} {exp:>32s} {sig:>30s} {need:>14s} {cnt:>20s} {diff:>9s}")
    w("  levels: a step under the sums' need, at it, a step over it, and far over the one point's need (where Pd has stopped rising); the scenes the sums say never reach Pd: three levels over the one point's need")
    w("  sigmas: of the count (so many scenes) and of the sums (so many draws) together; the count's need: read off its first three levels along the straight piece that holds Pd, +- the same two")
    flat = [e["label"] for e in c if e["need_sigma_db"] is not None and e["need_sigma_db"] > 1.0]
    if flat:
        w(f"  where Pd hardly rises with the SNR any more, a sigma is worth more than 1 dB of the need and neither road's need decides anything ({'; '.join(flat)}): there the roads are held together by Pd itself, "
          "the columns before")
    w("  not done: the fan's own images in the wall; row A on a second road (its count, and its report on such a list of targets); a detection in any of the person's cells; the person off its cell "
      "(section 12 does that for the wall alone); the other instant of the stride; row C")
    return [x.rstrip() for x in L]
