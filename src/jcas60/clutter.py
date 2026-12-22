"""Clutter that moves: a ceiling fan, and a curtain (milestone 2, step 4; example 04 section 10).

The table's target is alone.  Here something else in the room moves, and the
question is what the table's maps make of it: where it lands, whether it is
taken for a target, and what it costs the target next to it.

The fan is blades turning in a horizontal plane above the line of sight, the
hub as far from the radar as the table's target.  How fast a blade's tip may
go is a regulation's limit (``clutter.ceiling_fan_tip_speed_doe``); the
radius is a listed span's (``clutter.ceiling_fan_rpm_at_tip_limit``).
Everything else is this library's choice (``jcas60.clutter``): the number of
blades, a blade as so many points with carrier phases of their own (the
blade is in the antenna's near field: no flash is modelled), where the fan
hangs, and its RCS -- for which there is no source at all, so the table's
target's is put in its place and the rows that depend on it are swept.

A point on a blade goes round: over a frame its range rate changes.  It is
given to both roads as a path with a constant acceleration (the simulator's
``Path.path_accel_mps2``); what that leaves out of the circle is printed.

Two roads (law 4), on row B: the level of every point's cell -- closed form
against the waveform; and detection -- of the fan's own cells and of the
target at the fan's range -- closed form against the CA-CFAR run on noise
maps with the fan put in.  Row A has the closed form only (its report on a
list of targets is step 5); row C is not done here.

The curtain is the windblown-clutter spectrum of the entry
(``clutter.windblown_icm``: measured outdoors, on vegetation) read on the
rows' velocity axis: closed form only, and at the entry's lowest winds only
an upper bound for indoors.  Nothing here changes a number of the table.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import uniform_filter
from scipy.optimize import brentq

from . import body
from . import budget as B
from . import fmcw_row as A
from . import multipath
from . import regulatory as R
from . import sources as S
from . import wavesim as W
from .physconst import C0, db, undb
from .sources import Num
from .vendor.fmcw_radar.processing import cfar as _cfar

KEY = "jcas60.clutter"
SPANS = "clutter.ceiling_fan_rpm_at_tip_limit"
ICM = "clutter.windblown_icm"
WINDS = "clutter.windblown_velocity_rms"
MINUTE_S = 60.0


def cfg(name: str):
    return S.raw(f"{KEY}#{name}")


# ----------------------------------------------------------------------------- the fan
@dataclass(frozen=True)
class Fan:
    radius_m: float
    tip_mps: float
    blades: int
    points: int              # on a blade
    root_fraction: float     # of the radius: where a blade starts
    over_target_db: float    # its whole RCS over the table's target's

    @property
    def omega(self) -> float:
        return self.tip_mps / self.radius_m

    @property
    def rpm(self) -> float:
        return self.omega * MINUTE_S / (2.0 * math.pi)

    @property
    def radii(self) -> np.ndarray:
        return np.linspace(self.root_fraction, 1.0, self.points) * self.radius_m


@dataclass(frozen=True)
class Room:
    """The radar, the table's target at its boresight, and the hub at the target's slant range, straight above the
    line of sight."""
    slant_m: float
    target_up_m: float      # above the radar
    fan_up_m: float

    @property
    def along_m(self) -> float:
        """Radar to the hub, over the ground."""
        return math.sqrt(self.slant_m ** 2 - self.fan_up_m ** 2)

    @property
    def elevation_deg(self) -> float:
        return math.degrees(math.asin(self.fan_up_m / self.slant_m))

    def cos_off_boresight(self, ahead_m, slant_m):
        """Of a point of the blades' plane ``ahead_m`` past the hub along the line of sight, ``slant_m`` from the radar
        (to the side it may be anywhere that leaves it that slant range)."""
        target_along = math.sqrt(self.slant_m ** 2 - self.target_up_m ** 2)
        return (target_along * (self.along_m + ahead_m) + self.target_up_m * self.fan_up_m) / (self.slant_m * slant_m)


def tip_speed(reference: str, radius_m: float) -> float:
    """A tip speed [m/s] by reference: the limit itself, or a revolution rate at it on this radius."""
    v = S.num(reference).value
    return v * 2.0 * math.pi / MINUTE_S * radius_m if "#rpm" in reference else v


def room(g: B.Geometry) -> Room:
    radar = float(body.cfg("radar_height_m"))
    torso = float(body.cfg("heights_eighths")["torso"]) * body.person()["height_m"] / 8.0
    return Room(g.r_tx_m, torso - radar, float(cfg("fan")["blade_height_m"]) - radar)


def fan(s, **changes) -> Fan:
    f = cfg("fan")
    radius = S.num(f"{SPANS}#radius_m@span_in={float(f['span_in']):g}").value
    made = Fan(radius, tip_speed(str(f["tip"]), radius), int(f["blades"]), int(f["points_per_blade"]), float(f["root_fraction"]), float(f["rcs_dbsm"]) - s.rcs_dbsm.value)
    if "tip" in changes:
        changes["tip_mps"] = tip_speed(str(changes.pop("tip")), radius)
    return Fan(**{**made.__dict__, **changes})


def slant(rm: Room, f: Fan, angle_rad, t_s=0.0) -> np.ndarray:
    """(points, times): radar to every point of the blade that is ``angle_rad`` round from straight ahead in the middle
    of the frame, ``t_s`` from then."""
    rho = f.radii[:, None]
    return np.sqrt(rm.slant_m ** 2 + rho ** 2 + 2.0 * rm.along_m * rho * np.cos(angle_rad + f.omega * np.atleast_1d(np.asarray(t_s, dtype=float))[None, :]))


def blade(grid: body.Grid, g: B.Geometry, rm: Room, f: Fan, angle_rad: float, exponents: tuple) -> list:
    """The points of one blade as :class:`body.Placed` paths with a constant acceleration: range, range rate and its
    change taken in the middle of the frame.  Each point's echo is its share of the fan's, with its own range and seen
    through the antenna's pattern where it is (the antenna looks at the target)."""
    t_mid = (grid.window.size - 1) / 2.0 * grid.interval_s
    rho = f.radii
    r = slant(rm, f, angle_rad)[:, 0]
    rate = -rm.along_m * rho * f.omega * math.sin(angle_rad) / r
    accel = -rm.along_m * rho * f.omega ** 2 * math.cos(angle_rad) / r - rate ** 2 / r
    seen = rm.cos_off_boresight(rho * math.cos(angle_rad), r) ** sum(exponents)
    share = undb(f.over_target_db) / (f.blades * f.points)
    return [body.Placed(f"{k}", g.delay_s + (2.0 * (r[k] - rm.slant_m) - 2.0 * rate[k] * t_mid + accel[k] * t_mid ** 2) / C0, 2.0 * rate[k] - 2.0 * accel[k] * t_mid,
                        share * (rm.slant_m / r[k]) ** 4 * seen[k], 2.0 * accel[k]) for k in range(f.points)]


def on_the_circle(grid: body.Grid, g: B.Geometry, rm: Room, f: Fan, angle_rad: float) -> tuple:
    """The same blade's points as they go: (delays at the first packet, (points, packets) of how the paths lengthen)."""
    t = (np.arange(grid.window.size) - (grid.window.size - 1) / 2.0) * grid.interval_s
    r = slant(rm, f, angle_rad, t)
    return g.delay_s + 2.0 * (r[:, 0] - rm.slant_m) / C0, 2.0 * (r - r[:, :1])


def target(g: B.Geometry, speed_mps: float) -> body.Placed:
    return body.Placed("target", g.delay_s, g.path_rate(speed_mps), 1.0)


# ----------------------------------------------------------------------------- a row's cells about the target
@dataclass(frozen=True)
class Window:
    """The cells a row's sums are taken on: every Doppler row (they go round), and the CFAR's range cells from before
    the fan's nearest point to past its farthest, each end with the training cells of a cell there.  The target is put
    on a cell (as the table's criterion has it): row ``i0``, range cell ``j0``."""
    grid: body.Grid
    guard: int
    train: int
    rows: np.ndarray
    cells: np.ndarray
    i0: int
    j0: int
    kernel: np.ndarray       # (rows, packets)
    one: np.ndarray          # (rows, cells): the target alone
    unit: float              # its power in its cell

    @property
    def half(self) -> int:
        return self.guard + self.train


def window(grid: body.Grid, guard: int, train: int, tgt: body.Placed, rm: Room, f: Fan) -> Window:
    m, h = grid.window.size, guard + train
    r0, c0 = body.where(grid, tgt)
    reach = [2.0 * (math.sqrt(rm.slant_m ** 2 + f.radius_m ** 2 + sign * 2.0 * rm.along_m * f.radius_m) - rm.slant_m) / C0 * grid.cells_per_s * grid.pad for sign in (-1.0, 1.0)]
    lo, hi = int(math.floor(reach[0])) - h - 2, int(math.ceil(reach[1])) + h + 2
    rows, cells = r0 + np.arange(m) - m // 2, c0 + np.arange(lo, hi + 1) / grid.pad
    kernel = body._kernel(grid, rows)
    one = _amps(kernel, body.slow_times(grid, [tgt.delay_s], [body.moved(grid, tgt)], cells))[0]
    return Window(grid, guard, train, rows, cells, m // 2, -lo, kernel, one, float(abs(one[m // 2, -lo]) ** 2))


def _amps(kernel: np.ndarray, slow: np.ndarray) -> np.ndarray:
    """(points, cells, packets) to (points, rows, cells)."""
    return (slow @ kernel.T).transpose(0, 2, 1)


def _slow(win: Window, placed: list) -> np.ndarray:
    """(points, cells, packets): the points on the window's cells in every packet, at their weights."""
    grid = win.grid
    slow = body.slow_times(grid, [p.delay_s for p in placed], [body.moved(grid, p) for p in placed], win.cells)
    return slow * np.sqrt([p.weight for p in placed])[:, None, None]


def _cells(win: Window, placed: list) -> tuple:
    """(row index, cell index) of the window's cell nearest every point in the middle of the frame."""
    grid, m = win.grid, win.grid.window.size
    at = [body.where(grid, p) for p in placed]
    return (np.array([(win.i0 + int(round(r - win.rows[win.i0]))) % m for r, _ in at]), np.array([win.j0 + int(round((c - win.cells[win.j0]) * grid.pad)) for _, c in at]))


def rings(power: np.ndarray, guard: int, train: int) -> np.ndarray:
    """The mean of every cell's training cells, as the CA-CFAR takes it (the square ring; the Doppler rows go round):
    ``power`` is (..., rows, cells), and a cell nearer the range axis's ends than its ring is not to be read."""
    lead = (1,) * (power.ndim - 2)
    mode = ("constant",) * (power.ndim - 2) + ("wrap", "constant")
    wide, narrow = 2 * (guard + train) + 1, 2 * guard + 1
    outer = uniform_filter(power, lead + (wide, wide), mode=mode) * wide ** 2
    inner = uniform_filter(power, lead + (narrow, narrow), mode=mode) * narrow ** 2
    return (outer - inner) / (wide ** 2 - narrow ** 2)


# ----------------------------------------------------------------------------- the fan at every angle it may have
STEPS = "angle_step_deg"


def _per_turn() -> int:
    return int(round(360.0 / float(cfg(STEPS))))


def angles(f: Fan, every: int = 1) -> list:
    """The fan's angles as lists of blade angles, in steps of the choice's (every ``every``-th of them): each list is
    one place the fan may be in, one entry a blade, in units of the step."""
    n = _per_turn()
    if n % f.blades:
        raise ValueError(f"{f.blades} blades do not fall on steps of {cfg(STEPS)} degrees")
    apart = n // f.blades
    return [[k + b * apart for b in range(f.blades)] for k in range(0, apart, every)]


class Blades:
    """One row's sums for a fan: every blade angle's points on the window's cells, made when first asked for."""

    def __init__(self, win: Window, g: B.Geometry, rm: Room, f: Fan, exponents: tuple, each=None):
        """``each``: something done to every point before it goes on the map (None: nothing)."""
        self.win, self.g, self.rm, self.fan, self.exponents, self._made, self.scale, self.each = win, g, rm, f, exponents, {}, 1.0, each

    def with_blades(self, n: int) -> "Blades":
        """The same blades, another number of them on the hub: the same points, each with its share of the same RCS."""
        other = Blades(self.win, self.g, self.rm, self.fan, self.exponents, self.each)  # made with this fan's shares, whoever asks first
        other._made, other.scale = self._made, self.scale * math.sqrt(self.fan.blades / int(n))
        return other

    def at(self, index: int) -> tuple:
        if index not in self._made:
            placed = blade(self.win.grid, self.g, self.rm, self.fan, math.radians(index * float(cfg(STEPS))), self.exponents)
            if self.each is not None:
                placed = [self.each(p) for p in placed]
            self._made[index] = (placed, _slow(self.win, placed), _cells(self.win, placed))
        return self._made[index]

    def fan_at(self, indices: list) -> tuple:
        """(placed, slow, (rows, cells)) of the whole fan with its blades at those angles."""
        parts = [self.at(k) for k in indices]
        return ([p for part in parts for p in part[0]], self.scale * np.concatenate([part[1] for part in parts]),
                (np.concatenate([part[2][0] for part in parts]), np.concatenate([part[2][1] for part in parts])))


def draws(win: Window, blades: Blades, steps: list, offsets_db, seed: int) -> dict:
    """The row's cells over the fan's angles and its points' carrier phases, in closed form: per offset of the fan's
    RCS the target's cell and its training cells' mean, draw by draw (the target in), and -- the fan alone -- the cell
    nearest every point with its own training cells' mean, for the first so many draws of every angle; and the mean
    map."""
    n_draws, n_seen = int(cfg("phase_draws")), int(cfg("seen_draws"))
    rng = np.random.default_rng([int(cfg("seed")), seed])
    out = {"target": {float(o): ([], []) for o in offsets_db}, "seen": ([], []), "mean": np.zeros(win.one.shape)}
    for indices in steps:
        _, slow, (ip, jp) = blades.fan_at(indices)
        amps = _amps(win.kernel, slow)
        out["mean"] += (np.abs(amps) ** 2).sum(axis=0) / win.unit / len(steps)
        turn = np.exp(2j * np.pi * rng.uniform(size=(n_draws, amps.shape[0])))
        summed = np.tensordot(turn, amps, axes=1)                                        # (draws, rows, cells)
        for o in offsets_db:
            power = np.abs(win.one[None] + math.sqrt(undb(o)) * summed) ** 2 / win.unit
            out["target"][float(o)][0].append(power[:, win.i0, win.j0])
            out["target"][float(o)][1].append(rings(power, win.guard, win.train)[:, win.i0, win.j0])
        bare = np.abs(summed[:n_seen]) ** 2 / win.unit
        out["seen"][0].append(bare[:, ip, jp])
        out["seen"][1].append(rings(bare, win.guard, win.train)[:, ip, jp])
    out["target"] = {o: (np.concatenate(c), np.concatenate(r)) for o, (c, r) in out["target"].items()}
    out["seen"] = (np.concatenate(out["seen"][0]), np.concatenate(out["seen"][1]))       # (angles x draws, points)
    return out


# ----------------------------------------------------------------------------- detection, closed form
def _pds(cell: np.ndarray, ring: np.ndarray, stats: dict, snr_db: float) -> np.ndarray:
    x = undb(snr_db)
    return B.cfar_pd_cells(x * np.ravel(cell), stats, x * np.ravel(ring), int(cfg("threshold_nodes")))


def _pd(cell: np.ndarray, ring: np.ndarray, stats: dict, snr_db: float) -> float:
    return float(_pds(cell, ring, stats, snr_db).mean())


def _need(pd_of, pd: float) -> float | None:
    """The SNR [dB] at which ``pd_of`` reaches ``pd`` (None: it never does)."""
    lo, hi = -20.0, 80.0
    if pd_of(hi) < pd:
        return None
    return float(brentq(lambda x: pd_of(x) - pd, lo, hi, xtol=1e-12))


def alone(win: Window, stats: dict, pd: float) -> dict:
    """The table's target with no fan, through the same sums: its own skirts in its training cells are all there is."""
    ring = float(rings(np.abs(win.one) ** 2 / win.unit, win.guard, win.train)[win.i0, win.j0])
    need = _need(lambda snr: _pd(np.ones(1), np.array([ring]), stats, snr), pd)
    return {"need_db": need, "ring_db": db(ring), "threshold_up_db": db(1.0 + undb(need) * ring)}


def beside(d: dict, offset_db: float, stats: dict, pd: float, one: dict, snr_db: float) -> dict:
    """The target at the fan's range, the fan's RCS ``offset_db`` over the choice's: what its cell needs, in terms of
    the table's SNR, every draw of angle and phases with its own training cells; and what it gets at ``snr_db``."""
    cell, ring = d["target"][float(offset_db)]
    need = _need(lambda snr: _pd(cell, ring, stats, snr), pd)
    return {"offset_db": float(offset_db), "need_db": need, "more_db": None if need is None else need - one["need_db"], "range_fraction": None if need is None else undb((one["need_db"] - need) / 4.0),
            "ring_db": db(float(ring.mean())), "threshold_up_db": None if need is None else db(1.0 + undb(need) * float(ring.mean())), "pd_at_the_lone_targets_need": _pd(cell, ring, stats, one["need_db"]), "pd_here": _pd(cell, ring, stats, snr_db),
            "cell": _swing(cell), "_work": (cell, ring)}


def _swing(power: np.ndarray) -> dict:
    return {"mean_db": db(float(power.mean())), "low_db": db(float(power.min())), "high_db": db(float(power.max()))}


def seen(d: dict, stats: dict, snr_db: float) -> dict:
    """The fan alone at that table SNR: the share of its points whose cell is over the threshold, and how strong those
    cells are (their mean, and the strongest in the mean map), against the noise."""
    cell, ring = d["seen"]
    return {"snr_db": snr_db, "share": _pd(cell, ring, stats, snr_db), "points_cell_db": snr_db + db(float(cell.mean())), "ring_db": snr_db + db(float(ring.mean())),
            "strongest_mean_cell_db": snr_db + db(float(d["mean"].max()))}


# ----------------------------------------------------------------------------- detection, counted (row B)
def counted(s, pfa: float, win: Window, tgt: body.Placed, blades: Blades, steps: list, runs: list, seed: int) -> list:
    """The second road for the ay map: the CA-CFAR itself (fmcw_radar's ``ca_cfar_2d``) on noise maps of the ay map's
    shape (``table.cfar_check``'s, the same number of them) with fans put in side by side along range -- every point
    as it is in every packet, at an angle and at carrier phases drawn anew for every fan.  ``runs``: dicts of
    ``snr_db`` (the table's), ``offset_db`` (the fan's RCS) and ``target`` (is the target in); counted per run in the
    target's cell, and in the cell nearest every point of the fan."""
    key = "jcas60.cfar_monte_carlo"
    maps, nr = (int(S.num(f"{key}#{k}").value) for k in ("maps", "range_cells"))
    grid, m, width = win.grid, win.grid.window.size, win.cells.size
    wd = grid.window
    wn, _ = B.range_cells(s.rolloff.value, s.range_window, nr)
    back = np.exp(-2j * np.pi * (win.rows[win.i0] - m // 2) * np.arange(m) / m)          # the target's Doppler turned back to row 0
    fans = [blades.fan_at(indices) for indices in steps]
    slows = [slow * back[None, None, :] for _, slow, _ in fans]
    one = (body.slow_times(grid, [tgt.delay_s], [body.moved(grid, tgt)], win.cells)[0] * back[None, :]).T    # (packets, cells)
    at = np.arange(0, nr - width + 1, width)
    scale = math.sqrt(float(np.sum(wd ** 2)) * float(np.sum(wn ** 2)) / win.unit) / float(np.sum(wd))
    rng = np.random.default_rng(int(S.num(f"{key}#seed").value))
    rng_p = np.random.default_rng([int(cfg("seed")), seed, 1])
    hits, share, some = np.zeros(len(runs), dtype=int), np.zeros(len(runs)), np.zeros(len(runs), dtype=int)
    for _ in range(maps):
        x = np.fft.fft((rng.standard_normal((m, nr)) + 1j * rng.standard_normal((m, nr))) / math.sqrt(2.0) * wn[None, :], axis=1)
        t, tt, spots = np.zeros((m, nr), dtype=complex), np.zeros((m, nr), dtype=complex), []
        for c in at:
            k = int(rng_p.integers(len(steps)))
            turn = np.exp(2j * np.pi * rng_p.uniform(size=slows[k].shape[0]))
            t[:, c:c + width] = np.tensordot(turn, slows[k], axes=1).T
            tt[:, c:c + width] = one
            spots.append(((fans[k][2][0] - win.i0) % m, c + fans[k][2][1]))
        for q, run in enumerate(runs):
            field = math.sqrt(undb(run["offset_db"])) * t + (tt if run["target"] else 0.0)
            y = np.fft.fft((x + math.sqrt(undb(run["snr_db"])) * scale * field) * wd[:, None], axis=0)
            det = _cfar.ca_cfar_2d(np.abs(y) ** 2, win.guard, win.train, pfa)[1]
            hits[q] += int(det[0, at + win.j0].sum())
            got = [det[rows, cols] for rows, cols in spots]
            share[q] += float(np.mean([g_.mean() for g_ in got]))
            some[q] += sum(int(g_.any()) for g_ in got)
    trials = maps * at.size
    out = []
    for q, run in enumerate(runs):
        p = hits[q] / trials
        out.append({**run, "maps": maps, "fans_a_map": int(at.size), "trials": trials, "pd": float(p), "sigma": math.sqrt(max(p * (1.0 - p), 0.0) / trials), "share": float(share[q] / maps), "any": float(some[q] / trials)})
    return out


# ----------------------------------------------------------------------------- the level of every cell, two roads (row B)
def on_map(s, sim: W.Simulator, g: B.Geometry, rm: Room, f: Fan, tgt: body.Placed, indices: list, exponents: tuple) -> dict:
    """The fan at one angle on the sampled ay map, against the table's target read off the same map.

    Closed form: every point's value on the map's rows and lags (:func:`body.slow_times` under the Doppler window).
    Waveform: the simulator's noiseless frame of every point alone, the path with its acceleration.  Compared in the
    cell nearest each point; and all points in one frame against the sum of the single frames (the receiver is linear:
    what is left is the arithmetic's rounding and is reported as the simulator's bound for it).  Closed form only: the
    same points held at their mid-frame rate (what turning costs a point), and as they go on the circle itself (what
    the constant acceleration leaves out)."""
    grid, m, osr, fc = body.grid_ay(s), int(s.n_packets.value), sim.osr, s.carrier_hz.value
    placed = [p for k in indices for p in blade(grid, g, rm, f, math.radians(k * float(cfg(STEPS))), exponents)]
    at = [body.where(grid, p) for p in placed + [tgt]]
    margin = int(body.cfg("margin_cells"))
    lags = np.arange((int(math.floor(min(c for _, c in at))) - margin) * osr, (int(math.ceil(max(c for _, c in at))) + margin) * osr + 1)
    cols, kernel = lags - sim.lag_lo, body._kernel(grid, np.arange(m))
    t_mid = (m - 1) / 2.0 * grid.interval_s

    def closed(delays, moved):
        return _amps(kernel, body.slow_times(grid, delays, moved, lags / osr))

    def frame(paths):
        return sim.frame(paths, W.Options(noise=False)).rd[:, cols]
    weight = np.sqrt([p.weight for p in placed])[:, None, None]
    ref_c = float((np.abs(closed([tgt.delay_s], [body.moved(grid, tgt)])[0]) ** 2).max())
    ref_w = float((np.abs(frame([W.Path(0.0, tgt.delay_s, tgt.path_rate_mps)])) ** 2).max())
    amp_c = weight * closed([p.delay_s for p in placed], [body.moved(grid, p) for p in placed])
    raw = np.array([frame([W.Path(0.0, p.delay_s, p.path_rate_mps, path_accel_mps2=p.path_accel_mps2)]) for p in placed]) * weight
    amp_w = raw * np.exp(2j * np.pi * fc * np.array([p.delay_s for p in placed]))[:, None, None]
    held = [body.Placed(p.name, p.delay_s + (p.path_rate_mps * t_mid + p.path_accel_mps2 * t_mid ** 2 / 2.0 - (p.path_rate_mps + p.path_accel_mps2 * t_mid) * t_mid) / C0,
                        p.path_rate_mps + p.path_accel_mps2 * t_mid, p.weight) for p in placed]
    amp_h = weight * closed([p.delay_s for p in held], [body.moved(grid, p) for p in held])
    circle = [on_the_circle(grid, g, rm, f, math.radians(k * float(cfg(STEPS)))) for k in indices]
    amp_o = weight * closed(np.concatenate([c[0] for c in circle]), np.concatenate([c[1] for c in circle]))
    pts = []
    for n, (p, (row, cell)) in enumerate(zip(placed, at)):
        r, c = int(round(row)) % m, int(round(cell * osr)) - int(lags[0])
        own = {k: db(float(abs(a[n, r, c]) ** 2) / ref) for k, a, ref in (("closed", amp_c, ref_c), ("sim", amp_w, ref_w), ("held", amp_h, ref_c), ("circle", amp_o, ref_c))}
        pts.append({"blade": n // f.points, "point": n % f.points, "weight_db": db(p.weight), "velocity_mps": (p.path_rate_mps + p.path_accel_mps2 * t_mid) / 2.0, "change_mps": p.path_accel_mps2 / 2.0 * m * grid.interval_s,
                    "rows_from_zero": m // 2 - row, "cells_from_target": cell - at[-1][1], "closed_db": own["closed"], "sim_db": own["sim"],
                    "turning_db": own["closed"] - own["held"], "circle_db": own["circle"] - own["closed"]})
    mean_c, mean_w = (np.abs(amp_c) ** 2).sum(axis=0) / ref_c, (np.abs(amp_w) ** 2).sum(axis=0) / ref_w
    i, j = np.unravel_index(int(np.argmax(mean_c)), mean_c.shape)
    together = frame([W.Path(db(p.weight), p.delay_s, p.path_rate_mps, path_accel_mps2=p.path_accel_mps2) for p in placed])
    lit = mean_c >= mean_c.max() * undb(-float(cfg("map_floor_db")))
    linear = float((np.abs(together - raw.sum(axis=0)) ** 2).max()) / float((np.abs(together) ** 2).max())
    return {"angles_deg": [k * float(cfg(STEPS)) for k in indices], "points": pts,
            "worst_db": max(abs(q["closed_db"] - q["sim_db"]) for q in pts), "turning_db": min(q["turning_db"] for q in pts), "circle_db": max(abs(q["circle_db"]) for q in pts),
            "strongest": {"row": int(i), "lag": int(lags[j]), "same_cell_on_the_waveform": bool(np.argmax(mean_w) == np.argmax(mean_c)), "mean_closed_db": db(float(mean_c[i, j])), "mean_sim_db": db(float(mean_w[i, j]))},
            "map_worst_db": float(np.abs(10.0 * np.log10(mean_w[lit] / mean_c[lit])).max()), "map_cells": int(lit.sum()),
            "together_db": sim.rounding_dbc if linear <= undb(sim.rounding_dbc) else db(linear), "rounding_db": sim.rounding_dbc, "frames": len(placed) + 2}


# ----------------------------------------------------------------------------- where the fan lands
def lands(grid: body.Grid, g: B.Geometry, rm: Room, f: Fan, tgt: body.Placed, exponents: tuple) -> dict:
    """Over a turn: how far the fan's points get from the zero row and from the target's range cell, and how much a
    point's velocity changes in a frame."""
    m = grid.window.size
    cell_v = grid.wavelength_m / (2.0 * m * grid.interval_s)
    t_mid, c0 = (m - 1) / 2.0 * grid.interval_s, body.where(grid, tgt)[1]
    v, c, dv = [], [], []
    for k in range(_per_turn()):
        for p in blade(grid, g, rm, f, math.radians(k * float(cfg(STEPS))), exponents):
            v.append((p.path_rate_mps + p.path_accel_mps2 * t_mid) / 2.0)
            c.append(body.where(grid, p)[1] - c0)
            dv.append(abs(p.path_accel_mps2) / 2.0 * m * grid.interval_s)
    top = max(abs(x) for x in v)
    return {"velocity_cell_mps": cell_v, "unambiguous_mps": cell_v * m / 2.0, "fastest_mps": top, "fastest_rows": top / cell_v, "of_unambiguous": top / (cell_v * m / 2.0),
            "cells_near": min(c), "cells_far": max(c), "range_cell_m": C0 / (2.0 * grid.cells_per_s), "change_mps": max(dv), "change_rows": max(dv) / cell_v}


# ----------------------------------------------------------------------------- the curtain
def curtain(grid: body.Grid, s, tgt: body.Placed) -> dict:
    """The entry's windblown spectrum on a row's velocity axis: a steady part on the zero row, a swaying part spread as
    (beta / 2) exp(-beta |v|).  Per wind: how the echo divides, what share of the swaying part is past half a velocity
    cell and past the target's speed, and what the rows hold of the whole echo -- the Doppler window's skirts of the
    steady part included -- at the zero row, the first row past the ridge the detector leaves out, and the target's."""
    m = grid.window.size
    cell_v = grid.wavelength_m / (2.0 * m * grid.interval_s)
    f_ghz = C0 / grid.wavelength_m / 1e9
    c = {k: S.num(f"{ICM}#{k}").value for k in ("alpha_coeff", "alpha_wind_exponent", "alpha_freq_exponent", "beta_coeff", "beta_offset", "mph_per_mps")}
    v_t = tgt.path_rate_mps / 2.0
    rows = [0, int(s.sim["ridge_doppler_bins"]) + 1, int(round(v_t / cell_v))]
    per = int(cfg("curtain")["steps_a_cell"])
    edges = np.arange(m * per // 2 + 1) * cell_v / per                                   # out to the unambiguous velocity, either side
    mid = (edges[1:] + edges[:-1]) / 2.0
    placed = [body.Placed("", 0.0, 2.0 * x, 1.0) for x in (0.0, *mid, *(-mid))]
    gain = np.abs(body._kernel(grid, [m // 2 - r for r in rows]) @ np.array([np.exp(-2j * np.pi * body.moved(grid, p) / grid.wavelength_m) for p in placed]).T) ** 2      # (rows, velocities)
    out = []
    for w in (float(x) for x in S.raw(f"{WINDS}#wind_mps")):
        mph = w * c["mph_per_mps"]
        alpha = c["alpha_coeff"] * mph ** c["alpha_wind_exponent"] * f_ghz ** c["alpha_freq_exponent"]
        beta = 1.0 / (c["beta_coeff"] * (math.log10(mph) + c["beta_offset"]))
        mass = (np.exp(-beta * edges[:-1]) - np.exp(-beta * edges[1:])) / 2.0             # of the swaying part, in every step, on either side
        level = (alpha * gain[:, 0] + gain[:, 1:] @ np.concatenate([mass, mass])) / (alpha + 1.0)
        out.append({"wind_mps": w, "alpha_db": db(alpha), "swaying_share": 1.0 / (alpha + 1.0), "beta_s_per_m": beta, "beta_entry_s_per_m": S.num(f"{WINDS}#beta_s_per_m@wind_mps={w:g}").value,
                    "past_half_cell": math.exp(-beta * cell_v / 2.0), "past_target": math.exp(-beta * v_t), "rows": rows, "rows_db": [db(float(x)) for x in level]})
    return {"velocity_cell_mps": cell_v, "target_mps": v_t, "carrier_ghz": f_ghz, "winds": out}


# ----------------------------------------------------------------------------- the section
def _grids(s, pfa: Num) -> tuple:
    st_a, guard_a, train_a = body.cfar_a(pfa.value)
    return ((body.grid_ay(s), B.cfar_statistics(s, pfa.value), int(s.sim["cfar_guard"]), int(s.sim["cfar_train"])), (body.grid_a(), st_a, guard_a, train_a))


def _public(d: dict) -> dict:
    return {k: v for k, v in d.items() if not k.startswith("_")}


def build(s, bench, pfa: Num, need: Num) -> dict:
    eirp = R.readings(s)[0].eirp_dbm
    g, pd, v = B.geometry(s, "monostatic"), s.pd.value, s.velocity_mps.value
    rm, f, tgt, ex = room(g), fan(s), target(g, s.velocity_mps.value), multipath.exponents()
    snr = {"b": B.link(s, "monostatic", eirp).snr_cell_db.value, "a": A.rep("detection.snr_cell_db", unit="dB").value}
    offsets = sorted({0.0, *(float(x) for x in cfg("rcs_offsets_db"))})
    coarse = int(cfg("coarse_every"))
    variants = [(f"{n} blades", fan(s, blades=int(n)), 1) for n in cfg("blade_counts")] + [(None, fan(s, tip=str(t)), coarse) for t in cfg("tips")]
    variants += [(f"{n} points on a blade", fan(s, points=int(n)), coarse) for n in sorted({*(int(x) for x in cfg("points_counts")), f.points})]
    rows, sens = {}, [{"label": label or f"tip at {fv.tip_mps:.1f} m/s", "rpm": fv.rpm, "tip_mps": fv.tip_mps, "blades": fv.blades, "points": fv.points} for label, fv, _ in variants]
    for name, (grid, stats, guard, train) in zip("ba", _grids(s, pfa)):
        win = window(grid, guard, train, tgt, rm, f)
        blades = Blades(win, g, rm, f, ex)
        steps = angles(f)
        d, one = draws(win, blades, steps, offsets, 0), alone(win, stats, pd)
        beside_rows = [beside(d, o, stats, pd, one, snr[name]) for o in offsets]
        row = {"lands": lands(grid, g, rm, f, tgt, ex), "alone": one, "snr_db": snr[name], "steps": len(steps), "draws": int(d["target"][0.0][0].size),
               "seen": [{"offset_db": o, **seen(d, stats, snr[name] + o)} for o in offsets], "curtain": curtain(grid, s, tgt), "cells": int(win.cells.size)}
        if name == "b":
            runs = [{"snr_db": snr[name], "offset_db": o, "target": False} for o in (float(x) for x in cfg("counted_seen_offsets_db"))]
            for o in (float(x) for x in cfg("counted_offsets_db")):
                q = next(x for x in beside_rows if x["offset_db"] == o)
                runs += [{"snr_db": x, "offset_db": o, "target": True} for x in (one["need_db"], q["need_db"]) if x is not None]
            got = counted(s, pfa.value, win, tgt, blades, steps, runs, 0)
            for q in got:
                if q["target"]:
                    each = _pds(*d["target"][q["offset_db"]], stats, q["snr_db"])
                    q["pd_closed"], q["sigma_closed"] = float(each.mean()), float(each.std() / math.sqrt(each.size))
                else:
                    q["share_closed"] = seen(d, stats, q["snr_db"] + q["offset_db"])["share"]
            row["counted"] = got
        row["beside"] = [_public(q) for q in beside_rows]
        for entry, (_, fv, every) in zip(sens, variants):
            same = (fv.tip_mps, fv.points) == (f.tip_mps, f.points)
            dv = draws(win, blades.with_blades(fv.blades) if same else Blades(win, g, rm, fv, ex), angles(fv, every), [0.0], 1)
            entry[name] = {"lands": lands(grid, g, rm, fv, tgt, ex), "beside": _public(beside(dv, 0.0, stats, pd, one, snr[name])), "seen": seen(dv, stats, snr[name]), "steps": len(angles(fv, every))}
        rows[name] = row
    nominal = int(round(float(cfg("fan")["angle_deg"]) / float(cfg(STEPS))))
    hub = rm.cos_off_boresight(0.0, rm.slant_m)
    return {"fan": {"span_in": float(cfg("fan")["span_in"]), "radius_m": f.radius_m, "tip_mps": f.tip_mps, "rpm": f.rpm, "rpm_entry": S.num(str(cfg("fan")["rpm_entry"])).value, "blades": f.blades, "points": f.points,
                    "root_fraction": f.root_fraction, "height_m": float(cfg("fan")["blade_height_m"]), "radar_height_m": float(body.cfg("radar_height_m")), "slant_m": rm.slant_m, "elevation_deg": rm.elevation_deg,
                    "off_boresight_deg": math.degrees(math.acos(hub)), "hub_pattern_db": sum(ex) * db(hub), "rcs_dbsm": float(cfg("fan")["rcs_dbsm"]), "angle_step_deg": float(cfg(STEPS)),
                    "turn_deg_a_frame": math.degrees(f.omega * s.n_packets.value * s.interval_s.value), "far_field_m": 2.0 * (f.radius_m * (1.0 - f.root_fraction)) ** 2 / s.wavelength_m},
            "target": {"range_m": g.r_tx_m, "velocity_mps": v, "rcs_dbsm": s.rcs_dbsm}, "pd": pd, "need_table_db": need.value, "need_a_report_db": A.get("cfar.snr_pd90_db"),
            "map": on_map(s, bench.sim, g, rm, f, tgt, angles(f)[nominal], ex), "b": rows["b"], "a": rows["a"], "sensitivity": sens, "offsets_db": offsets, "pfa": pfa.value}


# ----------------------------------------------------------------------------- printing
def _num(x, fmt: str, unit: str, none: str = "never") -> str:
    """A number with its unit, or the word alone in the same width."""
    return f"{none:>{len(format(0.0, fmt) + unit)}s}" if x is None else format(x, fmt) + unit


def render(b: dict) -> list:
    L: list = []
    w = L.append
    f, tg, mp = b["fan"], b["target"], b["map"]
    rows = (("B (1.76 GHz)", b["b"]), ("A (4 GHz), closed only", b["a"]))
    w(f"== 10. clutter that moves: a ceiling fan over the line of sight, a curtain (the table's point: {tg['rcs_dbsm'].value:g} dBsm at {tg['range_m']:g} m, {tg['velocity_mps']:g} m/s; {KEY}) ==")
    w(f"  the fan: span {f['span_in']:g} in (radius {f['radius_m']:.4f} m), its tip at the limit of {str(cfg('fan')['tip']).partition('#')[0]}: {f['tip_mps']:g} m/s, {f['rpm']:.1f} r/min "
      f"(the entry's own figure from the limit in ft/min: {f['rpm_entry']:g}); {f['blades']} blades, each {f['points']} points from {f['root_fraction']:g} of the radius to the tip")
    w(f"  it hangs with its blades {f['height_m']:g} m up (the radar {f['radar_height_m']:g} m up), the hub {f['slant_m']:g} m from the radar as the target is: {f['elevation_deg']:.1f} deg up, "
      f"{f['off_boresight_deg']:.1f} deg off boresight ({f['hub_pattern_db']:.2f} dB through the pattern, both ways)")
    w(f"  its RCS has no source: it is put at {f['rcs_dbsm']:g} dBsm, the target's, shared out evenly over the points, and swept below; every point has a carrier phase of its own "
      f"(a blade's far field starts {f['far_field_m']:.0f} m out: no flash is modelled)")
    w(f"  it turns {f['turn_deg_a_frame']:.1f} deg in a frame and may be anywhere when the frame starts: taken in steps of {f['angle_step_deg']:g} deg; over the frame every point's range rate changes at a constant rate")
    w("  where it lands (over a turn; closed form):")
    w(f"  {'row':>24s} {'velocity cell':>14s} {'its fastest point':>30s} {'of the unambiguous':>19s} {'range cells from the target':>28s} {'a velocity changes in a frame by up to':>40s}")
    for name, r in rows:
        la = r["lands"]
        w(f"  {name:>24s} {la['velocity_cell_mps']:10.3f} m/s {la['fastest_mps']:11.2f} m/s = {la['fastest_rows']:5.2f} rows {la['of_unambiguous'] * 100:17.1f} % {la['cells_near']:+14.2f} .. {la['cells_far']:+6.2f} "
          f"{la['change_mps']:22.2f} m/s = {la['change_rows']:5.2f} rows")
    w(f"  -- row B's map, the fan with its blades at {', '.join(format(a, 'g') for a in mp['angles_deg'])} deg from straight ahead: every point's own cell, closed form against the waveform ({mp['frames']} noiseless frames) --")
    w(f"  {'blade at':>10s} {'point':>6s} {'velocity':>11s} {'changes by':>11s} {'rows from zero':>15s} {'cells from the target':>22s} {'share':>10s} {'its cell: closed':>17s} {'waveform':>10s} {'diff':>7s} "
      f"{'turning costs':>14s} {'the circle itself':>18s}")
    for q in mp["points"]:
        if q["point"] % int(cfg("print_every")) and q["point"] != f["points"] - 1:
            continue
        w(f"  {mp['angles_deg'][q['blade']]:6g} deg {q['point'] + 1:6d} {q['velocity_mps']:+7.2f} m/s {q['change_mps']:+7.2f} m/s {q['rows_from_zero']:+15.2f} {q['cells_from_target']:+22.2f} {q['weight_db']:7.2f} dB "
          f"{q['closed_db']:14.2f} dB {q['sim_db']:7.2f} dB {q['sim_db'] - q['closed_db']:+7.3f} {q['turning_db']:+11.2f} dB {q['circle_db']:+15.3f} dB")
    s_ = mp["strongest"]
    w("  share, its cell: against the table's target read off the same map (a point's share is its part of the fan's RCS, its range and the pattern); velocity: in the middle of the frame, receding positive")
    w("  turning costs: the point's cell against the same point held at its mid-frame velocity; the circle itself: the point going round as it does, against the constant change (both closed form only)")
    w(f"  all {len(mp['points'])} points: closed form and waveform within {mp['worst_db']:.3f} dB in the points' own cells; the map's mean over the phases, where it is within {float(cfg('map_floor_db')):g} dB of its "
      f"strongest cell ({mp['map_cells']} cells): within {mp['map_worst_db']:.3f} dB")
    w(f"  the strongest cell of that mean: closed {s_['mean_closed_db']:.2f} dB, waveform {s_['mean_sim_db']:.2f} dB ({s_['mean_sim_db'] - s_['mean_closed_db']:+.3f}); turning costs a point up to {-mp['turning_db']:.2f} dB; "
      f"the circle is within {mp['circle_db']:.3f} dB of the constant change")
    left = f"nothing above the arithmetic's rounding ({mp['rounding_db']:.0f} dB of its strongest cell)" if mp["together_db"] <= mp["rounding_db"] else f"{mp['together_db']:.1f} dB of its strongest cell"
    w(f"  all of them in one frame against single frames added: {left} -- the receiver is linear")
    w(f"  -- is the fan taken for targets?  the fan alone, at the rows' own SNR for {tg['range_m']:g} m; counted in the cell nearest each of its points, over {b['b']['steps']} angles x {int(cfg('seen_draws'))} draws of the phases --")
    w(f"  {'row':>24s} {'fan RCS':>10s} {'one point of it would have':>27s} {'its points cells, mean':>23s} {'their training cells':>21s} {'points over the threshold: closed':>33s} {'counted':>8s} {'frames with any: counted':>25s}")
    for name, r in rows:
        runs = {q["offset_db"]: q for q in r.get("counted", []) if not q["target"]}
        for q in r["seen"]:
            c = runs.get(q["offset_db"])
            w(f"  {name:>24s} {f['rcs_dbsm'] + q['offset_db']:5.0f} dBsm {q['snr_db']:24.2f} dB {q['points_cell_db']:20.2f} dB {q['ring_db']:18.2f} dB {q['share'] * 100:31.1f} % "
              + (f"{'':>8s} {'':>25s}" if c is None else f"{c['share'] * 100:6.1f} % {c['any'] * 100:23.1f} %"))
    c0 = next(q for q in b["b"]["counted"] if not q["target"])
    w(f"  counted: the CA-CFAR run on {c0['maps']} noise maps, {c0['fans_a_map']} fans side by side along range in each, angle and phases drawn anew ({c0['trials']} fans); a row's own noise alone crosses in "
      f"{b['pfa'] * 100:g} % of cells")
    w("  the fan's own points sit in one another's training cells: however strong it is, no more of them cross than the last lines show")
    w(f"  -- the target at the fan's range ({tg['range_m']:g} m, {tg['velocity_mps']:g} m/s; closed form: the target on a cell, every angle and draw with its own training cells; {b['b']['draws']} draws; SNR is the table's) --")
    w(f"  {'row':>24s} {'fan RCS':>10s} {'training cells hold':>20s} {'threshold up':>13s} {'the target cell swings':>30s} {'Pd ' + format(b['pd'], 'g') + ' needs':>13s} {'more':>9s} {'range':>8s} "
      f"{'Pd at the lone targets need':>28s} {'Pd at ' + format(tg['range_m'], 'g') + ' m':>10s}")
    for name, r in rows:
        w(f"  {name:>24s} {'no fan':>10s} {r['alone']['ring_db']:17.2f} dB {r['alone']['threshold_up_db']:10.2f} dB {'':>30s} {r['alone']['need_db']:10.2f} dB {'':>9s} {'':>8s} {b['pd']:28.3f} {1.0:10.3f}")
        for q in r["beside"]:
            sw = f"{q['cell']['low_db']:+.2f} .. {q['cell']['high_db']:+.2f} dB"
            w(f"  {name:>24s} {f['rcs_dbsm'] + q['offset_db']:5.0f} dBsm {q['ring_db']:17.2f} dB {_num(q['threshold_up_db'], '10.2f', ' dB')} {sw:>30s} {_num(q['need_db'], '10.2f', ' dB')} {_num(q['more_db'], '+6.2f', ' dB')} "
              f"{_num(None if q['range_fraction'] is None else q['range_fraction'] * 100, '6.1f', ' %')} {q['pd_at_the_lone_targets_need']:28.3f} {q['pd_here']:10.3f}")
    w("  training cells hold: their mean over angles and phases, against the target's cell; never: the fan in the training cells and in the cell keeps Pd under it at any SNR (both grow with the target)")
    w(f"  row B, the CA-CFAR run on the same maps with the target put in beside every fan ({c0['trials']} times), counted in the target's cell (sigma: of either road's own sampling):")
    for q in b["b"]["counted"]:
        if q["target"]:
            w(f"    fan at {f['rcs_dbsm'] + q['offset_db']:3.0f} dBsm, {q['snr_db']:6.2f} dB: counted {q['pd']:.4f} (sigma {q['sigma']:.4f}), closed {q['pd_closed']:.4f} (sigma {q['sigma_closed']:.4f}); {q['pd'] - q['pd_closed']:+.4f}")
    w(f"  other fans (at {f['rcs_dbsm']:g} dBsm; closed form; the rows past the blade counts take one angle in {int(cfg('coarse_every'))}):")
    w(f"  {'':>24s} {'r/min':>8s} {'fastest point, row B':>30s} {'points over the threshold: B':>29s} {'A':>8s} {'the target needs more: B':>25s} {'A':>9s}")
    for r in b["sensitivity"]:
        la = r["b"]["lands"]
        w(f"  {r['label']:>24s} {r['rpm']:8.1f} {la['fastest_mps']:11.2f} m/s = {la['fastest_rows']:5.2f} rows {r['b']['seen']['share'] * 100:27.1f} % {r['a']['seen']['share'] * 100:6.1f} % "
          f"{_num(r['b']['beside']['more_db'], '+22.2f', ' dB')} {_num(r['a']['beside']['more_db'], '+6.2f', ' dB')}")
    w("  a tip faster than the unambiguous velocity comes back in from the other side: the fan still covers the whole axis")
    cu = b["b"]["curtain"]
    w(f"  -- a curtain: the windblown spectrum of {ICM} on the velocity axis (measured outdoors on vegetation; indoors its lowest winds are an upper bound; closed form only) --")
    w(f"  {'wind':>10s} {'steady over swaying':>20s} {'swaying':>9s} {'its velocity scale':>19s} {'of it, past half a velocity cell':>33s} {'past the target':>16s} "
      f"{'rows hold of the whole echo, B: zero':>37s} {'row ' + str(cu['winds'][0]['rows'][1]):>9s} {'row ' + str(cu['winds'][0]['rows'][2]):>9s} {'A: zero':>10s} {'row ' + str(cu['winds'][0]['rows'][1]):>9s} {'row ' + str(cu['winds'][0]['rows'][2]):>9s}")
    for qb, qa in zip(cu["winds"], b["a"]["curtain"]["winds"]):
        w(f"  {qb['wind_mps']:6.1f} m/s {qb['alpha_db']:+17.2f} dB {qb['swaying_share'] * 100:7.1f} % {100.0 / qb['beta_s_per_m']:14.1f} cm/s {qb['past_half_cell'] * 100:31.1f} % {db(qb['past_target']):13.1f} dB "
          f"{qb['rows_db'][0]:34.2f} dB {qb['rows_db'][1]:6.1f} dB {qb['rows_db'][2]:6.1f} dB {qa['rows_db'][0]:7.2f} dB {qa['rows_db'][1]:6.1f} dB {qa['rows_db'][2]:6.1f} dB")
    w(f"  velocity scale: 1 / beta, the swaying part falls by e over it (the entry's own table: {', '.join(format(q['beta_entry_s_per_m'], 'g') for q in cu['winds'])} s/m); row {cu['winds'][0]['rows'][1]}: the first the detector "
      f"does not leave out as the zero ridge; row {cu['winds'][0]['rows'][2]}: the target's ({cu['target_mps']:g} m/s)")
    w("  a curtain is its steady part on the zero row (example 01 section 10's still reflector) and a swaying part within a row or two of it: to read as the target does in a row, it has to be stronger than "
      "the target by what that row holds less")
    w("  one road only: row A throughout (step 5 is its report on a list of targets); what turning costs and the circle; the other fans; the curtain; row C is not done")
    return [x.rstrip() for x in L]                                                       # a row's empty last columns leave no blanks behind
