"""A person as several scatterers (milestone 2, step 2; example 04 section 8).

The table's person is one steady point of -10 dBsm.  Here the same -10 dBsm
is shared out over the body the way a measurement shares it out (head,
torso, legs: ``target_rcs.human_parts_share_abadpour2023_77g``), the legs
move as a walk moves them (``human_gait.seifert2020_limb_velocity_24g``), and
the question is what the table's maps make of that: where each point lands,
what the strongest cell holds against a point of the whole RCS, how it
swings as the points beat against one another, what the person's own parts
do to the CA-CFAR's training cells, and whether 1.76 GHz and 4 GHz differ.

How the points are laid out is this library's choice (``jcas60.body``): eight
steady points -- head, torso, and knee, ankle and toe of either leg -- at two
instants of the stride.  Nothing here changes a number of the table.

Two roads (law 4), twice:

* the level of every cell -- closed form (:func:`response`: the pulse at each
  packet's delay under the Doppler window, as ``budget.on_grid`` has it for
  one target) against the waveform (:func:`on_map`: the simulator's own
  noiseless frame of every point, and all of them in one frame as a check);
* detection -- closed form (:func:`detection`: the CA-CFAR's decision with
  the points' summed field on the cell and its training cells as the mean,
  ``budget.cfar_pd_fields``, over the points' carrier phases) against the
  CA-CFAR itself run on noise maps of the ay map's shape with the person put
  in (:func:`counted`, as ``table.cfar_check`` does it for one steady target).

Row A has the closed form only: its map's cells are its report's, and the
report with a list of targets is step 5.  Both rows go through one form, every
draw of the phases with its own field (until the decision form they went
through sums of two powers, and row B's and the sensitivity rows' through a
quicker one of those; ``cairn/scene.md``).
"""
from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass
from typing import Callable

import numpy as np
from scipy.stats import norm as _norm

from . import budget as B
from . import fmcw_row as A
from . import regulatory as R
from . import sources as S
from . import wavesim as W
from .physconst import C0, db, undb
from .sources import Num
from .vendor.fmcw_radar.processing import cfar as _cfar
from .vendor.fmcw_radar.processing import cfarstats as _cfarstats
from .vendor.fmcw_radar.processing.windows import range_window as _range_window
from .vendor.fmcw_radar.processing.windows import window as _window

KEY = "jcas60.body"
SHARES = "target_rcs.human_parts_share_abadpour2023_77g"
MEASURED = "target_rcs.human_parts_abadpour2023_77g"
GAIT = "human_gait.seifert2020_limb_velocity_24g"
LEG = ("knee", "ankle", "toe")
INSTANTS = ("mid-swing", "double support")
TORSO = 1               # where :func:`points` puts the torso: the point the others are counted from


def cfg(name: str):
    return S.raw(f"{KEY}#{name}")


# ----------------------------------------------------------------------------- the person
@dataclass(frozen=True)
class Point:
    name: str
    share: float         # of the person's whole RCS
    height_m: float
    ahead_m: float       # along the walk (away from the radar), from the body's axis
    speed_mps: float     # over the ground, along the walk


def person(model: str | None = None) -> dict:
    """One of the entry's subjects: height, and the three segments' shares of the echo (made to add to one: the entry's
    percentages are rounded)."""
    model = model or cfg("model")
    part = {p: S.num(f"{SHARES}#{p}_percent@model={model}").value for p in ("head", "torso", "legs")}
    whole = sum(part.values())
    return {"model": model, "height_m": S.num(f"{MEASURED}#height_cm@model={model}").value / 100.0, "share": {p: v / whole for p, v in part.items()}}


def gait() -> dict:
    """The walk: the torso's speed, how much faster than it the swing leg's points get (the entry's peaks), the stride."""
    v = float(cfg("walking_speed_mps"))
    at = f"@treadmill_speed_mps={v:g}"
    return {"speed_mps": v, "faster_mps": {k: S.num(f"{GAIT}#{k}_front_mocap_mps{at}").value for k in LEG},
            "stride_m": S.num(f"{GAIT}#stride_length_cm{at}").value / 100.0}


def points(instant: str, model: str | None = None) -> list:
    """The eight points at one instant of the stride."""
    who, walk = person(model), gait()
    z = {k: v * who["height_m"] / 8.0 for k, v in cfg("heights_eighths").items()}
    v, leg = walk["speed_mps"], who["share"]["legs"] / (2 * len(LEG))
    knee = float(cfg("stance_knee_speed_fraction")) * v
    out = [Point("head", who["share"]["head"], z["head"], 0.0, v), Point("torso", who["share"]["torso"], z["torso"], 0.0, v)]
    if instant == "mid-swing":
        out += [Point(f"swing {k}", leg, z[k], 0.0, v + walk["faster_mps"][k]) for k in LEG]
        out += [Point(f"stance {k}", leg, z[k], 0.0, knee if k == "knee" else 0.0) for k in LEG]
    elif instant == "double support":
        ahead = cfg("double_support_ahead_strides")
        for side, sign in (("front", 1.0), ("rear", -1.0)):
            out += [Point(f"{side} {k}", leg, z[k], sign * ahead[k] * walk["stride_m"], knee if k == "knee" else 0.0) for k in LEG]
    else:
        raise ValueError(instant)
    return out


@dataclass(frozen=True)
class Placed:
    name: str
    delay_s: float          # on the receiver's lag axis, at the frame's first packet
    path_rate_mps: float    # d(path length)/dt
    weight: float           # its echo over that of the whole RCS at the torso's place
    path_accel_mps2: float = 0.0    # d2(path length)/dt2, constant over the frame (the rate above is then the first packet's)


def place(g: B.Geometry, pts: list, radar_height_m: float) -> list:
    """The points seen from the devices: the torso where the table's target is (its slant ranges are the geometry's),
    the others by their height and their place along the walk -- which is along the bisector, as the table's target
    moves.  Each one's echo falls with its own two legs' lengths; all of them at the antenna's boresight gain."""
    torso = next(p for p in pts if p.name == "torso")
    dz0 = torso.height_m - radar_height_m
    legs = [(r, math.sqrt(r * r - dz0 * dz0)) for r in (g.r_tx_m, g.r_rx_m)]          # the torso from each device: slant, over the ground
    out = []
    for p in pts:
        dz = p.height_m - radar_height_m
        extra, rate, spread = 0.0, 0.0, 1.0
        for r0, d0 in legs:
            d = d0 + p.ahead_m * g.cos_half_beta
            r = math.hypot(d, dz)
            extra, rate, spread = extra + r - r0, rate + p.speed_mps * g.cos_half_beta * d / r, spread * (r0 / r) ** 2
        out.append(Placed(p.name, g.delay_s + extra / C0, rate, p.share * spread))
    return out


# ----------------------------------------------------------------------------- a point on a map
@dataclass(frozen=True)
class Grid:
    """What a row's map is made of, as far as one point's value on it goes."""
    name: str
    wavelength_m: float
    interval_s: float       # packet to packet, or chirp to chirp
    window: np.ndarray      # across them
    cells_per_s: float      # range cells per second of delay (the ay rows: the chip rate; row A: its sweep)
    pad: int                # the CFAR's cells per range cell
    pulse: Callable         # along range: amplitude at so many range cells from the point, 1 at none
    nodes: tuple | None = None    # the pulse as a sum, where it is one: (f, w) with pulse(x) = sum w cos(2 pi f x)
    turn_per_cell: float = 0.0    # rad a CFAR cell along range: the row's decision form against this map (:class:`Cells`)


def grid_ay(s) -> Grid:
    """The ay rows' map (of ``s``: the bistatic rows hand in their own set-up)."""
    n = s.field.zero_sidelobe_chips                 # ``budget.cfar_statistics``'s weights: the spectrum's middle is their sample n // 2
    return Grid("ay", s.wavelength_m, s.interval_s.value, B._window(s), s.chip_rate_hz.value, 1, lambda tau: B.pulse(tau, s.rolloff.value, s.range_window),
                B.pulse_nodes(s.rolloff.value, s.range_window), 2.0 * math.pi * (n // 2) / n)


def _samples_a() -> int:
    return int(round(A.get("radar.adc_fs_msps") * A.get("radar.chirp_us")))


def grid_a() -> Grid:
    """Row A's map by its report's figures: the range cell, the chirp's samples under the range window (its transform
    about the chirp's middle, which is where a point's carrier phase is read), the chirps under the Doppler window, the
    range axis padded as its CFAR has it.  Nothing of the report is recomputed: these are the cells it says it has."""
    g = A.get
    n = _samples_a()
    w = _range_window(g("radar.range_window"), n, 0)
    k = np.arange(n) - (n - 1) / 2.0

    def pulse(x):
        x = np.asarray(x, dtype=float)
        return ((w[None, :] * np.cos(2.0 * np.pi * x.reshape(-1, 1) * k[None, :] / n)).sum(axis=1) / w.sum()).reshape(x.shape)
    return Grid("A", C0 / (g("radar.center_ghz") * 1e9), (g("radar.chirp_us") + g("radar.idle_us")) / 1e6, _window(g("radar.doppler_window"), int(g("radar.n_chirps"))),
                C0 / (2.0 * g("radar.range_res_rect_m")), int(g("cfar.range_pad")), pulse, (k / n, w / w.sum()),
                2.0 * math.pi * ((n - 1) / 2.0) / (n * int(g("cfar.range_pad"))))      # the pulse is taken about the chirp's middle sample


def cfar_a(pfa: float) -> tuple:
    """Row A's CA-CFAR as its report implies it (``tests/test_table.py`` recomputes the report's figure this way); with
    the statistics, under ``form``, the decision itself on the same cells (``budget.cfar_statistics`` likewise)."""
    g = A.get
    pad = int(g("cfar.range_pad"))
    guard = int(round(g("cfar.guard_bins_range") * pad))
    train = int(g("cfar.window_half_range")) - guard
    args = (_window(g("radar.doppler_window"), int(g("radar.n_chirps"))), 1, _range_window(g("radar.range_window"), _samples_a(), 0), pad, guard, train, pfa)
    return {**_cfarstats.cfar_statistics_2d(*args), "form": _cfarstats.cfar_form_2d(*args)}, guard, train


def turned(grid: Grid, mask: np.ndarray) -> np.ndarray:
    """(training cells,): what a field on a cell's training cells (in the mask's order) is multiplied by for the row's
    decision form to read it (:class:`Cells`); the cell under test itself is not turned."""
    return np.exp(-1j * grid.turn_per_cell * (np.nonzero(mask)[1] - mask.shape[1] // 2))


class Cells:
    """The cells a row's CA-CFAR reads about a cell under test, as its decision takes them (fmcw_radar's ``CfarForm``
    under ``stats["form"]``): the cell first, then its training cells in the order of the mask.

    The decision needs what stands on those cells as a complex field, in units of a cell's noise amplitude, and it
    needs the field in the phases its own noise has from cell to cell.  Along Doppler this library's maps and the
    form have one transform.  Along range they do not: the form takes a cell as the transform of its weights from
    their first sample on, and this library's pulse is real -- taken about the middle of the chirp's samples on row
    A, about the middle of the spectrum on the ay rows.  That is a turn of ``grid.turn_per_cell`` from one CFAR cell
    to the next and nothing else; with it a point's field on row A's padded cells lies in the space the form's
    noise spans (``CfarForm.outside``: 2e-6 of its norm; 0.15 without the turn), and a point on a cell gives back
    the four numbers the statistics carry for a tone (``tests/test_body.py``)."""

    def __init__(self, grid: Grid, stats: dict, guard: int, train: int):
        self.form, self.half = stats["form"], guard + train
        self.mask = _cfarstats.training_mask(guard, train)
        self.alpha = float(stats["threshold_factor"])
        self._turn = np.concatenate([[1.0], turned(grid, self.mask)])

    def field(self, cell, training) -> np.ndarray:
        """(..., 1 + training cells): the field in the cell under test and in its training cells (in the mask's order),
        as the form reads it."""
        return np.concatenate([np.asarray(cell)[..., None], np.asarray(training)], axis=-1) * self._turn

    def patch(self, values, i: int, j: int, around: bool = False) -> np.ndarray:
        """:meth:`field` of the cell (row ``i``, cell ``j``) of ``values`` (..., rows, cells), which hold its training
        cells whole (``around``: the rows are all of the map's and go round, as the CA-CFAR takes them)."""
        h = self.half
        rows = (i + np.arange(-h, h + 1)) % values.shape[-2] if around else i + np.arange(-h, h + 1)
        if not (around or h <= i < values.shape[-2] - h) or not h <= j < values.shape[-1] - h:
            raise ValueError(f"cell ({i}, {j}): its training cells are not all among the cells looked at")
        box = values[..., rows, :][..., j - h:j + h + 1]
        return self.field(box[..., h, h], box[..., self.mask])

    def coords(self, field) -> np.ndarray:
        """The decision's four numbers of a field of :meth:`field` (``budget.cfar_pd_fields``)."""
        return self.form.coords(field)

    def over(self, field) -> np.ndarray:
        """With no noise at all: is the cell over its threshold?"""
        p = np.abs(np.asarray(field)) ** 2
        return p[..., 0] > self.alpha * p[..., 1:].mean(axis=-1)


def where(grid: Grid, p: Placed) -> tuple:
    """(Doppler row, range cell) of a point in the middle of the frame: the row centred as the maps are (receding is
    under the middle one), both fractional."""
    m = grid.window.size
    if p.path_accel_mps2:                           # its rate and its place in the middle of the frame
        t_mid = (m - 1) / 2.0 * grid.interval_s
        return (m // 2 - (p.path_rate_mps + p.path_accel_mps2 * t_mid) / grid.wavelength_m * m * grid.interval_s,
                (p.delay_s + (p.path_rate_mps + p.path_accel_mps2 * t_mid / 2.0) * t_mid / C0) * grid.cells_per_s)
    return (m // 2 - p.path_rate_mps / grid.wavelength_m * m * grid.interval_s,
            (p.delay_s + p.path_rate_mps * (m - 1) / 2.0 * grid.interval_s / C0) * grid.cells_per_s)


def slow_time(grid: Grid, p: Placed, cells) -> np.ndarray:
    """(range cells, packets) complex: a unit point's value at those range cells in every packet -- the pulse at that
    packet's delay, turning at the point's Doppler.  The carrier phase at the frame's start is left out."""
    t = np.arange(grid.window.size) * grid.interval_s
    if p.path_accel_mps2:                           # the path's length in every packet, its rate changing
        moved = (p.path_rate_mps + p.path_accel_mps2 * t / 2.0) * t
        d = (p.delay_s + moved / C0) * grid.cells_per_s
        return np.array([grid.pulse(d - c) for c in np.asarray(cells, dtype=float)]) * np.exp(-2j * np.pi * moved / grid.wavelength_m)[None, :]
    d = (p.delay_s + p.path_rate_mps * t / C0) * grid.cells_per_s
    return np.array([grid.pulse(d - c) for c in np.asarray(cells, dtype=float)]) * np.exp(-2j * np.pi * p.path_rate_mps * t / grid.wavelength_m)[None, :]


def moved(grid: Grid, p: Placed) -> np.ndarray:
    """(packets,): how much longer a point's path is in every packet than in the first."""
    t = np.arange(grid.window.size) * grid.interval_s
    return (p.path_rate_mps + p.path_accel_mps2 * t / 2.0) * t


def slow_times(grid: Grid, delays_s, moved_m, cells) -> np.ndarray:
    """:func:`slow_time` for many points at once, each given by its delay at the first packet and by how its path
    lengthens over the packets ((points, packets): any motion): (points, range cells, packets).  The pulse is taken as
    the sum it is (``grid.nodes``): the same numbers as :func:`slow_time`'s to rounding, at a fraction of the work."""
    f, w = (x[grid.nodes[1] != 0.0] for x in grid.nodes)                             # the spectrum is zero past its roll-off
    cells, moved_m = np.asarray(cells, dtype=float), np.asarray(moved_m, dtype=float)
    back = w[:, None] * np.exp(-2j * np.pi * f[:, None] * cells[None, :])                                  # (nodes, cells)
    out = np.empty((moved_m.shape[0], cells.size, moved_m.shape[1]), dtype=complex)
    for n, (delay, path) in enumerate(zip(delays_s, moved_m)):
        d = (delay + path / C0) * grid.cells_per_s
        out[n] = ((np.exp(2j * np.pi * d[:, None] * f[None, :]) @ back).real * np.exp(-2j * np.pi * path / grid.wavelength_m)[:, None]).T
    return out


def _kernel(grid: Grid, rows) -> np.ndarray:
    """(rows, packets): the Doppler window and the transform to those rows (centred; any real number)."""
    m = grid.window.size
    return grid.window[None, :] * np.exp(-2j * np.pi * (np.asarray(rows, dtype=float)[:, None] - m // 2) * np.arange(m)[None, :] / m) / grid.window.sum()


def response(grid: Grid, p: Placed, rows, cells) -> np.ndarray:
    """(Doppler rows, range cells) complex: a unit point's value on the map at those rows (centred; any real number)
    and range cells -- ``budget.on_grid``'s sum, at any cell.  A point at rest on a cell reads 1 there."""
    return _kernel(grid, rows) @ slow_time(grid, p, cells).T


def responses(grid: Grid, placed: list, rows, cells) -> np.ndarray:
    """(points, Doppler rows, range cells) complex: :func:`response` for many points at once, each with its weight in
    (:func:`slow_times`' sums: the same numbers to rounding, at a fraction of the work)."""
    slow = slow_times(grid, [p.delay_s for p in placed], [moved(grid, p) for p in placed], cells) * np.sqrt([p.weight for p in placed])[:, None, None]
    return (slow @ _kernel(grid, rows).T).transpose(0, 2, 1)


def phases(n_points: int) -> np.ndarray:
    """(draws, points): every point's carrier phase, any -- a point's place on the body is not known to a wavelength."""
    rng = np.random.default_rng(int(cfg("seed")))
    return np.exp(2j * np.pi * rng.uniform(size=(int(cfg("phase_draws")), n_points)))


def _swing(power: np.ndarray, ref: float) -> dict:
    return {"mean_db": db(float(power.mean()) / ref), "low_db": db(float(power.min()) / ref), "high_db": db(float(power.max()) / ref),
            "tenth_db": db(float(np.quantile(power, 0.1)) / ref)}


# ----------------------------------------------------------------------------- the level of every cell, two roads
def on_map(s, sim: W.Simulator, g: B.Geometry, placed: list, turn: np.ndarray) -> dict:
    """The person on a sampled ay map, against one point of the whole RCS at the torso's place read off the same map.

    Closed form: every point's :func:`response` on the map's rows and lags.  Waveform: the simulator's noiseless frame
    of every point alone.  The mean of a cell over the points' carrier phases is the sum of their powers there; the
    strongest such cell is then followed over the drawn phases, on either road with the same draws.  Last, the points
    all in one frame at a few of those draws, each moved by the fraction of a wavelength that gives it its phase:
    against the sum of single frames at those same places (the receiver is linear, so single frames are the whole of
    it: what is left is the arithmetic's rounding and is reported as the simulator's bound for it), and against the
    single frames above with the phase put on them (what moving the pulse that little leaves out)."""
    grid, m, osr, fc = grid_ay(s), int(s.n_packets.value), sim.osr, s.carrier_hz.value
    at = [where(grid, p) for p in placed]
    margin = int(cfg("margin_cells"))
    lags = np.arange((int(math.floor(min(c for _, c in at))) - margin) * osr, (int(math.ceil(max(c for _, c in at))) + margin) * osr + 1)      # samples
    cols, rows = lags - sim.lag_lo, np.arange(m)

    def frame(p, earlier_s=0.0):
        return sim.frame([W.Path(0.0, p.delay_s - earlier_s, p.path_rate_mps, path_accel_mps2=p.path_accel_mps2)], W.Options(noise=False)).rd[:, cols]
    unit_c = [response(grid, p, rows, lags / osr) for p in placed]
    unit_w = [frame(p) for p in placed]                                                      # as the simulator has them, carrier phase and all
    ref_c, ref_w = float((np.abs(unit_c[TORSO]) ** 2).max()), float((np.abs(unit_w[TORSO]) ** 2).max())      # the one point is the torso's frame at the whole RCS
    raw = [math.sqrt(p.weight) * a for p, a in zip(placed, unit_w)]
    amp_c = np.array([math.sqrt(p.weight) * a for p, a in zip(placed, unit_c)])
    amp_w = np.array([a * np.exp(2j * np.pi * fc * p.delay_s) for a, p in zip(raw, placed)])
    mean_c, mean_w = (np.abs(amp_c) ** 2).sum(axis=0), (np.abs(amp_w) ** 2).sum(axis=0)
    i, j = np.unravel_index(int(np.argmax(mean_c)), mean_c.shape)
    ridge = int(s.sim["ridge_doppler_bins"])
    pts = []
    for p, (row, cell), a_c, a_w in zip(placed, at, amp_c, amp_w):
        r, c = int(round(row)), int(round(cell * osr)) - int(lags[0])
        pts.append({"name": p.name, "weight_db": db(p.weight), "lag": int(round(cell * osr)), "rows_from_zero": m // 2 - row, "rows_from_torso": at[TORSO][0] - row, "cells_from_torso": cell - at[TORSO][1],
                    "in_ridge": abs(m // 2 - row) <= ridge, "alone_closed_db": db(float(abs(a_c[r, c]) ** 2) / ref_c), "alone_sim_db": db(float(abs(a_w[r, c]) ** 2) / ref_w),
                    "cell_closed_db": db(float(mean_c[r, c]) / ref_c), "cell_sim_db": db(float(mean_w[r, c]) / ref_w)})
    linear = turned = 0.0
    for k in range(int(cfg("check_draws"))):
        earlier = [float(np.angle(turn[k, n])) / (2.0 * np.pi * fc) for n in range(len(placed))]
        together = sim.frame([W.Path(db(p.weight), p.delay_s - e, p.path_rate_mps, path_accel_mps2=p.path_accel_mps2) for p, e in zip(placed, earlier)], W.Options(noise=False)).rd[:, cols]
        singles = sum(math.sqrt(p.weight) * frame(p, e) for p, e in zip(placed, earlier))
        top = float((np.abs(together) ** 2).max())
        linear = max(linear, float((np.abs(together - singles) ** 2).max()) / top)
        turned = max(turned, float((np.abs(together - sum(turn[k, n] * a for n, a in enumerate(raw))) ** 2).max()) / top)
    return {"points": pts, "strongest": {"row": int(i), "lag": int(lags[j]), "rows_from_torso": at[TORSO][0] - i, "cells_from_torso": lags[j] / osr - at[TORSO][1],
                                         "same_cell_on_the_waveform": bool(np.argmax(mean_w) == np.argmax(mean_c)),
                                         "closed": _swing(np.abs(turn @ amp_c[:, i, j]) ** 2, ref_c), "sim": _swing(np.abs(turn @ amp_w[:, i, j]) ** 2, ref_w),
                                         "mean_closed_db": db(float(mean_c[i, j]) / ref_c), "mean_sim_db": db(float(mean_w[i, j]) / ref_w)},
            "one_point_closed_db": db(ref_c), "one_point_sim_db": db(ref_w), "together_db": sim.rounding_dbc if linear <= undb(sim.rounding_dbc) else db(linear), "rounding_db": sim.rounding_dbc, "together_turned_db": db(turned),
            "velocity_cell_mps": s.wavelength_m / (2.0 * m * s.interval_s.value * g.cos_half_beta),
            "cell_m": C0 / (2.0 * s.chip_rate_hz.value), "lags_per_chip": osr}


# ----------------------------------------------------------------------------- detection, closed form
def _offsets(grid: Grid, placed: list) -> list:
    """Every point's (rows, CFAR cells) from the torso's."""
    r0, c0 = where(grid, placed[TORSO])
    return [(r - r0, (c - c0) * grid.pad) for r, c in (where(grid, p) for p in placed)]


def around(grid: Grid, placed: list, half: int) -> dict:
    """The points' values on the cells around the torso, the torso put on a cell (what the table's criterion takes its
    one point to be): (points, rows, CFAR cells), wide enough for every point's nearest cell to have its training
    cells whole.  ``unit`` is the one point of the whole RCS on that cell."""
    off = _offsets(grid, placed)
    lo = (int(math.floor(min(r for r, _ in off))) - half - 1, int(math.floor(min(c for _, c in off))) - half - 1)
    hi = (int(math.ceil(max(r for r, _ in off))) + half + 1, int(math.ceil(max(c for _, c in off))) + half + 1)
    r0, c0 = where(grid, placed[TORSO])
    rows, cells = r0 + np.arange(lo[0], hi[0] + 1), c0 + np.arange(lo[1], hi[1] + 1) / grid.pad
    slow = np.array([math.sqrt(p.weight) * slow_time(grid, p, cells) for p in placed])              # (points, cells, packets)
    amps = np.einsum("rn,pcn->prc", _kernel(grid, rows), slow)
    return {"amps": amps, "one": amps[TORSO] / math.sqrt(placed[TORSO].weight), "slow": slow, "cells": cells, "origin": (-lo[0], -lo[1]), "offsets": off, "lo": lo, "hi": hi}


def _ring(power: np.ndarray, i: int, j: int, mask: np.ndarray) -> float:
    h = mask.shape[0] // 2
    return float(power[i - h:i + h + 1, j - h:j + h + 1][mask].mean())


def _need(pd_of, pd: float) -> float | None:
    """The SNR [dB] at which ``pd_of`` reaches ``pd`` (None: it never does -- the person's own parts hold the threshold up)."""
    lo, hi = -20.0, 80.0
    if pd_of(hi) < pd:
        return None
    for _ in range(30):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if pd_of(mid) < pd else (lo, mid)
    return 0.5 * (lo + hi)


def detection(grid: Grid, stats: dict, guard: int, train: int, placed: list, turn: np.ndarray, pd: float, at: int | None = None) -> dict:
    """Detecting the person's strongest cell under the row's CA-CFAR, in closed form, in terms of the cell SNR one point
    of the whole RCS would have (the table's SNR).

    The cell holds the points that reach it, each at its own carrier phase; its training cells hold the person's
    other parts and every point's skirts, at the same phases.  For one draw of the phases that is a steady complex
    field on the cell and its training cells, and the detection probability is the CFAR's decision with that field as
    the mean (``budget.cfar_pd_fields``, :class:`Cells`); the draws are averaged.  The field grows with the SNR as the
    target does.  The one point is put through the same form (its own skirts in its training cells are part of its
    field), so what is printed as its need is this function's and can be held against the table's: row B's is the
    table's, row A's its report's.

    (Until the decision form the probability was a function of two powers of the field -- the cell's, and the
    training cells' mean added to the threshold -- and row B's line took the training cells' mean over all phases
    against the cell's draws in groups.  A field has no such short cut: every draw is taken as it is, on both rows.)

    ``at``: the cell nearest that point instead of the strongest one (a point's own cell, whatever else is stronger)."""
    a = around(grid, placed, guard + train)
    cells = Cells(grid, stats, guard, train)
    mask = cells.mask
    unit = float(abs(a["one"][a["origin"]]) ** 2)
    mean = (np.abs(a["amps"]) ** 2).sum(axis=0) / unit
    h = guard + train
    inner = mean[h:-h, h:-h]
    i, j = (int(x) + h for x in np.unravel_index(int(np.argmax(inner)), inner.shape))
    if at is not None:
        i, j = (int(round(x)) + o for x, o in zip(a["offsets"][at], a["origin"]))
    field = turn @ cells.patch(a["amps"], i, j) / math.sqrt(unit)                       # (draws, 1 + training cells)
    cell, coords = np.abs(field[:, 0]) ** 2, cells.coords(field)
    ring = _ring(mean, i, j, mask)
    one = cells.patch(a["one"], *a["origin"]) / math.sqrt(unit)
    ring_one, coords_one = float(np.mean(np.abs(one[1:]) ** 2)), cells.coords(one)

    def pd_person(snr_db):
        return float(B.cfar_pd_fields(coords, stats, undb(snr_db)).mean())

    def pd_one(snr_db):
        return float(B.cfar_pd_fields(coords_one, stats, undb(snr_db))[0])
    need_one, need = _need(pd_one, pd), _need(pd_person, pd)
    o = a["origin"]
    return {"strongest_from_torso": (i - o[0], j - o[1]), "mean_db": db(float(mean[i, j])), "swing": _swing(cell, 1.0), "ring_db": db(ring), "ring_one_db": db(ring_one),
            "need_one_db": need_one, "need_db": need, "more_db": None if need is None else need - need_one, "range_fraction": None if need is None else undb((need_one - need) / 4.0),
            "pd_at_one_points_need": pd_person(need_one), "threshold_up_db": None if need is None else db(1.0 + undb(need) * ring),
            "threshold_up_one_db": db(1.0 + undb(need_one) * ring_one),
            "_work": {"around": a, "mean": mean, "cell": (i, j), "ring": ring, "unit": unit, "coords": coords, "coords_one": coords_one, "cells": cells}}


def candidates(d: dict, half: int) -> list:
    """The cells a detection of the person is looked for in: the one nearest each point, less those next to a stronger
    one (their noise is not their own)."""
    a, mean = d["_work"]["around"], d["_work"]["mean"]
    o = a["origin"]
    cells = sorted({(int(round(r)) + o[0], int(round(c)) + o[1]) for r, c in a["offsets"]} | {d["_work"]["cell"]}, key=lambda c: -mean[c])
    kept = []
    for c in cells:
        if all(max(abs(c[0] - k[0]), abs(c[1] - k[1])) > 1 for k in kept):
            kept.append(c)
    return kept


def any_cell_closed(d: dict, stats: dict, guard: int, train: int, turn: np.ndarray, snr_db: float) -> float:
    """The person detected in any of :func:`candidates`' cells: given the phases the cells' noise decides, each cell on
    its own (they are apart), so one less the product of the misses, averaged over the draws."""
    a, unit, cells = d["_work"]["around"], d["_work"]["unit"], d["_work"]["cells"]
    miss = np.ones(turn.shape[0])
    for i, j in candidates(d, guard + train):
        miss = miss * (1.0 - B.cfar_pd_fields(cells.coords(turn @ cells.patch(a["amps"], i, j) / math.sqrt(unit)), stats, undb(snr_db)))
    return float(1.0 - miss.mean())


def fluctuating_point(stats: dict, coords_one: np.ndarray, need_one: float, pd: float) -> dict:
    """One point of the whole RCS whose RCS is log-normal about its mean (the entry's standard deviation in dB, the mean
    held as the entry holds it): what a model that has the person as one fluctuating point asks -- the one point's
    field (``coords_one``, :func:`detection`'s) at so many equally likely strengths.  Closed form only."""
    sigma = S.num(cfg("fluctuation"), "dB")
    n = int(cfg("draw_groups"))
    q = _norm.ppf((np.arange(n) + 0.5) / n)
    factor = undb(sigma.value * q - math.log(10.0) / 20.0 * sigma.value ** 2)

    def pd_of(snr_db):
        return float(B.cfar_pd_fields(factor[:, None] * coords_one[None, :], stats, undb(snr_db)).mean())
    need = _need(pd_of, pd)
    return {"sigma_db": sigma, "need_db": need, "more_db": need - need_one, "range_fraction": undb((need_one - need) / 4.0)}


# ----------------------------------------------------------------------------- detection, counted
def _positions(n: int, lo: int, hi: int, half: int) -> np.ndarray:
    """Where along an axis of ``n`` cells persons spanning ``lo`` .. ``hi`` cells from their torso go, each one's parts
    clear of the next one's training cells and of the map's edges."""
    return np.arange(half - lo + 1, n - half - hi - 1, hi - lo + half + 3)


def counted(s, pfa: float, placed: list, d: dict, snrs_db, orders=None) -> dict:
    """The second road of :func:`detection` for the ay map: the CA-CFAR itself (fmcw_radar's ``ca_cfar_2d``) on noise
    maps of the ay map's shape (``table.cfar_check``'s, the same number of them) with persons put in -- every point as
    it is in every packet (:func:`slow_time`), the torso on a cell, the carrier phases drawn anew for every person --
    counted in the strongest cell and in any of :func:`candidates`' cells.

    ``orders``: the points' phases are not each its own but so many times one phase, drawn per person (paths whose
    lengths differ by multiples of one difference)."""
    key = "jcas60.cfar_monte_carlo"
    maps, nr = (int(S.num(f"{key}#{k}").value) for k in ("maps", "range_cells"))
    guard, train = int(s.sim["cfar_guard"]), int(s.sim["cfar_train"])
    grid, m, h = grid_ay(s), int(s.n_packets.value), guard + train
    wd = grid.window
    wn, _ = B.range_cells(s.rolloff.value, s.range_window, nr)
    a = d["_work"]["around"]
    lo_c, hi_c, (i0, j0) = a["lo"][1], a["hi"][1], a["origin"]
    r0, _ = where(grid, placed[TORSO])
    st = a["slow"] * np.exp(-2j * np.pi * (r0 - m // 2) * np.arange(m) / m)[None, None, :]      # the torso's Doppler turned back to row 0
    span_r = [int(math.floor(min(r for r, _ in a["offsets"]))), int(math.ceil(max(r for r, _ in a["offsets"])))]
    span_c = [int(math.floor(min(c for _, c in a["offsets"]))), int(math.ceil(max(c for _, c in a["offsets"])))]
    kd, kr = _positions(m, span_r[0], span_r[1], h), _positions(nr, span_c[0], span_c[1], h)
    put = np.exp(2j * np.pi * kd[:, None] * np.arange(m)[None, :] / m)                  # (Doppler positions, packets)
    scale = math.sqrt(float(np.sum(wd ** 2)) * float(np.sum(wn ** 2)) / d["_work"]["unit"]) / float(np.sum(wd))
    cand = [(i - i0, j - j0) for i, j in candidates(d, h)]
    best = (d["_work"]["cell"][0] - i0, d["_work"]["cell"][1] - j0)
    rng = np.random.default_rng(int(S.num(f"{key}#seed").value))
    rng_p = np.random.default_rng([int(cfg("seed")), 1])
    hits, anys, trials = np.zeros(len(snrs_db), dtype=int), np.zeros(len(snrs_db), dtype=int), 0
    for _ in range(maps):
        x = np.fft.fft((rng.standard_normal((m, nr)) + 1j * rng.standard_normal((m, nr))) / math.sqrt(2.0) * wn[None, :], axis=1)
        t = np.zeros((m, nr), dtype=complex)
        if orders is None:
            ph = np.exp(2j * np.pi * rng_p.uniform(size=(kd.size, kr.size, len(placed))))
        else:
            ph = np.exp(2j * np.pi * rng_p.uniform(size=(kd.size, kr.size, 1)) * np.asarray(orders, dtype=float))
        for b, c in enumerate(kr):
            body = np.einsum("apn,pcn->anc", ph[:, b, :, None] * put[:, None, :], st)       # (Doppler positions, packets, cells)
            t[:, c + lo_c: c + hi_c + 1] += body.sum(axis=0)
        trials += kd.size * kr.size
        for q, snr in enumerate(snrs_db):
            y = np.fft.fft((x + math.sqrt(undb(snr)) * scale * t) * wd[:, None], axis=0)
            det = _cfar.ca_cfar_2d(np.abs(y) ** 2, guard, train, pfa)[1]
            hits[q] += int(det[np.ix_((kd + best[0]) % m, kr + best[1])].sum())
            seen = np.zeros((kd.size, kr.size), dtype=bool)
            for di, dj in cand:
                seen |= det[np.ix_((kd + di) % m, kr + dj)]
            anys[q] += int(seen.sum())
    return {"trials": trials, "maps": maps, "persons_a_map": int(kd.size * kr.size), "cells": len(cand),
            "rows": [{"snr_db": float(snr), "pd": hits[q] / trials, "pd_any": anys[q] / trials, "sigma": math.sqrt(max(hits[q] / trials * (1.0 - hits[q] / trials), 0.0) / trials)}
                     for q, snr in enumerate(snrs_db)]}


# ----------------------------------------------------------------------------- the whole RCS at measured values
def whole_rcs(s, need: Num) -> list:
    """The table's person is -10 dBsm; measured wholes are higher.  The detection range of row B at the communication
    limit with the RCS at each of them (``budget.detection_range_m``; the layout of the points does not come into it)."""
    eirp = R.readings(s)[0].eirp_dbm
    base = B.detection_range_m(s, "monostatic", eirp, need).value
    out = []
    for ref in cfg("whole_rcs"):
        rcs = S.num(ref, "dBsm")
        r = B.detection_range_m(dataclasses.replace(s, rcs_dbsm=rcs), "monostatic", eirp, need).value
        out.append({"ref": ref, "rcs_dbsm": rcs, "more_db": rcs.value - s.rcs_dbsm.value, "range_m": r, "range_factor": r / base, "by_r4": undb((rcs.value - s.rcs_dbsm.value) / 4.0)})
    return out


# ----------------------------------------------------------------------------- the row of what stands still
def zero_row(s, bench, first: dict) -> dict:
    """The stance foot does not move over the ground: its cell is on the map's zero-Doppler row, where the transmit
    leakage's skirt and everything that stands still in the room are.  The leakage's part of it at the foot's lag, for
    row B at the communication limit: the pulse's skirt that far from the leakage's delay (closed form), and the
    simulator's noiseless frame of the leakage alone; beside them the foot's cell and a cell's noise."""
    eirp = R.readings(s)[0].eirp_dbm
    link = B.link(s, "monostatic", eirp)
    foot = next(q for q in first["b"]["points"] if q["name"] == "stance ankle")
    sim, m = bench.sim, int(s.n_packets.value)
    lag = foot["lag"]
    rows = []
    for label, iso in s.fe.isolation_db:
        level = eirp.value - s.fe.tx_gain_dbi.value - iso.value
        leak = W.Path(level, s.leak_delay_s.value, 0.0, "leakage")
        skirt = float(B.pulse(np.array([lag / sim.osr - s.leak_delay_s.value * s.chip_rate_hz.value]), s.rolloff.value, s.range_window)[0])
        rows.append({"label": label, "isolation_db": iso.value, "leak_dbm": level, "closed_dbm": level + 2.0 * db(abs(skirt)),
                     "sim_dbm": db(float(sim.frame([leak], W.Options(noise=False)).power[m // 2, lag - sim.lag_lo]))})
    return {"rows": rows, "foot_cell_dbm": link.p_rx_dbm.value + first["b"]["one_point_closed_db"] + foot["cell_closed_db"],
            "noise_cell_dbm": link.p_rx_dbm.value - link.snr_cell_db.value, "lag_chips": lag / sim.osr}


# ----------------------------------------------------------------------------- all of it
def _public(d: dict) -> dict:
    return {k: v for k, v in d.items() if not k.startswith("_")}


def _both(grids: tuple, placed: list, turn: np.ndarray, pd: float) -> tuple:
    return tuple(detection(gr, st, guard, train, placed, turn, pd) for gr, st, guard, train in grids)


def build(s, bench, pfa: Num, need: Num) -> dict:
    g, sb = B.geometry(s, "monostatic"), s.bistatic
    gb = B.geometry(sb, "bistatic")
    height, pd = float(cfg("radar_height_m")), s.pd.value
    walk, who = gait(), person()
    ay, fm = grid_ay(s), grid_a()
    st_b, guard_b, train_b = B.cfar_statistics(s, pfa.value), int(s.sim["cfar_guard"]), int(s.sim["cfar_train"])
    st_a, guard_a, train_a = cfar_a(pfa.value)
    grids = ((ay, st_b, guard_b, train_b), (fm, st_a, guard_a, train_a))
    instants = []
    for name in INSTANTS:
        pts = points(name)
        placed, turn = place(g, pts, height), phases(len(pts))
        d_b, d_a = _both(grids, placed, turn, pd)
        run = counted(s, pfa.value, placed, d_b, [x for x in (d_b["need_one_db"], d_b["need_db"]) if x is not None])
        for q in run["rows"]:
            q["pd_closed"] = float(B.cfar_pd_fields(d_b["_work"]["coords"], st_b, undb(q["snr_db"])).mean())
            q["pd_any_closed"] = any_cell_closed(d_b, st_b, guard_b, train_b, turn, q["snr_db"])
        instants.append({"name": name, "points": [dataclasses.asdict(p) for p in pts],
                         "b": on_map(s, bench.sim, g, placed, turn), "c": on_map(sb, bench.sim_for(sb.field, "bistatic"), gb, place(gb, pts, height), turn),
                         "a_points": [{"name": p.name, "rows_from_torso": -r, "cells_from_torso": c / fm.pad} for p, (r, c) in zip(placed, _offsets(fm, placed))],
                         "detect_b": _public(d_b), "detect_a": _public(d_a), "counted": run})
        if name == INSTANTS[0]:
            lone = fluctuating_point(st_b, d_b["_work"]["coords_one"], d_b["need_one_db"], pd)
    first = instants[0]
    sens = []
    for label, model, h in [(f"subject {m}", m, height) for m in S.raw(f"{SHARES}#model")] + [(f"radar {x:g} m up", who["model"], float(x)) for x in cfg("radar_heights_m")]:
        pts = points(INSTANTS[0], model)
        placed = place(g, pts, h)
        if (model, h) == (who["model"], height):
            d_b, d_a = first["detect_b"], first["detect_a"]
        else:
            d_b, d_a = (_public(d) for d in _both(grids, placed, phases(len(pts)), pd))
        who_m = person(model)
        sens.append({"label": label, "height_m": who_m["height_m"], "share": who_m["share"], "b": d_b, "a": d_a, "head_from_torso_m": (placed[0].delay_s - placed[TORSO].delay_s) * C0 / 2.0})
    return {"model": who["model"], "height_m": who["height_m"], "share": who["share"], "gait": walk, "radar_height_m": height, "rcs_dbsm": s.rcs_dbsm, "range_m": s.range_m.value, "pd": pd,
            "instants": instants, "need_table_db": need.value, "need_a_report_db": A.get("cfar.snr_pd90_db"), "fluctuating": lone, "sensitivity": sens, "whole_rcs": whole_rcs(s, need),
            "zero_row": zero_row(s, bench, first),
            "cells": {"b_velocity_mps": ay.wavelength_m / (2.0 * ay.window.size * ay.interval_s), "b_range_m": C0 / (2.0 * ay.cells_per_s),
                      "a_velocity_mps": fm.wavelength_m / (2.0 * fm.window.size * fm.interval_s), "a_range_m": C0 / (2.0 * fm.cells_per_s), "a_pad": fm.pad,
                      "a_guard": guard_a, "a_train": train_a, "b_guard": guard_b, "b_train": train_b, "a_n_train": int(st_a["n_train"]), "b_n_train": int(st_b["n_train"])},
            "ridge_rows": int(s.sim["ridge_doppler_bins"])}


# ----------------------------------------------------------------------------- printing
def _sw(q: dict) -> str:
    return f"{q['low_db']:+6.2f} .. {q['high_db']:+5.2f} dB, one draw in ten under {q['tenth_db']:+5.2f} dB"


def _pct(x) -> str:
    return "     —" if x is None else f"{x * 100:4.0f} %"


def _dbs(x, fmt: str = "5.2f") -> str:
    return "    —" if x is None else format(x, fmt)


def render(b: dict) -> list:
    L: list = []
    w = L.append
    sh, gt, c = b["share"], b["gait"], b["cells"]
    at_its_need = "Pd at the one point's need"
    w(f"== 8. a person as eight steady points -- head, torso, knee / ankle / toe of either leg (subject {b['model']}, {b['height_m']:.2f} m; walking away at {gt['speed_mps']:g} m/s; "
      f"torso at {b['range_m']:g} m; radar {b['radar_height_m']:g} m up; the whole RCS the table's {b['rcs_dbsm'].value:g} dBsm) ==")
    w(f"  shares of the echo ({SHARES}): head {sh['head'] * 100:.1f} %, torso {sh['torso'] * 100:.1f} %, legs {sh['legs'] * 100:.1f} % -- the legs' in six equal points; how the points are laid out is this library's ({KEY})")
    w(f"  limbs ({GAIT}, its treadmill at {gt['speed_mps']:g} m/s): the swing leg's knee / ankle / toe get {' / '.join(format(gt['faster_mps'][k], '.2f') for k in LEG)} m/s faster than the torso; a stride is {gt['stride_m']:.3f} m")
    w(f"  cells (velocity x range): row B {c['b_velocity_mps']:.3f} m/s x {c['b_range_m'] * 100:.2f} cm; row A {c['a_velocity_mps']:.3f} m/s x {c['a_range_m'] * 100:.2f} cm (its report's; its CFAR runs on {c['a_pad']} cells a range cell); "
      f"row C {b['instants'][0]['c']['velocity_cell_mps']:.3f} m/s x {b['instants'][0]['c']['cell_m'] * 100:.2f} cm (along the bisector)")
    for it in b["instants"]:
        w(f"  -- {it['name']} --")
        w(f"  {'point':>13s} {'height':>8s} {'speed':>9s} {'echo':>10s} {'row B: rows from zero':>22s} {'from the torso: rows, cells':>28s} {'row A':>15s} {'row C':>15s} "
          f"{'its cell on row B: closed':>26s} {'waveform':>9s} {'diff':>6s} {'on row C: closed':>17s} {'waveform':>9s} {'diff':>6s}")
        for p, qb, qa, qc in zip(it["points"], it["b"]["points"], it["a_points"], it["c"]["points"]):
            still = " *" if qb["in_ridge"] else "  "
            w(f"  {p['name']:>13s} {p['height_m']:6.2f} m {p['speed_mps']:5.2f} m/s {qb['weight_db']:7.2f} dB {qb['rows_from_zero']:20.2f}{still} {qb['rows_from_torso']:+17.2f}, {qb['cells_from_torso']:+5.2f}     "
              f"{qa['rows_from_torso']:+7.2f}, {qa['cells_from_torso']:+6.2f} {qc['rows_from_torso']:+8.2f}, {qc['cells_from_torso']:+5.2f} "
              f"{qb['cell_closed_db']:23.2f} dB {qb['cell_sim_db']:6.2f} dB {qb['cell_sim_db'] - qb['cell_closed_db']:+6.2f} {qc['cell_closed_db']:14.2f} dB {qc['cell_sim_db']:6.2f} dB {qc['cell_sim_db'] - qc['cell_closed_db']:+6.2f}")
        w(f"  echo: the point's share, and its own distance; rows: velocity cells (faster is +), cells: range cells (further is +); * within {b['ridge_rows']} rows of zero Doppler, where what stands still is")
        w("  its cell: the map's cell nearest the point, the mean over the points' carrier phases (the sum of their powers there), against one point of the whole RCS at the torso's place read off the same map")
        for row, q in (("B", it["b"]), ("C", it["c"])):
            s_ = q["strongest"]
            w(f"  the strongest cell on row {row} ({s_['rows_from_torso']:+.2f} rows, {s_['cells_from_torso']:+.2f} cells from the torso): mean closed {s_['mean_closed_db']:.2f} dB, waveform {s_['mean_sim_db']:.2f} dB "
              f"({s_['mean_sim_db'] - s_['mean_closed_db']:+.2f}); as the points beat, closed {_sw(s_['closed'])}; waveform {_sw(s_['sim'])}")
            left = f"nothing above the arithmetic's rounding ({q['rounding_db']:.0f} dB of its strongest cell)" if q["together_db"] <= q["rounding_db"] else f"{q['together_db']:.1f} dB of its strongest cell"
            w(f"    all eight in one frame against single frames added: {left} -- the receiver is linear; against the frames above with the phases put on them: {q['together_turned_db']:.1f} dB")
        w("  detection, the torso on a cell; SNR is the cell SNR one point of the whole RCS has (the table's); detected out to: SNR as R^-4, the points laid out as at this range:")
        w(f"  {'row':>22s} {'strongest cell: mean':>21s} {'as the points beat':>52s} {'own parts in the training cells: threshold up':>46s} {'Pd ' + format(b['pd'], 'g') + ' needs':>13s} {'more than one point':>20s} "
          f"{'detected out to':>16s} {at_its_need:>26s}")
        for name, d in (("B (1.76 GHz)", it["detect_b"]), ("A (4 GHz), closed only", it["detect_a"])):
            w(f"  {name:>22s} {d['mean_db']:18.2f} dB {_sw(d['swing']):>52s} {_dbs(d['threshold_up_db']):>26s} dB (one point {d['threshold_up_one_db']:.2f}) {_dbs(d['need_db']):>10s} dB "
              f"{_dbs(d['more_db'], '+.2f'):>17s} dB {_pct(d['range_fraction']):>16s} {d['pd_at_one_points_need']:26.3f}")
        r = it["counted"]
        w(f"  row B, the CA-CFAR run on {r['maps']} noise maps with {r['persons_a_map']} persons in each, phases drawn anew ({r['trials']} persons):")
        w(f"  {'SNR':>12s} {'the strongest cell: counted':>28s} {'closed':>8s} {'diff':>8s} {'any of its ' + str(r['cells']) + ' cells: counted':>30s} {'closed':>8s} {'diff':>8s}")
        for q in r["rows"]:
            w(f"  {q['snr_db']:9.2f} dB {q['pd']:28.4f} {q['pd_closed']:8.4f} {q['pd'] - q['pd_closed']:+8.4f} {q['pd_any']:30.4f} {q['pd_any_closed']:8.4f} {q['pd_any'] - q['pd_any_closed']:+8.4f}")
    w(f"  the one point by the same form needs {b['instants'][0]['detect_b']['need_one_db']:.2f} dB on row B (the table: {b['need_table_db']:.2f}) and {b['instants'][0]['detect_a']['need_one_db']:.2f} dB on row A (its report: {b['need_a_report_db']:.2f}); "
      "both rows, here and in sections 9-12, go through the CFAR's decision itself with what stands on the cell and its training cells as a field (fmcw_radar's CfarForm), every draw of the phases with its own")
    w("  row A's range cells are finer and its CFAR's training cells start half a range cell from the cell under test: the person's own head and legs are in them (closed form only; the report on a list of targets is step 5)")
    f = b["fluctuating"]
    w(f"  one point fluctuating instead (log-normal, {f['sigma_db'].value:g} dB: {f['sigma_db'].ref}; row B, closed form only): Pd {b['pd']:g} needs {f['need_db']:.2f} dB, {f['more_db']:+.2f} dB, detected out to {_pct(f['range_fraction']).strip()}")
    w("  every point here is steady: the swing above is only the points of one cell beating; what a real torso does on its own is not in it")
    z = b["zero_row"]
    w(f"  on the zero row at the stance foot's lag ({z['lag_chips']:g} chips; row B, communication limit): the foot's cell {z['foot_cell_dbm']:.1f} dBm, a cell's noise {z['noise_cell_dbm']:.1f} dBm; the leakage's skirt there "
      + "; ".join(f"{q['closed_dbm']:.1f} dBm closed, {q['sim_dbm']:.1f} waveform (isolation {q['isolation_db']:g} dB)" for q in z["rows"]))
    w("  the leakage alone does not hide the feet at 5 m; whatever stands still in the room is on that row with them (step 3)")
    w("  sensitivity (mid-swing; closed form, as the lines above have it):")
    w(f"  {'':>16s} {'height':>7s} {'head / torso / legs':>21s} {'head beyond torso':>18s} {'row B: strongest cell':>22s} {'beats down to':>14s} {'threshold up':>13s} {'needs more':>11s} {'out to':>7s} "
      f"{'row A: strongest cell':>22s} {'beats down to':>14s} {'threshold up':>13s} {'needs more':>11s} {'out to':>7s}")
    for r in b["sensitivity"]:
        sh = r["share"]
        cols = " ".join(f"{d['mean_db']:19.2f} dB {d['swing']['low_db']:11.2f} dB {_dbs(d['threshold_up_db']):>10s} dB {_dbs(d['more_db'], '+.2f'):>8s} dB {_pct(d['range_fraction']):>7s}" for d in (r["b"], r["a"]))
        w(f"  {r['label']:>16s} {r['height_m']:5.2f} m {sh['head'] * 100:7.1f} / {sh['torso'] * 100:4.1f} / {sh['legs'] * 100:4.1f} % {r['head_from_torso_m'] * 100:15.2f} cm {cols}")
    w("  the whole RCS at measured values (row B, communication limit; the table keeps -10 dBsm; how the points are laid out does not come into it):")
    for r in b["whole_rcs"]:
        w(f"    {r['rcs_dbsm'].value:+.2f} dBsm ({r['ref']}): {r['more_db']:+.2f} dB, detected to {r['range_m']:.1f} m, {r['range_factor']:.2f} times as far (R^-4 alone: {r['by_r4']:.2f})")
    return L
