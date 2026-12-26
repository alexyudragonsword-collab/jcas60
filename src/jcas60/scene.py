"""The scene (milestone 2): what the comparison table keeps when the target is no longer one slow point.

Nothing here changes a number of the table.  Each part takes the table's
:class:`~jcas60.config.Setup`, and answers by two roads where it draws a
conclusion (law 4); what has one road says so.

Step 1 -- velocity ambiguity (the ROADMAP's "not done" item 1):

1. :func:`unambiguous` -- every row's unambiguous velocity and the distance
   between two folds.  Row A's is its report's and nothing more: what the
   report does with a faster target is fmcw_radar's to say (fmcw_radar#55).
2. :func:`fast_on_map` -- a target past the unambiguous velocity: where the
   map shows it and how far under a target at rest on a cell.  Two things
   take from it as it gets faster: the carrier's turn inside one packet (the
   correlation windows no longer add in phase) and the walk in range over
   the frame (the packets no longer add on one lag).  Where it falls between
   two lags and between two Doppler rows is in the same figure and is not
   the walk (:func:`summed_parts` -- taken for it until 2026-12-19).
3. :func:`fold_decision` -- how many times it folded, decided inside the
   packet.  The carrier's turn from one correlation window to the next is
   not ambiguous: at the detected cell every window's own value is kept, each
   hypothesis (the map's velocity plus k folds) turns them back and adds
   them, the largest sum wins.  Closed form: the pairwise error of two
   equal-energy signals told apart without their phase, summed over the
   other hypotheses; simulation: the simulator's own noise on the simulator's
   own noiseless target, counted.
4. :func:`two_intervals` -- the frame split in two sub-bursts with packet
   intervals in a ratio p : q: each folds differently, and one velocity
   fits both.

5. :func:`aligned_on_map` -- the packets re-aligned by the fold: every
   hypothesis reads each packet where a target that many folds faster would
   have walked to, and turns the correlation windows back by its own Doppler.
   On its own fold's map a fast target adds up again; on the others it shows
   as a weaker copy.
6. :func:`fold_map_detection` -- detecting on those maps, a cell reporting
   the largest of them: what the search costs every target in threshold, and
   how often the largest is the wrong fold (the walk tells the folds apart
   too, so the L-CEF can).
7. :func:`keystone_on_map`, :func:`keystone_detection` -- every Doppler row
   re-aligned by its own velocity as well (``Simulator.keystone``): the maps
   of the folds become one longer velocity axis, each cell aligned by the
   velocity it stands for.  Sections 5 and 6 over again on those maps, the
   simulator's noise re-aligned row by row.

Step 2 -- a person as several scatterers: section 8 is :mod:`jcas60.body`'s
(its own module: the layout of the points, their values on each row's map,
detection on both roads).

Step 3 -- a wall beside the target, the floor, a wall behind it: section 9
is :mod:`jcas60.multipath`'s (the mirror image as a second target, and as
fading where the map cannot tell the two apart).

Step 4 -- clutter that moves: section 10 is :mod:`jcas60.clutter`'s (a
ceiling fan over the line of sight -- where it lands, whether it is taken
for targets, what it costs the target beside it -- and a curtain).

Step 5 -- row A on the same scenes: section 11 is :mod:`jcas60.row_a_scene`'s
(sections 8-10's scenes as lists of steady targets, fmcw_radar's own report
on each beside this library's map of row A; since fmcw_radar 0.2.42 its
CA-CFAR with the whole list on the map as well, and the ledgers from sections
8-10's figures for row A to the report's).

After the steps -- where in its cell the target lies: section 12 is
:mod:`jcas60.in_cell`'s (section 9's wall with the grid slid over a cell,
rows B and A read one way, row B on two roads).  And the three of them in one
scene: section 13 is :mod:`jcas60.together`'s (section 8's person, every
point with its images in section 9's wall, under section 10's fan -- whether
the costs of those sections may be added; row B on two roads, row A on the
closed form).
"""
from __future__ import annotations

import dataclasses
import math
from functools import lru_cache

import numpy as np
from scipy.special import i0e
from scipy.stats import ncx2

from . import body
from . import budget as B
from . import clutter
from . import in_cell
from . import config
from . import fmcw_row as A
from . import multipath
from . import regulatory as R
from . import row_a_scene
from . import sources as S
from . import table as T
from . import together
from . import wavesim as W
from .physconst import C0, db, undb
from .sources import Num, derive
from .vendor.fmcw_radar.processing import rd as _rd

KEY = "jcas60.scene"


# ----------------------------------------------------------------------------- 1. where the folds are
def fold_spacing_mps(s, g: B.Geometry) -> float:
    """The velocity between two folds: one whole turn of the carrier from packet to packet, lambda / (2 T) (bistatic:
    along the bisector).  The unambiguous velocity is half of it either way."""
    return s.wavelength_m / (2.0 * s.interval_s.value * g.cos_half_beta)


def folded(s, g: B.Geometry, v: float) -> tuple[float, int]:
    """(the velocity the map shows for a target at ``v``, how many folds lie between the two); a target on the
    unambiguous velocity itself counts as not folded."""
    step = fold_spacing_mps(s, g)
    k = math.ceil(v / step - 0.5 - 1e-9)
    return v - k * step, k


def unambiguous(s) -> list:
    rows = [{"row": "A  FMCW", "v_unambiguous_mps": A.rep("radar.max_velocity_mps", unit="m/s").value, "fold_mps": None, "from": "its report"}]
    for name, kind in (("B  ay, monostatic", "monostatic"), ("C  ay, bistatic", "bistatic")):
        sv = s.of(kind)
        step = fold_spacing_mps(sv, B.geometry(sv, kind))
        rows.append({"row": name, "v_unambiguous_mps": 0.5 * step, "fold_mps": step, "interval_s": sv.interval_s.value,
                     "from": "lambda / (4 T)" + (" / cos(half the bistatic angle)" if kind == "bistatic" else "")})
    return rows


# ----------------------------------------------------------------------------- 2. a fast target on the map
def moving(s, v: float):
    """The set-up with the target at another velocity (everything else the same objects)."""
    return dataclasses.replace(s, velocity_mps=Num(float(v), "assumed", KEY + "#fast_velocities_mps", "m/s"))


def walk_chips(s, g: B.Geometry, v: float) -> float:
    """How far the target's delay moves from the frame's first packet to its last, in chips."""
    return g.path_rate(v) * (s.n_packets.value - 1.0) * s.interval_s.value / C0 * s.chip_rate_hz.value


def mean_lag(s, sim: W.Simulator, g: B.Geometry, v: float) -> int:
    """The lag (samples) nearest the target's delay in the middle of the frame."""
    return int(round((g.delay_s * s.chip_rate_hz.value + 0.5 * walk_chips(s, g, v)) * sim.osr))


def on_map_closed(s, field, g: B.Geometry, v: float, lags_per_chip: int) -> dict:
    """The strongest cell a sampled map shows of a unit target at ``v``, in dB under one at rest on a cell: the packets'
    sum over the pulse at each packet's delay (``budget.on_grid``: the walk and the grid), and the turn inside a packet."""
    amp, lag, k = B.on_grid(moving(s, v), g, lags_per_chip)
    inside = B.inpacket_loss_db(s, field, g.path_rate(v))
    return {"db": 2.0 * db(amp) + inside, "inpacket_db": inside, "sum_db": 2.0 * db(amp), "lag": lag, "bin": k}


def summed_parts(s, g: B.Geometry, v: float, lags_per_chip: int) -> dict:
    """What "the packets summed" (``budget.on_grid``) is made of, in dB: where the target's delay in the middle of the
    frame falls between two lags, where its Doppler falls between two rows (the Doppler window's scalloping), and the
    rest -- the walk in range, the packets no longer on one lag.  The first two are the luck of the grid and are there
    for a slow target as well; only the third grows with the velocity."""
    m = int(s.n_packets.value)
    t = np.arange(m) * s.interval_s.value
    rate = g.path_rate(v)
    mid = float(np.mean((g.delay_s + rate * t / C0) * s.chip_rate_hz.value))
    near = int(round(mid * lags_per_chip))
    lag = max(float(B.pulse(np.array([mid - k / lags_per_chip]), s.rolloff.value, s.range_window)[0]) for k in range(near - 2, near + 3))
    w = B._window(s)
    rows = float(np.abs(np.fft.fft(w * np.exp(-2j * np.pi * rate * t / s.wavelength_m))).max() / w.sum())
    total = 2.0 * db(B.on_grid(moving(s, v), g, lags_per_chip)[0])
    return {"lag_db": 2.0 * db(lag), "rows_db": 2.0 * db(rows), "walk_db": total - 2.0 * db(lag) - 2.0 * db(rows), "sum_db": total}


def on_map_sim(sim: W.Simulator, g: B.Geometry, v: float) -> dict:
    """The same off the waveform: one noiseless frame of a 0 dBm path (at rest on a cell it reads 0 dBm)."""
    p = sim.frame([W.Path(0.0, g.delay_s, g.path_rate(v))], W.Options(noise=False)).power
    i, j = np.unravel_index(int(np.argmax(p)), p.shape)
    return {"db": db(float(p[i, j])), "row": int(i), "lag": int(j + sim.lag_lo)}


def fast_on_map(s, bench) -> dict:
    g = B.geometry(s, "monostatic")
    step = fold_spacing_mps(s, g)
    vs = [0.0, s.velocity_mps.value, 0.5 * step] + [float(v) for v in S.raw(KEY + "#fast_velocities_mps")]
    fields = []
    for name, field in (("L-CEF", s.field), ("TRN field", s.trn_field)):
        sim = bench.sim_for(field)
        rows = []
        for v in vs:
            c, m = on_map_closed(s, field, g, v, sim.osr), on_map_sim(sim, g, v)
            shown = float(sim.velocity_axis(g)[m["row"]])
            rows.append({"velocity_mps": v, "reads_mps": folded(s, g, v)[0], "folds": folded(s, g, v)[1], "sim_reads_mps": shown,
                         "walk_chips": walk_chips(s, g, v), "closed_db": c["db"], "inpacket_db": c["inpacket_db"], "sum_db": c["sum_db"],
                         "sim_db": m["db"], "same_lag": c["lag"] == m["lag"], "parts": summed_parts(s, g, v, sim.osr)})
        fields.append({"name": name, "rows": rows})
    return {"fields": fields, "fold_mps": step, "width_chips": B.width_at_half_power_chips(s.rolloff.value, s.range_window),
            "velocity_res_mps": s.wavelength_m / (2.0 * s.n_packets.value * s.interval_s.value)}


# ----------------------------------------------------------------------------- 3. the fold, decided inside the packet
def window_times_s(s, field) -> np.ndarray:
    """The middle of each correlation window, in seconds from the first's."""
    lengths = {len(ref) for _, ref in field.windows}
    if len(lengths) != 1:
        raise ValueError("the fold decision takes correlation windows of one length")
    start = np.array([w0 for w0, _ in field.windows], dtype=float)
    return (start - start[0]) / s.chip_rate_hz.value


def fold_correlation(s, field, n: int) -> float:
    """How alike two velocities ``n`` folds apart look across the windows of one packet: |sum over the windows of
    e^{j 2 pi n t_w / T}| / (number of windows).  1: the packet cannot tell them apart; 0: orthogonal."""
    t = window_times_s(s, field)
    return float(abs(np.exp(2j * np.pi * n * t / s.interval_s.value).sum()) / t.size)


def pair_error(snr_db: float, r: float) -> float:
    """The probability of taking one of two equal-energy signals for the other when their phase is unknown (the larger
    of the two matched outputs wins), in white noise: Q1(a, b) - 1/2 e^{-(a^2 + b^2)/2} I0(a b), a^2, b^2 =
    (SNR / 2)(1 -+ sqrt(1 - r^2)), ``r`` the two signals' correlation and SNR the matched output's (the cell's)."""
    g, root = undb(snr_db), math.sqrt(max(0.0, 1.0 - r * r))
    a2, b2 = 0.5 * g * (1.0 - root), 0.5 * g * (1.0 + root)
    return float(ncx2.sf(b2, 2, max(a2, 1e-9)) - 0.5 * math.exp(-0.5 * (math.sqrt(a2) - math.sqrt(b2)) ** 2) * i0e(math.sqrt(a2 * b2)))


def wrong_fold_closed(snr_db: float, rs) -> float:
    """The probability of deciding on another fold: the pairwise errors against every other hypothesis, added (a union
    bound: a little high where they are not small), and never more than guessing among them."""
    rs = list(rs)
    return min(sum(pair_error(snr_db, r) for r in rs), len(rs) / (len(rs) + 1.0))


def snr_for_wrong_fold(p: float, rs) -> float | None:
    """The cell SNR at which ``wrong_fold_closed`` has fallen to ``p``; None when it has not by 80 dB."""
    lo, hi = -20.0, 80.0
    if wrong_fold_closed(hi, rs) > p:
        return None
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if wrong_fold_closed(mid, rs) > p else (lo, mid)
    return 0.5 * (lo + hi)


def hypotheses(k_true: int, searched: int) -> list:
    """The folds the decision chooses among: ``searched`` either side of none."""
    if abs(k_true) > searched:
        raise ValueError(f"the target folded {k_true} times and the decision looks {searched} either side")
    return list(range(-searched, searched + 1))


def noise_windows(sim: W.Simulator, frames: int, lag_step: int, doppler_step: int, seed: int) -> np.ndarray:
    """(cells, windows): what noise alone leaves in each correlation window's own range-Doppler map, as the simulator
    makes it -- frames with no path in them, read every ``lag_step`` chips of the clean zone and every ``doppler_step``
    Doppler rows, far enough apart under the two windows to be cells of their own."""
    lags = tuple(range(0, sim.field.zero_sidelobe_chips * sim.osr, lag_step * sim.osr))
    out = []
    for k in range(frames):
        fr = sim.frame([], W.Options(seed=seed, window_lags=lags), k)
        rdw = _rd.doppler_fft(fr.windows, sim.s.doppler_window, 1)                     # (Doppler rows, windows, lags)
        out.append(np.moveaxis(rdw[::doppler_step], 1, 2).reshape(-1, rdw.shape[1]))
    return np.concatenate(out)


def signal_windows(sim: W.Simulator, g: B.Geometry, v: float) -> dict:
    """The target alone, without noise: each window's own map at the cell where the summed map peaks."""
    s = sim.s
    centre = mean_lag(s, sim, g, v)
    lags = tuple(range(centre - 2 * sim.osr, centre + 2 * sim.osr + 1))
    fr = sim.frame([W.Path(0.0, g.delay_s, g.path_rate(v))], W.Options(noise=False, window_lags=lags))
    rdw = _rd.doppler_fft(fr.windows, s.doppler_window, 1)
    summed = np.abs(rdw.mean(axis=1))                                # windows of one length: their mean is the map
    i, j = np.unravel_index(int(np.argmax(summed)), summed.shape)
    m = rdw.shape[0]
    f_bin = (i - m // 2) / (m * s.interval_s.value)
    k_true = int(round((-g.path_rate(v) / s.wavelength_m - f_bin) * s.interval_s.value))
    # k_true counts whole turns of the Doppler frequency, which is negative for a receding target: minus the velocity's folds
    return {"x": rdw[i, :, j], "row": int(i), "lag": int(lags[j]), "f_bin_hz": float(f_bin), "k_true": k_true,
            "map_peak_db": 2.0 * db(float(summed[i, j])), "map_matches": bool(np.allclose(rdw.mean(axis=1)[:, j], fr.rd[:, lags[j] - sim.lag_lo]))}


def steering(s, field, f_bin_hz: float, ks) -> np.ndarray:
    """(hypotheses, windows): the turn from window to window of a carrier at the map's Doppler plus k folds."""
    t = window_times_s(s, field)
    return np.exp(2j * np.pi * (f_bin_hz + np.asarray(ks, dtype=float)[:, None] / s.interval_s.value) * t[None, :])


def count_wrong(sig: dict, noise: np.ndarray, steer: np.ndarray, ks, snr_db) -> np.ndarray:
    """How many of the noise cells make the decision come out wrong, the target scaled so that the cell's SNR -- its
    windows turned back by the true fold and added, over the noise the same sum leaves -- is ``snr_db`` (an array)."""
    true = list(ks).index(sig["k_true"])
    floor = float(np.mean(np.abs(noise.mean(axis=1)) ** 2))
    peak = abs(np.vdot(steer[true], sig["x"]) / steer.shape[1]) ** 2
    out = []
    for snr in np.atleast_1d(snr_db):
        x = math.sqrt(undb(float(snr)) * floor / peak) * sig["x"][None, :] + noise
        out.append(int(np.count_nonzero(np.argmax(np.abs(x @ steer.conj().T), axis=1) != true)))
    return np.array(out)


def _crossing(snr_db: np.ndarray, rate: np.ndarray, p: float) -> float | None:
    """The SNR at which a falling ``rate`` first passes ``p``, between the two points either side (in log rate)."""
    for k in range(1, rate.size):
        if rate[k - 1] > p >= rate[k] > 0.0:
            x = (math.log(rate[k - 1]) - math.log(p)) / (math.log(rate[k - 1]) - math.log(rate[k]))
            return float(snr_db[k - 1] + x * (snr_db[k] - snr_db[k - 1]))
    return None


def _decision(sv, sim: W.Simulator, g: B.Geometry, field, v: float, need_db: float, cfg: dict, seed: int) -> dict:
    searched = int(cfg["folds_searched"])
    sig = signal_windows(sim, g, v)
    ks = hypotheses(sig["k_true"], searched)
    steer = steering(sv, field, sig["f_bin_hz"], ks)
    rs = [fold_correlation(sv, field, k - sig["k_true"]) for k in ks if k != sig["k_true"]]
    noise = noise_windows(sim, int(cfg["noise_frames"]), int(cfg["noise_lag_step_chips"]), int(cfg["noise_doppler_step_bins"]), seed)
    snrs = [float(x) for x in cfg["trial_snr_db"]]
    counted = count_wrong(sig, noise, steer, ks, snrs)
    lo, hi, step = (float(x) for x in cfg["trial_sweep_db"])
    sweep = np.arange(lo, hi + 0.5 * step, step)
    rate = count_wrong(sig, noise, steer, ks, sweep) / noise.shape[0]
    at = float(cfg["compare_at"])
    true = ks.index(sig["k_true"])
    turned = abs(np.vdot(steer[true], sig["x"]) / steer.shape[1]) ** 2
    inside = B.inpacket_loss_db(sv, field, g.path_rate(v))
    out = _closed_decision(sv, field, searched, need_db, cfg)
    if -sig["k_true"] != folded(sv, g, v)[1]:
        raise ValueError("the waveform's peak row and the closed form disagree on how many times the target folded")
    out.update({"velocity_mps": v, "reads_mps": folded(sv, g, v)[0], "folds": folded(sv, g, v)[1], "map_matches": sig["map_matches"], "cells": int(noise.shape[0]), "r": rs,
                "rows": [{"snr_db": x, "wrong": int(n), "rate": n / noise.shape[0], "closed": wrong_fold_closed(x, rs)} for x, n in zip(snrs, counted)],
                "compare_at": at, "snr_at_closed_db": snr_for_wrong_fold(at, rs), "snr_at_sim_db": _crossing(sweep, rate, at),
                "back_closed_db": -inside, "back_sim_db": db(turned) - sig["map_peak_db"],
                # the detection range of this target: its map's cell needs ``need_db``, and the decision's SNR is that plus what the right fold gives back
                "range_fraction": [None if q["snr_db"] is None else min(1.0, undb(-(q["snr_db"] - need_db + inside) / 4.0)) for q in out["needs"]]})
    return out


def _closed_decision(sv, field, searched: int, need_db: float, cfg: dict) -> dict:
    """What the packet's windows can tell of the fold, closed form only: the target not folded, ``searched`` hypotheses either side."""
    ks = [k for k in range(-searched, searched + 1) if k]
    rs = [fold_correlation(sv, field, k) for k in ks]
    t = window_times_s(sv, field)
    needs = [{"p": float(p), "snr_db": snr_for_wrong_fold(float(p), rs)} for p in cfg["wrong_fold_at"]]
    return {"windows": int(t.size), "span_s": float(t[-1] - t[0]), "r1": fold_correlation(sv, field, 1), "r2": fold_correlation(sv, field, 2),
            "needs": needs, "margin_db": [None if q["snr_db"] is None else q["snr_db"] - need_db for q in needs]}


def fold_decision(s, bench, need: Num) -> dict:
    cfg = S.raw(KEY)
    sb = s.bistatic
    rows = [
        {"row": "B  ay TRN, monostatic", **_decision(s, bench.sim_for(s.trn_field), B.geometry(s, "monostatic"), s.trn_field,
                                                    float(cfg["fold_velocity_mps"]), need.value, cfg, bench.seed)},
        {"row": "C  ay TRN, bistatic", **_decision(sb, bench.sim_for(s.trn_field, "bistatic"), B.geometry(sb, "bistatic"), s.trn_field,
                                                  float(cfg["bistatic_fold_velocity_mps"]), need.value, cfg, bench.seed)},
    ]
    closed_only = [{"row": "B  ay L-CEF, monostatic", **_closed_decision(s, s.field, int(cfg["folds_searched"]), need.value, cfg)},
                   {"row": "C  ay L-CEF, bistatic", **_closed_decision(sb, s.field, int(cfg["folds_searched"]), need.value, cfg)}]
    return {"rows": rows, "closed_only": closed_only, "need_db": need.value, "searched": int(cfg["folds_searched"])}


# ----------------------------------------------------------------------------- 4. two packet intervals
def resolve_two(u1: float, step1: float, u2: float, step2: float, v_max: float) -> dict:
    """The velocity two folded readings agree on: ``u1`` read with folds ``step1`` apart, ``u2`` with ``step2``; of all
    the velocities within ``v_max`` either reading allows, the pair nearest one another."""
    best = None
    for n1 in range(-int(v_max / step1) - 1, int(v_max / step1) + 2):
        for n2 in range(-int(v_max / step2) - 1, int(v_max / step2) + 2):
            c1, c2 = u1 + n1 * step1, u2 + n2 * step2
            if abs(0.5 * (c1 + c2)) <= v_max and (best is None or abs(c1 - c2) < best["mismatch_mps"]):
                best = {"velocity_mps": 0.5 * (c1 + c2), "mismatch_mps": abs(c1 - c2), "folds": (n1, n2)}
    return best


def two_intervals(s, bench) -> dict:
    p, q = (int(x) for x in S.raw(KEY + "#stagger"))
    g = B.geometry(s, "monostatic")
    eirp = R.readings(s)[0].eirp_dbm
    half = derive(s.n_packets.value // 2, "half the burst's packets", s.n_packets, unit="packets")
    views = [dataclasses.replace(s, n_packets=half),
             dataclasses.replace(s, n_packets=half, interval_s=derive(s.interval_s.value * q / p, "the burst's interval x q / p", s.interval_s, unit="s"))]
    steps = [fold_spacing_mps(v, g) for v in views]
    v_max = 0.5 * p * steps[0]
    sims = [W.Simulator(v) for v in views]
    field = s.field

    def one(sv, sim, v, start_s=0.0):
        r = s.range_m.value + v * start_s                              # where the target is when this burst starts
        gv = B.geometry(sv, "monostatic", r)
        link = B.link(moving(sv, v), "monostatic", eirp, range_m=r, field=field)
        closed = link.snr_grid_db.value + B.inpacket_loss_db(sv, field, gv.path_rate(v))
        got = bench.read([W.Path(link.p_rx_dbm.value, gv.delay_s, gv.path_rate(v))], bench.options("monostatic"), mean_lag(sv, sim, gv, v), strong=(), sim=sim)
        m = int(sv.n_packets.value)
        return {"snr_closed_db": closed, "snr_sim_db": got["snr_db"], "reads_mps": float(sim.velocity_axis(g, m)[got["first"]["doppler_index"]]),
                "folded_mps": folded(sv, g, v)[0], "parts": summed_parts(sv, gv, v, sim.osr)}

    rows = []
    for v in (float(x) for x in S.raw(KEY + "#stagger_velocities_mps")):
        whole = one(s, bench.sim_for(field), v)
        subs = [one(sv, sim, v, start) for sv, sim, start in zip(views, sims, (0.0, half.value * views[0].interval_s.value))]
        got = resolve_two(subs[0]["reads_mps"], steps[0], subs[1]["reads_mps"], steps[1], v_max)
        rows.append({"velocity_mps": v, "whole": whole, "subs": subs, "resolved_mps": got["velocity_mps"], "mismatch_mps": got["mismatch_mps"],
                     "folds": list(got["folds"])})
    m = int(half.value)
    return {"ratio": [p, q], "packets": m, "intervals_s": [v.interval_s.value for v in views], "fold_mps": steps, "v_unambiguous_mps": v_max,
            "velocity_res_mps": [s.wavelength_m / (2.0 * m * v.interval_s.value) for v in views],
            "frame_s": sum(m * v.interval_s.value for v in views), "frame_whole_s": s.n_packets.value * s.interval_s.value,
            "lattice_mps": steps[0] / q, "snr_cost_db": db(s.n_packets.value / m), "rows": rows, "field": "L-CEF"}


# ----------------------------------------------------------------------------- 5. one map per fold
def fold_rate_mps(s) -> float:
    """The path rate between two folds: one whole turn of the carrier from packet to packet, lambda / T -- in either
    geometry (the bistatic angle is in what velocity that rate is, not in the rate)."""
    return s.wavelength_m / s.interval_s.value


def fold_walk_chips(s) -> float:
    """How much further one fold more walks over the frame: lambda (M - 1) Rc / c = (M - 1) Rc / f_c chips -- the packets'
    spacing has gone out of it."""
    return fold_rate_mps(s) * (s.n_packets.value - 1.0) * s.interval_s.value / C0 * s.chip_rate_hz.value


def map_rates_mps(s, ks, row_rate: float = 0.0) -> tuple:
    """The path rate each hypothesis re-aligns the packets by.  k counts whole turns of the Doppler frequency a packet
    (``steering``'s k; a receding target's are negative): a path growing at -k lambda / T.  What the row's own velocity
    walks is left in -- inside the unambiguous velocity it is what the table's map has -- unless ``row_rate``, the path
    rate of one Doppler row, is given: then every hypothesis is that row's velocity plus its folds, as a receiver that
    re-aligns each row by its own velocity would have it on that row."""
    return tuple(row_rate - float(k) * fold_rate_mps(s) for k in ks)


def row_rate_mps(s, f_row_hz: float) -> float:
    """The path rate a Doppler row stands for: -lambda f."""
    return -s.wavelength_m * f_row_hz


def fold_maps(sim: W.Simulator, windows: np.ndarray, ks) -> np.ndarray:
    """(hypotheses, Doppler rows, lags): the map of each fold hypothesis from a frame's windows as ``Options.window_walk_mps``
    = ``map_rates_mps`` read them -- (hypotheses, packets, windows, lags).  The Doppler transform along the packets, then
    on every row the windows turned back by that row's Doppler plus k folds and averaged.  Hypothesis 0 is the table's
    map with the row's own turn inside the packet taken out."""
    s = sim.s
    m = windows.shape[1]
    f_row = (np.arange(m) - m // 2) / (m * s.interval_s.value)
    t = window_times_s(s, sim.field)
    out = []
    for h, k in enumerate(ks):
        rdw = _rd.doppler_fft(windows[h], s.doppler_window, 1)                          # (rows, windows, lags)
        back = np.exp(-2j * np.pi * (f_row[:, None] + k / s.interval_s.value) * t[None, :])
        out.append((rdw * back[:, :, None]).mean(axis=1))
    return np.array(out)


def target_on_fold_maps(sim: W.Simulator, g: B.Geometry, v: float, ks, row_rate: float = 0.0) -> dict:
    """The target alone, without noise, on every hypothesis's map: ``a`` its value in each at the cell where its own
    fold's map peaks (a 0 dBm path: at rest on a cell its own map reads 1).  With ``row_rate`` (``map_rates_mps``) the
    maps are right on that row only, and the cell is looked for on the row the target is on."""
    s = sim.s
    centre = mean_lag(s, sim, g, v)
    lags = tuple(range(centre - 2 * sim.osr, centre + 2 * sim.osr + 1))
    fr = sim.frame([W.Path(0.0, g.delay_s, g.path_rate(v))], W.Options(noise=False, window_lags=lags, window_walk_mps=map_rates_mps(s, ks, row_rate)))
    maps = fold_maps(sim, fr.windows, ks)
    own = list(ks).index(-folded(s, g, v)[1])
    i, j = np.unravel_index(int(np.argmax(np.abs(maps[own]))), maps[own].shape)
    m = maps.shape[1]
    return {"a": maps[:, i, j], "own": own, "row": int(i), "lag": int(lags[j]), "own_db": 2.0 * db(float(abs(maps[own, i, j]))),
            "f_row_hz": float((i - m // 2) / (m * s.interval_s.value))}


def fold_maps_closed(s, field, g: B.Geometry, v: float, ks, lags_per_chip: int, own_row: bool = False) -> dict:
    """The same in closed form, and how alike the maps' noise is.

    ``a``: at the strongest cell of the target's own fold's map, its value on every hypothesis's map -- the
    window-weighted sum over the packets of the pulse, each packet read where the hypothesis takes it to have walked
    to, times the mean over the correlation windows of what is left of the carrier's turn after the hypothesis has
    turned them back (and the turn inside one window, which no hypothesis gives back).  ``rho[i, j]`` = E[n_i conj(n_j)]
    of two maps' noise in one cell: the packets' noise read at two lags apart (``budget.noise_pulse``, the Doppler
    window squared for weights) times the windows' two turns against one another.

    ``own_row``: every hypothesis re-aligns by the target's row's own velocity as well (``map_rates_mps``'s
    ``row_rate``).  The noise's ``rho`` is the same either way: only the difference between two readings is in it."""
    m = int(s.n_packets.value)
    interval, chip = s.interval_s.value, s.chip_rate_hz.value
    t = np.arange(m) * interval
    rate = g.path_rate(v)
    d = (g.delay_s + rate * t / C0) * chip                                              # delay of each packet, chips
    turn = np.exp(-2j * np.pi * rate * t / s.wavelength_m)
    w = B._window(s)
    own = list(ks).index(-folded(s, g, v)[1])
    centre = int(round(float(np.mean(d)) * lags_per_chip))

    def strongest(read_own):
        best = (0.0, 0, 0)
        for lag in range(centre - 2, centre + 3):
            col = np.fft.fft(w * B.pulse(d - read_own - lag / lags_per_chip, s.rolloff.value, s.range_window) * turn) / w.sum()
            b = int(np.argmax(np.abs(col)))
            if abs(col[b]) > best[0]:
                best = (float(abs(col[b])), lag, b)
        return best[1:]

    def reads(row_rate):                                                                # chips later each packet is read
        return [k_rate * (t - t.mean()) / C0 * chip for k_rate in map_rates_mps(s, ks, row_rate)]

    read = reads(0.0)
    lag, b = strongest(read[own])
    if own_row:
        read = reads(row_rate_mps(s, float(np.fft.fftfreq(m, d=interval)[b])))
        lag, b2 = strongest(read[own])
        if b2 != b:
            raise ValueError("re-aligning the row by its own velocity moved the target to another row")
    row = np.exp(-2j * np.pi * b * np.arange(m) / m)
    walk = np.array([(w * B.pulse(d - r - lag / lags_per_chip, s.rolloff.value, s.range_window) * turn * row).sum() / w.sum() for r in read])
    f0, f_row = -rate / s.wavelength_m, float(np.fft.fftfreq(m, d=interval)[b])
    tw = window_times_s(s, field)
    inside = abs(np.exp(2j * np.pi * f0 * np.arange(len(field.windows[0][1])) / chip).mean())
    packet = np.array([np.exp(2j * np.pi * (f0 - f_row - k / interval) * tw).mean() for k in ks])
    w2 = w * w
    rho = np.array([[(w2 * B.noise_pulse(read[i] - read[j], s.rolloff.value, s.range_window)).sum() / w2.sum()
                     * np.exp(2j * np.pi * (ks[j] - ks[i]) * tw / interval).mean() for j in range(len(ks))] for i in range(len(ks))])
    return {"a": walk * packet * inside, "rho": rho, "own": own, "lag": lag, "bin": b, "own_db": 2.0 * db(float(abs(walk[own] * packet[own]) * inside)),
            "inside_window_db": 2.0 * db(float(inside))}


def _rel_db(a: np.ndarray, own: int, k: int) -> float:
    return 2.0 * db(float(abs(a[k] / a[own])))


def _next_folds_db(a: np.ndarray, own: int) -> list:
    """The target on the maps one fold fewer and one fold more than its own, against its own [dB]; None where the
    search does not reach.  (k counts turns of the Doppler frequency: one more of them is one fold of velocity fewer.)"""
    return [_rel_db(a, own, k) if 0 <= k < len(a) else None for k in (own + 1, own - 1)]


def aligned_on_map(s, bench) -> dict:
    g = B.geometry(s, "monostatic")
    step = fold_spacing_mps(s, g)
    vs = [0.0, s.velocity_mps.value, 0.5 * step] + [float(v) for v in S.raw(KEY + "#fast_velocities_mps")]
    fields = []
    for name, field in (("L-CEF", s.field), ("TRN field", s.trn_field)):
        sim = bench.sim_for(field)
        rows = []
        for v in vs:
            k0 = -folded(s, g, v)[1]
            ks = [k0 + dk for dk in (-2, -1, 0, 1, 2)]                                  # the fold itself and two either side
            c, m = fold_maps_closed(s, field, g, v, ks, sim.osr), target_on_fold_maps(sim, g, v, ks)
            before, plain = on_map_closed(s, field, g, v, sim.osr), on_map_sim(sim, g, v)
            others = [k for k in range(len(ks)) if k != c["own"]]
            rows.append({"velocity_mps": v, "folds": folded(s, g, v)[1], "before_db": before["db"], "before_sim_db": plain["db"], "own_closed_db": c["own_db"],
                         "own_sim_db": m["own_db"], "same_cell": c["lag"] == m["lag"],
                         "off_closed_db": [_rel_db(c["a"], c["own"], k) for k in others], "off_sim_db": [_rel_db(m["a"], m["own"], k) for k in others]})
        fields.append({"name": name, "rows": rows})
    return {"fields": fields, "walk_per_fold_chips": fold_walk_chips(s), "walk_per_fold_bistatic_chips": fold_walk_chips(s.bistatic),
            "row_walk_db": -summed_parts(s, g, 0.5 * step, bench.sim.osr)["walk_db"]}


# ----------------------------------------------------------------------------- 6. detecting on the fold maps
def pair_error_general(a1: complex, a2: complex, rho: complex) -> float:
    """The probability that |a2 + n2| comes out larger than |a1 + n1|: two complex Gaussian noises of unit variance,
    ``rho`` = E[n1 conj(n2)].  ``pair_error`` is the case a2 = a1 conj(rho) (a matched filter: a signal's response in
    the other hypothesis is the two hypotheses' correlation); under a range and a Doppler window the response and the
    noise's correlation are two different numbers.

    n2 turned so that the correlation is real: the sum and the difference of the two outputs are independent, with
    variances 2 (1 +- |rho|), and |U1|^2 - |U2|^2 = Re(sum conj(difference)).  The difference scaled to the sum's
    variance, that sign is which of two independent Rice variables of one variance is the larger: Q1(a, b) -
    1/2 e^{-(a^2 + b^2)/2} I0(a b), a^2, b^2 = |mean of the sum -+ mean of the scaled difference|^2 / (4 (1 + |rho|))."""
    r = min(abs(rho), 1.0 - 1e-9)
    a2 = a2 * (rho / abs(rho) if abs(rho) else 1.0)
    mx, my = a1 + a2, (a1 - a2) * math.sqrt((1.0 + r) / (1.0 - r))
    var = 2.0 * (1.0 + r)
    a, b = abs(mx - my) ** 2 / (2.0 * var), abs(mx + my) ** 2 / (2.0 * var)
    return float(ncx2.sf(b, 2, max(a, 1e-9)) - 0.5 * math.exp(-0.5 * (math.sqrt(a) - math.sqrt(b)) ** 2) * i0e(math.sqrt(a * b)))


def wrong_map_closed(snr_db: float, a: np.ndarray, rho: np.ndarray, own: int) -> float:
    """The probability that another hypothesis's map is the largest in the target's cell, the target's SNR in its own
    map ``snr_db``: the pairwise errors added (a union bound), never more than guessing."""
    gain = math.sqrt(undb(snr_db)) / abs(a[own])
    others = [k for k in range(len(a)) if k != own]
    return min(sum(pair_error_general(gain * a[own], gain * a[k], rho[own, k]) for k in others), len(others) / (len(others) + 1.0))


def _snr_where(wrong, p: float) -> float | None:
    """The SNR at which a falling ``wrong(snr_db)`` has come down to ``p``; None when it has not by 80 dB."""
    lo, hi = -20.0, 80.0
    if wrong(hi) > p:
        return None
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if wrong(mid) > p else (lo, mid)
    return 0.5 * (lo + hi)


def both_exceed(threshold: float, r: float) -> float:
    """The probability that two cells of noise alone, complex Gaussian of unit power and correlation ``r``, are both
    over ``threshold`` (in power): given the first at x the second is over it with Q1(sqrt(2 r^2 x / (1 - r^2)),
    sqrt(2 threshold / (1 - r^2))), integrated over the first's e^{-x} beyond the threshold (Gauss-Laguerre)."""
    r = min(abs(r), 1.0 - 1e-9)
    u, wt = np.polynomial.laguerre.laggauss(40)
    q = ncx2.sf(2.0 * threshold / (1.0 - r * r), 2, np.maximum(2.0 * r * r * (threshold + u) / (1.0 - r * r), 1e-9))
    return math.exp(-threshold) * float(wt @ q)


def false_alarm_bounds(threshold: float, rho: np.ndarray) -> dict:
    """A cell that reports the largest of its maps, on noise alone: one map e^{-threshold}; all of them at most the
    union bound less every neighbouring pair's joint exceedance (Hunter's bound on the chain of neighbours), at least
    the union bound less every pair's (Bonferroni)."""
    n = rho.shape[0]
    one = math.exp(-threshold)
    pair = {(i, j): both_exceed(threshold, abs(rho[i, j])) for i in range(n) for j in range(i + 1, n)}
    return {"one": one, "union": n * one, "upper": n * one - sum(pair[(i, i + 1)] for i in range(n - 1)), "lower": max(one, n * one - sum(pair.values()))}


def per_map_rate(pfa: float, rho: np.ndarray) -> float:
    """The false-alarm rate each map may have for the cell's -- the largest of them -- to stay at ``pfa`` (by the upper
    bound: on the safe side)."""
    lo, hi = -math.log(pfa), -math.log(pfa / rho.shape[0])
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if false_alarm_bounds(mid, rho)["upper"] > pfa else (lo, mid)
    return math.exp(-0.5 * (lo + hi))


def noise_on_fold_maps(sim: W.Simulator, ks, frames: int, lag_step: int, doppler_step: int, seed: int, row_rate: float = 0.0) -> np.ndarray:
    """(cells, hypotheses): what noise alone leaves on every hypothesis's map, as the simulator makes it -- frames with no
    path in them, the cells of ``noise_windows``.  With ``row_rate`` every row is read with that one row's re-alignment:
    the other rows' cells then stand in for that row's noise (white noise does not know which row it is on -- a row is
    a turn from packet to packet, the re-alignment a shift inside each packet)."""
    lags = tuple(range(0, sim.field.zero_sidelobe_chips * sim.osr, lag_step * sim.osr))
    out = []
    for k in range(frames):
        fr = sim.frame([], W.Options(seed=seed, window_lags=lags, window_walk_mps=map_rates_mps(sim.s, ks, row_rate)), k)
        out.append(fold_maps(sim, fr.windows, ks)[:, ::doppler_step].reshape(len(ks), -1).T)
    return np.concatenate(out)


def count_wrong_map(a: np.ndarray, own: int, noise: np.ndarray, snr_db) -> np.ndarray:
    """How many of the noise cells make another map the largest, the target scaled to ``snr_db`` (an array) in its own map."""
    floor = float(np.mean(np.abs(noise[:, own]) ** 2))
    out = []
    for snr in np.atleast_1d(snr_db):
        x = math.sqrt(undb(float(snr)) * floor) / abs(a[own]) * a[None, :] + noise
        out.append(int(np.count_nonzero(np.argmax(np.abs(x), axis=1) != own)))
    return np.array(out)


def count_false_alarms(noise: np.ndarray, p: float, one: int) -> dict:
    """Noise cells over the threshold that leaves one map a rate ``p`` (each map against its own mean power): on map
    ``one`` alone, and on the largest of the maps."""
    power = np.abs(noise) ** 2 / np.mean(np.abs(noise) ** 2, axis=0)
    thr = -math.log(p)
    return {"one": int(np.count_nonzero(power[:, one] > thr)), "largest": int(np.count_nonzero(power.max(axis=1) > thr))}


def _own_row_case(sv, sim: W.Simulator, g: B.Geometry, field, v: float, ks, frames: int, cfg: dict, seed: int, f_row_hz: float, counted: bool) -> dict:
    """The same decision where every row is re-aligned by its own velocity as well; counted on the waveform when asked."""
    c = fold_maps_closed(sv, field, g, v, ks, sim.osr, own_row=True)
    own = c["own"]

    def closed(x):
        return wrong_map_closed(x, c["a"], c["rho"], own)

    at = float(cfg["compare_at"])
    out = {"own_db": c["own_db"], "response_closed_db": _next_folds_db(c["a"], own),
           "needs": [{"p": float(p), "snr_db": _snr_where(closed, float(p))} for p in cfg["wrong_fold_at"]], "snr_at_closed_db": _snr_where(closed, at),
           "own_sim_db": None, "response_sim_db": None, "snr_at_sim_db": None}
    if counted:
        rate = row_rate_mps(sv, f_row_hz)
        m = target_on_fold_maps(sim, g, v, ks, rate)
        noise = noise_on_fold_maps(sim, ks, frames, int(cfg["noise_lag_step_chips"]), int(cfg["noise_doppler_step_bins"]), seed, rate)
        lo, hi, step = (float(x) for x in cfg["trial_sweep_db"])
        sweep = np.arange(lo, hi + 0.5 * step, step)
        out.update({"own_sim_db": m["own_db"], "response_sim_db": _next_folds_db(m["a"], m["own"]), "same_cell": c["lag"] == m["lag"],
                    "snr_at_sim_db": _crossing(sweep, count_wrong_map(m["a"], m["own"], noise, sweep) / noise.shape[0], at)})
    return out


def _map_case(sv, sim: W.Simulator, g: B.Geometry, field, v: float, need: Num, pfa: Num, frames: int, cfg: dict, seed: int, own_row_counted: bool) -> dict:
    searched = int(cfg["folds_searched"])
    ks = hypotheses(-folded(sv, g, v)[1], searched)
    c, m = fold_maps_closed(sv, field, g, v, ks, sim.osr), target_on_fold_maps(sim, g, v, ks)
    own = c["own"]
    noise = noise_on_fold_maps(sim, ks, frames, int(cfg["noise_lag_step_chips"]), int(cfg["noise_doppler_step_bins"]), seed)
    cells = int(noise.shape[0])
    cov = noise.T @ noise.conj() / cells
    rho_sim = cov / np.sqrt(np.outer(np.diag(cov).real, np.diag(cov).real))

    def closed(x):
        return wrong_map_closed(x, c["a"], c["rho"], own)

    snrs = [float(x) for x in cfg["trial_snr_db"]]
    counted = count_wrong_map(m["a"], m["own"], noise, snrs)
    lo, hi, step = (float(x) for x in cfg["trial_sweep_db"])
    sweep = np.arange(lo, hi + 0.5 * step, step)
    rate = count_wrong_map(m["a"], m["own"], noise, sweep) / cells
    at = float(cfg["compare_at"])
    needs = [{"p": float(p), "snr_db": _snr_where(closed, float(p))} for p in cfg["wrong_fold_at"]]
    alarms = []
    for p in (float(x) for x in cfg["false_alarm_at"]):
        bound = false_alarm_bounds(-math.log(p), c["rho"])
        alarms.append({"p": p, **count_false_alarms(noise, p, ks.index(0)), "one_closed": bound["one"] * cells, "lower": bound["lower"] * cells, "upper": bound["upper"] * cells})
    each = per_map_rate(pfa.value, c["rho"])
    need_maps = B.cfar_snr_required(sv, derive(each, "the rate each fold map may have for the largest of them to stay at the cell's Pfa", pfa))
    cost = need_maps.value - need.value
    before = on_map_closed(sv, field, g, v, sim.osr)["db"]
    return {"velocity_mps": v, "folds": folded(sv, g, v)[1], "maps": len(ks), "cells": cells, "same_cell": c["lag"] == m["lag"],
            # the maps' noise one and two folds apart (it depends on how far apart two maps are, not on which two)
            "alike_closed": [float(abs(c["rho"][0, 1])), float(abs(c["rho"][0, 2]))], "alike_sim": [float(abs(rho_sim[0, 1])), float(abs(rho_sim[0, 2]))],
            "response_closed_db": _next_folds_db(c["a"], own), "response_sim_db": _next_folds_db(m["a"], m["own"]),
            "needs": needs, "rows": [{"snr_db": x, "wrong": int(n), "rate": n / cells, "closed": closed(x)} for x, n in zip(snrs, counted)],
            "compare_at": at, "snr_at_closed_db": _snr_where(closed, at), "snr_at_sim_db": _crossing(sweep, rate, at),
            "alarms": alarms, "per_map_rate": each, "need_db": need_maps.value, "cost_db": cost,
            "before_db": before, "own_db": c["own_db"], "own_sim_db": m["own_db"],
            # against the same target at rest on a cell, detected on the one map (SNR falls as R^-4)
            "range_before": undb(before / 4.0), "range_after": undb((c["own_db"] - cost) / 4.0), "range_slow": undb(-cost / 4.0),
            "range_fold_right": [None if q["snr_db"] is None else min(1.0, undb(-(q["snr_db"] - need_maps.value) / 4.0)) for q in needs],
            "own_row": _own_row_case(sv, sim, g, field, v, ks, frames, cfg, seed, m["f_row_hz"], own_row_counted)}


def fold_map_detection(s, bench, need: Num, pfa: Num) -> dict:
    cfg = S.raw(KEY)
    sb = s.bistatic
    frames = cfg["map_noise_frames"]
    vb, vc = float(cfg["fold_velocity_mps"]), float(cfg["bistatic_fold_velocity_mps"])
    gb, gc = B.geometry(s, "monostatic"), B.geometry(sb, "bistatic")
    rows = [{"row": "B  ay L-CEF, monostatic", **_map_case(s, bench.sim_for(s.field), gb, s.field, vb, need, pfa, int(frames["lcef"]), cfg, bench.seed, True)},
            {"row": "B  ay TRN, monostatic", **_map_case(s, bench.sim_for(s.trn_field), gb, s.trn_field, vb, need, pfa, int(frames["trn"]), cfg, bench.seed, False)},
            {"row": "C  ay L-CEF, bistatic", **_map_case(sb, bench.sim_for(s.field, "bistatic"), gc, s.field, vc, need, pfa, int(frames["lcef"]), cfg, bench.seed, True)},
            {"row": "C  ay TRN, bistatic", **_map_case(sb, bench.sim_for(s.trn_field, "bistatic"), gc, s.trn_field, vc, need, pfa, int(frames["trn"]), cfg, bench.seed, False)}]
    return {"rows": rows, "need_db": need.value, "pfa": pfa.value, "searched": int(cfg["folds_searched"])}


# ----------------------------------------------------------------------------- 7. every row by its own velocity
def _centred_row(s, fft_bin: int) -> int:
    """The map's (centred) row of an FFT bin."""
    m = int(s.n_packets.value)
    return (fft_bin + m // 2) % m


def _rows_near(s, row: int) -> list:
    """The row and two either side (around the map's edge)."""
    m = int(s.n_packets.value)
    return [(row + d) % m for d in (-2, -1, 0, 1, 2)]


def target_on_keystone(sim: W.Simulator, g: B.Geometry, v: float, ks, rows=None) -> dict:
    """The target alone, without noise, on the keystone maps (``Simulator.keystone``: every row re-aligned by its own
    velocity plus the hypothesis's folds), all the map's lags and ``rows`` (default every row).  ``a``: its value on
    every hypothesis's map at the cell where its own fold's map peaks near its delay; ``largest``: where the largest
    cell of all that was computed is -- which fold, which row, which lag, and the velocity that cell stands for on
    the longer axis the maps make together."""
    s = sim.s
    fr = sim.frame([W.Path(0.0, g.delay_s, g.path_rate(v))], W.Options(noise=False, keep_spectrum=True))
    m = int(s.n_packets.value)
    rows = list(range(m)) if rows is None else [int(r) for r in rows]
    maps = sim.keystone(fr.spectrum, ks, rows)
    own = list(ks).index(-folded(s, g, v)[1])
    j0 = mean_lag(s, sim, g, v) - sim.lag_lo
    near = np.abs(maps[own][:, j0 - 2 * sim.osr: j0 + 2 * sim.osr + 1])
    a, dj = np.unravel_index(int(np.argmax(near)), near.shape)
    j = j0 - 2 * sim.osr + int(dj)
    h, a2, j2 = np.unravel_index(int(np.argmax(np.abs(maps))), maps.shape)
    axis = sim.velocity_axis(g)
    return {"a": maps[:, a, j], "own": own, "row": rows[a], "lag": int(j + sim.lag_lo), "own_db": 2.0 * db(float(abs(maps[own, a, j]))),
            "rows": len(rows), "lags": int(maps.shape[2]),
            "largest": {"folds": -int(ks[h]), "row": rows[a2], "lag": int(j2 + sim.lag_lo), "velocity_mps": float(axis[rows[a2]]) - ks[h] * fold_spacing_mps(s, g),
                        "db": 2.0 * db(float(abs(maps[h, a2, j2])))}}


def keystone_closed(s, field, g: B.Geometry, v: float, ks, lags_per_chip: int) -> dict:
    """``fold_maps_closed`` with every row re-aligned by its own velocity, and the (centred) row the target is on."""
    c = fold_maps_closed(s, field, g, v, ks, lags_per_chip, own_row=True)
    return {**c, "row": _centred_row(s, c["bin"])}


def keystone_on_map(s, bench) -> dict:
    g = B.geometry(s, "monostatic")
    step = fold_spacing_mps(s, g)
    vs = [0.0, s.velocity_mps.value, 0.5 * step] + [float(v) for v in S.raw(KEY + "#fast_velocities_mps")]
    fields = []
    for name, field, whole in (("L-CEF", s.field, True), ("TRN field", s.trn_field, False)):
        sim = bench.sim_for(field)
        rows = []
        for v in vs:
            k0 = -folded(s, g, v)[1]
            ks = [k0 + dk for dk in (-2, -1, 0, 1, 2)]
            c = keystone_closed(s, field, g, v, ks, sim.osr)
            folds_only = fold_maps_closed(s, field, g, v, ks, sim.osr)
            m = target_on_keystone(sim, g, v, ks, None if whole else _rows_near(s, c["row"]))
            rows.append({"velocity_mps": v, "folds": folded(s, g, v)[1], "folds_only_db": folds_only["own_db"], "own_closed_db": c["own_db"], "own_sim_db": m["own_db"],
                         "same_cell": c["lag"] == m["lag"] and c["row"] == m["row"], "next_folds_only_db": _next_folds_db(folds_only["a"], folds_only["own"]),
                         "next_closed_db": _next_folds_db(c["a"], c["own"]), "next_sim_db": _next_folds_db(m["a"], m["own"]),
                         "largest": m["largest"], "largest_is_own": m["largest"]["folds"] == folded(s, g, v)[1] and m["largest"]["lag"] == m["lag"],
                         "rows_computed": m["rows"], "lags_computed": m["lags"]})
        fields.append({"name": name, "rows": rows, "whole": whole})
    return {"fields": fields, "row_mps": s.wavelength_m / (2.0 * s.n_packets.value * s.interval_s.value), "fold_mps": step}


def noise_on_keystone(sim: W.Simulator, ks, frames: int, lag_step: int, doppler_step: int, seed: int) -> dict:
    """What noise alone leaves on the keystone maps, as the simulator makes it: the frames and the cells of
    ``noise_on_fold_maps`` (every ``doppler_step``-th row, every row re-aligned by its own velocity this time).
    ``maps``: (cells, hypotheses); ``plain``: the same cells of the table's map, from the same frames; ``rows``: how many
    rows a frame gave (the cells run frame by frame, row by row)."""
    lags = np.arange(0, sim.field.zero_sidelobe_chips * sim.osr, lag_step * sim.osr)
    m = int(sim.s.n_packets.value)
    rows = list(range(0, m, doppler_step))
    maps, plain = [], []
    for k in range(frames):
        fr = sim.frame([], W.Options(seed=seed, keep_spectrum=True), k)
        maps.append(sim.keystone(fr.spectrum, ks, rows, lags).reshape(len(ks), -1).T)
        plain.append(fr.rd[::doppler_step][:, lags - sim.lag_lo].reshape(-1))
    return {"maps": np.concatenate(maps), "plain": np.concatenate(plain), "rows": len(rows), "frames": frames}


def _floors_db(nz: dict) -> dict:
    """The keystone maps' noise floor against the table's map's on the same cells: map by map, and the rows that
    differ most (all the maps of a row together)."""
    power, plain = np.abs(nz["maps"]) ** 2, np.abs(nz["plain"]) ** 2
    by_row = power.reshape(nz["frames"], nz["rows"], -1, power.shape[1]).mean(axis=(0, 2, 3)) / plain.reshape(nz["frames"], nz["rows"], -1).mean(axis=(0, 2))
    return {"maps_db": [db(float(x)) for x in power.mean(axis=0) / plain.mean()], "rows_db": [db(float(by_row.min())), db(float(by_row.max()))],
            "cells_per_row": int(power.size // nz["rows"])}


def _keystone_case(sv, sim: W.Simulator, g: B.Geometry, field, v: float, need: Num, pfa: Num, frames: int, cfg: dict, seed: int, whole: bool) -> dict:
    searched = int(cfg["folds_searched"])
    ks = hypotheses(-folded(sv, g, v)[1], searched)
    c = keystone_closed(sv, field, g, v, ks, sim.osr)
    m = target_on_keystone(sim, g, v, ks, None if whole else _rows_near(sv, c["row"]))
    own = c["own"]
    nz = noise_on_keystone(sim, ks, frames, int(cfg["noise_lag_step_chips"]), int(cfg["noise_doppler_step_bins"]), seed)
    noise = nz["maps"]
    cells = int(noise.shape[0])
    cov = noise.T @ noise.conj() / cells
    rho_sim = cov / np.sqrt(np.outer(np.diag(cov).real, np.diag(cov).real))

    def closed(x):
        return wrong_map_closed(x, c["a"], c["rho"], own)

    snrs = [float(x) for x in cfg["trial_snr_db"]]
    counted = count_wrong_map(m["a"], m["own"], noise, snrs)
    lo, hi, step = (float(x) for x in cfg["trial_sweep_db"])
    sweep = np.arange(lo, hi + 0.5 * step, step)
    rate = count_wrong_map(m["a"], m["own"], noise, sweep) / cells
    at = float(cfg["compare_at"])
    needs = [{"p": float(p), "snr_db": _snr_where(closed, float(p))} for p in cfg["wrong_fold_at"]]
    alarms = []
    for p in (float(x) for x in cfg["false_alarm_at"]):
        bound = false_alarm_bounds(-math.log(p), c["rho"])
        alarms.append({"p": p, **count_false_alarms(noise, p, ks.index(0)), "one_closed": bound["one"] * cells, "lower": bound["lower"] * cells, "upper": bound["upper"] * cells})
    each = per_map_rate(pfa.value, c["rho"])
    need_maps = B.cfar_snr_required(sv, derive(each, "the rate each keystone map may have for the largest of them to stay at the cell's Pfa", pfa))
    cost = need_maps.value - need.value
    before = on_map_closed(sv, field, g, v, sim.osr)["db"]
    return {"velocity_mps": v, "folds": folded(sv, g, v)[1], "maps": len(ks), "cells": cells, "same_cell": c["lag"] == m["lag"] and c["row"] == m["row"],
            "rows_computed": m["rows"], "largest": m["largest"], "largest_is_own": m["largest"]["folds"] == folded(sv, g, v)[1] and m["largest"]["lag"] == m["lag"],
            "floors": _floors_db(nz),
            "alike_closed": [float(abs(c["rho"][0, 1])), float(abs(c["rho"][0, 2]))], "alike_sim": [float(abs(rho_sim[0, 1])), float(abs(rho_sim[0, 2]))],
            "response_closed_db": _next_folds_db(c["a"], own), "response_sim_db": _next_folds_db(m["a"], m["own"]),
            "needs": needs, "rows": [{"snr_db": x, "wrong": int(n), "rate": n / cells, "closed": closed(x)} for x, n in zip(snrs, counted)],
            "compare_at": at, "snr_at_closed_db": _snr_where(closed, at), "snr_at_sim_db": _crossing(sweep, rate, at),
            "alarms": alarms, "per_map_rate": each, "need_db": need_maps.value, "cost_db": cost,
            "before_db": before, "own_db": c["own_db"], "own_sim_db": m["own_db"],
            "range_before": undb(before / 4.0), "range_after": undb((c["own_db"] - cost) / 4.0), "range_slow": undb(-cost / 4.0),
            "range_fold_right": [None if q["snr_db"] is None else min(1.0, undb(-(q["snr_db"] - need_maps.value) / 4.0)) for q in needs]}


def keystone_detection(s, bench, need: Num, pfa: Num) -> dict:
    """Section 6's four cases on the keystone maps: the simulator's noise on every row re-aligned by its own velocity
    (no other row standing in), the TRN field's rows counted as well."""
    cfg = S.raw(KEY)
    sb = s.bistatic
    frames = cfg["map_noise_frames"]
    vb, vc = float(cfg["fold_velocity_mps"]), float(cfg["bistatic_fold_velocity_mps"])
    gb, gc = B.geometry(s, "monostatic"), B.geometry(sb, "bistatic")
    rows = [{"row": "B  ay L-CEF, monostatic", **_keystone_case(s, bench.sim_for(s.field), gb, s.field, vb, need, pfa, int(frames["lcef"]), cfg, bench.seed, True)},
            {"row": "B  ay TRN, monostatic", **_keystone_case(s, bench.sim_for(s.trn_field), gb, s.trn_field, vb, need, pfa, int(frames["trn"]), cfg, bench.seed, False)},
            {"row": "C  ay L-CEF, bistatic", **_keystone_case(sb, bench.sim_for(s.field, "bistatic"), gc, s.field, vc, need, pfa, int(frames["lcef"]), cfg, bench.seed, True)},
            {"row": "C  ay TRN, bistatic", **_keystone_case(sb, bench.sim_for(s.trn_field, "bistatic"), gc, s.trn_field, vc, need, pfa, int(frames["trn"]), cfg, bench.seed, False)}]
    return {"rows": rows, "need_db": need.value, "pfa": pfa.value, "searched": int(cfg["folds_searched"])}


# ----------------------------------------------------------------------------- all of it
@lru_cache(maxsize=1)
def build() -> dict:
    s = config.setup()
    bench = T._Bench(s)
    pfa = T.row_a()["pfa"]
    need = B.cfar_snr_required(s, pfa)
    return {"setup": s, "unambiguous": unambiguous(s), "fast": fast_on_map(s, bench), "fold": fold_decision(s, bench, need), "stagger": two_intervals(s, bench),
            "aligned": aligned_on_map(s, bench), "maps": fold_map_detection(s, bench, need, pfa),
            "keystone": keystone_on_map(s, bench), "keystone_maps": keystone_detection(s, bench, need, pfa), "body": body.build(s, bench, pfa, need), "multipath": multipath.build(s, bench, pfa, need),
            "clutter": clutter.build(s, bench, pfa, need), "row_a": row_a_scene.build(s), "in_cell": in_cell.build(s, pfa), "together": together.build(s, pfa)}


def _snr(x) -> str:
    return "      —" if x is None else f"{x:7.2f}"


def render(t: dict | None = None) -> str:
    from . import ENGINE_BANNER, WORDING
    t = t or build()
    L: list[str] = []
    w = L.append
    w(ENGINE_BANNER)
    w(WORDING)
    w("")
    w("== 1. the unambiguous velocity of every row ==")
    for r in t["unambiguous"]:
        w(f"  {r['row']:20s} +-{r['v_unambiguous_mps']:.2f} m/s" + ("" if r["fold_mps"] is None else f", folds {r['fold_mps']:.2f} m/s apart (packets {r['interval_s'] * 1e6:.2f} us apart)")
          + f"   [{r['from']}]")
    w("  row A: the report says no more than this figure; what it makes of a faster target, and whether its chirps can be staggered, is asked of fmcw_radar (fmcw_radar#55)")
    w("")
    f = t["fast"]
    w(f"== 2. a target faster than that, on row B's map (5 m; a unit target; dB under one at rest on a cell; folds {f['fold_mps']:.2f} m/s apart) ==")
    w(f"{'field':>10s} {'velocity':>10s} {'the map reads':>15s} {'folds':>6s} {'walk over the frame':>21s} {'inside a packet':>17s} {'packets summed':>16s} {'closed':>9s} {'waveform':>10s} {'difference':>11s}")
    for fl in f["fields"]:
        for r in fl["rows"]:
            w(f"{fl['name']:>10s} {r['velocity_mps']:6.2f} m/s {r['sim_reads_mps']:+11.2f} m/s {r['folds']:6d} {r['walk_chips']:15.2f} chips {r['inpacket_db']:14.2f} dB {r['sum_db']:13.2f} dB "
              f"{r['closed_db']:6.2f} dB {r['sim_db']:7.2f} dB {r['sim_db'] - r['closed_db']:+8.2f} dB")
    w(f"  the map reads: the waveform's peak row (a row is {f['velocity_res_mps']:.3f} m/s); inside a packet: the carrier's turn across the correlation windows; packets summed: the pulse at each")
    w(f"  packet's delay under the Doppler window, read on the lag grid -- the pulse is {f['width_chips']:.2f} chips wide at half power, so a walk of a chip or two is not small")
    w("  'packets summed' is three things (closed form, the same on either field): where the target's delay falls between two lags, where its Doppler falls between two rows, and the walk")
    w(f"  {'velocity':>10s} {'between two lags':>18s} {'between two rows':>18s} {'the walk in range':>19s}")
    for r in f["fields"][0]["rows"]:
        q = r["parts"]
        w(f"  {r['velocity_mps']:6.2f} m/s {q['lag_db']:15.2f} dB {q['rows_db']:15.2f} dB {q['walk_db']:16.2f} dB")
    w("  the first two are the luck of the grid, there for a slow target too; only the walk grows with the velocity")
    w("")
    d = t["fold"]
    w(f"== 3. how many times it folded, decided inside the packet (the detected cell's value in every correlation window; hypotheses: {d['searched']} folds either side of none) ==")
    w(f"{'row':>24s} {'windows':>8s} {'over':>10s} {'alike, 1 / 2 folds apart':>26s} " + " ".join(f"{'cell SNR for ' + format(q['p'], 'g') + ' wrong':>24s}" for q in d["rows"][0]["needs"])
      + f" {'over the ' + format(d['need_db'], '.2f') + ' dB detection needs':>36s}")
    for r in d["closed_only"][:1] + d["rows"][:1] + d["closed_only"][1:] + d["rows"][1:]:
        w(f"{r['row']:>24s} {r['windows']:8d} {r['span_s'] * 1e6:7.2f} us {r['r1']:18.4f} / {r['r2']:.4f} " + " ".join(f"{_snr(q['snr_db']):>21s} dB" for q in r["needs"])
          + " " + f"{' / '.join(_snr(x).strip() for x in r['margin_db']) + ' dB':>36s}")
    w("  closed form: the pairwise error of two equal-energy signals told apart without their phase, added over the other hypotheses (a union bound), the target taken as not folded")
    w("  the L-CEF rows have this road only: two windows, a third of a microsecond apart, cannot tell the folds apart at any SNR these rows reach (by the walk over the frame they can: section 6)")
    for r in d["rows"]:
        alone = " alone, no direct path in the frame" if r["row"].startswith("C") else ""
        w(f"  {r['row']}, a target at {r['velocity_mps']:g} m/s{alone} (the map reads {r['reads_mps']:+.2f} m/s, {r['folds']:d} fold): the simulator's noise on its own noiseless target, {r['cells']} cells")
        w(f"    {'cell SNR':>10s} {'wrong: counted':>16s} {'rate':>9s} {'closed':>9s}")
        for q in r["rows"]:
            w(f"    {q['snr_db']:7.1f} dB {q['wrong']:10d} of {r['cells']} {q['rate']:9.4f} {q['closed']:9.4f}")
        sim_at = "not reached" if r["snr_at_sim_db"] is None else f"{r['snr_at_sim_db']:.2f} dB"
        diff = "" if r["snr_at_sim_db"] is None else f", difference {r['snr_at_sim_db'] - r['snr_at_closed_db']:+.2f} dB"
        w(f"    {r['compare_at']:g} wrong: closed {r['snr_at_closed_db']:.2f} dB, counted {sim_at}{diff}")
        w(f"    the right fold gives back what the turn inside the packet took: closed {r['back_closed_db']:.2f} dB, waveform {r['back_sim_db']:.2f} dB (the walk in range is not: the packets are not re-aligned here)")
        frac = ", ".join("no SNR reaches it" if x is None else f"{q['p']:g} wrong out to {x * 100:.0f} % of this target's detection range" for q, x in zip(r["needs"], r["range_fraction"]))
        w(f"    in range (SNR falls as R^-4; the cell SNR above is the map's plus what is given back): {frac}")
    w("  cell SNR: the target's windows turned back by the true fold and added, over the noise the same sum leaves -- the map's cell with the turn inside the packet taken out")
    w("")
    g = t["stagger"]
    w(f"== 4. two packet intervals: the frame as two sub-bursts of {g['packets']} packets, {g['intervals_s'][0] * 1e6:g} and {g['intervals_s'][1] * 1e6:g} us apart ({g['ratio'][0]} : {g['ratio'][1]}; row B, {g['field']}, 5 m, communication limit) ==")
    w(f"  folds {g['fold_mps'][0]:.2f} and {g['fold_mps'][1]:.2f} m/s apart; one velocity fits both readings up to +-{g['v_unambiguous_mps']:.2f} m/s; a velocity row is {g['velocity_res_mps'][0]:.3f} / {g['velocity_res_mps'][1]:.3f} m/s")
    w(f"  the two readings' candidates differ by multiples of {g['lattice_mps']:.2f} m/s: a wrong fold needs the readings off by {0.5 * g['lattice_mps']:.2f} m/s between them")
    w(f"  cost: each sub-burst has half the packets, {-g['snr_cost_db']:.2f} dB for a slow target; the frame lasts {g['frame_s'] * 1e3:.2f} ms in place of {g['frame_whole_s'] * 1e3:.2f} ms, the air time is the same")
    w("  a fast target loses less than that (closed form, sub-burst 1 / 2 against the whole frame): "
      + "; ".join(f"{r['velocity_mps']:g} m/s {r['subs'][0]['snr_closed_db'] - r['whole']['snr_closed_db']:+.2f} / {r['subs'][1]['snr_closed_db'] - r['whole']['snr_closed_db']:+.2f} dB" for r in g["rows"]))
    w("  its walk in range is shorter in a sub-burst (whole frame -> sub-burst 1 / 2): "
      + "; ".join(f"{r['velocity_mps']:g} m/s {-r['whole']['parts']['walk_db']:.2f} -> {-r['subs'][0]['parts']['walk_db']:.2f} / {-r['subs'][1]['parts']['walk_db']:.2f} dB" for r in g["rows"])
      + "; the rest of the difference is where the target falls between the lags and the rows of each, which is not the same from one to the other")
    w(f"{'velocity':>10s} {'whole frame: reads, SNR closed / waveform':>44s} " + " ".join(f"{'sub-burst ' + str(k + 1) + ': reads, SNR closed / waveform':>44s}" for k in range(2))
      + f" {'resolved':>12s} {'off by':>10s} {'readings apart':>16s}")
    for r in g["rows"]:
        cells = " ".join(f"{q['reads_mps']:+18.2f} m/s {q['snr_closed_db']:9.2f} / {q['snr_sim_db']:.2f} dB" for q in [r["whole"]] + r["subs"])
        w(f"{r['velocity_mps']:6.2f} m/s {cells} {r['resolved_mps']:+8.2f} m/s {r['resolved_mps'] - r['velocity_mps']:+6.2f} m/s {r['mismatch_mps']:12.2f} m/s")
    w("  closed: the link's SNR on the grid with that many packets at that spacing (the walk is shorter in a sub-burst); waveform: the mean of the table's frames; reads: the peak's row")
    gaps = [q["snr_sim_db"] - q["snr_closed_db"] for r in g["rows"] for q in [r["whole"]] + r["subs"]]
    w(f"  the two roads over these {len(gaps)} cells: waveform - closed {min(gaps):+.2f} ... {max(gaps):+.2f} dB")
    w("  resolved: of the velocities either reading allows, the pair nearest one another, averaged; both sub-bursts have to detect the target for it; sub-burst 2 starts where sub-burst 1 left the target")
    w("")
    a = t["aligned"]
    w("== 5. the packets re-aligned by the fold: one map per hypothesis (row B, 5 m; a unit target; dB under one at rest on a cell) ==")
    w("  a hypothesis reads every packet where a target that many folds faster has walked to since the middle of the frame, and turns the correlation windows back by the row's Doppler plus its folds")
    w(f"  one fold more walks {a['walk_per_fold_chips']:.2f} chips over the frame, on row C as well ({a['walk_per_fold_bistatic_chips']:.2f}): (packets - 1) x chip rate / carrier, the packets' spacing is not in it")
    w(f"{'field':>10s} {'velocity':>10s} {'folds':>6s} {'on the one map':>15s} {'on the map of its own fold: closed':>35s} {'waveform':>10s} {'difference':>11s} {'comes back':>11s} "
      f"{'one fold fewer / more: closed':>30s} {'waveform':>17s} {'two fewer / more: closed':>25s} {'waveform':>17s}")
    for fl in a["fields"]:
        for r in fl["rows"]:
            c, m = r["off_closed_db"], r["off_sim_db"]
            w(f"{fl['name']:>10s} {r['velocity_mps']:6.2f} m/s {r['folds']:6d} {r['before_db']:12.2f} dB {r['own_closed_db']:32.2f} dB {r['own_sim_db']:7.2f} dB {r['own_sim_db'] - r['own_closed_db']:+8.2f} dB "
              f"{r['own_closed_db'] - r['before_db']:8.2f} dB {c[2]:20.2f} / {c[1]:6.2f} dB {m[2]:7.2f} / {m[1]:6.2f} dB {c[3]:15.2f} / {c[0]:6.2f} dB {m[3]:7.2f} / {m[0]:6.2f} dB")
    w("  on the one map: section 2's closed form.  What is left on its own fold's map is the grid's (between two lags, between two rows: section 2) and the walk of the row's own velocity,")
    w(f"  which a re-alignment by whole folds leaves in: {a['row_walk_db']:.2f} dB at the map's edge")
    w("  one / two folds fewer / more: the same cell on the neighbouring hypotheses' maps, against its own.  A copy that strong on the next map is why a cell reports only the largest of its maps")
    w("")
    d = t["maps"]
    w(f"== 6. detecting on the fold maps: a cell reports the largest of its maps ({d['searched']} folds either side of none), and the fold is the map that was the largest ==")
    w(f"{'row':>24s} {'target':>16s} {'maps':>5s} {'noise alike 1 / 2 folds apart: closed':>38s} {'waveform':>17s} {'each map may have':>18s} {'detection needs':>16s} {'more than one map':>18s}")
    for r in d["rows"]:
        ac, am = r["alike_closed"], r["alike_sim"]
        w(f"{r['row']:>24s} {r['velocity_mps']:5.0f} m/s, {r['folds']:d} fold {r['maps']:5d} {ac[0]:28.4f} / {ac[1]:.4f} {am[0]:8.4f} / {am[1]:.4f} {r['per_map_rate']:18.2e} {r['need_db']:13.2f} dB {r['cost_db']:+15.2f} dB")
    w(f"  each map may have: the false-alarm rate of one map for the cell's -- the largest of them -- to stay at {d['pfa']:g}; detection needs: the cell SNR for the table's Pd under the table's CA-CFAR at that rate")
    w(f"  (one map: {d['need_db']:.2f} dB).  Every target pays it, the slow ones too.  Closed form only: at {d['pfa']:g} these cells count nothing")
    w("  false alarms counted on noise alone, the threshold where one map's rate is p (each map against its own mean power); closed form for the largest: at most the union bound less each")
    w("  neighbouring pair's joint exceedance, at least the union bound less every pair's (or one map's, when that is more)")
    w(f"{'row':>24s} {'cells':>7s} " + " ".join(f"{'p = ' + format(q['p'], 'g') + ', one map: counted (closed)':>36s} {'the largest: counted (closed)':>36s}" for q in d["rows"][0]["alarms"]))
    for r in d["rows"]:
        w(f"{r['row']:>24s} {r['cells']:7d} " + " ".join(f"{q['one']:26d} ({q['one_closed']:7.1f}) {q['largest']:15d} ({q['lower']:7.1f} .. {q['upper']:7.1f})" for q in r["alarms"]))
    w("  which fold -- the target's value on every map at its own cell, the simulator's noise on all the maps of one cell, counted:")
    head = (f"{'row':>24s} {'on the map one fold fewer / more: closed':>41s} {'waveform':>17s} {'own-map SNR for ' + ' / '.join(format(q['p'], 'g') for q in d['rows'][0]['needs']) + ' wrong':>34s} "
            f"{format(d['rows'][0]['compare_at'], 'g') + ' wrong: closed, counted':>30s}")
    w(head)
    for r in d["rows"]:
        c, m = r["response_closed_db"], r["response_sim_db"]
        sim_at = "not reached" if r["snr_at_sim_db"] is None else f"{r['snr_at_sim_db']:.2f} dB ({r['snr_at_sim_db'] - r['snr_at_closed_db']:+.2f})"
        w(f"{r['row']:>24s} {c[0]:31.2f} / {c[1]:6.2f} dB {m[0]:7.2f} / {m[1]:6.2f} {' / '.join(_snr(q['snr_db']).strip() for q in r['needs']) + ' dB':>34s} {r['snr_at_closed_db']:10.2f} dB, {sim_at}")
    w(f"{'wrong: counted (closed)':>24s} " + " ".join(f"{'own-map SNR ' + format(q['snr_db'], 'g') + ' dB':>22s}" for q in d["rows"][0]["rows"]))
    for r in d["rows"]:
        w(f"{r['row']:>24s} " + " ".join(f"{q['rate']:13.4f} ({q['closed']:.4f})" for q in r["rows"]))
    w("  closed form: the pairwise error between two maps (their noise's correlation and the target's response on the other map each as it is: under the two windows they are not one number), added over the other maps")
    w("  the L-CEF tells the folds apart by the walk alone; the TRN field by the walk and the turn inside the packet (section 3 had the turn only: " + ", ".join(
        f"{q['row'][:1]} {_snr(q['needs'][0]['snr_db']).strip()} dB" for q in t["fold"]["rows"]) + f" for {t['fold']['rows'][0]['needs'][0]['p']:g} wrong)")
    w("  every row re-aligned by its own velocity as well (then the next fold's map is a whole fold's walk off wherever the target sits in the fold; the noise the same):")
    w(head)
    for r in d["rows"]:
        o = r["own_row"]
        c, m = o["response_closed_db"], o["response_sim_db"]
        wave = f"{'closed form only':>16s}" if m is None else f"{m[0]:7.2f} / {m[1]:6.2f}"
        sim_at = "closed form only" if o["snr_at_sim_db"] is None else f"{o['snr_at_sim_db']:.2f} dB ({o['snr_at_sim_db'] - o['snr_at_closed_db']:+.2f})"
        w(f"{r['row']:>24s} {c[0]:31.2f} / {c[1]:6.2f} dB {wave} {' / '.join(_snr(q['snr_db']).strip() for q in o['needs']) + ' dB':>34s} {o['snr_at_closed_db']:10.2f} dB, {sim_at}")
    w("  (waveform, the L-CEF rows: the target's row re-aligned by its own velocity; the noise of the other rows read the same way stands in for that row's)")
    w("  in range (SNR falls as R^-4; against the same target at rest on a cell, detected on the one map):")
    w(f"{'row':>24s} {'target':>16s} {'on the one map':>15s} {'on the map of its own fold':>27s} {'detected out to: one map':>25s} {'the fold maps':>14s} {'a slow target':>14s} "
      + " ".join(f"{'fold right (' + format(q['p'], 'g') + ' wrong) out to':>32s}" for q in d["rows"][0]["needs"]))
    for r in d["rows"]:
        right = " ".join(f"{'no SNR reaches it':>32s}" if x is None else f"{x * 100:17.0f} % of that range" for x in r["range_fold_right"])
        w(f"{r['row']:>24s} {r['velocity_mps']:5.0f} m/s, {r['folds']:d} fold {r['before_db']:12.2f} dB {r['own_db']:24.2f} dB {r['range_before'] * 100:23.0f} % {r['range_after'] * 100:12.0f} % {r['range_slow'] * 100:12.0f} % {right}")
    w("  the fold maps: its own fold's map at the higher threshold; a slow target: on the map of no fold, which is the one map, at the higher threshold")
    w("")
    k, d6 = t["keystone"], t["maps"]
    d = t["keystone_maps"]
    w("== 7. every row re-aligned by its own velocity as well: the keystone maps (a cell of fold k on the row of velocity u is aligned for u plus k folds) ==")
    w(f"  the maps of the folds are then one longer velocity axis, every cell of it aligned by its own velocity (a row is {k['row_mps']:.3f} m/s, a fold {k['fold_mps']:.2f} m/s); a row and a fold cost one")
    whole, part = k["fields"][0]["rows"][0], k["fields"][1]["rows"][0]
    w(f"  transform of the packet each: the L-CEF's maps are computed whole ({whole['rows_computed']} rows x 5 folds x {whole['lags_computed']} lags), the TRN field's on the target's row and two either side ({part['rows_computed']} rows)")
    w("  row B, 5 m; a unit target; dB under one at rest on a cell:")
    w(f"{'field':>10s} {'velocity':>10s} {'folds':>6s} {'by whole folds':>15s} {'keystone: closed':>17s} {'waveform':>10s} {'difference':>11s} {'more than by whole folds':>25s} "
      f"{'one fold fewer / more: by whole folds':>38s} {'keystone, closed':>17s} {'waveform':>17s} {'the largest cell of all the maps':>33s}")
    for fl in k["fields"]:
        for r in fl["rows"]:
            a, c, m, big = r["next_folds_only_db"], r["next_closed_db"], r["next_sim_db"], r["largest"]
            where = f"{big['velocity_mps']:+7.2f} m/s, {big['folds']:d} fold" + ("" if r["largest_is_own"] else "  NOT THE TARGET'S")
            w(f"{fl['name']:>10s} {r['velocity_mps']:6.2f} m/s {r['folds']:6d} {r['folds_only_db']:12.2f} dB {r['own_closed_db']:14.2f} dB {r['own_sim_db']:7.2f} dB {r['own_sim_db'] - r['own_closed_db']:+8.2f} dB "
              f"{r['own_closed_db'] - r['folds_only_db']:+22.2f} dB {a[0]:28.2f} / {a[1]:6.2f} dB {c[0]:7.2f} / {c[1]:6.2f} dB {m[0]:7.2f} / {m[1]:6.2f} dB {where:>33s}")
    w("  by whole folds: section 5's closed form.  What comes back on top of it is the walk of the row's own velocity; what is left is the grid's (between two lags, between two rows)")
    w("  one fold fewer / more: the cell one fold along the longer axis either way, against the target's own -- the same either side now, at the map's edge too")
    w("  the largest cell of all the maps: the velocity that cell stands for (its row's plus its folds), without noise; the target's own fold and lag")
    w("  detecting on the keystone maps -- section 6's four cases, the simulator's noise on every row re-aligned by its own velocity (the same frames, every row its own: no row stands in for another):")
    w(f"{'row':>24s} {'target':>16s} {'cells':>7s} {'noise floor against the one map: map by map':>45s} {'the rows furthest off':>24s} {'noise alike 1 / 2 folds apart: closed':>38s} {'waveform':>17s} "
      f"{'detection needs':>16s} {'more than one map':>18s}")
    for r in d["rows"]:
        fl, ac, am = r["floors"], r["alike_closed"], r["alike_sim"]
        w(f"{r['row']:>24s} {r['velocity_mps']:5.0f} m/s, {r['folds']:d} fold {r['cells']:7d} {min(fl['maps_db']):+33.2f} .. {max(fl['maps_db']):+.2f} dB {fl['rows_db'][0]:+12.2f} .. {fl['rows_db'][1]:+.2f} dB "
          f"{ac[0]:28.4f} / {ac[1]:.4f} {am[0]:8.4f} / {am[1]:.4f} {r['need_db']:13.2f} dB {r['cost_db']:+15.2f} dB")
    w("  noise floor: the mean power of these cells on each keystone map over the same cells of the table's map, from the same frames; the rows furthest off: all the maps of one row together")
    w(f"  ({d['rows'][0]['floors']['cells_per_row']} values a row on the L-CEF, {d['rows'][1]['floors']['cells_per_row']} on the TRN field: that scatter is the count's).  The noise does not know it was re-aligned: the same floor, the same")
    w("  correlation between two folds as section 6's closed form has, so the same threshold (closed form only, as there)")
    w(f"{'row':>24s} {'cells':>7s} " + " ".join(f"{'p = ' + format(q['p'], 'g') + ', one map: counted (closed)':>36s} {'the largest: counted (closed)':>36s}" for q in d["rows"][0]["alarms"]))
    for r in d["rows"]:
        w(f"{r['row']:>24s} {r['cells']:7d} " + " ".join(f"{q['one']:26d} ({q['one_closed']:7.1f}) {q['largest']:15d} ({q['lower']:7.1f} .. {q['upper']:7.1f})" for q in r["alarms"]))
    w("  which fold -- every row of the simulator's noise re-aligned as its own cell is, counted:")
    w(f"{'row':>24s} {'one fold fewer / more: closed':>30s} {'waveform':>17s} {'own-cell SNR for ' + ' / '.join(format(q['p'], 'g') for q in d['rows'][0]['needs']) + ' wrong':>35s} "
      f"{format(d['rows'][0]['compare_at'], 'g') + ' wrong: closed, counted':>30s} {'section 6, another row standing in':>36s}")
    for r, r6 in zip(d["rows"], d6["rows"]):
        c, m = r["response_closed_db"], r["response_sim_db"]
        sim_at = "not reached" if r["snr_at_sim_db"] is None else f"{r['snr_at_sim_db']:.2f} dB ({r['snr_at_sim_db'] - r['snr_at_closed_db']:+.2f})"
        stood = r6["own_row"]["snr_at_sim_db"]
        w(f"{r['row']:>24s} {c[0]:20.2f} / {c[1]:6.2f} dB {m[0]:7.2f} / {m[1]:6.2f} {' / '.join(_snr(q['snr_db']).strip() for q in r['needs']) + ' dB':>35s} {r['snr_at_closed_db']:10.2f} dB, {sim_at} "
          + (f"{'not counted there':>36s}" if stood is None else f"{stood:33.2f} dB"))
    w(f"{'wrong: counted (closed)':>24s} " + " ".join(f"{'own-cell SNR ' + format(q['snr_db'], 'g') + ' dB':>22s}" for q in d["rows"][0]["rows"]))
    for r in d["rows"]:
        w(f"{r['row']:>24s} " + " ".join(f"{q['rate']:13.4f} ({q['closed']:.4f})" for q in r["rows"]))
    w("  in range (SNR falls as R^-4; against the same target at rest on a cell, detected on the one map):")
    w(f"{'row':>24s} {'target':>16s} {'on the one map':>15s} {'by whole folds':>15s} {'keystone':>9s} {'detected out to: one map':>25s} {'whole folds':>12s} {'keystone':>9s} {'a slow target':>14s} "
      + " ".join(f"{'fold right (' + format(q['p'], 'g') + '): whole folds -> keystone':>42s}" for q in d["rows"][0]["needs"]))
    for r, r6 in zip(d["rows"], d6["rows"]):
        right = " ".join(f"{'no SNR reaches it':>42s}" if x is None or y is None else f"{y * 100:33.0f} % -> {x * 100:3.0f} %" for x, y in zip(r["range_fold_right"], r6["range_fold_right"]))
        w(f"{r['row']:>24s} {r['velocity_mps']:5.0f} m/s, {r['folds']:d} fold {r['before_db']:12.2f} dB {r6['own_db']:12.2f} dB {r['own_db']:6.2f} dB {r['range_before'] * 100:23.0f} % {r6['range_after'] * 100:10.0f} % "
          f"{r['range_after'] * 100:7.0f} % {r['range_slow'] * 100:12.0f} % {right}")
    w("  fold right: out to that share of the range the target is detected to on the maps of its own kind")
    w("")
    L.extend(body.render(t["body"]))
    w("")
    L.extend(multipath.render(t["multipath"]))
    w("")
    L.extend(clutter.render(t["clutter"]))
    w("")
    digits = int(row_a_scene.cfg("decimals"))
    L.extend(row_a_scene.render(t["row_a"], {round(r["velocity_mps"], digits): {"walk_chips": r["walk_chips"], "walk_db": r["parts"]["walk_db"]} for r in f["fields"][0]["rows"]}))
    L.extend(in_cell.render(t["in_cell"]))
    w("")
    L.extend(together.render(t["together"]))
    return "\n".join(L) + "\n"
