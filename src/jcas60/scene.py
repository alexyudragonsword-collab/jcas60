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
   take from it: the carrier's turn inside one packet (the correlation
   windows no longer add in phase) and the walk in range over the frame (the
   packets no longer add on one lag).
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

The parts that wait for numbers from outside (a person as several
scatterers, a wall's reflection, moving clutter) come as further sections.
"""
from __future__ import annotations

import dataclasses
import math
from functools import lru_cache

import numpy as np
from scipy.special import i0e
from scipy.stats import ncx2

from . import budget as B
from . import config
from . import fmcw_row as A
from . import regulatory as R
from . import sources as S
from . import table as T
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
                         "sim_db": m["db"], "same_lag": c["lag"] == m["lag"]})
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
                "folded_mps": folded(sv, g, v)[0]}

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


# ----------------------------------------------------------------------------- all of it
@lru_cache(maxsize=1)
def build() -> dict:
    s = config.setup()
    bench = T._Bench(s)
    need = B.cfar_snr_required(s, T.row_a()["pfa"])
    return {"setup": s, "unambiguous": unambiguous(s), "fast": fast_on_map(s, bench), "fold": fold_decision(s, bench, need), "stagger": two_intervals(s, bench)}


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
    rest = f["fields"][0]["rows"][0]["sum_db"]
    w(f"  of 'packets summed', {-rest:.2f} dB is the lag grid's (the target at rest); the walk takes the rest, on either field: "
      + ", ".join(f"{rest - r['sum_db']:.2f} dB at {r['velocity_mps']:.2f} m/s" for r in f["fields"][0]["rows"][2:]))
    w("")
    d = t["fold"]
    w(f"== 3. how many times it folded, decided inside the packet (the detected cell's value in every correlation window; hypotheses: {d['searched']} folds either side of none) ==")
    w(f"{'row':>24s} {'windows':>8s} {'over':>10s} {'alike, 1 / 2 folds apart':>26s} " + " ".join(f"{'cell SNR for ' + format(q['p'], 'g') + ' wrong':>24s}" for q in d["rows"][0]["needs"])
      + f" {'over the ' + format(d['need_db'], '.2f') + ' dB detection needs':>36s}")
    for r in d["closed_only"][:1] + d["rows"][:1] + d["closed_only"][1:] + d["rows"][1:]:
        w(f"{r['row']:>24s} {r['windows']:8d} {r['span_s'] * 1e6:7.2f} us {r['r1']:18.4f} / {r['r2']:.4f} " + " ".join(f"{_snr(q['snr_db']):>21s} dB" for q in r["needs"])
          + " " + f"{' / '.join(_snr(x).strip() for x in r['margin_db']) + ' dB':>36s}")
    w("  closed form: the pairwise error of two equal-energy signals told apart without their phase, added over the other hypotheses (a union bound), the target taken as not folded")
    w("  the L-CEF rows have this road only: two windows, a third of a microsecond apart, cannot tell the folds apart at any SNR these rows reach")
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
    w("  a fast target loses less than that, its walk in range being shorter in a sub-burst (closed form, sub-burst 1 / 2 against the whole frame): "
      + "; ".join(f"{r['velocity_mps']:g} m/s {r['subs'][0]['snr_closed_db'] - r['whole']['snr_closed_db']:+.2f} / {r['subs'][1]['snr_closed_db'] - r['whole']['snr_closed_db']:+.2f} dB" for r in g["rows"]))
    w(f"{'velocity':>10s} {'whole frame: reads, SNR closed / waveform':>44s} " + " ".join(f"{'sub-burst ' + str(k + 1) + ': reads, SNR closed / waveform':>44s}" for k in range(2))
      + f" {'resolved':>12s} {'off by':>10s} {'readings apart':>16s}")
    for r in g["rows"]:
        cells = " ".join(f"{q['reads_mps']:+18.2f} m/s {q['snr_closed_db']:9.2f} / {q['snr_sim_db']:.2f} dB" for q in [r["whole"]] + r["subs"])
        w(f"{r['velocity_mps']:6.2f} m/s {cells} {r['resolved_mps']:+8.2f} m/s {r['resolved_mps'] - r['velocity_mps']:+6.2f} m/s {r['mismatch_mps']:12.2f} m/s")
    w("  closed: the link's SNR on the grid with that many packets at that spacing (the walk is shorter in a sub-burst); waveform: the mean of the table's frames; reads: the peak's row")
    gaps = [q["snr_sim_db"] - q["snr_closed_db"] for r in g["rows"] for q in [r["whole"]] + r["subs"]]
    w(f"  the two roads over these {len(gaps)} cells: waveform - closed {min(gaps):+.2f} ... {max(gaps):+.2f} dB")
    w("  resolved: of the velocities either reading allows, the pair nearest one another, averaged; both sub-bursts have to detect the target for it; sub-burst 2 starts where sub-burst 1 left the target")
    return "\n".join(L) + "\n"
