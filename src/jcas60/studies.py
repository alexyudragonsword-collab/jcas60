"""Studies beside the comparison table: what the table raises and does not answer (the ROADMAP's list, in its order).

Nothing here changes a number of the table.  Each study takes the same
:class:`~jcas60.config.Setup`, varies one thing, and answers by two roads
where it draws a conclusion (law 4):

1. :func:`limiter` -- the receiver's compression is an analogue thing and the
   table computes it at the ADC's two samples a chip.  The same criterion with
   everything ahead of the ADC at 4 and 8 samples a chip (closed form: the
   envelope sampled as densely; simulation: the limiter at that rate, an ideal
   low-pass, then the ADC), and with a softer and a harder knee.
2. :func:`gain_settings` -- the receiver's gain setting as a variable: each
   setting of the radar chip's figure has its own noise figure and in-band
   compression point, and what the leakage costs is read as the SNR that is
   left, not as three thresholds relative to a floor that moves with them.
3. :func:`beyond_window` -- a target farther than the clean window: where in
   the map it lands and how strong (chip-domain correlation of the field
   against a copy of itself; the waveform simulation at the same delays), and
   the two roads' difference across the window up to its edge.
4. :func:`fast_targets` -- what a fast target loses inside one packet, as a
   closed form next to the simulation.
5. :func:`undithered_adc` -- the ADC at the low isolation, where the thermal
   noise is a small fraction of an LSB: the ridge and the peak's wobble as a
   statistic over the target's delay rather than one cell's reading, and
   what a dither buys and costs.
6. :func:`leakage_paths` -- the leakage's delay as a variable, and a near
   reflector as a second path whose phase-noise residue adds in amplitude.
7. :func:`same_lo` -- every row on one LO (the table's, mmw60_trx's x10 LO
   file), beside what each stood on before: fmcw_radar's report of the same
   radar on its own ADPLL next to row A's, and the ay rows'
   phase-noise terms on the TGad evaluation model.
8. :func:`bistatic_sync` -- what the two devices' leftover carrier offset
   costs inside a packet, and the direct path's phase noise on the TRN field.
9. :func:`range_window` -- the table's range window (the one row A's range
   FFT has, by name) against the pulse alone: width, sidelobes, SNR, on both
   roads.
10. :func:`second_target` -- what a strong target (or a static reflector)
    leaves at another target's place: in range, with and without that
    window; in Doppler; and through the LO's phase noise.
11. :func:`designed_waveform` -- a waveform made for sensing in the TRN
    field's place (the entries allow one, on four conditions): every block
    correlated, against the table's subfield.
12. :func:`measured_knee` -- the limiter's knee from two measured 60 GHz
    compression curves fitted with the same Rapp model (the table reads the
    receiver's), and what each knee makes of the compression criterion and
    the ghost.
13. :func:`trn_lengths` -- the table's long TRN subfield (TRN_BL = 256)
    beside the normal one: the same field length and SNR, twice the clean
    zone, correlation windows twice as long.
14. :func:`bistatic_exchange` -- row C laid on the exchange the 802.11bf
    entry has (BRP frames, SIFS, BRPIFS, a reply): closed form only.
15. :func:`offset_cfar` -- row C's direct path with a carrier offset left on
    it, on the cells the table's CA-CFAR runs on, the offset swept: its
    sidelobes lag by lag, the false alarms they make, and what a slow target
    then needs; each on two roads.
"""
from __future__ import annotations

import dataclasses
import math
from functools import lru_cache

import numpy as np
from scipy.optimize import brentq, minimize_scalar

from . import budget as B
from . import config
from . import field as F
from . import fmcw_row as A
from . import frontend as FE
from . import regulatory as R
from . import sources as S
from . import table as T
from . import wavesim as W
from .physconst import C0, db, undb
from .sources import Num
from .vendor.fmcw_radar.link.compression import rapp
from .vendor.fmcw_radar.processing import cfar as _cfar
from .vendor.fmcw_radar.processing import cfarstats as _cfarstats
from .vendor.fmcw_radar.processing.detection import ncx2_sf
from .vendor.fmcw_radar.processing.windows import window as _window

KEY = "jcas60.studies"
FIG = "rx60.radar_iwr6843_fig7_2"


def _bench(s) -> T._Bench:
    bench = T._Bench(s)
    bench.frames = int(S.num(KEY + "#frames").value)
    return bench


def _leak(s, level_dbm: float) -> W.Path:
    return W.Path(float(level_dbm), s.leak_delay_s.value, 0.0, "leakage")


# ----------------------------------------------------------------------------- 1. the limiter
def _limiter_roads(s, bench, analog: int, knee: float, levels=None) -> dict:
    """The compression criterion and the image at the best isolation found, for one analogue rate and one knee."""
    sp = dataclasses.replace(s, rx_rapp_p=Num(float(knee), "assumed", KEY + "#knees", "-"))
    sim = W.Simulator(sp, analog_osr=analog)
    eirp = R.readings(sp)[0].eirp_dbm
    link = B.link(sp, "monostatic", eirp)
    g, tgt, _ = bench.paths("monostatic", link, 0.0)
    near = int(round(g.delay_s * sim.fs))
    cond = eirp.value - sp.fe.tx_gain_dbi.value
    p1, loss = sp.fe.p1db_inband_dbm.value, sp.desense_allowed_db.value
    env = sim.unit_envelope(sp.leak_delay_s.value)
    level_closed = B.strong_level_for_snr_loss(env, sp, loss)
    x = np.array([level_closed + float(o) for o in S.raw(KEY + "#level_offsets_db")])
    opt = bench.options("monostatic", rx_p1db_dbm=p1)
    lin = bench.read([tgt, _leak(sp, x[0])], bench.options("monostatic"), near, sim=sim)
    y = np.array([bench.read([tgt, _leak(sp, v)], opt, near, sim=sim)["snr_db"] - lin["snr_db"] for v in x])
    level_sim = T._crossing(x, y, -loss)
    iso = sp.fe.isolation_db[-1][1].value
    c = B.compression(env, cond - iso, sp)

    def image(level):
        q = sim.read(sim.frame([tgt, _leak(sp, level)], bench.options("monostatic", rx_p1db_dbm=p1, noise=False), 0), near, (0,))
        return db(q["image_mw"] / q["peak_mw"]), db(q["peak_mw"])

    out = {"analog": analog, "knee": float(knee), "inverse_envelope_mean": float(np.mean(1.0 / env)),
           "need_closed_db": cond - level_closed, "need_sim_db": None if level_sim is None else cond - level_sim,
           "limit_closed_db": B.compression(env, p1 + 60.0, sp)["snr"], "isolation_db": iso,
           "image_bound_dbc": c["image"] - c["signal"], "image_sim_dbc": image(cond - iso)[0]}
    if levels is not None:                                   # the image against the level: where it meets the map's floor
        floor_dbc = -link.snr_grid_db.value
        at = B.strong_level_for_image(env, sp, floor_dbc)
        got = T._crossing(np.asarray(levels), np.array([image(v)[0] for v in levels]), floor_dbc)
        out.update(floor_dbc=floor_dbc, ghost_closed_db=None if at is None else cond - at, ghost_sim_db=None if got is None else cond - got)
    return out


def limiter(s, bench) -> dict:
    rates = [int(a) for a in S.raw(KEY + "#analog_samples_per_chip")]
    knees = [float(p) for p in S.raw(KEY + "#knees")]
    rate = int(S.num(KEY + "#knee_rate").value)
    p1 = s.fe.p1db_inband_dbm.value
    span, step = float(s.sim["compression_span_db"]), float(s.sim["compression_step_db"])
    levels = p1 + np.arange(-span, span + step / 2, step)
    return {"by_rate": [_limiter_roads(s, bench, a, s.rx_rapp_p.value) for a in rates],
            "by_knee": [_limiter_roads(s, bench, rate, p, levels) for p in knees], "knee_rate": rate}


# ----------------------------------------------------------------------------- 2. the gain setting
def _with_leakage_closed(sg, link: B.Link, cost: B.Monostatic, env: np.ndarray, leak_dbm: float) -> dict:
    """The SNR change with the leakage at ``leak_dbm`` and all three mechanisms at once.  The limiter comes first:
    it takes the echo and the thermal noise down by its small-signal gains; the phase-noise residue rides on the
    leakage, in quadrature to it, and leaves with the leakage's own gain; the ADC's range follows the leakage as it
    leaves the limiter.  Powers add at the correlator."""
    c = B.compression(env, leak_dbm, sg)
    n0 = link.noise_chip_dbm.value
    thermal = undb(c["noise"])
    pn = undb(leak_dbm + c["strong"] + cost.pn_residual_dbc.value - n0)
    adc = undb(B.adc_noise_inband_dbm(leak_dbm + c["strong"], sg.adc_enob.value, sg) - n0)
    return {"echo_db": c["signal"], "thermal_db": c["noise"], "pn_over_thermal_db": db(pn / thermal), "adc_over_thermal_db": db(adc / thermal),
            "snr_change_db": c["signal"] - db(thermal + pn + adc)}


def gain_settings(s, bench) -> dict:
    eirp = R.readings(s)[0].eirp_dbm
    rows = []
    for gdb in S.raw(FIG + "#gain_db"):
        at = f"@gain_db={float(gdb):g}"
        fe = dataclasses.replace(s.fe, nf_db=S.num(FIG + "#nf_db" + at, "dB"), rx_gain_db=S.num(FIG + "#gain_db" + at, "dB"),
                                 p1db_inband_dbm=S.num(FIG + "#p1db_inband_dbm" + at, "dBm"))
        sg = dataclasses.replace(s, fe=fe)
        sim = W.Simulator(sg)
        env = sim.unit_envelope(sg.leak_delay_s.value)
        link = B.link(sg, "monostatic", eirp)
        cost = B.monostatic_cost(sg, eirp, env)
        g, tgt, _ = bench.paths("monostatic", link, 0.0)
        near = int(round(g.delay_s * sim.fs))
        have = []
        for label, iso, _short, leak, _enob in cost.have:
            c = _with_leakage_closed(sg, link, cost, env, leak.value)
            opt = bench.options("monostatic", adc_enob=sg.adc_enob.value, lo="shared", rx_p1db_dbm=fe.p1db_inband_dbm.value)
            got = bench.read([tgt, _leak(sg, leak.value)], opt, near, sim=sim)
            have.append({"label": label, "isolation_db": iso.value, "leak_dbm": leak.value, **c,
                         "snr_closed_db": link.snr_grid_db.value + c["snr_change_db"], "snr_sim_db": got["snr_db"]})
        rows.append({"gain_db": float(gdb), "nf_db": fe.nf_db.value, "p1db_dbm": fe.p1db_inband_dbm.value, "snr_no_leak_db": link.snr_grid_db.value,
                     "need_compression_db": cost.need_compression_db.value, "need_pn_db": cost.need_pn_db.value, "need_adc_db": cost.need_adc_db.value,
                     "need_db": cost.need_db.value, "binding": cost.binding, "have": have})
    best = [max(range(len(rows)), key=lambda k: rows[k]["have"][j]["snr_closed_db"]) for j in range(len(rows[0]["have"]))]
    return {"rows": rows, "best": best, "table_nf_db": s.fe.nf_db.value, "table_gain_db": s.fe.rx_gain_db.value,
            "snr_no_leak_max_db": max(r["snr_no_leak_db"] for r in rows)}


# ----------------------------------------------------------------------------- 3. beyond the clean window
def _chip_profile(s, field, reach: int, bare: bool = False) -> np.ndarray:
    """|C(k)|^2 for k = -reach .. 0 (chips), C(k) = the summed window correlations of the field against a copy of
    itself that arrives -k chips later, nothing ahead of the field and nothing behind it, normalised to the peak:
    what a target k chips before the lag being read puts there.  Exact, in chips, for the Nyquist pulse; under the
    setup's range window the pulse is wider than a chip and each lag also holds its neighbours' sums, weighted by the
    pulse at whole chips (``budget.pulse``, out to one clean zone either way).  ``bare``: the chips alone, whatever
    the window -- a statement about the sequences."""
    n = 1 << int(math.ceil(math.log2(field.chips.size + reach + field.zero_sidelobe_chips + 2)))
    rx = np.zeros(n, dtype=complex)
    rx[: field.chips.size] = field.chips
    tmpl = np.zeros(n, dtype=complex)
    for w0, ref in field.windows:
        tmpl[w0: w0 + len(ref)] = ref
    c = np.fft.ifft(np.fft.fft(rx) * np.conj(np.fft.fft(tmpl))) / field.n_correlated       # c[k mod n] = C(k)
    if s.range_window != "rect" and not bare:
        k = np.minimum(np.arange(n), n - np.arange(n))                                      # chips either way, circular
        far = field.zero_sidelobe_chips
        taps = np.where(k <= far, B.pulse(np.minimum(k, far).astype(float), s.rolloff.value, s.range_window), 0.0)
        c = np.fft.ifft(np.fft.fft(c) * np.fft.fft(taps))
    return np.abs(c[np.arange(-reach, 1) % n]) ** 2


def _ghost(profile: np.ndarray, delay: int, far: int) -> tuple[float, int]:
    """(level relative to an in-window target of the same strength [linear], the lag it shows at) for a target
    ``delay`` chips away, read on lags 0 .. ``far``."""
    reach = profile.size - 1
    lags = np.arange(0, far + 1)
    k = lags - delay                                             # C's argument at each lag
    v = np.where(k >= -reach, profile[np.clip(k + reach, 0, reach)], 0.0)
    j = int(np.argmax(v))
    return float(v[j]), int(lags[j])


def _beyond_rows(s, prof, sim, delays, far) -> list:
    """A target at each of ``delays`` chips: the strongest it shows on lags 0 .. ``far``, by the chips and simulated."""
    chip0 = (-sim.lag_lo) % sim.osr                                  # the lag index of the chip-spaced lags
    floor = undb(sim.rounding_dbc)                                   # under it a level is the arithmetic's rounding, not a reading
    rows = []
    for d in delays:
        closed, lag = _ghost(prof, d, far)
        cir = sim.frame([W.Path(0.0, d / s.chip_rate_hz.value, 0.0)], W.Options(noise=False, n_packets=1)).cir[0]
        p = np.abs(cir[chip0:: sim.osr]) ** 2
        lags = sim.lags[chip0:: sim.osr] // sim.osr
        keep = (lags >= 0) & (lags <= far)
        j = int(np.argmax(np.where(keep, p, 0.0)))
        rows.append({"delay_chips": d, "range_m": d * s.chip_m, "level_closed": max(closed, floor), "lag_closed": lag if closed > floor else None,
                     "level_sim": max(float(p[j]), floor), "lag_sim": int(lags[j]) if p[j] > floor else None})
    return rows


def _beyond_delays(field) -> list:
    """The delays a field is tried at: one list for a clean window of one normal block (the L-CEF's prefix, TRN_BL =
    128), one reaching further for a longer window (TRN_BL = 256)."""
    short = int(S.num("edmg.trn_field#trn_bl@trn_seq_length=normal").value)
    return [int(d) for d in S.raw(KEY + ("#long_delays_chips" if field.zero_sidelobe_chips > short else "#beyond_delays_chips"))]


def beyond_window(s, bench) -> dict:
    short = int(S.num("edmg.trn_field#trn_bl@trn_seq_length=normal").value)
    margin = int(S.num(KEY + "#floor_margin_chips").value)
    long_buf = dataclasses.replace(s, sim={**s.sim, "buffer_chips": int(S.num(KEY + "#beyond_buffer_chips").value)})
    eirp = R.readings(s)[0].eirp_dbm
    out = {"fields": [], "ranges": []}
    for name, field in (("L-CEF", s.field), ("TRN field", s.trn_field)):
        delays = _beyond_delays(field)
        far = field.zero_sidelobe_chips - margin
        prof = _chip_profile(s, field, max(delays) + field.zero_sidelobe_chips)
        sim = W.Simulator(long_buf, field)
        rows = _beyond_rows(s, prof, sim, delays, far)
        # the worst a target anywhere past the window does, chip by chip (the chip road alone: it is exact)
        worst = max(((_ghost(prof, d, far)[0], d) for d in range(field.zero_sidelobe_chips + 1, max(delays) + 1)))
        out["fields"].append({"name": name, "window_chips": field.zero_sidelobe_chips, "window_m": field.zero_sidelobe_chips * s.chip_m,
                              "read_to_chips": far, "rows": rows, "worst_level": worst[0], "worst_delay_chips": worst[1]})
        # inside the window, out to its edge: the two roads at several ranges
        sim_w = bench.sim_for(field)
        for r in list(S.raw(KEY + "#window_ranges_m")) + (list(S.raw(KEY + "#window_ranges_long_m")) if field.zero_sidelobe_chips > short else []):
            link = B.link(s, "monostatic", eirp, float(r), field)
            g = B.geometry(s, "monostatic", float(r))
            tgt = W.Path(link.p_rx_dbm.value, g.delay_s, g.path_rate(s.velocity_mps.value), "target")
            strong = T.strong_path_dbm(s, "monostatic", eirp, s.fe.isolation_db[-1][1])
            got = bench.read([tgt, _leak(s, strong.value)], bench.options("monostatic"), int(round(g.delay_s * sim_w.fs)), sim=sim_w)
            out["ranges"].append({"field": name, "range_m": float(r), "delay_chips": g.delay_s * s.chip_rate_hz.value,
                                  "snr_closed_db": link.snr_grid_db.value, "snr_sim_db": got["snr_db"]})
    return out


# ----------------------------------------------------------------------------- 4. fast targets
def fast_targets(s, bench) -> dict:
    v_max = s.wavelength_m / (4.0 * s.interval_s.value)
    vs = [s.velocity_mps.value, v_max] + [float(v) for v in S.raw(KEY + "#fast_velocities_mps")]
    g = B.geometry(s, "monostatic")
    delay = round(g.delay_s * s.chip_rate_hz.value) / s.chip_rate_hz.value       # on a chip: the peak is one lag's reading
    out = []
    for name, field in (("L-CEF", s.field), ("TRN field", s.trn_field)):
        sim = bench.sim_for(field)
        j = int(round(delay * sim.fs)) - sim.lag_lo

        def peak(v, sim=sim, j=j):
            return abs(sim.frame([W.Path(0.0, delay, 2.0 * v)], W.Options(noise=False, n_packets=1)).cir[0][j]) ** 2
        at_rest = peak(0.0)
        span = (field.windows[-1][0] + len(field.windows[-1][1]) - field.windows[0][0]) / s.chip_rate_hz.value
        out.append({"name": name, "span_s": span,
                    "rows": [{"velocity_mps": v, "loss_closed_db": -B.inpacket_loss_db(s, field, 2.0 * v), "loss_sim_db": -db(peak(v) / at_rest)} for v in vs]})
    return {"fields": out, "v_unambiguous_mps": v_max}


# ----------------------------------------------------------------------------- 5. the ADC that nothing dithers
def _spread(values) -> dict:
    a = np.asarray(values, dtype=float)
    return {"median": float(np.median(a)), "min": float(a.min()), "max": float(a.max()), "rms": float(np.sqrt(np.mean(a ** 2))), "mean": float(a.mean())}


def undithered_adc(s, bench) -> dict:
    eirp = R.readings(s)[0].eirp_dbm
    link = B.link(s, "monostatic", eirp)
    sim = bench.sim
    cost = B.monostatic_cost(s, eirp, sim.unit_envelope(s.leak_delay_s.value))
    _label, iso, _short, leak, _enob = cost.have[0]
    g = B.geometry(s, "monostatic")
    n, step, enob = int(S.num(KEY + "#adc_delays").value), S.num(KEY + "#adc_delay_step_chips").value, s.adc_enob.value
    n0 = link.noise_chip_dbm.value
    lin: dict = {}

    def at(k, dither=None):
        tau = g.delay_s + (k - n // 2) * step / s.chip_rate_hz.value
        paths = [W.Path(link.p_rx_dbm.value, tau, g.path_rate(s.velocity_mps.value), "target"), _leak(s, leak.value)]
        near = int(round(tau * sim.fs))
        if k not in lin:
            lin[k] = bench.read(paths, bench.options("monostatic"), near, sim=sim)
        adc = bench.read(paths, bench.options("monostatic", adc_enob=enob, adc_dither_lsb=dither), near, sim=sim)
        return {"ridge_under_target_db": adc["ridge_dbm"] - lin[k]["peak_dbm"], "peak_change_db": adc["peak_dbm"] - lin[k]["peak_dbm"],
                "rise_db": adc["floor_dbm"] - lin[k]["floor_dbm"], "snr_change_db": adc["snr_db"] - lin[k]["snr_db"]}

    def gather(ks, dither=None):
        rows = [at(k, dither) for k in ks]
        q = sim.frame([W.Path(link.p_rx_dbm.value, g.delay_s, g.path_rate(s.velocity_mps.value), "target"), _leak(s, leak.value)],
                      bench.options("monostatic", adc_enob=enob, adc_dither_lsb=dither), 0).quant
        d = 0.0 if dither is None else float(dither)
        # the quantiser's own noise is 1/12 LSB^2 a rail; a dither of d LSB rms adds d^2 to it
        closed = B.floor_rise_db(B.adc_noise_inband_dbm(leak.value, enob, s) + db(1.0 + 3.0 * 4.0 * d * d), n0)
        return {"dither_lsb": d, "delays": len(rows), "repeating_share": q["repeating_share"], "noise_lsb": q["noise_lsb"], "rise_closed_db": closed,
                **{k: _spread([r[k] for r in rows]) for k in rows[0]}}
    return {"isolation_db": iso.value, "leak_dbm": leak.value, "step_chips": step,
            "cases": [gather(range(n))] + [gather(range(0, n, 2), float(d)) for d in S.raw(KEY + "#adc_dither_lsb")]}


# ----------------------------------------------------------------------------- 6. the leakage's delay, and a second path
def leakage_paths(s, bench) -> dict:
    eirp = R.readings(s)[0].eirp_dbm
    link = B.link(s, "monostatic", eirp)
    sim = bench.sim
    g, tgt, _ = bench.paths("monostatic", link, 0.0)
    near = int(round(g.delay_s * sim.fs))
    iso = s.fe.isolation_db[-1][1].value
    level = eirp.value - s.fe.tx_gain_dbi.value - iso
    n0 = link.noise_chip_dbm.value

    def rise_sim(paths):
        lin = bench.read([tgt] + paths, bench.options("monostatic"), near, sim=sim)
        return bench.read([tgt] + paths, bench.options("monostatic", lo="shared"), near, sim=sim)["floor_dbm"] - lin["floor_dbm"]
    rows = []
    for tau in (float(x) for x in S.raw(KEY + "#leak_delays_s")):
        st = dataclasses.replace(s, leak_delay_s=Num(tau, "assumed", KEY + "#leak_delays_s", "s"))
        cost = B.monostatic_cost(st, eirp, sim.unit_envelope(tau))
        rows.append({"delay_s": tau, "residual_dbc": cost.pn_residual_dbc.value, "need_pn_db": cost.need_pn_db.value,
                     "rise_closed_db": B.floor_rise_db(level + cost.pn_residual_dbc.value, n0), "rise_sim_db": rise_sim([W.Path(level, tau, 0.0, "leakage")])})
    # a near reflector: a second path, weaker and later, off the same LO
    extra, rel = S.num(KEY + "#reflector_range_m").value, S.num(KEY + "#reflector_level_db").value
    tau1 = s.leak_delay_s.value
    tau2 = tau1 + 2.0 * extra / C0
    a2 = math.sqrt(undb(rel))
    phase = lambda tau: -2.0 * math.pi * s.carrier_hz.value * tau              # noqa: E731
    alone = B.pn_residual_shared(s, tau1)
    as_built = B.pn_residual_paths(s, ((1.0, phase(tau1), tau1), (a2, phase(tau2), tau2)))
    span = [B.pn_residual_paths(s, ((1.0, 0.0, tau1), (a2, th, tau2))) for th in (0.0, math.pi)]
    average = alone + a2 * a2 * B.pn_residual_shared(s, tau2)
    base = B.monostatic_cost(s, eirp, sim.unit_envelope(tau1)).need_pn_db.value
    both = [W.Path(level, tau1, 0.0, "leakage"), W.Path(level + rel, tau2, 0.0, "reflector")]
    return {"isolation_db": iso, "leak_dbm": level, "rows": rows,
            "reflector": {"range_m": extra, "level_db": rel, "delay_s": tau2, "turns": (tau2 - tau1) * s.carrier_hz.value,
                          "need_pn_alone_db": base, "need_pn_db": base + db(as_built / alone), "need_pn_average_db": base + db(average / alone),
                          "need_pn_min_db": base + db(min(span) / alone), "need_pn_max_db": base + db(max(span) / alone),
                          "rise_closed_db": B.floor_rise_db(level + db(as_built), n0), "rise_sim_db": rise_sim(both),
                          "rise_alone_closed_db": B.floor_rise_db(level + db(alone), n0)}}


# ----------------------------------------------------------------------------- 7. one LO for every row
def _bistatic_pn(sv, bench, field, sim, frames: int | None = None) -> dict:
    """The direct path's phase noise in the bistatic rows: two LOs, each packet turned back by the phase read on the
    direct path over the correlated field.  ``frames``: how many frames the floor is read on (the TRN field's phase
    noise is slow to synthesise, and a floor is the mean of thousands of cells: one frame reads it)."""
    keep, bench.frames = bench.frames, frames or bench.frames
    try:
        return _bistatic_pn_read(sv, bench, field, sim)
    finally:
        bench.frames = keep


def _bistatic_pn_read(sv, bench, field, sim) -> dict:
    sv = sv.bistatic                                              # the exchange's packets and spacing; ``sim`` is built on it
    eirp = R.readings(sv)[0].eirp_dbm
    link = B.link(sv, "bistatic", eirp, field=field)
    direct = T.strong_path_dbm(sv, "bistatic", eirp)
    g, tgt, st = bench.paths("bistatic", link, direct.value)
    near = int(round(g.delay_s * sim.fs))
    lin = bench.read([tgt, st], bench.options("bistatic"), near, sim=sim)
    pn = bench.read([tgt, st], bench.options("bistatic", lo="independent"), near, sim=sim)
    span = (field.windows[-1][0] + len(field.windows[-1][1]) - field.windows[0][0]) / sv.chip_rate_hz.value
    unit = len(field.windows[0][1]) / sv.chip_rate_hz.value           # one correlation window: a complementary unit
    res, whole = B.pn_residual_independent(sv, unit), B.pn_residual_independent(sv, span)
    return {"reference_s": unit, "span_s": span, "residual_dbc": db(res), "rise_whole_field_closed_db": B.floor_rise_db(direct.value + db(whole), link.noise_chip_dbm.value), "rise_closed_db": B.floor_rise_db(direct.value + db(res), link.noise_chip_dbm.value),
            "rise_sim_db": pn["floor_dbm"] - lin["floor_dbm"], "snr_change_sim_db": pn["snr_db"] - lin["snr_db"]}


def same_lo(s, bench) -> dict:
    """The table's LO (one file for every row) and, beside it, what each row stood on until 2026-12-05: the ay rows
    on the TGad evaluation model, row A on fmcw_radar's own ADPLL (its report of the same config on that LO)."""
    sm = dataclasses.replace(s, fe=FE.with_model_lo(s.fe))
    eirp = R.readings(s)[0].eirp_dbm
    rep = {"table": A.report(), "adpll": A.variant("adpll")["report"]}
    a = {k: {"lo_source": r["radar"]["lo_source"], "snr_cell_db": r["detection"]["snr_cell_db"], "lo_rms_rad": r["phase_noise"]["lo_rms_rad"],
             "pn_mean_cell_dbc": r["phase_noise"]["mean_cell_dbc"], "pn_local_cell_dbc": r["phase_noise"]["local_cell_dbc"]} for k, r in rep.items()}
    a["inputs_equal"] = rep["table"]["inputs"] == rep["adpll"]["inputs"]
    iso = s.fe.isolation_db[-1][1].value
    rows = []
    for name, sv in (("the table's: mmw60_trx's x10 LO", s), ("beside: the TGad evaluation model", sm)):
        sim = W.Simulator(sv)
        cost = B.monostatic_cost(sv, eirp, sim.unit_envelope(sv.leak_delay_s.value))
        link = B.link(sv, "monostatic", eirp)
        g, tgt, _ = bench.paths("monostatic", link, 0.0)
        near = int(round(g.delay_s * sim.fs))
        level = cost.conducted_dbm.value - iso
        lin = bench.read([tgt, _leak(sv, level)], bench.options("monostatic"), near, sim=sim)
        pn = bench.read([tgt, _leak(sv, level)], bench.options("monostatic", lo="shared"), near, sim=sim)
        rows.append({"lo": name, "at_1mhz_dbchz": float(sv.fe.pn_dbchz(1e6)), "at_100mhz_dbchz": float(sv.fe.pn_dbchz(1e8)),
                     "residual_dbc": cost.pn_residual_dbc.value, "need_pn_db": cost.need_pn_db.value, "need_db": cost.need_db.value, "binding": cost.binding,
                     "rise_closed_db": B.floor_rise_db(level + cost.pn_residual_dbc.value, link.noise_chip_dbm.value), "rise_sim_db": pn["floor_dbm"] - lin["floor_dbm"],
                     "bistatic": [{"field": fname, **_bistatic_pn(sv, bench, field, W.Simulator(sv.bistatic, field), frames)}
                                  for fname, field, frames in (("L-CEF", sv.field, None), ("TRN field", sv.trn_field, 1))]})
    return {"row_a": a, "isolation_db": iso, "rows": rows}


# ----------------------------------------------------------------------------- 8. the bistatic rows' synchronisation
ESTIMATE = "derived.ay_sc_cfo_residual_hz"        # mmw60_trx's reading of what its ay SC receiver's estimate leaves (mmw60_trx#97)


def cfo_estimate(s, eirp) -> dict:
    """What is left of the two devices' carrier offset once the receiver has estimated it on the direct path's preamble
    and turned it back (``s`` is the bistatic view): mmw60_trx's own reading of its ay single-carrier receiver, taken at
    the direct path's SNR a chip.

    The entry has the estimator alone (white noise, an ideal chain) at six SNRs; between two of them the logarithm of
    the error is taken as linear in dB.  Beside it the first-order form of that estimator (``budget.lag_estimate_rms_hz``),
    on the training field the entry says the estimate is made on (mmw60_trx's own: not the standard's L-STF).  Its
    columns with its preset LO's phase noise are read only to be printed: that LO is a pole-zero model, the table's is
    the x10 LO's file, and what the table's LO does to this estimate is not built (ROADMAP item 9)."""
    direct = T.strong_path_dbm(s, "bistatic", eirp)
    snr = direct.value - B.link(s, "bistatic", eirp).noise_chip_dbm.value
    grid = [float(x) for x in S.raw(ESTIMATE + "#snr_db")]
    if not grid[0] <= snr <= grid[-1]:
        raise ValueError(f"the direct path's SNR a chip ({snr:.2f} dB) is outside what {ESTIMATE} was read on ({grid[0]:g} to {grid[-1]:g} dB)")

    def at(column):
        return float(10.0 ** np.interp(snr, grid, np.log10(S.raw(f"{ESTIMATE}#{column}"))))
    k = int(np.searchsorted(grid, snr, side="right")) - 1
    k = min(k, len(grid) - 2)
    period, repeats = S.num("assumed.ay_preamble#stf_length"), S.num("assumed.ay_preamble#stf_repeats")
    products = period.value * (repeats.value - 2)                    # the first period skipped, the last has no partner
    return {"snr_chip_db": snr, "rms_hz": at("rms_hz"), "p95_hz": at("p95_abs_hz"), "between_db": grid[k: k + 2],
            "between_rms_hz": [S.num(f"{ESTIMATE}#rms_hz@snr_db={grid[k + n]:g}").value for n in (0, 1)],
            "rms_closed_hz": B.lag_estimate_rms_hz(s.chip_rate_hz.value, period.value, products, snr),
            "period_chips": period.value, "products": products, "rms_with_its_lo_hz": at("rms_phase_noise_hz")}


def _sync_rows(s, bench, sim, field, eirp, offsets) -> dict:
    """One field's rows on ``sim``'s packet spacing (``s`` is the bistatic view)."""
    link = B.link(s, "bistatic", eirp, field=field)
    direct = T.strong_path_dbm(s, "bistatic", eirp)
    g, tgt, st = bench.paths("bistatic", link, direct.value)
    near = int(round(g.delay_s * sim.fs))

    def maps(cfo):
        """The map with the target and the direct path, and the direct path's alone: the receiver is linear here and
        the packets' phases are the same draws, so the difference is the target's own."""
        opt = bench.options("bistatic", noise=False, cfo_hz=cfo)
        return sim.frame([tgt, st], opt, 0).rd, sim.frame([st], opt, 0).rd
    both, alone = maps(0.0)
    first = sim.read(sim.frame([tgt, st], bench.options("bistatic", noise=False), 0), near, (0,))
    i, j = first["doppler_index"], first["lag"] - sim.lag_lo
    cell = (slice(i - 1, i + 2), slice(j - 1, j + 2))
    clean = float((np.abs(both - alone)[cell] ** 2).max())
    # the simulator's rounding bound is against the strongest thing in its buffer -- here the direct path, this far
    # over the target the levels below are referred to.  What an exact cancellation leaves sits under it and differs
    # from one processor to the next, so it is reported as the bound (as everywhere else), not as a reading
    floor = sim.rounding_dbc + direct.value - link.p_rx_dbm.value
    rate = tgt.path_rate_mps                                    # the target's own Doppler is in the same sum: the offset adds to it
    rows = [{"cfo_hz": 0.0, "direct_at_target_dbc": max(db(float(abs(alone[i, j]) ** 2) / clean + 1e-300), floor)}]
    for c in offsets:
        both, alone = maps(float(c))
        rows.append({"cfo_hz": float(c), "turns": float(c) * field.chips.size / s.chip_rate_hz.value,
                     "loss_closed_db": B.inpacket_loss_db(s, field, rate) - B.inpacket_loss_db(s, field, rate - float(c) * s.wavelength_m),
                     "loss_sim_db": -db(float((np.abs(both - alone)[cell] ** 2).max()) / clean),
                     "direct_at_target_dbc": max(db(float(abs(alone[i, j]) ** 2) / clean + 1e-300), floor)})
    return {"rows": rows[1:], "direct_clean_dbc": rows[0]["direct_at_target_dbc"], "target_bins": abs(sim.doppler_bin(rate) - int(s.n_packets.value) // 2),
            "direct_over_target_db": direct.value - link.p_rx_dbm.value, "rounding_dbc": floor}


def _sync_sweep(s, bench, sim, field, eirp, left) -> dict:
    """The target's speed swept across the burst's Doppler cells (``sync_target_cells``, and the table's own speed): the
    direct path alone, read at the cell the target's peak is in, against the target's own peak at that speed.

    Two things make the answer, and each has its own closed form beside the simulation.  The direct path stands still
    from packet to packet, so at the target's delay it is in cell 0 and, under the slow-time window, in the cells
    beside it at the window's response (``budget.doppler_response``) and in no other.  The target's peak is read in the
    nearest cell and is lower off its centre by the same response at the fraction of a cell it is off."""
    link = B.link(s, "bistatic", eirp, field=field)
    direct = T.strong_path_dbm(s, "bistatic", eirp)
    g, tgt0, st = bench.paths("bistatic", link, direct.value)
    m = int(s.n_packets.value)
    mid, j0, span = m // 2, int(round(g.delay_s * sim.fs)) - sim.lag_lo, 2 * sim.osr
    per_mps = g.path_rate(1.0) / s.wavelength_m * m * s.interval_s.value        # Doppler cells a m/s along the bisector
    offsets = [0.0] + list(left)
    alone = {c: sim.frame([st], bench.options("bistatic", noise=False, cfo_hz=c), 0).rd for c in offsets}
    floor = sim.rounding_dbc + direct.value - link.p_rx_dbm.value               # as in ``_sync_rows``

    def target(cells):
        """The target's own map at ``cells`` from zero (the receiver is linear: the map with both less the direct
        path's), the cell its peak is in and the peak's power."""
        v = cells / per_mps
        _, tgt, _ = bench.paths("bistatic", link, direct.value, velocity=v)
        own = np.abs(sim.frame([tgt, st], bench.options("bistatic", noise=False), 0).rd - alone[0.0]) ** 2
        i, dj = np.unravel_index(int(np.argmax(own[:, j0 - span: j0 + span + 1])), (m, 2 * span + 1))
        return v, tgt.path_rate_mps, int(i), j0 - span + int(dj), float(own[i, j0 - span + int(dj)])

    ref_cell = float(S.raw(KEY + "#sync_reference_cell"))
    _, ref_rate, _, j_ref, ref = target(ref_cell)
    table_cells = abs(sim.doppler_bin(tgt0.path_rate_mps) - mid)
    rows = []
    for cells in sorted({*(float(c) for c in S.raw(KEY + "#sync_target_cells")), table_cells}):
        v, rate, i, j, peak = target(cells)
        off = cells - round(cells)
        rows.append({"cells": cells, "velocity_mps": v, "read_cell": abs(i - mid), "the_tables": cells == table_cells,
                     "peak_closed_db": db(float(B.doppler_response([off], s.doppler_window, m)[0]))
                     + B.inpacket_loss_db(s, field, rate) - B.inpacket_loss_db(s, field, ref_rate),
                     "peak_sim_db": db(peak / ref),
                     "direct_dbc": [max(db(float(abs(alone[c][i, j]) ** 2) / peak + 1e-300), floor) for c in offsets]})
    # the direct path alone across the cells, at the reference target's delay: cell 0 against that target's peak, the
    # cell beside it against cell 0, and the two after the window's last filled cell against the same peak (what an
    # exact null leaves is the arithmetic's, so it is kept as the rounding bound like every such level)
    clear = next(k for k in range(1, mid) if float(B.doppler_response([float(k)], s.doppler_window, m)[0]) < 1e-20)
    # against the thermal noise of a cell the direct path's level does not go by the target: the budget's noise, under a
    # target on a cell's centre (the table's target on the grid, less what its place between two cells takes off it)
    snr_ref = link.snr_grid_db.value - next(r["peak_closed_db"] for r in rows if r["the_tables"])
    by_cell = []
    for c in offsets:
        p = np.abs(alone[c][:, j_ref]) ** 2
        zero = db(float(p[mid]) / ref + 1e-300)
        filled = [db(float(max(p[mid - k], p[mid + k])) / float(p[mid]) + 1e-300) if zero > floor else None for k in range(1, clear)]
        by_cell.append({"cfo_hz": c, "cell0_dbc": max(zero, floor), "filled_db": filled,
                        "over_noise_db": [zero + x + snr_ref if zero > floor else None for x in [0.0] + [x or 0.0 for x in filled]],
                        "clear_dbc": [max(db(float(max(p[mid - k], p[mid + k])) / ref + 1e-300), floor) for k in (clear, clear + 1)]})
    filled_closed = [db(float(B.doppler_response([float(k)], s.doppler_window, m)[0])) for k in range(1, clear)]
    worst = []
    for n, c in enumerate(offsets):
        per_cell = {}
        for r in rows:
            if r["read_cell"] not in per_cell or r["direct_dbc"][n] > per_cell[r["read_cell"]]["dbc"]:
                per_cell[r["read_cell"]] = {"dbc": r["direct_dbc"][n], "cells": r["cells"], "velocity_mps": r["velocity_mps"]}
        worst.append({"cfo_hz": c, "by_read_cell": per_cell})
    return {"rows": rows, "offsets_hz": offsets, "by_cell": by_cell, "filled_closed_db": filled_closed, "clear_from_cell": clear, "rounding_dbc": floor, "reference_cell": ref_cell,
            "cell_mps": 1.0 / per_mps, "snr_reference_db": snr_ref, "worst": worst}


def bistatic_sync(s, bench) -> dict:
    """What the carrier offset left between the two devices does: to the target (its loss inside a packet, both
    roads), and to the direct path, whose range sidelobes it raises on the zero-Doppler row -- which the target's
    cell is inside the main lobe of on the exchange's short burst, and was not on a burst spread out like row B's."""
    sb = s.bistatic
    eirp = R.readings(sb)[0].eirp_dbm
    estimate = [{"reading": r.name, **cfo_estimate(sb, r.eirp_dbm)} for r in R.readings(sb)]
    # the offsets: what the estimate leaves (its rms, at the reading the section runs on), then the assumed ones beyond it
    offsets = [estimate[0]["rms_hz"]] + [float(c) for c in S.raw(KEY + "#cfo_hz")]
    out = []
    for name, field in (("L-CEF", s.field), ("TRN field", s.trn_field)):
        on = _sync_rows(sb, bench, bench.sim_for(field, "bistatic"), field, eirp, offsets)
        spread = _sync_rows(sb, bench, bench.sim_for(field), field, eirp, offsets)      # the same packets' field, a packet every 100 us
        for r, r0 in zip(on["rows"], spread["rows"]):
            r["direct_at_target_spread_dbc"] = r0["direct_at_target_dbc"]
        out.append({"name": name, **on, "spread": {"target_bins": spread["target_bins"], "direct_clean_dbc": spread["direct_clean_dbc"], "rounding_dbc": spread["rounding_dbc"]},
                    "sweep": _sync_sweep(sb, bench, bench.sim_for(field, "bistatic"), field, eirp, offsets)})
    return {"fields": out, "equivalent_mps_per_hz": s.wavelength_m / 2.0, "estimate": estimate}


def _offset_cfar(s, bench, sim, field, eirp, pfa: Num, estimate: dict) -> dict:
    """The direct path with a carrier offset left on it, as the detector sees it: on the chip-spaced lags the CA-CFAR
    runs on, in the Doppler cells a path that stands still fills (0 and the one each side).

    Three things, each on two roads where there are two.  The level of its sidelobes over a cell's thermal noise,
    lag by lag: ``budget.offset_sidelobes`` and the simulator's frame of the direct path alone.  The false alarms: the
    sidelobes are a steady level, not noise, so the cells they stand in cross the threshold on their own -- the tail of
    a non-central chi-square over a threshold raised by what the training ring holds of them, and the CFAR itself run
    on that frame plus maps of noise drawn as ``table.cfar_check`` draws them.  And what a slow target then needs for
    the table's Pd: the ring's rise alone in closed form, the CFAR on the same maps with the target's own frame added.
    The receiver is linear here and the LO ideal (the maps are sums); what the two LOs' phase noise adds is section 7's."""
    link = B.link(s, "bistatic", eirp, field=field)
    direct = T.strong_path_dbm(s, "bistatic", eirp)
    g, _, st = bench.paths("bistatic", link, direct.value)
    m = int(s.n_packets.value)
    mid = m // 2
    guard, train, clear = (int(s.sim[k]) for k in ("cfar_guard", "cfar_train", "exclude_range_lags"))
    half = guard + train
    chip = slice((-sim.lag_lo) % sim.osr, None, sim.osr)                         # the lags the CFAR runs on
    lags = sim.lags[chip] // sim.osr
    read = (lags >= clear + half) & (lags <= field.zero_sidelobe_chips - half)   # a training ring clear of the path's own spot, and of the zone's end
    own, at = int(np.flatnonzero(lags == 0)[0]), int(np.argmin(np.abs(lags - g.delay_s * s.chip_rate_hz.value)))
    over_noise = link.snr_cell_db.value + direct.value - link.p_rx_dbm.value     # the direct path in its own cell over a cell's thermal noise
    allowed = db(undb(s.desense_allowed_db.value) - 1.0)                         # the level that lifts a cell's floor by what the table allows
    beside = db(float(B.doppler_response([1.0], s.doppler_window, m)[0]))        # the cell each side of zero, against cell 0
    offsets = [0.0] + [float(c) for c in S.raw(KEY + "#sync_cfar_offsets_hz")]
    marks = {estimate["rms_hz"]: "rms", estimate["p95_hz"]: "p95"}            # what the estimate leaves: read beside the sweep, not in it
    alone = {c: sim.frame([st], bench.options("bistatic", noise=False, cfo_hz=c), 0).rd[:, chip] for c in offsets + list(marks)}
    peak = float(abs(alone[0.0][mid, own]) ** 2)

    def closed(c):
        return 20.0 * np.log10(np.abs(B.offset_sidelobes(s, field, c, lags)) + 1e-300) + over_noise

    def simulated(c, row=mid):
        return 10.0 * np.log10(np.abs(alone[c][row]) ** 2 / peak + 1e-300) + over_noise

    levels = []
    for c in offsets + list(marks):
        sm, cl = simulated(c), closed(c)
        k = int(np.flatnonzero(read)[int(np.argmax(sm[read]))])
        loud = read & (sm > sm[k] - 20)                                           # the lags that matter at this offset
        levels.append({"cfo_hz": c, "at_target_db": [float(cl[at]), float(sm[at])], "worst_db": [float(cl[read].max()), float(sm[k])], "worst_lag_chips": int(lags[k]),
                       "mean_db": [db(float(np.mean(B.undb_arr(cl[read])))), db(float(np.mean(B.undb_arr(sm[read]))))],
                       "roads_db": float(np.abs(sm - cl)[loud].max()), "beside_db": float(simulated(c, mid + 1)[k] - sm[k])})

    # the offset at which a cell's floor is up by the allowed amount -- cell 0 or the one beside it, at the lag nearest
    # the table's target or at the worst lag read: the closed form's first crossing, and the simulator run at that offset
    def crossing(where, shift):
        def over(v):
            return float(v[where].max()) + shift - allowed
        hit = next((n for n, c in enumerate(offsets) if over(closed(c)) >= 0.0), None)
        if hit is None:
            return {"hz": None, "sim_over_db": None}
        c = 0.0 if hit == 0 else float(brentq(lambda x: over(closed(x)), offsets[hit - 1], offsets[hit]))
        if c not in alone:
            alone[c] = sim.frame([st], bench.options("bistatic", noise=False, cfo_hz=c), 0).rd[:, chip]
        return {"hz": c, "sim_over_db": over(simulated(c))}

    one = np.zeros(lags.size, dtype=bool)
    one[at] = True
    thresholds = {"cell0": {"at_target": crossing(one, 0.0), "worst": crossing(read, 0.0)}, "beside": {"at_target": crossing(one, beside), "worst": crossing(read, beside)}}

    # ---- the CFAR on it: maps of noise as the ay map makes them, the direct path's frame added in the same units
    key = "jcas60.cfar_monte_carlo"
    n_maps, rng = int(S.num(key + "#maps").value), np.random.default_rng(int(S.num(key + "#seed").value))
    wd, wn = _window(s.doppler_window, m), B.range_cells(s.rolloff.value, s.range_window, lags.size)[0]
    noise = float(np.sum(wd ** 2)) * float(np.sum(wn ** 2))                      # a cell's noise power in the maps' units
    scale = math.sqrt(noise * undb(over_noise) / peak)                            # the simulator's frame in those units
    noise_maps = []
    for _ in range(n_maps):
        x = (rng.standard_normal((m, lags.size)) + 1j * rng.standard_normal((m, lags.size))) / math.sqrt(2.0) * wn[None, :]
        noise_maps.append(np.fft.fftshift(np.fft.fft(np.fft.fft(x, axis=1) * wd[:, None], axis=0), axes=0))
    stats = B.cfar_statistics(s, pfa.value)
    t0 = -math.log(stats["pfa_cell"])                                             # the fixed threshold with this CFAR's false-alarm rate on noise alone
    unit = _cfar.ca_cfar_2d(np.ones((m, lags.size)), guard, train, pfa.value)[0]
    rows_of = {"cell0": [mid], "beside": [mid - 1, mid + 1], "elsewhere": [r for r in range(m) if abs(r - mid) > half + 1]}
    cfar, ring = [], {}
    for c in offsets + list(marks):
        dm = alone[c] * scale
        d = np.abs(dm) ** 2 / noise
        ring[c] = _cfar.ca_cfar_2d(d, guard, train, pfa.value)[0] / unit         # what the training ring holds of the direct path, over the noise
        p_closed = ncx2_sf(2.0 * t0 * (1.0 + ring[c]), 2, np.maximum(2.0 * d, 1e-9))
        hits = np.zeros((m, lags.size))
        for y in noise_maps:
            hits += _cfar.ca_cfar_2d(np.abs(y + dm) ** 2, guard, train, pfa.value)[1]
        rate = hits / n_maps
        row = {"cfo_hz": c}
        for name, rr in rows_of.items():
            row[name] = [float(p_closed[rr][:, read].mean()), float(rate[rr][:, read].mean())]
        k = int(np.flatnonzero(read)[int(np.argmax(d[mid, read]))])               # the lag its sidelobe is highest at (the levels' own worst lag)
        row["worst"] = {"lag_chips": int(lags[k]), **{name: [float(p_closed[rows_of[name]][:, k].mean()), float(rate[rows_of[name]][:, k].mean())] for name in ("cell0", "beside")}}
        row["at_target_closed"] = [float(p_closed[mid, at]), float(p_closed[mid + 1, at])]
        cfar.append(row)

    # ---- a slow target on a cell's centre beside zero: the SNR its own cell needs for the table's Pd
    per_mps = g.path_rate(1.0) / s.wavelength_m * m * s.interval_s.value
    cell = float(S.raw(KEY + "#sync_reference_cell"))
    _, tgt, _ = bench.paths("bistatic", link, direct.value, velocity=cell / per_mps)
    need0 = B.cfar_snr_required(s, pfa).value
    # draws: each noise map read at every place a training window apart from the last (the maps wrap on both axes, as
    # the transforms that made them do), the target's carrier phase against the direct path's any
    step = int(S.num(key + "#target_spacing_cells").value)
    span = np.arange(-half, half + 1)
    places = [(r0, c0) for r0 in range(0, m - m % step, step) for c0 in range(0, lags.size - lags.size % step, step)]
    n_box = np.array([y[np.ix_((r0 + span) % m, (c0 + span) % lags.size)] for y in noise_maps for r0, c0 in places])
    turns = np.exp(2j * np.pi * rng.uniform(size=len(n_box)))[:, None, None]
    ring_cells = _cfarstats.training_mask(guard, train)
    factor = _cfar.threshold_factor(int(ring_cells.sum()), pfa.value)             # ca_cfar_2d's own threshold, on the window around one cell
    slow = []
    for c in offsets + list(marks):
        mine = sim.frame([tgt, st], bench.options("bistatic", noise=False, cfo_hz=c), 0).rd[:, chip] - alone[c]
        i, dj = np.unravel_index(int(np.argmax(np.abs(mine[:, at - guard: at + guard + 1]))), (m, 2 * guard + 1))
        j = at - guard + int(dj)
        box = (slice(i - half, i + half + 1), slice(j - half, j + half + 1))
        t_unit, d_box = mine[box] / abs(mine[i, j]), (alone[c] * scale)[box]

        def pd(snr_db, t_unit=t_unit, d_box=d_box):
            p = np.abs(n_box + d_box + math.sqrt(noise * undb(snr_db)) * turns * t_unit) ** 2
            return float(np.mean(p[:, half, half] > factor * p[:, ring_cells].mean(axis=1)))

        lo, hi = need0 - 6, need0 + 20
        need = None
        if pd(hi) >= s.pd.value:
            a, b = lo, hi
            while b - a > 0.01:
                x = 0.5 * (a + b)
                a, b = (a, x) if pd(x) >= s.pd.value else (x, b)
            need = 0.5 * (a + b)
        level, around = float(np.abs(d_box[half, half]) ** 2 / noise), float(ring[c][i, j])
        top = B.cfar_pd_on_a_steady_level(hi, stats, level, around) >= s.pd.value
        slow.append({"cfo_hz": c, "read_cell": abs(int(i) - mid), "lag_chips": int(lags[j]), "level_db": db(level), "ring_db": db(1.0 + around),
                     "need_db": [float(brentq(lambda x, level=level, around=around: B.cfar_pd_on_a_steady_level(x, stats, level, around) - s.pd.value, lo, hi)) if top else None, need]})
    for r in slow:
        r["loss_db"] = [None if a is None or b is None else a - b for a, b in zip(r["need_db"], slow[0]["need_db"])]
    # ---- the estimate made anew on every packet (what mmw60_trx's entry was read on: its receiver estimates per packet)
    n = len(offsets)
    anew = _anew(s, bench, sim, field, st, estimate["rms_hz"], lags, chip, read, at, peak, over_noise, wd,
                 {"guard": guard, "train": train, "pfa": pfa.value, "t0": t0, "unit": unit, "rows_of": rows_of})
    for rows in (levels, cfar, slow):
        for r, which in zip(rows[n:], marks.values()):
            r["which"] = which
    return {"read_lags_chips": [int(lags[read][0]), int(lags[read][-1])], "target_lag_chips": int(lags[at]), "direct_over_noise_db": over_noise, "allowed_db": allowed,
            "beside_closed_db": beside, "levels": levels[:n], "thresholds_hz": thresholds,
            "cfar": {"pfa": pfa.value, "pfa_cell_closed": stats["pfa_cell"], "maps": n_maps, "guard": guard, "train": train,
                     "cells": {k: len(v) * int(read.sum()) * n_maps for k, v in rows_of.items()}, "rows": cfar[:n]},
            "slow": {"cell": cell, "velocity_mps": cell / per_mps, "need_table_db": need0, "pd": s.pd.value, "draws": len(n_box), "rows": slow[:n]},
            "at_estimate": {"levels": levels[n:], "cfar": cfar[n:], "slow": slow[n:], "every_packet_anew": anew}}


def _anew(s, bench, sim, field, st, rms_hz, lags, chip, read, at, peak, over_noise, wd, cf) -> dict:
    """The estimate made anew on every packet: the residual differs from one packet to the next (independent, Gaussian,
    of the estimate's rms), so what it adds to the direct path's sidelobes is not steady and does not stay in the three
    slow cells.  Each packet is turned back by the phase of its own peak, as the bistatic rows do.  What is the same in
    every packet (the mean) stays in cell 0 and beside it; the rest is spread by the slow-time window over every
    Doppler cell alike, ``spread_db`` under its variance.

    Two roads for the level in each kind of cell: ``budget.anew_sidelobes`` and the simulator, the direct path alone,
    every packet of a frame with its own draw (``Options.cfo_packets_hz``), the cells' power averaged over
    ``sync_anew_frames`` frames.  The false alarms are a closed form only: the spread part is Gaussian beside the
    thermal noise (a sum over the packets of Gaussian draws, to first order in them), so it lifts a cell's floor; the
    steady part is section 15's steady level.  What that changes is below what the maps can count (said in the text)."""
    m = int(s.n_packets.value)
    mid = m // 2
    key = "jcas60.cfar_monte_carlo"
    frames = int(S.raw(KEY + "#sync_anew_frames"))
    spread = float(np.sum(wd ** 2)) / float(np.sum(wd)) ** 2
    beside = float(B.doppler_response([1.0], s.doppler_window, m)[0])
    mean2, var = B.anew_sidelobes(s, field, rms_hz, lags)
    d0 = undb(over_noise)
    rows = {"cell0": [mid], "beside": [mid - 1, mid + 1], "elsewhere": [r for r in range(m) if abs(r - mid) > 1]}
    closed = {"cell0": d0 * (mean2 + var * spread), "beside": d0 * (mean2 * beside + var * spread), "elsewhere": d0 * var * spread}
    power = np.zeros((m, lags.size))
    for k in range(frames):
        draw = np.random.default_rng([int(S.num(key + "#seed").value), k]).standard_normal(m) * rms_hz
        power += np.abs(sim.frame([st], bench.options("bistatic", noise=False, cfo_packets_hz=tuple(float(x) for x in draw)), k).rd[:, chip]) ** 2
    power *= d0 / (peak * frames)
    simulated = {name: power[rr].mean(axis=0) for name, rr in rows.items()}
    k = int(np.flatnonzero(read)[int(np.argmax(closed["elsewhere"][read]))])     # the lag the spread part is highest at
    loud = read & (closed["elsewhere"] > closed["elsewhere"][k] / 10.0)
    out = {"frames": frames, "spread_db": db(spread), "worst_lag_chips": int(lags[k]), "target_lag_chips": int(lags[at]), "rms_hz": rms_hz}
    for name in rows:
        c, v = closed[name], simulated[name]
        out[name] = {"worst_db": [db(float(c[k])), db(float(v[k]))], "at_target_db": [db(float(c[at])), db(float(v[at]))],
                     "mean_db": [db(float(c[read].mean())), db(float(v[read].mean()))]}
    out["elsewhere"]["roads_db"] = float(np.abs(10.0 * np.log10(simulated["elsewhere"][loud] / closed["elsewhere"][loud])).max())
    out["elsewhere"]["cells_averaged"] = frames * len(rows["elsewhere"])
    # the step this replaces (2026-12-12's first reading): the sidelobe's change with the offset, to first order, without the turn back by the peak
    first = d0 * spread * np.abs(B.offset_sidelobes(s, field, rms_hz, lags) - B.offset_sidelobes(s, field, 0.0, lags))[read] ** 2
    out["first_order_db"] = {"worst": db(float(first.max())), "mean": db(float(first.mean()))}
    out["rise_db"] = {"worst": db(1.0 + float(closed["elsewhere"][k])), "at_target": db(1.0 + float(closed["elsewhere"][at])), "mean": db(1.0 + float(closed["elsewhere"][read].mean()))}
    # ---- false alarms a cell, closed form only: the steady part over a floor (and a threshold) the spread part lifts
    steady = np.zeros((m, lags.size))
    steady[mid] = d0 * mean2
    steady[[mid - 1, mid + 1]] = d0 * mean2 * beside
    floor = np.tile(d0 * var * spread, (m, 1))
    ring = _cfar.ca_cfar_2d(steady + floor, cf["guard"], cf["train"], cf["pfa"])[0] / cf["unit"]
    p = ncx2_sf(2.0 * cf["t0"] * (1.0 + ring) / (1.0 + floor), 2, np.maximum(2.0 * steady / (1.0 + floor), 1e-9))
    far = cf["rows_of"]["elsewhere"]                                               # a training ring off zero Doppler, as the sweep's rows read it
    out["false_alarms"] = {"cell0": float(p[mid, read].mean()), "beside": float(p[[mid - 1, mid + 1]][:, read].mean()), "elsewhere": float(p[far][:, read].mean()),
                           "elsewhere_worst": float(p[far][:, k].mean()), "cells_at_worst_lag": len(far) * int(S.num(key + "#maps").value)}
    return out


def offset_cfar(s, bench) -> dict:
    """Row C's direct path with a residual carrier offset, under the table's own CA-CFAR, the offset swept
    (``sync_cfar_offsets_hz``): what stands in the slow cells, what it does to the false alarms there, and what a slow
    target then needs."""
    sb = s.bistatic
    eirp = R.readings(sb)[0].eirp_dbm
    pfa = A.rep("detection.pfa", "assumed")
    estimate = cfo_estimate(sb, eirp)
    return {"estimate": estimate,
            "fields": [{"name": name, **_offset_cfar(sb, bench, bench.sim_for(field, "bistatic"), field, eirp, pfa, estimate)} for name, field in (("L-CEF", s.field), ("TRN field", s.trn_field))]}


# ----------------------------------------------------------------------------- 9. a range window
def range_window(s, bench) -> dict:
    """The table's range window -- row A's, by name -- against the pulse alone (or, were the table's none, against
    row A's): the response on both roads, what the window costs at the peak and on the lag grid."""
    name = A.get("radar.range_window")
    mine = s.range_window
    other = "rect" if mine != "rect" else name
    marks = [float(x) for x in S.raw(KEY + "#mask_offsets_chips")]
    offsets = T.response_offsets()
    eirp = R.readings(s)[0].eirp_dbm
    link = B.link(s, "monostatic", eirp)
    g, tgt, _ = bench.paths("monostatic", link, 0.0)
    off_grid = abs(g.delay_s * s.chip_rate_hz.value * s.adc_osr.value - round(g.delay_s * s.chip_rate_hz.value * s.adc_osr.value)) / s.adc_osr.value
    straddle = lambda w: -db(float(B.range_response(off_grid, s.rolloff.value, w)[0]))      # noqa: E731  what the lag grid takes off this target's peak
    sims = {mine: bench.sim, other: W.Simulator(s, range_window=other)}
    snr = {w: bench.read([tgt], bench.options("monostatic"), int(round(g.delay_s * sim.fs)), strong=(), sim=sim)["snr_db"] for w, sim in sims.items()}
    cases = []
    for w, sim in sims.items():
        closed, got = B.range_response(offsets, s.rolloff.value, w), T.response_sim(s, sim, offsets)
        masks = [{"offset_chips": m, "closed_db": db(float(closed[np.abs(offsets - m) <= 0.5].max())), "sim_db": db(float(got[np.abs(offsets - m) <= 0.5].max()))}
                 for m in marks]
        cases.append({"window": "none" if w == "rect" else w, "the_tables": w == mine, "closed": T.response_shape(offsets, closed), "sim": T.response_shape(offsets, got),
                      "loss_closed_db": B.range_window_loss_db(s.rolloff.value, w), "straddle_db": straddle(w),
                      "loss_grid_closed_db": B.range_window_loss_db(s.rolloff.value, w) + straddle(w) - straddle("rect"), "loss_sim_db": snr["rect"] - snr[w], "masks": masks})
    return {"window": name, "the_tables": "none" if mine == "rect" else mine, "cases": cases, "chip_m": s.chip_m, "off_grid_chips": off_grid,
            "row_a_width_m": A.get("radar.range_res_m"), "row_a_sidelobe_db": A.get("radar.window_sidelobe_db")}


# ----------------------------------------------------------------------------- 10. a second target, a static reflector
def second_target(s, bench) -> dict:
    sim = bench.sim
    eirp = R.readings(s)[0].eirp_dbm
    link = B.link(s, "monostatic", eirp)
    g, tgt, _ = bench.paths("monostatic", link, 0.0)
    m = int(s.n_packets.value)
    chips = round(g.delay_s * s.chip_rate_hz.value)
    j = chips * sim.osr - sim.lag_lo
    bins = [int(b) for b in S.raw(KEY + "#doppler_offsets_bins")]
    floor = sim.rounding_dbc

    def doppler_row(v):
        """The map's row through a noise-free target on a chip at velocity ``v``, normalised to its strongest cell."""
        p = sim.frame([W.Path(0.0, chips / s.chip_rate_hz.value, 2.0 * v)], W.Options(noise=False)).power[:, j]
        return p / p.max(), int(np.argmax(p))
    out = {"doppler": []}
    dv = s.wavelength_m / (2.0 * m * s.interval_s.value)                      # one Doppler bin, in m/s
    for label, v in (("static", 0.0), ("moving", s.velocity_mps.value)):
        row, i0 = doppler_row(v)
        frac = v / dv - round(v / dv)                                         # how far off its bin's centre the target sits
        k = np.arange(m) - i0
        k = (k + m // 2) % m - m // 2                                         # circular offset from the peak's bin
        rows = []
        for b in bins:
            far = np.abs(k) >= b
            # the target's Doppler is -2v/lambda (receding): bin offsets from its true place are k + frac
            closed = float(B.doppler_response(k[far] + frac, s.doppler_window, m).max())
            rows.append({"beyond_bins": b, "closed_db": max(db(closed + 1e-40), floor), "sim_db": max(db(float(row[far].max()) + 1e-40), floor)})
        out["doppler"].append({"what": label, "velocity_mps": v, "off_bin": frac, "rows": rows})
    # a static reflector far stronger than the target: what its phase noise puts on the floor (shared LO)
    over, rng_m = S.num(KEY + "#clutter_over_target_db").value, S.num(KEY + "#clutter_range_m").value
    gc = B.geometry(s, "monostatic", rng_m)
    level = link.p_rx_dbm.value + over
    clutter = W.Path(level, gc.delay_s, 0.0, "reflector")
    near = int(round(g.delay_s * sim.fs))

    def beside(path):
        """A static path beside the target: its SNR with an ideal LO, and how far the shared LO's phase noise on that
        path lifts the floor -- closed form and simulated.  The simulated figure is one floor reading less another;
        the same two readings without the path (``rise_sim_alone_db``) say how fine it reads."""
        strong = (int(round(path.delay_s * sim.fs)),)
        lin = bench.read([tgt, path], bench.options("monostatic"), near, strong=strong)
        pn = bench.read([tgt, path], bench.options("monostatic", lo="shared"), near, strong=strong)
        alone = bench.read([tgt], bench.options("monostatic", lo="shared"), near, strong=strong)["floor_dbm"] - bench.read([tgt], bench.options("monostatic"), near, strong=strong)["floor_dbm"]
        res = B.pn_residual_shared(s, path.delay_s)
        return {"level_dbm": path.power_dbm, "residual_dbc": db(res), "rise_closed_db": B.floor_rise_db(path.power_dbm + db(res), link.noise_chip_dbm.value),
                "rise_sim_db": pn["floor_dbm"] - lin["floor_dbm"], "rise_sim_alone_db": alone, "snr_linear_db": lin["snr_db"]}
    out["clutter"] = {"over_target_db": over, "range_m": rng_m, **beside(clutter), "snr_alone_db": bench.read([tgt], bench.options("monostatic"), near, strong=())["snr_db"]}
    # what a smooth wall facing the radar gives instead (the mirror image's echo; jcas60.multipath)
    from . import multipath                       # here, not at the top: multipath reads arrays, and arrays reads this module
    out["clutter"]["mirror_there_db"] = multipath.facing_walls(s, rng_m)[-1]["over_target_db"]
    out["walls"] = [{"label": f["label"], "distance_m": f["distance_m"], "over_target_db": f["over_target_db"], "as_rcs_dbsm": f["as_rcs_dbsm"],
                     **beside(W.Path(f["level_dbm"], f["delay_s"], 0.0, "reflector"))} for f in multipath.facing_walls(s)]
    out["bin_mps"] = dv
    return out


# ----------------------------------------------------------------------------- 11. a waveform made for sensing
def _psd_10mhz(s, chips, width_hz) -> np.ndarray:
    """The chips' power spectrum averaged over ``width_hz`` (a running mean around each frequency), on a fine grid."""
    n = 1 << int(math.ceil(math.log2(chips.size))) + 1
    p = np.abs(np.fft.fft(chips, n)) ** 2
    m = max(1, int(round(width_hz / (s.chip_rate_hz.value / n))))
    c = np.cumsum(np.concatenate([p[-m:], p, p[:m]]))
    return (c[2 * m:] - c[:-2 * m])[: n] / (2 * m)


def designed_waveform(s, bench) -> dict:
    std, new = s.trn_field, F.designed(int(s.trn_field.chips.size))
    n = int(S.num("edmg.trn_field#trn_bl@trn_seq_length=normal").value)          # the designed waveform's blocks: Ga128 / Gb128
    eirp = R.readings(s)[0].eirp_dbm
    items = list(S.raw("jcas60.sensing_waveform#pattern"))
    kinds = [x.strip("+-") for x in items]
    run = max(sum(1 for _ in g) for g in (list(v) for _, v in __import__("itertools").groupby(kinds * 2)))
    width = S.num("ieee80211bf.dmg_monostatic_ppdu#trn_waveform_psd_average_hz").value
    ratio = db(1.0) + 10.0 * np.log10(_psd_10mhz(s, new.chips, width) / _psd_10mhz(s, std.chips, width))
    conditions = {"length_chips": (int(new.chips.size), int(std.chips.size)), "modulus_max_error": float(np.abs(np.abs(new.chips) - 1.0).max()),
                  "consecutive_same_sequence": (run, int(S.num("ieee80211bf.dmg_monostatic_ppdu#max_consecutive_ga128").value)),
                  "psd_average_hz": width, "psd_excess_max_db": float(ratio.max()), "psd_excess_min_db": float(ratio.min()),
                  "psd_total_db": db(float(np.sum(np.abs(new.chips) ** 2) / np.sum(np.abs(std.chips) ** 2)))}
    sim = W.Simulator(s, new)
    req = B.cfar_snr_required(s, A.rep("detection.pfa", "assumed"))
    rows = []
    for name, field, fsim in ((f"the table's subfield (TRN_BL {s.trn_bl.value:g}), blocks 2-5", std, bench.sim_trn), ("designed, every block", new, sim)):
        link = B.link(s, "monostatic", eirp, field=field)
        g, tgt, _ = bench.paths("monostatic", link, 0.0)
        strong = T.strong_path_dbm(s, "monostatic", eirp, s.fe.isolation_db[-1][1])
        got = bench.read([tgt, _leak(s, strong.value)], bench.options("monostatic"), int(round(g.delay_s * fsim.fs)), sim=fsim)
        golay = T.golay_under_doppler(s, bench, (0.0, s.velocity_mps.value), fsim, field.chips.size)
        rows.append({"name": name, "correlated_chips": field.n_correlated, "clean_chips": field.zero_sidelobe_chips, "clean_m": field.zero_sidelobe_chips * s.chip_m,
                     "snr_cell_db": link.snr_cell_db.value, "snr_grid_db": link.snr_grid_db.value, "snr_sim_db": got["snr_db"],
                     "range_snr_m": B.detection_range_m(s, "monostatic", eirp, req, field).value,
                     "sidelobe_rest_dbc": golay[0][1], "sidelobe_moving_dbc": golay[1][1],
                     "inpacket_loss_db": -B.inpacket_loss_db(s, field, 2.0 * s.wavelength_m / (4.0 * s.interval_s.value))})
    margin = int(S.num(KEY + "#floor_margin_chips").value)
    delays = [int(d) for d in S.raw(KEY + "#beyond_delays_chips")]
    far = new.zero_sidelobe_chips - margin
    prof = _chip_profile(s, new, max(delays) + new.zero_sidelobe_chips + n * len(items))
    beyond = _beyond_rows(s, prof, sim, delays, far)
    k = np.arange(-(prof.size - 1), 1)
    chips = _chip_profile(s, new, prof.size - 1, bare=True)       # the sequences' own: the window's skirts are section 9's
    zones = [{"from_chips": a, "to_chips": b, "level": max(float(chips[(k <= -a) & (k >= -b)].max()), undb(sim.rounding_dbc))}
             for a, b in ((1, new.zero_sidelobe_chips), (new.zero_sidelobe_chips + 1, n * (len(items) - 2)), (n * len(items), n * len(items)))]
    bl, sub = int(s.trn_bl.value), len(S.raw("edmg.trn_field#basic_subfield")) * int(s.trn_bl.value)
    ghost = _ghost(_chip_profile(s, std, 2 * bl + std.zero_sidelobe_chips), 2 * bl, std.zero_sidelobe_chips - margin)[0]
    return {"pattern": items, "guard_blocks": int(S.num("jcas60.sensing_waveform#guard_blocks").value), "period_chips": n * len(items),
            "table": {"trn_bl": bl, "ghost_delay_chips": 2 * bl, "ghost_level": ghost, "fold_chips": sub},
            "conditions": conditions, "rows": rows, "beyond": beyond, "read_to_chips": far, "zones": zones, "gain_db": db(new.n_correlated / std.n_correlated)}


# ----------------------------------------------------------------------------- 12. the limiter's knee from measured curves
CURVES = (("rx60.amp_spasaro2024_compression", "gt_db", "an amplifier"), ("rx60.rx_moody2023_compression", "conversion_gain_db", "a receiver"))
CHIP2 = "rx60.radar_bgt60tr13c"
BI = "ieee80211bf.dmg_bistatic_ppdu"


def _rapp_gain_db(pin_dbm, ip1db_dbm: float, p: float) -> np.ndarray:
    """The Rapp limiter's gain [dB] at each input power, its input 1 dB point at ``ip1db_dbm`` (fmcw_radar's ``rapp``)."""
    a = np.sqrt(10.0 ** (np.atleast_1d(np.asarray(pin_dbm, dtype=float)) / 10.0))
    return 20.0 * np.log10(np.abs(rapp(a, math.sqrt(undb(ip1db_dbm)), p)) / a)


def _fit_knee(pin, gain, ip1db: float, free_p1db: bool) -> dict:
    """Least squares of the Rapp gain curve on every point read off the figure: the knee ``p`` and the small-signal
    gain, with the input 1 dB point the paper's own figure, or (``free_p1db``) fitted as well."""
    tight = {"xatol": 1e-10}

    def left(p, p1):
        r = gain - _rapp_gain_db(pin, p1, p)
        return r - float(np.mean(r)), float(np.mean(r))

    def cost(p, p1):
        return float(np.sum(left(p, p1)[0] ** 2))

    def best_p1(p):
        return minimize_scalar(lambda p1: cost(p, p1), bounds=(ip1db - 3.0, ip1db + 3.0), method="bounded", options=tight)
    if free_p1db:
        p = float(minimize_scalar(lambda q: best_p1(q).fun, bounds=(0.3, 8.0), method="bounded", options=tight).x)
        p1 = float(best_p1(p).x)
    else:
        p = float(minimize_scalar(lambda q: cost(q, ip1db), bounds=(0.3, 8.0), method="bounded", options=tight).x)
        p1 = ip1db
    r, g0 = left(p, p1)
    return {"p": p, "ip1db_dbm": p1, "small_signal_gain_db": g0, "rms_db": float(np.sqrt(np.mean(r ** 2))), "worst_db": float(np.abs(r).max())}


def measured_knee(s, bench) -> dict:
    """The knee had no source.  Two measured 60 GHz compression curves (spec_sources#59;
    read off the papers' figures) fitted with the same Rapp model, and what each fitted knee makes of the comparison
    table's compression criterion and of the ghost.  Only the shape is taken from them: the 1 dB point stays the
    radar chip's.  The table's own knee is the receiver curve's since fmcw_radar 0.2.36 reads it too (law 2: rows A
    and B on one number); the placeholder both had before, p = 2, stays as a row to compare with."""
    over = S.num(KEY + "#knee_point_over_p1db_db").value
    rate = int(S.num(KEY + "#knee_rate").value)
    p1 = s.fe.p1db_inband_dbm.value
    span, step = float(s.sim["compression_span_db"]), float(s.sim["compression_step_db"])
    levels = p1 + np.arange(-span, span + step / 2, step)
    eirp = R.readings(s)[0].eirp_dbm
    cost = B.monostatic_cost(s, eirp, bench.sim.unit_envelope(s.leak_delay_s.value))
    rows = []
    for key, column, what in CURVES:
        pin, gain = np.asarray(S.raw(f"{key}#pin_dbm"), dtype=float), np.asarray(S.raw(f"{key}#{column}"), dtype=float)
        ip1db = S.num(f"{key}#ip1db_dbm").value
        fixed, free = _fit_knee(pin, gain, ip1db, False), _fit_knee(pin, gain, ip1db, True)
        # the other road: one point, the compression read 3 dB above the 1 dB point (how spec_sources compared them)
        at = float(gain[0] - np.interp(ip1db + over, pin, gain))
        one = brentq(lambda p: -_rapp_gain_db(ip1db + over, ip1db, p)[0] - at, 0.3, 8.0)
        roads = _limiter_roads(s, bench, rate, fixed["p"], levels)
        needs = {"in-band compression": roads["need_closed_db"], "ADC quantisation": cost.need_adc_db.value, "LO phase noise on the leakage": cost.need_pn_db.value}
        rows.append({"key": key, "what": what, "points": int(pin.size), "ip1db_dbm": ip1db, "fixed": fixed, "free": free,
                     "compression_over_db": at, "p_one_point": float(one), "roads": roads,
                     "binding": max(needs, key=needs.get), "need_db": max(needs.values())})
    def own(sg, c):
        return {"p": sg.rx_rapp_p.value, "ref": sg.rx_rapp_p.ref, "need_compression_db": c.need_compression_db.value, "need_pn_db": c.need_pn_db.value,
                "need_adc_db": c.need_adc_db.value, "need_db": c.need_db.value, "binding": c.binding,
                "compression_over_db": float(-_rapp_gain_db(over, 0.0, sg.rx_rapp_p.value)[0])}
    former = dataclasses.replace(s, rx_rapp_p=S.num("jcas60.rx_rapp_p#placeholder"))
    iso = S.num(CHIP2 + "#tx_rx_isolation_db_typ")
    return {"rows": rows, "table": own(s, cost), "placeholder": own(former, B.monostatic_cost(former, eirp, bench.sim.unit_envelope(s.leak_delay_s.value))),
            "over_db": over, "rate": rate, "isolation_best_db": s.fe.isolation_db[-1][1].value,
            "chip2": {"isolation_db": iso.value, "p1db_typ_dbm": S.num(CHIP2 + "#rx_p1db_dbm_typ").value, "spare_db": iso.value - cost.need_db.value}}


# ----------------------------------------------------------------------------- 13. the TRN subfield's sequence length
def _no_signed_zero(x: float, digits: int = 1) -> float:
    """A reading that is 0 dB to within floating point (the target's own peak, ~1e-13 dB either side) prints as 0.0 on
    every platform: rounded first, then -0.0 + 0.0 is +0.0.  Readings that round to a real -0.0 elsewhere are left alone."""
    return round(float(x), digits) + 0.0


def trn_lengths(s, bench) -> dict:
    """The table's TRN field beside the other sequence length (``jcas60.trn_sensing#beside``): TRN_SEQ_LENGTH long
    makes every block a Golay sequence of 256 chips (spec_sources#59 brought the pair) and half as many units keep
    the field's length, so the air time and the correlated chips are the same either way.  What differs is the clean
    zone, where a target past it shows, and how long one correlation window is."""
    blocks = tuple(int(b) for b in S.raw("jcas60.trn_sensing#correlated_blocks"))
    beside = S.raw("jcas60.trn_sensing#beside")
    units_b, seq_b = int(beside["units"]), str(beside["seq_length"])
    n_tab, n_b = int(s.trn_bl.value), int(S.num(f"edmg.trn_field#trn_bl@trn_seq_length={seq_b}").value)
    if units_b * n_b != s.trn_units.value * n_tab:
        raise ValueError("jcas60.trn_sensing#beside is not a field of the table's length")
    std, new = s.trn_field, F.trn(units_b, blocks, seq_b)
    long_buf = dataclasses.replace(s, sim={**s.sim, "buffer_chips": int(S.num(KEY + "#beyond_buffer_chips").value)})
    sim = W.Simulator(long_buf, new)
    eirp = R.readings(s)[0].eirp_dbm
    req = B.cfar_snr_required(s, A.rep("detection.pfa", "assumed"))
    n_long = max(n_tab, n_b)
    ga, gb = F.tabulated(f"ga{n_long}"), F.tabulated(f"gb{n_long}")
    ra, rb = F.from_recursion(n_long)
    acf = np.correlate(ga, ga, "full") + np.correlate(gb, gb, "full")
    rows = []
    for name, field, fsim in ((f"the table: TRN_BL = {n_tab}, {s.trn_units.value:g} units", std, bench.sim_trn), (f"beside: TRN_BL = {n_b}, {units_b:g} units", new, sim)):
        link = B.link(s, "monostatic", eirp, field=field)
        g, tgt, _ = bench.paths("monostatic", link, 0.0)
        strong = T.strong_path_dbm(s, "monostatic", eirp, s.fe.isolation_db[-1][1])
        got = bench.read([tgt, _leak(s, strong.value)], bench.options("monostatic"), int(round(g.delay_s * fsim.fs)), sim=fsim)
        golay = T.golay_under_doppler(s, bench, (0.0, s.velocity_mps.value), fsim, field.chips.size)
        rows.append({"name": name, "trn_bl": field.zero_sidelobe_chips, "field_chips": int(field.chips.size), "correlated_chips": field.n_correlated,
                     "clean_chips": field.zero_sidelobe_chips, "window_chips": len(field.windows[0][1]),
                     "clean_m": field.zero_sidelobe_chips * s.chip_m, "snr_cell_db": link.snr_cell_db.value, "snr_grid_db": link.snr_grid_db.value,
                     "snr_sim_db": got["snr_db"], "range_snr_m": B.detection_range_m(s, "monostatic", eirp, req, field).value,
                     "sidelobe_rest_dbc": golay[0][1], "sidelobe_moving_dbc": golay[1][1]})
    margin = int(S.num(KEY + "#floor_margin_chips").value)
    delays = _beyond_delays(new)
    far = new.zero_sidelobe_chips - margin
    prof = _chip_profile(s, new, max(delays) + new.zero_sidelobe_chips)
    worst = max(((_ghost(prof, d, far)[0], d) for d in range(new.zero_sidelobe_chips + 1, max(delays) + 1)))
    return {"rows": rows, "beside_units": units_b, "beside_trn_bl": n_b, "beyond": _beyond_rows(s, prof, sim, delays, far), "read_to_chips": far,
            "worst_level": worst[0], "worst_delay_chips": worst[1], "subfield_chips": len(S.raw("edmg.trn_field#basic_subfield")) * n_b,
            "pair": {"length": n_long, "recursion_equals_table": bool(np.array_equal(ra, ga) and np.array_equal(rb, gb)),
                     "acf_peak": float(acf[n_long - 1]), "acf_worst_sidelobe": float(np.abs(np.delete(acf, n_long - 1)).max())}}


# ----------------------------------------------------------------------------- 14. the bistatic exchange as the entry has it
def _data_ahead(s, bench) -> dict:
    """Does the BRP frame's data field, which stands right ahead of the TRN field, reach a correlation window?  One
    packet, no noise, one path of unit level: the correlator's output with the data field ahead less the output
    without it, over the lags the map is read on, against the path's peak."""
    rng = np.random.default_rng(int(s.sim["seed"]))
    blocks = int(s.bi_exchange.data_chips.value - S.num("dmg.phy_params#sc_gi_chips").value) // int(S.num("dmg.phy_params#sc_block_chips").value)
    # the table's simulator (the field alone) against one whose buffer also holds the data field; both put the chips at
    # the same power, so the difference is the data field and what the longer buffer does to the pulse (rounding)
    bare, full = bench.sim_for(s.trn_field, "bistatic"), W.Simulator(s, F.behind_data(s.trn_field, blocks, rng))
    read = (bare.lags >= 0) & (bare.lags <= (s.trn_field.zero_sidelobe_chips - int(s.sim["exclude_range_lags"])) * bare.osr)
    opt = W.Options(noise=False, n_packets=1)
    peak, rows = None, []
    for d in S.raw("jcas60.bistatic_exchange#data_check_delays_chips"):
        path = [W.Path(0.0, int(d) / s.chip_rate_hz.value, 0.0)]
        c0, c1 = bare.frame(path, opt).cir[0], full.frame(path, opt).cir[0]
        peak = float(np.abs(c0).max()) if peak is None else peak     # the first delay is inside the window: its peak is the reference
        rows.append({"delay_chips": int(d), "inside": bool(int(d) <= s.trn_field.zero_sidelobe_chips),
                     "added_dbc": db(float(np.abs(c1 - c0)[read].max() / peak) ** 2 + 1e-300),
                     "bare_dbc": db(float(np.abs(c0)[read].max() / peak) ** 2 + 1e-300), "with_data_dbc": db(float(np.abs(c1)[read].max() / peak) ** 2 + 1e-300)})
    return {"blocks": blocks, "data_chips": int(full.field.n0), "guard_chips": int(s.trn_field.windows[0][0]), "rows": rows}


def bistatic_exchange(s, bench) -> dict:
    """Row C is laid on the entry's measurement exchange (spec_sources#59; ``jcas60.bistatic_exchange``): BRP frames,
    whose SC packet carries at least 18 SC blocks of data, SIFS between the frames of one station, a frame back from
    the other after at most BRPIFS -- one exchange a frame.  Beside it, by arithmetic on the packet lengths: one
    exchange a packet, and the one-way burst the table had before.  Then two things the exchange brings: the data
    field ahead of the TRN field (waveform simulation), and the frame that comes back (a link budget)."""
    sb, x = s.bistatic, s.bistatic.bi_exchange
    rc, n, frames = s.chip_rate_hz.value, int(s.n_packets.value), s.frames_per_s.value
    sifs, brpifs = s.sifs_s.value, x.reply_after_s.value
    sound, reply = sb.packet_seconds(sb.trn_field).value, sb.packet_s.value
    comm, radar = R.readings(sb, sb.trn_field)
    scale = s.wavelength_m / B.geometry(s, "bistatic").cos_half_beta  # along the bisector, as the table's rows have it

    def doppler(pri):
        return {"interval_s": pri, "velocity_max_mps": scale / (4.0 * pri), "velocity_res_mps": scale / (2.0 * n * pri),
                "target_bins": s.velocity_mps.value / (scale / (2.0 * n * pri))}
    # the table's: one exchange a frame -- the packets back to back at SIFS, one frame back after BRPIFS (at most) or SIFS (at least)
    whole = R.exchange_seconds(sb).value
    a = {"frame_s": whole, "air": R.air_time(sb, comm, sb.trn_field).fraction.value, "air_min": (whole - brpifs + sifs) * frames, **doppler(sb.interval_s.value)}
    # beside it: one exchange a packet, at the monostatic rows' packet interval -- sounding, BRPIFS, the frame back
    each = sound + brpifs + reply
    b = {"exchange_s": each, "fits_the_interval": bool(each + sifs <= s.interval_s.value), "air": each * n * frames,
         "air_emitted": (sound + reply) * n * frames, **doppler(s.interval_s.value)}
    # and what the table had before: the monostatic rows' packets sent one way (no data field, nothing back)
    was = {"air": R.air_time(s, R.readings(s)[0], s.trn_field).fraction.value, "air_l_cef": R.air_time(s, R.readings(s)[0]).fraction.value,
           "packet_s": s.packet_seconds(s.trn_field).value, **doppler(s.interval_s.value)}
    # the frame that comes back crosses the baseline the direct path crosses, the other way: the same level
    need = S.num(f"dmg.rx_sensitivity_dbm#dbm@mcs={S.raw('jcas60.bistatic_exchange#reply_mcs')}")
    back = [{"reading": r.name, "level_dbm": T.strong_path_dbm(sb, "bistatic", r.eirp_dbm).value,
             "margin_db": T.strong_path_dbm(sb, "bistatic", r.eirp_dbm).value - need.value} for r in (comm, radar)]
    body = S.raw(BI + "#body_octets")
    return {"layout": x.layout, "data_blocks": int(S.num(BI + "#min_data_sc_blocks").value), "data_chips": x.data_chips.value, "data_s": x.data_chips.value / rc,
            "sounding_s": sound, "reply_s": reply, "sifs_s": sifs, "brpifs_s": brpifs, "one_exchange_a_frame": a, "one_exchange_a_packet": b, "one_way": was,
            "table": doppler(sb.interval_s.value), "body_octets": int(sum(body.values())), "frame_type": str(S.raw(BI + "#frame_type")),
            "data_ahead": _data_ahead(sb, bench), "reply": {"mcs": S.raw("jcas60.bistatic_exchange#reply_mcs"), "sensitivity_dbm": need.value, "readings": back}}


# ----------------------------------------------------------------------------- 16. the TRN row on bonded channels
BOND = "jcas60.bonding"


def _half_power_width(x: np.ndarray, p: np.ndarray) -> float:
    """Full width at half the peak of the curve ``p(x)`` (power) sampled finely: linear between the samples."""
    k = int(np.argmax(p))
    half = p[k] / 2.0
    lo = k
    while p[lo] > half:
        lo -= 1
    hi = k
    while p[hi] > half:
        hi += 1
    left = x[lo] + (half - p[lo]) * (x[lo + 1] - x[lo]) / (p[lo + 1] - p[lo])
    right = x[hi - 1] + (half - p[hi - 1]) * (x[hi] - x[hi - 1]) / (p[hi] - p[hi - 1])
    return float(right - left)


def _profile_width_chips(profile: np.ndarray, lags_per_chip: int) -> float:
    """-3 dB width, in chips, of a complex range profile sampled ``lags_per_chip`` times a chip: the profile is
    band-limited (the pulse's spectrum ends inside the ADC's Nyquist band), so it is interpolated with the sinc
    kernel over the lags there are, around its strongest one."""
    step, span = S.num(BOND + "#width_step_chip").value, S.num(BOND + "#width_span_chips").value
    n = np.arange(profile.size) / lags_per_chip                   # chips
    k = int(np.argmax(np.abs(profile)))
    x = n[k] + np.arange(-span / 2.0, span / 2.0 + step / 2.0, step)
    fine = np.sinc((x[:, None] - n[None, :]) * lags_per_chip) @ profile
    return _half_power_width(x, np.abs(fine) ** 2)


def _walked_width_chips(s, g: B.Geometry) -> float:
    """The same width by the closed form, for a target that moves: the window-weighted sum over the packets of the
    pulse at each packet's delay, turned at the target's Doppler bin (``budget.on_grid``'s sum, read along the delay)."""
    step, span = S.num(BOND + "#width_step_chip").value, S.num(BOND + "#width_span_chips").value
    m = int(s.n_packets.value)
    t = np.arange(m) * s.interval_s.value
    rate = g.path_rate(s.velocity_mps.value)
    d = rate * (t - t.mean()) / C0 * s.chip_rate_hz.value         # each packet's delay from the burst's middle, chips
    w = _window(s.doppler_window, m)
    _, _, k = B.on_grid(s, g, int(s.adc_osr.value))
    turn = w * np.exp(-2j * np.pi * rate * t / s.wavelength_m) * np.exp(-2j * np.pi * k * np.arange(m) / m)
    x = np.arange(-span / 2.0, span / 2.0 + step / 2.0, step)
    grid = np.arange(x[0] - np.abs(d).max() - step, x[-1] + np.abs(d).max() + 2.0 * step, step)
    tab = B.pulse(grid, s.rolloff.value, s.range_window)
    col = np.array([np.sum(turn * np.interp(d - xi, grid, tab)) for xi in x])
    return _half_power_width(x, np.abs(col) ** 2)


def _bonded_row(s, bench, name: str, channels, pfa: Num) -> dict:
    """One placement: the setup ``s`` (the table's, or a bonded view of it), sensed on its TRN field."""
    field, sim = s.trn_field, bench.sim_trn
    g = B.geometry(s, "monostatic")
    near = int(round(g.delay_s * sim.fs))
    req = B.cfar_snr_required(s, pfa)
    width = B.width_at_half_power_chips(s.rolloff.value, s.range_window)
    readings = []
    for rd in R.readings(s, field):
        link = B.link(s, "monostatic", rd.eirp_dbm, field=field)
        readings.append({"name": rd.name, "tier": rd.tier, "cap_dbm": rd.cap_dbm.value, "cap_kind": rd.cap_kind, "eirp_dbm": rd.eirp_dbm.value,
                         "backoff_db": rd.backoff_db.value, "off_time_required_s": None if rd.off_time_required_s is None else rd.off_time_required_s.value,
                         "off_time_have_s": rd.off_time_have_s,
                         "off_time_share": None if rd.off_time_required_s is None else rd.off_time_required_s.value / rd.off_time_window_s.value,
                         "snr_cell_db": link.snr_cell_db.value, "snr_grid_db": link.snr_grid_db.value,
                         "range_snr_m": B.detection_range_m(s, "monostatic", rd.eirp_dbm, req, field).value,
                         "nf_extra": [(float(x), link.snr_cell_db.value - float(x)) for x in S.raw(BOND + "#nf_extra_db")]})
    # the communication limit's: the waveform simulation beside the closed form, and what the receiver pays
    eirp = R.communication(s).eirp_dbm
    link = B.link(s, "monostatic", eirp, field=field)
    iso = s.fe.isolation_db[-1][1]
    leak = T.strong_path_dbm(s, "monostatic", eirp, iso)
    _, tgt, st = bench.paths("monostatic", link, leak.value)
    frames = int(S.num(BOND + "#frames").value)
    bench.frames = frames
    lin = bench.read([tgt, st], bench.options("monostatic"), near, sim=sim)
    # what the ADC and the LO add to the floor: the first frame of each against the first of the linear receiver,
    # the same noise in all three (a floor is the mean of some thousand cells: one frame reads it)
    bench.frames = 1
    floor1 = db(lin["first"]["floor_mw"])
    adc = bench.read([tgt, st], bench.options("monostatic", adc_enob=s.adc_enob.value), near, sim=sim)
    pn = bench.read([tgt, st], bench.options("monostatic", lo="shared"), near, sim=sim)
    quiet = sim.frame([tgt], bench.options("monostatic", noise=False), 0)
    at = sim.read(quiet, near, ())
    i, j = at["doppler_index"], at["lag"] - sim.lag_lo
    env = sim.unit_envelope(s.leak_delay_s.value)
    cost = B.monostatic_cost(s, eirp, env)
    worse = dataclasses.replace(s, adc_enob_per_octave=S.num(BOND + "#adc_bits_per_octave_pessimistic"))
    cost_worse = B.monostatic_cost(worse, eirp, env)
    lo, hi = s.band_hz
    return {
        "name": name, "channels": [int(c) for c in channels], "n_cb": s.n_cb, "band_ghz": (lo / 1e9, hi / 1e9), "carrier_ghz": s.carrier_hz.value / 1e9,
        "carrier_tag": s.carrier_hz.label, "chip_rate_hz": s.chip_rate_hz.value, "oxygen_db_per_km": s.oxygen_db_per_km.value,
        "trn_bl": int(s.trn_bl.value), "golay_length": field.zero_sidelobe_chips, "units": s.trn_units.value, "field_chips": int(field.chips.size),
        "correlated_chips": field.n_correlated, "field_s": field.chips.size / s.chip_rate_hz.value, "packet_s": s.packet_seconds(field).value,
        "ahead_s": s.packet_s.value, "air_share": R.air_share(s, field).value,
        "cell_m": s.chip_m, "width_m": width * s.chip_m, "width_sim_m": _profile_width_chips(quiet.cir[0], sim.osr) * s.chip_m,
        "width_moving_m": _walked_width_chips(s, g) * s.chip_m, "width_moving_sim_m": _profile_width_chips(quiet.rd[i], sim.osr) * s.chip_m,
        "walk_m": abs(g.path_rate(s.velocity_mps.value)) / 2.0 * s.n_packets.value * s.interval_s.value, "peak_lag": int(j),
        "clean_m": field.zero_sidelobe_chips * s.chip_m, "readings": readings,
        "straddle_db": link.straddle_db.value, "snr_sim_db": lin["snr_db"], "paths_delta_db": lin["snr_db"] - link.snr_grid_db.value, "frames": frames,
        "adc_fs_hz": s.adc_fs_hz.value, "enob": s.adc_enob.value, "enob_worse": worse.adc_enob.value,
        "need_compression_db": cost.need_compression_db.value, "need_adc_db": cost.need_adc_db.value, "need_adc_worse_db": cost_worse.need_adc_db.value,
        "need_pn_db": cost.need_pn_db.value, "pn_residual_dbc": cost.pn_residual_dbc.value, "need_db": cost.need_db.value, "binding": cost.binding,
        "isolation_db": iso.value, "isolation_what": s.fe.isolation_db[-1][0], "leak_dbm": leak.value, "conducted_dbm": cost.conducted_dbm.value,
        "lo_at_half_rate_dbchz": float(s.fe.pn_dbchz(s.chip_rate_hz.value / 2.0)),
        "adc_rise_closed_db": B.floor_rise_db(B.adc_noise_inband_dbm(leak.value, s.adc_enob.value, s), link.noise_chip_dbm.value),
        "adc_rise_sim_db": adc["floor_dbm"] - floor1,
        "pn_rise_closed_db": B.floor_rise_db(leak.value + cost.pn_residual_dbc.value, link.noise_chip_dbm.value),
        "pn_rise_sim_db": pn["floor_dbm"] - floor1}


def _lo_plateau(s) -> dict | None:
    """Where the LO file's far-out level gives way to its last value: the last offset above that value, the level
    there, and the value (None without a file: the TGad model has no such step)."""
    if s.fe.pn_profile is None:
        return None
    fp, lp = (np.asarray(x, dtype=float) for x in s.fe.pn_profile)
    k = int(np.nonzero(lp > lp[-1])[0][-1])
    return {"to_hz": float(fp[k]), "level_dbchz": float(lp[k]), "past_dbchz": float(lp[-1])}


def bonded_channels(s, bench) -> dict:
    """The monostatic TRN row on bonded channels (``jcas60.bonding``; ROADMAP's channel bonding): the entry's TRN
    field on N_CB adjacent channels has Golay sequences N_CB times as long at N_CB times the chip rate, so the field
    lasts as long and the range cell is N_CB times finer.  Each placement is a view of the table's setup
    (``Setup.bonded``) with the same front-end instance; the table's own TRN row leads for reference.  Both readings
    of the rule are run on each placement's own band: which radar tier it falls in is the placement's."""
    pfa = A.rep("detection.pfa", "assumed")
    number = int(S.num("jcas60.channel#number").value)
    rows = [_bonded_row(s, T._Bench(s), f"channel {number}: the table's TRN row", [number], pfa)]     # a bench of its own: the frames differ
    for pl in S.raw(BOND + "#placements"):
        sb = s.bonded(pl["channels"], int(pl["units"]), str(pl["seq_length"]))
        rows.append(_bonded_row(sb, T._Bench(sb), "channels " + "+".join(str(c) for c in pl["channels"]), pl["channels"], pfa))
    a = T.row_a()
    return {"rows": rows, "row_a": {"cell_m": a["range_res_m"].value, "width_m": a["range_width_m"].value, "snr_db": a["snr_db"].value,
                                    "eirp_dbm": a["eirp_dbm"].value, "cap_dbm": a["cap_dbm"].value, "tier": a["tier"], "range_snr_m": a["range_pd_m"].value},
            "pfa": pfa.value, "pd": s.pd.value, "nf_extra_db": [float(x) for x in S.raw(BOND + "#nf_extra_db")],
            "bits_per_octave": (s.adc_enob_per_octave.value, S.num(BOND + "#adc_bits_per_octave_pessimistic").value),
            "edmg_cef_chips": S.num("edmg.sc_siso_preamble#" + str(S.raw(BOND + "#edmg_cef_as")), "chips").value,
            "single_chip_rate_hz": s.chip_rate_hz.value, "leak_delay_s": s.leak_delay_s.value, "desense_db": s.desense_allowed_db.value,
            "lo_plateau": _lo_plateau(s), "velocity_mps": s.velocity_mps.value}


# ----------------------------------------------------------------------------- all of them
@lru_cache(maxsize=1)
def build() -> dict:
    s = config.setup()
    bench = _bench(s)
    return {"setup": s, "limiter": limiter(s, bench), "gains": gain_settings(s, bench), "beyond": beyond_window(s, bench),
            "fast": fast_targets(s, bench), "adc": undithered_adc(s, bench), "leak": leakage_paths(s, bench),
            "lo": same_lo(s, bench), "sync": bistatic_sync(s, bench), "window": range_window(s, bench), "second": second_target(s, bench),
            "designed": designed_waveform(s, bench), "knee": measured_knee(s, bench), "trn_lengths": trn_lengths(s, bench), "exchange": bistatic_exchange(s, bench),
            "sync_cfar": offset_cfar(s, bench), "bonded": bonded_channels(s, bench)}


def _khz(c) -> str:
    return "no offset" if not c else f"{c / 1e3:.2f}".rstrip("0").rstrip(".") + " kHz"


def _f(v, fmt="{:.2f}") -> str:
    return "—" if v is None else fmt.format(v)


def render(t: dict | None = None) -> str:
    from . import ENGINE_BANNER, WORDING
    t = t or build()
    s = t["setup"]
    L: list[str] = []
    w = L.append
    w(ENGINE_BANNER)
    w(WORDING)
    w("")
    lim = t["limiter"]
    w("== 1. the limiter in continuous time, and its knee (row B, L-CEF, communication limit) ==")
    w(f"{'samples a chip ahead of the ADC':>32s} {'mean 1/envelope':>16s} {'isolation for 1 dB: closed':>28s} {'simulated':>10s} "
      f"{'hard-limit SNR loss':>20s} {'image at ' + format(lim['by_rate'][0]['isolation_db'], 'g') + ' dB: bound':>24s} {'simulated':>10s}")
    for r in lim["by_rate"]:
        w(f"{r['analog']:32d} {r['inverse_envelope_mean']:16.4f} {r['need_closed_db']:25.2f} dB {_f(r['need_sim_db']):>7s} dB "
          f"{-r['limit_closed_db']:17.2f} dB {r['image_bound_dbc']:20.1f} dBc {r['image_sim_dbc']:6.1f} dBc")
    w(f"  the first row is the table's own (the ADC's rate); the limiter (jcas60.rx_rapp_p = {s.rx_rapp_p.value:g}) acts on the leakage delayed by "
      f"{s.leak_delay_s.value * s.chip_rate_hz.value:.3f} chip")
    w(f"  the knee, at {lim['knee_rate']} samples a chip (the map's floor for this target is {lim['by_knee'][0]['floor_dbc']:.1f} dBc):")
    w(f"{'Rapp p':>32s} {'isolation for 1 dB: closed':>28s} {'simulated':>10s} {'image at ' + format(lim['by_knee'][0]['isolation_db'], 'g') + ' dB: bound':>24s} "
      f"{'simulated':>10s} {'isolation for the image under the floor: closed (bound)':>58s} {'simulated':>10s}")
    for r in lim["by_knee"]:
        w(f"{r['knee']:32g} {r['need_closed_db']:25.2f} dB {_f(r['need_sim_db']):>7s} dB {r['image_bound_dbc']:20.1f} dBc {r['image_sim_dbc']:6.1f} dBc "
          f"{_f(r['ghost_closed_db']):>55s} dB {_f(r['ghost_sim_db']):>7s} dB")
    w("")
    gs = t["gains"]
    w(f"== 2. the receiver's gain setting as a variable ({FIG}; row B, L-CEF, communication limit) ==")
    w(f"  every setting has its noise figure and compression point off the same figure; the table's rows are the {gs['table_gain_db']:g} dB setting's "
      f"(NF {gs['table_nf_db']:g} dB), and so is row A's report")
    head = "".join(f" {'SNR with ' + format(h['isolation_db'], 'g') + ' dB isolation: closed / simulated':>50s}" for h in gs["rows"][0]["have"])
    w(f"{'gain':>8s} {'NF':>8s} {'P1dB in band':>14s} {'SNR, no leakage':>16s} {'isolation for 1 dB: compression / PN / ADC':>44s}{head}")
    for k, r in enumerate(gs["rows"]):
        have = "".join(f" {h['snr_closed_db']:36.2f} / {h['snr_sim_db']:6.2f} dB{'*' if gs['best'][j] == k else ' '}" for j, h in enumerate(r["have"]))
        w(f"{r['gain_db']:5g} dB {r['nf_db']:5.1f} dB {r['p1db_dbm']:10g} dBm {r['snr_no_leak_db']:13.2f} dB "
          f"{r['need_compression_db']:28.1f} / {r['need_pn_db']:.1f} / {r['need_adc_db']:.1f} dB{have}")
    for j, h0 in enumerate(gs["rows"][0]["have"]):
        b = gs["rows"][gs["best"][j]]
        h = b["have"][j]
        w(f"  {h0['isolation_db']:g} dB of isolation: the best setting (closed form, *) is {b['gain_db']:g} dB, SNR {h['snr_closed_db']:.2f} dB -- "
          f"{gs['snr_no_leak_max_db'] - h['snr_closed_db']:.2f} dB under the best setting without leakage ({gs['snr_no_leak_max_db']:.2f} dB); there the echo "
          f"{h['echo_db']:+.2f} dB, the thermal noise {h['thermal_db']:+.2f} dB, the phase-noise residue {h['pn_over_thermal_db']:+.1f} dB and the ADC "
          f"{h['adc_over_thermal_db']:+.1f} dB against it")
    w("  the three isolation figures are each 'at most 1 dB over the thermal floor': a noisier setting passes them more easily, which is why the SNR that is left is the figure to read")
    w("  what the closed form adds to example 00: the limiter takes the thermal noise down more than it takes the leakage down, so the phase-noise residue and the "
      "ADC's noise, which ride on the leakage, stand higher against it than in a linear receiver")
    low = gs["rows"][0]["have"][0]
    w(f"  at {low['isolation_db']:g} dB of isolation less than 10 dB of SNR is left and the roads part by {low['snr_sim_db'] - low['snr_closed_db']:.1f} dB: the closed form over-states the "
      "ADC's noise where nothing dithers it (example 00, section 5) and the simulation's peak search reads high at that SNR; neither figure is a design point")
    w("")
    bw = t["beyond"]
    w("== 3. a target beyond the clean window (one packet, no noise, a target of the strength that reads 0 dB inside the window) ==")
    for f in bw["fields"]:
        w(f"  {f['name']}: clean window {f['window_chips']} chips = {f['window_m']:.2f} m of range, read to {f['read_to_chips']} chips")
        w(f"{'target at [chips]':>20s} {'range [m]':>10s} {'strongest in the window: chips road':>38s} {'at lag':>8s} {'simulation':>12s} {'at lag':>8s}")
        for r in f["rows"]:
            w(f"{r['delay_chips']:20d} {r['range_m']:10.2f} {db(r['level_closed']):35.1f} dB {_f(r['lag_closed'], '{:d}'):>8s} "
              f"{db(r['level_sim']):9.1f} dB {_f(r['lag_sim'], '{:d}'):>8s}")
        w(f"    the worst of any delay past the window up to {f['rows'][-1]['delay_chips']} chips: {db(f['worst_level']):.1f} dB, a target at {f['worst_delay_chips']} chips "
          f"({f['worst_delay_chips'] * s.chip_m:.2f} m)")
    if t["window"]["the_tables"] == "none":
        w("  a level at the arithmetic's rounding bound (example 00, section 7) is an exact cancellation: the far edge of the window is clean")
    else:
        w("  at the far edge of the window the sequences cancel exactly (example 00, section 7, read without the range window); what is read for a target there is the "
          "skirt of its pulse under the range window, several chips from the last lag read (section 9)")
    w("  the L-CEF has nothing ahead of its cyclic prefix here; in a packet the STF is there (its layout: spec_sources#59), so its figures past 128 chips are this model's, not a packet's")
    w("  inside the window, the two roads (closed form on the grid against the waveform simulation):")
    for r in bw["ranges"]:
        w(f"    {r['field']:10s} {r['range_m']:5.1f} m ({r['delay_chips']:6.1f} chips): closed {r['snr_closed_db']:6.2f} dB, simulated {r['snr_sim_db']:6.2f} dB, "
          f"difference {r['snr_sim_db'] - r['snr_closed_db']:+.2f} dB")
    w("")
    ft = t["fast"]
    w(f"== 4. what a fast target loses inside one packet (one packet, no noise, the target on a chip; unambiguous velocity {ft['v_unambiguous_mps']:.1f} m/s) ==")
    for f in ft["fields"]:
        w(f"  {f['name']}: the correlated chips span {f['span_s'] * 1e6:.2f} us")
        w(f"{'radial velocity [m/s]':>26s} {'closed form':>14s} {'simulated':>12s}")
        for r in f["rows"]:
            w(f"{r['velocity_mps']:26.1f} {r['loss_closed_db']:11.4f} dB {r['loss_sim_db']:9.4f} dB")
    w("  closed form: |mean over the correlated chips of exp(j 2 pi f_d t)|^2 from where the correlation windows lie; inside the unambiguous velocity the table needs no such term")
    w("")
    ad = t["adc"]
    w(f"== 5. the ADC that nothing dithers ({ad['isolation_db']:g} dB of isolation: leakage {ad['leak_dbm']:g} dBm; linear receiver; the target moved over delays "
      f"{ad['step_chips']:g} chip apart) ==")
    w(f"{'dither [LSB rms]':>18s} {'delays':>7s} {'error the same in every packet':>32s} {'floor rise: closed':>20s} {'simulated':>10s} "
      f"{'zero-Doppler ridge under the target: median (min ... max)':>60s} {'the peak moves: rms (min ... max)':>36s} {'SNR change':>12s}")
    for c in ad["cases"]:
        rg, pk = c["ridge_under_target_db"], c["peak_change_db"]
        w(f"{c['dither_lsb']:18.2f} {c['delays']:7d} {c['repeating_share'] * 100:30.0f} % {c['rise_closed_db']:17.2f} dB {c['rise_db']['mean']:7.2f} dB "
          f"{rg['median']:38.1f} dB ({rg['min']:6.1f} ... {rg['max']:6.1f}) {pk['rms']:16.2f} dB ({pk['min']:+5.2f} ... {pk['max']:+5.2f}) {c['snr_change_db']['mean']:9.2f} dB")
    w(f"  thermal noise is {ad['cases'][0]['noise_lsb']:.2f} LSB rms; the dither is Gaussian, added ahead of the quantiser and not taken out again; the closed form counts the "
      "quantiser's 1/12 LSB^2 and the dither as noise")
    w("")
    lk = t["leak"]
    w(f"== 6. the leakage's delay, and a near reflector (shared LO; floor rise at {lk['isolation_db']:g} dB of isolation, leakage {lk['leak_dbm']:g} dBm) ==")
    w(f"{'leakage delay [ns]':>20s} {'phase-noise residue':>22s} {'isolation for 1 dB':>20s} {'floor rise: closed':>20s} {'simulated':>10s}")
    for r in lk["rows"]:
        w(f"{r['delay_s'] * 1e9:20.2f} {r['residual_dbc']:18.1f} dBc {r['need_pn_db']:17.1f} dB {r['rise_closed_db']:17.2f} dB {r['rise_sim_db']:7.2f} dB")
    rf = lk["reflector"]
    w(f"  a reflector {rf['range_m'] * 100:g} cm out, {rf['level_db']:g} dB under the direct leakage (delay {rf['delay_s'] * 1e9:.3f} ns, {rf['turns']:.2f} carrier turns behind it): "
      "the two residues come from one LO and add in amplitude")
    w(f"      isolation for 1 dB: {rf['need_pn_alone_db']:.1f} dB without it; {rf['need_pn_db']:.1f} dB with it at this phase; {rf['need_pn_min_db']:.1f} ... {rf['need_pn_max_db']:.1f} dB "
      f"over the phase between the paths, {rf['need_pn_average_db']:.1f} dB on average")
    w(f"      floor rise with it: closed {rf['rise_closed_db']:.2f} dB / simulated {rf['rise_sim_db']:.2f} dB (without it: {rf['rise_alone_closed_db']:.2f} dB)")
    w("")
    lo = t["lo"]
    w("== 7. every row on one LO (mmw60_trx's x10 LO: the table's), beside what each row stood on before: the TGad evaluation model for the ay rows, its own ADPLL for row A ==")
    for k, label in (("table", "A   " + A.provenance()["config"].rpartition("/")[2]), ("adpll", "A'  " + A.variant("adpll")["_provenance"]["config"].rpartition("/")[2])):
        r = lo["row_a"][k]
        w(f"  {label:32s} SNR(cell) {r['snr_cell_db']:.2f} dB; LO {r['lo_rms_rad']:.3f} rad rms; phase-noise floor of the map: mean {r['pn_mean_cell_dbc']:.1f} dBc, "
          f"at the target {r['pn_local_cell_dbc']:.1f} dBc   ({r['lo_source']})")
    ra, rb = lo["row_a"]["table"], lo["row_a"]["adpll"]
    w(f"  A and A' are one radar: their inputs are {'equal' if lo['row_a']['inputs_equal'] else 'NOT EQUAL'} and the LO is the one config field that differs; A's LO is the file plus its chirp generator's quantisation. "
      f"In rms it is only a little quieter than A' ({ra['lo_rms_rad']:.3f} against {rb['lo_rms_rad']:.3f} rad); the map's phase-noise floor per cell is "
      f"{rb['pn_mean_cell_dbc'] - ra['pn_mean_cell_dbc']:.1f} dB lower on average and {rb['pn_local_cell_dbc'] - ra['pn_local_cell_dbc']:.1f} dB lower at the target")
    w("  (fmcw_radar's reading since its 0.2.47: a cell's floor counts only the part of the LO's noise that changes from chirp to chirp; what repeats on every ramp is a pattern in the target's own Doppler row, not floor)")
    w(f"  the ay rows (communication limit; floor rises at {lo['isolation_db']:g} dB of isolation for B, on the direct path for C):")
    w(f"{'LO':>44s} {'L(1 MHz)':>10s} {'L(100 MHz)':>11s} {'B: residue':>12s} {'isolation for 1 dB':>20s} {'of all three':>14s} {'floor rise closed / sim':>26s} "
      f"{'C, L-CEF: closed / sim':>24s} {'C, TRN field: closed / sim':>28s}")
    for r in lo["rows"]:
        c0, c1 = r["bistatic"]
        w(f"{r['lo']:>44s} {r['at_1mhz_dbchz']:10.1f} {r['at_100mhz_dbchz']:11.1f} {r['residual_dbc']:8.1f} dBc {r['need_pn_db']:17.1f} dB {r['need_db']:11.1f} dB "
          f"{r['rise_closed_db']:15.2f} / {r['rise_sim_db']:.2f} dB {c0['rise_closed_db']:13.2f} / {c0['rise_sim_db']:.2f} dB {c1['rise_closed_db']:17.2f} / {c1['rise_sim_db']:.2f} dB")
    for r in lo["rows"]:
        c0, c1 = r["bistatic"]
        w(f"      {r['lo']}: B is bound by {r['binding']}; C's residue is the phase noise less its mean over one correlation window: {c0['residual_dbc']:.1f} dBc on the L-CEF "
          f"({c0['reference_s'] * 1e6:.2f} us), {c1['residual_dbc']:.1f} dBc on the TRN field ({c1['reference_s'] * 1e6:.2f} us, a window of TRN_BL = {s.trn_bl.value:g}); "
          f"taken over the whole correlated span instead the closed form would say {c0['rise_whole_field_closed_db']:.2f} dB "
          f"(L-CEF, {c0['span_s'] * 1e6:.2f} us) and {c1['rise_whole_field_closed_db']:.2f} dB (TRN field, {c1['span_s'] * 1e6:.2f} us)")
    w("")
    sy = t["sync"]
    w("== 8. the bistatic rows: the carrier offset the two devices are left with (one frame, no noise; every packet's phase taken from the direct path) ==")
    e0 = sy["estimate"][0]
    w(f"  what is left is what the receiver's estimate on the direct path's preamble leaves: mmw60_trx's reading of its ay single-carrier receiver ({ESTIMATE}; the estimator alone, white noise), "
      "taken at the direct path's SNR a chip")
    w(f"{'':>24s} {'direct path, SNR a chip':>26s} {'rms left: the entry':>22s} {'first-order form':>18s} {'apart':>8s} {'|error| at 95 %':>18s}")
    for e in sy["estimate"]:
        w(f"{e['reading']:>24s} {e['snr_chip_db']:23.2f} dB {e['rms_hz'] / 1e3:18.2f} kHz {e['rms_closed_hz'] / 1e3:14.2f} kHz {(e['rms_closed_hz'] / e['rms_hz'] - 1) * 100:+6.1f} % {e['p95_hz'] / 1e3:14.2f} kHz")
    w(f"  the entry between its points at {e0['between_db'][0]:g} and {e0['between_db'][1]:g} dB ({e0['between_rms_hz'][0] / 1e3:g} and {e0['between_rms_hz'][1] / 1e3:g} kHz), the logarithm of the error linear in dB; "
      f"the form is for a lag autocorrelation over {e0['products']:g} products {e0['period_chips']:g} chips apart: the estimate is one step, on mmw60_trx's own training field (not the standard's L-STF)")
    w(f"  not used: the entry's columns with mmw60_trx's preset LO, where the estimate stops at {e0['rms_with_its_lo_hz'] / 1e3:.1f} kHz -- over its microsecond it reads the two LOs' wander as an offset.  "
      "The table's LO is mmw60_trx's x10 LO file, not that pole-zero model, and its phase noise is section 7's; what that LO does to the estimate is not built.  An estimate that far off is still one wrong correction held over the packet: "
      "were it this library's, section 15's rows from 10 kHz up would be the reading, not the two at the estimate")
    w(f"  the first offset below is that rms on the {e0['reading']} ({_khz(e0['rms_hz'])}), held over the burst; the others are assumed (jcas60.studies cfo_hz)")
    for f in sy["fields"]:
        w(f"  {f['name']}:")
        w(f"{'offset':>16s} {'as a velocity':>16s} {'turns across the field':>24s} {'the target loses: closed':>26s} {'simulated':>12s} "
          f"{'the direct path at the target cell':>36s} {'with a packet every ' + format(s.interval_s.value * 1e6, 'g') + ' us':>30s}")
        dbc = lambda v, bound=f["rounding_dbc"]: "nothing (rounding)" if v <= bound else f"{v:.1f} dBc"      # noqa: E731
        far = f["spread"]["rounding_dbc"]
        w(f"{0:12.2f} kHz {0:12.1f} m/s {0:24.3f} {'':>26s} {'':>12s} {dbc(f['direct_clean_dbc']):>36s} {dbc(f['spread']['direct_clean_dbc'], far):>30s}")
        for r in f["rows"]:
            w(f"{r['cfo_hz'] / 1e3:12.2f} kHz {r['cfo_hz'] * sy['equivalent_mps_per_hz']:12.1f} m/s {r['turns']:24.3f} {r['loss_closed_db']:23.4f} dB {r['loss_sim_db']:9.4f} dB "
              f"{dbc(r['direct_at_target_dbc']):>36s} {dbc(r['direct_at_target_spread_dbc'], far):>30s}")
    f0 = sy["fields"][0]
    w("  between packets nothing is left: the offset is common to the target and to the direct path the phase is read on; inside a packet it is the fast target's loss of section 4, "
      "the offset added to the target's own Doppler")
    w(f"  the direct path ({f0['direct_over_target_db']:.1f} dB over the target) pays too: the offset turns its chips inside a packet, the pair no longer cancels, and its range sidelobes stand on the zero-Doppler row.  "
      f"A path that stands still fills the Doppler cells 0 and +-1 under the {s.doppler_window} window and no other.  On the exchange's burst the target is {f0['target_bins']:.2f} cells from zero and its peak is read in cell "
      f"{round(f0['target_bins'])}: {'one of those three' if round(f0['target_bins']) <= 1 else 'the first cell clear of them, by where this frame length puts the grid and not by a margin (the sweep below moves the target)'}; "
      f"with a packet every {s.interval_s.value * 1e6:g} us it was {f0['spread']['target_bins']:.2f} cells off, clear of all three.  "
      "The last two columns are the direct path alone, read at the target's cell, against the target's own peak without an offset (simulation only)")
    sw0 = f0["sweep"]
    khz = [_khz(c) for c in sw0["offsets_hz"]]
    w(f"  the target's speed swept across the burst's Doppler cells (one cell is {sw0['cell_mps']:.2f} m/s along the bisector): the direct path alone in the cell the target's peak is read in, "
      f"against the target's own peak at that speed (one frame, no noise)")
    for f in sy["fields"]:
        sw = f["sweep"]
        dbc = lambda v, bound=sw["rounding_dbc"]: "nothing (rounding)" if v <= bound else f"{v:.1f} dBc"      # noqa: E731
        w(f"  {f['name']}:")
        w(f"{'target [cells]':>18s} {'[m/s]':>8s} {'':>14s} {'peak read in cell':>18s} {'peak against a target on cell ' + format(sw['reference_cell'], 'g') + ': closed':>40s} {'simulated':>10s} "
          + " ".join(f"{k:>20s}" for k in khz))
        mark = "(the table's)"
        for r in sw["rows"]:
            w(f"{r['cells']:18.2f} {r['velocity_mps']:8.2f} {mark if r['the_tables'] else '':>14s} {r['read_cell']:18d} {_no_signed_zero(r['peak_closed_db'], 2):37.2f} dB {_no_signed_zero(r['peak_sim_db'], 2):7.2f} dB "
              + " ".join(f"{dbc(v):>20s}" for v in r["direct_dbc"]))
        seen, clear = [b for b in sw["by_cell"] if b["filled_db"][0] is not None], sw["clear_from_cell"]
        gone = all(x <= sw["rounding_dbc"] for b in sw["by_cell"] for x in b["clear_dbc"])
        w("      the direct path alone at that delay, in cell 0: " + " / ".join(dbc(b["cell0_dbc"]) for b in sw["by_cell"]) + f" of the target on cell {sw['reference_cell']:g}; in cell 1 "
          + " / ".join(f"{b['filled_db'][0]:.2f}" for b in seen) + f" dB under that (the window: {sw['filled_closed_db'][0]:.2f} dB); in cells {clear} and {clear + 1} "
          + ("nothing (rounding), as the window says" if gone else "NOT nothing: " + " / ".join(dbc(b["clear_dbc"][0]) for b in sw["by_cell"])))
        w(f"      against the thermal noise of a cell (a target on a cell's centre is {sw['snr_reference_db']:.2f} dB over it; the direct path's level there does not go by the target): "
          + "; ".join(f"cell {k} " + " / ".join(f"{b['over_noise_db'][k]:+.1f}" for b in seen) + " dB" for k in range(clear)))
        one, zero = ([x["by_read_cell"].get(k) for x in sw["worst"]] for k in (1, 0))
        w(f"      the worst of the targets read in cell 1 (at {one[0]['cells']:g} cells, {one[0]['velocity_mps']:.2f} m/s): " + " / ".join(dbc(x["dbc"]) for x in one)
          + ".  "
          + f"A target read in cell 0 (at {zero[0]['cells']:g} cells, {zero[0]['velocity_mps']:.2f} m/s): " + " / ".join(dbc(x["dbc"]) for x in zero)
          + f".  From cell {clear} on (past {(clear - 0.5) * sw['cell_mps']:.2f} m/s) the direct path leaves nothing, whatever the offset")
    edge = sw0["clear_from_cell"] - 0.5
    w(f"  what the sweep says: the cost is to targets within {edge:g} cells of zero Doppler, and it is set by the offset left, not by the cell -- the table's target clears it by "
      f"{f0['target_bins'] - edge:.2f} of a cell.  The direct path's sidelobes lag by lag (they differ from one delay to the next) and what the table's CFAR makes of them: section 15.  Not swept: approaching targets (the window is symmetric), "
      "a static reflector at the target's own range")
    w("")
    rw = t["window"]
    w(f"== 9. the range window: the table's ({rw['the_tables']}; row A's is {rw['window']}) across the occupied band, after the matched filter, and the other choice beside ==")
    w(f"{'window':>10s} {'-3 dB width: closed':>22s} {'simulated':>12s} {'in range':>10s} {'highest sidelobe: closed':>26s} {'simulated':>10s} {'SNR lost at the peak':>22s} {'on the lag grid: closed':>25s} {'simulated':>10s}")
    for c in rw["cases"]:
        w(f"{c['window']:>10s} {c['closed']['width_chips']:16.3f} chips {c['sim']['width_chips']:6.3f} chips {c['sim']['width_chips'] * rw['chip_m'] * 100:7.2f} cm "
          f"{c['closed']['sidelobe_db']:23.1f} dB {c['sim']['sidelobe_db']:7.1f} dB {c['loss_closed_db']:19.2f} dB {c['loss_grid_closed_db']:22.2f} dB {c['loss_sim_db']:7.2f} dB")
    windowed, bare = (next(c for c in rw["cases"] if (c["window"] == "none") == no) for no in (False, True))
    wide = windowed["sim"]["width_chips"] * rw["chip_m"]
    w(f"  row A: {rw['row_a_width_m'] * 100:.2f} cm with the same window, sidelobes {rw['row_a_sidelobe_db']:.1f} dB; like for like the ay rows are "
      f"{wide / rw['row_a_width_m']:.2f} times as wide (without a window on either side the bandwidths give 2.27)")
    w(f"  on the lag grid the window costs less than at the peak: this target sits {rw['off_grid_chips']:.2f} chip off a lag, and a wider main lobe loses less there "
      f"({bare['straddle_db']:.2f} dB without the window, {windowed['straddle_db']:.2f} dB with it)")
    w("  what a target leaves for a second one at the same velocity (the highest level within half a chip of each offset):")
    w(f"{'offset [chips]':>16s} " + " ".join(f"{c['window'] + ': closed / simulated':>30s}" for c in rw["cases"]))
    for k, mk in enumerate(rw["cases"][0]["masks"]):
        w(f"{mk['offset_chips']:16.1f} " + " ".join(f"{c['masks'][k]['closed_db']:19.1f} / {c['masks'][k]['sim_db']:6.1f} dB" for c in rw["cases"]))
    w("")
    st2 = t["second"]
    w(f"== 10. what a strong target leaves in Doppler, and a static reflector (one frame, no noise; a Doppler bin is {st2['bin_mps']:.2f} m/s) ==")
    w(f"{'the strong one':>16s} {'off its bin':>12s} " + " ".join(f"{'beyond ' + str(r['beyond_bins']) + ' bins: closed / sim':>34s}" for r in st2["doppler"][0]["rows"]))
    for d in st2["doppler"]:
        w(f"{d['what'] + ' ' + format(d['velocity_mps'], 'g') + ' m/s':>16s} {d['off_bin']:+12.2f} " + " ".join(f"{r['closed_db']:23.1f} / {r['sim_db']:6.1f} dB" for r in d["rows"]))
    w("  a static path sits on a bin and the window's nulls fall on every other bin: past the main lobe it leaves the arithmetic's rounding; a mover is off its bin and leaves the window's sidelobes")
    cl = st2["clutter"]
    w(f"  a static reflector {cl['over_target_db']:g} dB over the target, at {cl['range_m']:g} m ({cl['level_dbm']:.1f} dBm): linear receiver and ideal LO, the target's SNR is "
      f"{cl['snr_linear_db']:.2f} dB (alone: {cl['snr_alone_db']:.2f} dB); with the shared LO's phase noise (residue {cl['residual_dbc']:.1f} dBc at that delay) the floor rises "
      f"{cl['rise_closed_db']:.2f} dB closed / {cl['rise_sim_db']:.2f} dB simulated")
    w(f"  the simulated figure is one floor reading less another: the same two readings with no reflector there give {cl['rise_sim_alone_db']:.3f} dB, so it reads {cl['rise_sim_db'] - cl['rise_sim_alone_db']:.3f} dB more with the reflector than without")
    w(f"  that reflector has no source and is more than a smooth wall gives: a perfect mirror facing the radar at {cl['range_m']:g} m is {cl['mirror_there_db']:.1f} dB over the target.  "
      f"A wall facing the radar {st2['walls'][0]['distance_m']:g} m out, behind the target (jcas60.multipath; example 04 section 9):")
    for q in st2["walls"]:
        w(f"    {q['label']:>18s}: {q['over_target_db']:+.2f} dB over the target ({q['as_rcs_dbsm']:+.2f} dBsm at its own range), {q['level_dbm']:.1f} dBm; residue {q['residual_dbc']:.1f} dBc; "
          f"the floor rises {q['rise_closed_db']:.3f} dB closed / {q['rise_sim_db']:.3f} dB simulated ({q['rise_sim_alone_db']:.3f} dB with no wall: {q['rise_sim_db'] - q['rise_sim_alone_db']:+.3f} dB)")
    w("")
    dw = t["designed"]
    cd = dw["conditions"]
    w("== 11. a waveform made for sensing in the TRN field's place (jcas60.sensing_waveform; the entry ieee80211bf.dmg_monostatic_ppdu allows one on four conditions) ==")
    w(f"  one period: {' '.join(dw['pattern'])} ({dw['period_chips']} chips); {dw['guard_blocks']} guard blocks at each end, every block between them correlated")
    w(f"{'':>36s} {'correlated chips':>18s} {'clean zone':>22s} {'SNR(cell)':>11s} {'on the grid: closed':>21s} {'simulated':>10s} {'range at Pd 0.9 by SNR':>24s} "
      f"{'sidelobes at rest':>19s} {'at 2 m/s':>10s} {'in-packet loss at v_max':>25s}")
    for r in dw["rows"]:
        w(f"{r['name']:>36s} {r['correlated_chips']:18d} {r['clean_chips']:6d} chips = {r['clean_m']:5.2f} m {r['snr_cell_db']:8.2f} dB {r['snr_grid_db']:18.2f} dB "
          f"{r['snr_sim_db']:7.2f} dB {r['range_snr_m']:22.2f} m {r['sidelobe_rest_dbc']:15.1f} dBc {r['sidelobe_moving_dbc']:6.1f} dBc {r['inpacket_loss_db']:22.3f} dB")
    w(f"  the entry's conditions: length {cd['length_chips'][0]} chips against the TRN field's {cd['length_chips'][1]}: fits; power over every 128 Tc: the same (unit modulus, "
      f"worst error {cd['modulus_max_error']:.0e}): fits; at most {cd['consecutive_same_sequence'][1]} of one sequence in a row: {cd['consecutive_same_sequence'][0]}: fits")
    w(f"      spectral density averaged over {cd['psd_average_hz'] / 1e6:g} MHz, no higher than the TRN field's: {cd['psd_excess_max_db']:+.2f} dB at the worst frequency "
      f"({cd['psd_excess_min_db']:+.2f} dB at the best, {cd['psd_total_db']:+.2f} dB in all): does not fit as built -- the excess is where the TRN field's own spectrum dips")
    w(f"      backed off by that {cd['psd_excess_max_db']:.2f} dB it fits, and the {dw['gain_db']:.2f} dB of more chips become {dw['gain_db'] - cd['psd_excess_max_db']:+.2f} dB against the table's subfield; "
      "the longer clean zone and what follows do not depend on the level")
    w("  what a target leaves for a lag this many chips from it, either side (the chips alone; rounding bound = exact cancellation): "
      + "; ".join(f"{z['from_chips']}" + ("" if z['from_chips'] == z['to_chips'] else f"-{z['to_chips']}") + f": {db(z['level']):.1f} dB" for z in dw["zones"])
      + ("" if t["window"]["the_tables"] == "none" else "; the pulse under the range window lays its own skirts over these (section 9), as in the rows below"))
    w(f"{'target at [chips]':>20s} {'range [m]':>10s} {'strongest on lags 0-' + str(dw['read_to_chips']) + ': chips road':>38s} {'simulation':>12s}")
    for r in dw["beyond"]:
        w(f"{r['delay_chips']:20d} {r['range_m']:10.2f} {db(r['level_closed']):35.1f} dB {db(r['level_sim']):9.1f} dB")
    w(f"  against section 3: the table's subfield (TRN_BL = {dw['table']['trn_bl']}) is clean to {dw['table']['trn_bl']} chips, shows a target at {dw['table']['ghost_delay_chips']} chips "
      f"{-db(dw['table']['ghost_level']):.1f} dB down and folds at {dw['table']['fold_chips']} chips; this one is clean to {dw['rows'][1]['clean_chips']} chips, "
      "noise-like about 21 dB down from there to 768, and folds at 1024 chips")
    w("")
    kn = t["knee"]
    ph, tb = kn["placeholder"], kn["table"]
    w("== 12. the limiter's knee from measured curves (spec_sources#59: two 60 GHz compression curves read off the papers' figures, fitted with the same Rapp model) ==")
    w(f"{'curve':>36s} {'points':>7s} {'its P1dB':>10s} {'p, P1dB as published':>22s} {'residual rms / worst':>22s} {'p, P1dB fitted too':>20s} {'P1dB':>10s} {'rms':>9s} "
      f"{'compression ' + format(kn['over_db'], 'g') + ' dB over P1dB':>30s} {'p from that point':>19s}")
    for r in kn["rows"]:
        w(f"{r['key']:>36s} {r['points']:7d} {r['ip1db_dbm']:6.1f} dBm {r['fixed']['p']:22.3f} {r['fixed']['rms_db']:11.3f} / {r['fixed']['worst_db']:.3f} dB {r['free']['p']:20.3f} "
          f"{r['free']['ip1db_dbm']:6.2f} dBm {r['free']['rms_db']:6.3f} dB {r['compression_over_db']:27.2f} dB {r['p_one_point']:19.3f}")
    w(f"  the table's knee is p = {tb['p']:g} ({tb['ref']}: the receiver's curve, its small-signal gain fitted with it; fmcw_radar reads the same entry since 0.2.36): "
      f"{tb['compression_over_db']:.2f} dB of compression at that point")
    w(f"  until 2026-12-05 it was the placeholder p = {ph['p']:g} (fmcw_radar's too): {ph['compression_over_db']:.2f} dB at that point.  Both measured curves bend more gently than that")
    w(f"  what each knee makes of row B (communication limit; the radar chip's own P1dB kept, only the shape exchanged; {kn['rate']} samples a chip):")
    w(f"{'knee':>36s} {'compression needs: closed':>27s} {'simulated':>10s} {'phase noise':>12s} {'ADC':>9s} {'isolation needed':>18s} {'what binds':>30s} "
      f"{'against ' + format(kn['isolation_best_db'], 'g') + ' dB':>15s} {'ghost under the floor: bound':>30s} {'simulated':>10s}")
    for q, name in ((tb, "the table"), (ph, "the placeholder")):
        w(f"{'p = ' + format(q['p'], 'g') + ' (' + name + ')':>36s} {q['need_compression_db']:24.2f} dB {'':>10s} {q['need_pn_db']:9.2f} dB {q['need_adc_db']:6.2f} dB {q['need_db']:15.2f} dB "
          f"{q['binding']:>30s} {q['need_db'] - kn['isolation_best_db']:+12.2f} dB")
    for r in kn["rows"]:
        q = r["roads"]
        w(f"{'p = ' + format(r['fixed']['p'], '.3f') + ' (' + r['what'] + ')':>36s} {q['need_closed_db']:24.2f} dB {_f(q['need_sim_db']):>7s} dB {ph['need_pn_db']:9.2f} dB {ph['need_adc_db']:6.2f} dB "
          f"{r['need_db']:15.2f} dB {r['binding']:>30s} {r['need_db'] - kn['isolation_best_db']:+12.2f} dB {_f(q['ghost_closed_db']):>27s} dB {_f(q['ghost_sim_db']):>7s} dB")
    w("  the ghost's closed form is the small-signal image, an upper bound once the leakage is deep in the limiter (the table's section 5); the simulated figure is the reading")
    w("  a gentler knee lets the compression criterion go and leaves the LO's phase noise on the leakage as what binds: the isolation needed hardly moves, the reason does")
    w("  the table's row is at the ADC's rate, the curves' rows at the rate named above: the same knee read twice differs by what the rate does (section 1)")
    w("  not known from these curves: AM/PM (neither paper gives it), memory, and whether the radar chip's receiver bends like either device")
    c2 = kn["chip2"]
    w(f"  another radar chip's datasheet ({CHIP2}): TX-to-RX isolation {c2['isolation_db']:g} dB typ at the die, package excluded -- {c2['spare_db']:+.2f} dB against the table's need; "
      f"its receiver's P1dB is {c2['p1db_typ_dbm']:g} dBm typ, one number, no curve")
    w("")
    lt = t["trn_lengths"]
    w(f"== 13. the TRN subfield's sequence length: the table's TRN_BL = {lt['rows'][0]['trn_bl']} beside TRN_BL = {lt['beside_trn_bl']} "
      f"(jcas60.trn_sensing; the long pair is spec_sources#59's edmg.golay_sequences_long) ==")
    w(f"  Ga{lt['pair']['length']} / Gb{lt['pair']['length']}: the entry's D and W through the recursion give the tabulated sequences: {'yes' if lt['pair']['recursion_equals_table'] else 'NO'}; "
      f"aperiodic autocorrelations summed: {lt['pair']['acf_peak']:g} at zero shift, {lt['pair']['acf_worst_sidelobe']:g} at the worst other")
    w(f"{'':>36s} {'field':>12s} {'correlated chips':>18s} {'one window':>12s} {'clean zone':>22s} {'SNR(cell)':>11s} {'on the grid: closed':>21s} {'simulated':>10s} {'range at Pd 0.9 by SNR':>24s} "
      f"{'sidelobes at rest':>19s} {'at 2 m/s':>10s}")
    for r in lt["rows"]:
        w(f"{r['name']:>36s} {r['field_chips']:6d} chips {r['correlated_chips']:18d} {r['window_chips']:6d} chips {r['clean_chips']:6d} chips = {r['clean_m']:5.2f} m {r['snr_cell_db']:8.2f} dB "
          f"{r['snr_grid_db']:18.2f} dB {r['snr_sim_db']:7.2f} dB {r['range_snr_m']:22.2f} m {r['sidelobe_rest_dbc']:15.1f} dBc {r['sidelobe_moving_dbc']:6.1f} dBc")
    w(f"  TRN_BL = {lt['beside_trn_bl']}, a target past its window (the table's own field is in section 3):")
    w(f"{'target at [chips]':>20s} {'range [m]':>10s} {'strongest on lags 0-' + str(lt['read_to_chips']) + ': chips road':>38s} {'simulation':>12s} {'shows at [chips]':>18s}")
    for r in lt["beyond"]:
        w(f"{r['delay_chips']:20d} {r['range_m']:10.2f} {db(r['level_closed']):35.1f} dB {db(r['level_sim']):9.1f} dB {_f(r['lag_closed'], '{:d}'):>18s}")
    w(f"  the worst a target anywhere past that window does: {db(lt['worst_level']):.1f} dB, from {lt['worst_delay_chips']} chips; its subfield is {lt['subfield_chips']} chips, "
      "where a target folds back whole.  The same field length, air time and SNR either way; the longer sequence has twice the clean zone, the ghost twice as far, "
      "and correlation windows twice as long (what that does to the bistatic rows' phase noise: section 7)")
    w("")
    ex = t["exchange"]
    xa, xb, xw = ex["one_exchange_a_frame"], ex["one_exchange_a_packet"], ex["one_way"]
    w("== 14. the bistatic exchange as the entry has it (ieee80211bf.dmg_bistatic_ppdu after spec_sources#59): row C's layout, and two beside it ==")
    w(f"  a BRP frame ({ex['frame_type']}; {ex['body_octets']} octets of body known) in an SC packet carries at least {ex['data_blocks']} SC blocks: {ex['data_chips']:g} chips, {ex['data_s'] * 1e6:.2f} us of data field")
    w(f"  the sounding packet is {ex['sounding_s'] * 1e6:.2f} us (it was {xw['packet_s'] * 1e6:.2f} without the data field); the BRP frame that comes back {ex['reply_s'] * 1e6:.2f} us; "
      f"SIFS {ex['sifs_s'] * 1e6:g} us between one station's frames, at most BRPIFS {ex['brpifs_s'] * 1e6:g} us before the other's")
    w(f"{'':>58s} {'air time':>12s} {'packet interval':>17s} {'unambiguous to +-':>22s} {'velocity resolution':>21s} {'the target sits at':>20s}")
    for name, r in ((f"row C in the table: {ex['layout']}", xa), ("beside: one exchange a packet, at row B's interval", xb), ("beside: one way, no data field (the table until now)", xw)):
        w(f"{name:>58s} {r['air'] * 100:10.2f} % {r['interval_s'] * 1e6:14.2f} us {r['velocity_max_mps']:18.2f} m/s {r['velocity_res_mps']:17.2f} m/s {r['target_bins']:15.2f} bins")
    w(f"  row C: {s.n_packets.value:g} frames at SIFS and one frame back hold the medium {xa['frame_s'] * 1e3:.3f} ms; {xa['air_min'] * 100:.2f} % if the frame back comes after SIFS.  "
      "The packets cannot be spread out, so the Doppler axis is the packet's own length: a shorter burst, a coarser velocity cell")
    w(f"  one exchange a packet: sounding, BRPIFS and the frame back take {xb['exchange_s'] * 1e6:.2f} us of the {xb['interval_s'] * 1e6:g} us ({'fits' if xb['fits_the_interval'] else 'DOES NOT FIT'}); "
      f"{xb['air_emitted'] * 100:.2f} % is emitted, the rest of the {xb['air'] * 100:.2f} % is the medium held through BRPIFS")
    w(f"  one way: {xw['air'] * 100:.2f} % on the TRN field, {xw['air_l_cef'] * 100:.2f} % read on the L-CEF with no TRN field behind the packet; an exchange has no such packet")
    da = ex["data_ahead"]
    w(f"  the data field ahead of the TRN field ({da['blocks']} blocks of random pi/2-BPSK symbols, Ga64 guard intervals: {da['data_chips']} chips; one packet, no noise; the first window opens {da['guard_chips']} chips into the field):")
    w(f"      {'path delay [chips]':>20s} {'':>24s} {'what the data field adds [dBc]':>32s} {'highest reading without it':>28s} {'with it':>10s}")
    for r in da["rows"]:
        w(f"      {r['delay_chips']:20d} {'inside the clean zone' if r['inside'] else 'past it':>24s} {r['added_dbc']:32.1f} {_no_signed_zero(r['bare_dbc']):28.1f} {_no_signed_zero(r['with_data_dbc']):10.1f}")
    w("      inside the clean zone the data never reaches a window: what is left is the tail of its last pulses.  Past it the guard block no longer holds the data off, "
      "but the reading there is the pair's own ghost (section 3); the data adds little to it")
    rp = ex["reply"]
    w("  the frame that comes back crosses the baseline the direct path crosses: " + "; ".join(f"{r['level_dbm']:.1f} dBm ({r['reading']}), {r['margin_db']:+.1f} dB" for r in rp["readings"])
      + f" against the sensitivity of MCS {rp['mcs']} ({rp['sensitivity_dbm']:g} dBm, dmg.rx_sensitivity_dbm); the sounding frames' data field has the same margin the other way")
    w("  not built: the frames' bits, the session's set-up (its first BRP packet is in control mode), what the frame back reports.  "
      "Not found in public material (spec_sources#59): the MAC header's length, a reply once per several exchanges, an exchange with no reply")
    w("")
    oc = t["sync_cfar"]
    c0 = oc["fields"][0]["cfar"]
    w(f"== 15. row C: the direct path with a carrier offset left on it, under the table's CA-CFAR (guard {c0['guard']}, train {c0['train']}, design Pfa {c0['pfa']:g}; "
      "chip-spaced lags; the receiver linear and the LO ideal: sums of maps) ==")
    est = oc["estimate"]
    label = {"rms": "the estimate's rms", "p95": "its 95 % point"}
    khz = lambda r: (label[r["which"]] + ": " if "which" in r else "") + _khz(r["cfo_hz"])      # noqa: E731
    rate = lambda v: f"{v:.2e}"                                    # noqa: E731
    w(f"  beside the sweep, two rows at what the receiver's estimate leaves at the direct path's SNR a chip ({est['snr_chip_db']:.2f} dB; section 8): "
      f"its rms {_khz(est['rms_hz'])} and the 95 % point of |error| {_khz(est['p95_hz'])}, each held over the burst")
    for f in oc["fields"]:
        cf, sl = f["cfar"], f["slow"]
        w(f"  {f['name']}: the direct path {f['direct_over_noise_db']:.2f} dB over a cell's noise in its own cell; read {f['read_lags_chips'][0]} to {f['read_lags_chips'][1]} chips from it "
          f"(a training ring clear of its own spot and of the zero-sidelobe zone's end); the table's target nearest lag {f['target_lag_chips']}")
        w(f"    its sidelobes in Doppler cell 0, over a cell's noise (cells +-1: {-f['beside_closed_db']:.2f} dB under, the {s.doppler_window} window; further cells: nothing)")
        w(f"{'offset':>30s} {'at the target lag: closed':>28s} {'simulated':>10s} {'worst lag read: closed':>24s} {'simulated':>10s} {'at lag':>7s} {'mean over the lags: closed':>28s} {'simulated':>10s} "
          f"{'two roads apart, top 20 dB':>28s} {'cells +-1: simulated':>22s}")
        for r in f["levels"] + f["at_estimate"]["levels"]:
            w(f"{khz(r):>30s} {r['at_target_db'][0]:25.2f} dB {r['at_target_db'][1]:7.2f} dB {r['worst_db'][0]:21.2f} dB {r['worst_db'][1]:7.2f} dB {r['worst_lag_chips']:7d} "
              f"{r['mean_db'][0]:25.2f} dB {r['mean_db'][1]:7.2f} dB {r['roads_db']:25.3f} dB {r['beside_db']:19.2f} dB")

        def at(x):
            if x["hz"] is None:
                return "not within the sweep"
            if not x["hz"]:
                return f"already without an offset ({x['sim_over_db']:+.2f} dB over the level)"
            return f"{x['hz'] / 1e3:.2f} kHz (the simulator there: {_no_signed_zero(x['sim_over_db'], 3):+.3f} dB off the level)"
        th = f["thresholds_hz"]
        w(f"    the offset that lifts a cell's floor by {s.desense_allowed_db.value:g} dB (the sidelobe {-f['allowed_db']:.2f} dB under the noise; closed form, the simulator run at it):")
        for name, k in (("cell 0", "cell0"), ("cells +-1", "beside")):
            w(f"      {name:>10s}: at the target's lag {at(th[k]['at_target'])}; at the worst lag read {at(th[k]['worst'])}")
        w(f"    false alarms a cell (closed without the direct path: {rate(cf['pfa_cell_closed'])}); closed: a non-central chi-square over the threshold the ring's share of the sidelobes raises; "
          f"counted: the CFAR on {cf['maps']} maps of noise with the direct path's frame added")
        w(f"{'offset':>30s} {'cell 0, all lags: closed':>26s} {'counted':>10s} {'cells +-1: closed':>20s} {'counted':>10s} {'further cells: closed':>22s} {'counted':>10s} "
          f"{'at the worst lag':>18s} {'cell 0: closed':>16s} {'counted':>10s} {'cells +-1: closed':>20s} {'counted':>10s} {'at the target lag, closed only: cell 0':>40s} {'cells +-1':>10s}")
        for r in cf["rows"] + f["at_estimate"]["cfar"]:
            w(f"{khz(r):>30s} {rate(r['cell0'][0]):>26s} {rate(r['cell0'][1]):>10s} {rate(r['beside'][0]):>20s} {rate(r['beside'][1]):>10s} {rate(r['elsewhere'][0]):>22s} {rate(r['elsewhere'][1]):>10s} "
              f"{r['worst']['lag_chips']:18d} {rate(r['worst']['cell0'][0]):>16s} {rate(r['worst']['cell0'][1]):>10s} "
              f"{rate(r['worst']['beside'][0]):>20s} {rate(r['worst']['beside'][1]):>10s} {rate(r['at_target_closed'][0]):>40s} {rate(r['at_target_closed'][1]):>10s}")
        w(f"      counted over {cf['cells']['cell0']} / {cf['cells']['beside']} / {cf['cells']['elsewhere']} cells; one lag is {cf['maps']} cells in cell 0 and {2 * cf['maps']} in cells +-1, "
          "so a count there resolves nothing under a few in a thousand")
        w(f"    a target on cell {sl['cell']:g} ({sl['velocity_mps']:.2f} m/s; read at lag {sl['rows'][0]['lag_chips']}): the SNR its own cell needs for Pd {sl['pd']:g} "
          f"(the table's closed form, nothing else in the map: {sl['need_table_db']:.2f} dB); closed: the sidelobe in its cell at any carrier phase against it, the ring's share in the threshold; "
          f"counted: {sl['draws']} draws")
        w(f"{'offset':>30s} {'the sidelobe in its cell':>26s} {'the ring raises the threshold':>30s} {'needs: closed':>16s} {'counted':>10s} {'more than without an offset: closed':>36s} {'counted':>10s}")
        for r in sl["rows"] + f["at_estimate"]["slow"]:
            w(f"{khz(r):>30s} {r['level_db']:23.2f} dB {r['ring_db']:27.3f} dB {_f(r['need_db'][0]):>13s} dB {_f(r['need_db'][1]):>7s} dB "
              f"{_f(None if r['loss_db'][0] is None else _no_signed_zero(r['loss_db'][0], 2)):>33s} dB {_f(None if r['loss_db'][1] is None else _no_signed_zero(r['loss_db'][1], 2)):>7s} dB")
        an = f["at_estimate"]["every_packet_anew"]
        w(f"    the estimate made anew on every packet -- what the entry was read on: mmw60_trx's receiver estimates on each packet, and it found one packet's error independent of the next's (mmw60_trx#97).  "
          f"Every packet's residual drawn on its own (Gaussian, rms {_khz(an['rms_hz'])}), each packet turned back by its own peak's phase; the direct path's sidelobes against a cell's noise, closed form / simulated ({an['frames']} frames):")
        heads = (f"at the worst lag ({an['worst_lag_chips']} chips)", "at the target's lag", "over the lags read")
        w(f"    {'':>34s} " + " ".join(f"{h:>28s}" for h in heads))
        for name, title in (("cell0", "Doppler cell 0"), ("beside", "cells +-1"), ("elsewhere", "every other cell")):
            r = an[name]
            w(f"    {title:>34s} " + " ".join(f"{r[k][0]:13.2f} dB {r[k][1]:8.2f} dB" for k in ("worst_db", "at_target_db", "mean_db")))
        w(f"    what is alike in every packet stays in cell 0 and beside it (the row without an offset above, nearly); the rest is spread over every cell, {-an['spread_db']:.1f} dB under its variance.  In the other cells the two roads are at most "
          f"{an['elsewhere']['roads_db']:.2f} dB apart on the lags within 10 dB of the worst ({an['elsewhere']['cells_averaged']} cells averaged a lag; cell 0 has {an['frames']}).  "
          f"The first-order step this replaces, without the turn back by the peak: {an['first_order_db']['worst']:.1f} / {an['first_order_db']['mean']:.1f} dB (worst lag / over the lags)")
        fa = an["false_alarms"]
        w(f"    so every cell's floor is up {an['rise_db']['worst']:.2f} dB at the worst lag, {an['rise_db']['at_target']:.2f} dB at the target's, {an['rise_db']['mean']:.2f} dB over the lags read.  "
          f"False alarms a cell, closed form only ({cf['pfa_cell_closed']:.2e} without the direct path): cell 0 {fa['cell0']:.2e}, cells +-1 {fa['beside']:.2e}, further off {fa['elsewhere']:.2e} over the lags and "
          f"{fa['elsewhere_worst']:.2e} at the worst lag -- where the maps' {fa['cells_at_worst_lag']} cells would hold {fa['elsewhere_worst'] * fa['cells_at_worst_lag']:.1f} alarms, too few to count")
    w("  the sweep's offsets are assumed; the two rows beside it are the estimate's, held over the burst (one estimate, used for all its packets): the worse case for the slow cells.  The entry itself is the other case, "
      "an estimate on every packet, read under each field above.  Which of the two a bistatic receiver is, is its design: the exchange gives every frame a preamble of its own.")
    w("  Not in either: the two LOs' phase noise on the same path (section 7's, and it adds to this), what the table's LO does to the estimate, a slow drift common to a burst's packets; "
      "estimating the offset inside the packet from the direct path itself is not built")
    w("")
    bd = t["bonded"]
    ra = bd["row_a"]
    cm = lambda x: f"{x * 100:.2f}"                                # noqa: E731
    w("== 16. the TRN row on bonded channels (jcas60.bonding: monostatic, the table's target and burst; a study -- none of it is a row of the table) ==")
    w(f"  the entry's TRN field on N_CB channels has Golay sequences TRN_BL x N_CB long at N_CB x {bd['single_chip_rate_hz'] / 1e9:g} GHz (edmg.trn_field): the field lasts as long, "
      "a chip is N_CB times shorter.  What no entry has yet (spec_sources#87) is taken as jcas60.bonding says: the wide channel's centre (the mean of its channels'), "
      f"the EDMG-CEF's length (the L-CEF's, {bd['edmg_cef_chips']:g} single-channel chips), the oxygen between the entry's points; the front end's numbers are the table's, "
      "which were measured on narrower bands")
    w(f"{'':>34s} {'band [GHz]':>14s} {'centre':>22s} {'chip rate':>10s} {'Golay length':>20s} {'units':>6s} {'field':>9s} {'packet':>9s} {'air share':>10s} {'clean to':>9s}")
    for r in bd["rows"]:
        w(f"{r['name']:>34s} {r['band_ghz'][0]:6.2f}-{r['band_ghz'][1]:5.2f} {r['carrier_ghz']:9.2f} {r['carrier_tag']:>12s} {r['chip_rate_hz'] / 1e9:6.2f} GHz "
          f"{str(r['trn_bl']) + ' x ' + str(r['n_cb']) + ' = ' + str(r['golay_length']):>20s} {r['units']:6g} {r['field_s'] * 1e6:6.2f} us {r['packet_s'] * 1e6:6.2f} us {r['air_share'] * 100:8.2f} % {r['clean_m']:7.1f} m")
    w(f"  range, as processed ({rw['the_tables']} window; cm): the cell c / (2 Rc), the -3 dB width of a target at rest -- closed form / read off one simulated packet -- and of the table's target, "
      f"which moves {cm(bd['rows'][0]['walk_m'])} cm in the burst -- closed form / read off the simulated map (no noise; the profile interpolated between the lags)")
    moving = f"at {bd['velocity_mps']:g} m/s: closed"
    w(f"{'':>34s} {'cell':>8s} {'at rest: closed':>18s} {'simulated':>10s} {moving:>20s} {'simulated':>10s}")
    for r in bd["rows"]:
        w(f"{r['name']:>34s} {cm(r['cell_m']):>8s} {cm(r['width_m']):>18s} {cm(r['width_sim_m']):>10s} {cm(r['width_moving_m']):>20s} {cm(r['width_moving_sim_m']):>10s}")
    w(f"{'row A (fmcw_radar, its report)':>34s} {cm(ra['cell_m']):>8s} {cm(ra['width_m']):>18s}")
    w(f"  under each reading of the rule, on the placement's own band (SNR of the cell, closed form; range for Pd {bd['pd']:g} by SNR alone -- past the clean range it is the clean range that ends it):")
    w(f"{'':>34s} {'communication limit: EIRP':>26s} {'SNR':>9s} {'range':>8s}   {'radar reading: EIRP':>20s} {'SNR':>9s} {'range':>8s} {'off-time needed / there is':>28s}   tier")
    for r in bd["rows"]:
        c, d = r["readings"]
        off = "none asked" if d["off_time_required_s"] is None else f"{d['off_time_required_s'] * 1e3:.1f} / {d['off_time_have_s'] * 1e3:.2f} ms"
        w(f"{r['name']:>34s} {c['eirp_dbm']:22g} dBm {c['snr_cell_db']:6.2f} dB {c['range_snr_m']:6.1f} m   {d['eirp_dbm']:16g} dBm {d['snr_cell_db']:6.2f} dB {d['range_snr_m']:6.1f} m {off:>28s}   "
          f"{d['tier']}" + ("" if d["cap_kind"] == "peak EIRP" else f" ({d['cap_kind']}: {d['cap_dbm']:g} dBm)"))
    w(f"{'row A (fmcw_radar, its report)':>34s} {'':>26s} {'':>9s} {'':>8s}   {ra['eirp_dbm']:16g} dBm {ra['snr_db']:6.2f} dB {ra['range_snr_m']:6.1f} m {'':>28s}   {ra['tier']}")
    w(f"  two roads, communication limit: the closed form on the sampling grid / the waveform simulation ({bd['rows'][0]['frames']} frames) / the difference; what the grid and the walk cost the closed form")
    for r in bd["rows"]:
        c = r["readings"][0]
        w(f"{r['name']:>34s} {c['snr_grid_db']:8.2f} dB {r['snr_sim_db']:8.2f} dB {r['paths_delta_db']:+7.2f} dB {r['straddle_db']:8.2f} dB")
    r0 = bd["rows"][0]
    w(f"  what the receiver pays (communication limit, conducted {r0['conducted_dbm']:g} dBm): isolation for the leakage to cost at most {bd['desense_db']:g} dB of sensitivity, closed form.  "
      f"The ADC keeps its samples a chip; its ENOB by mmw60_trx's model ({bd['bits_per_octave'][0]:g} bit less an octave) and by {bd['bits_per_octave'][1]:g} bit an octave beside")
    w(f"{'':>34s} {'ADC rate':>11s} {'ENOB':>6s} {'beside':>7s} {'compression':>12s} {'ADC':>9s} {'beside':>9s} {'LO phase noise':>15s} {'(residual)':>12s} {'LO at Rc / 2':>14s}   set by")
    for r in bd["rows"]:
        w(f"{r['name']:>34s} {r['adc_fs_hz'] / 1e9:6.2f} GS/s {r['enob']:6.2f} {r['enob_worse']:7.2f} {r['need_compression_db']:9.1f} dB {r['need_adc_db']:6.1f} dB {r['need_adc_worse_db']:6.1f} dB "
          f"{r['need_pn_db']:12.1f} dB {r['pn_residual_dbc']:8.1f} dBc {r['lo_at_half_rate_dbchz']:7.1f} dBc/Hz   {r['binding']}: {r['need_db']:.1f} dB")
    w(f"  with the {r0['isolation_db']:g} dB there is ({r0['isolation_what']}; leakage {r0['leak_dbm']:g} dBm): how far each lifts the floor, closed form / simulated (the first frame against the linear receiver's, the same noise)")
    w(f"{'':>34s} {'ADC: closed':>14s} {'simulated':>10s} {'LO phase noise: closed':>24s} {'simulated':>10s}   {'isolation':>10s}")
    for r in bd["rows"]:
        gap = r["isolation_db"] - r["need_db"]
        w(f"{r['name']:>34s} {r['adc_rise_closed_db']:11.2f} dB {r['adc_rise_sim_db']:7.2f} dB {r['pn_rise_closed_db']:21.2f} dB {r['pn_rise_sim_db']:7.2f} dB   "
          + (f"enough, by {gap:.1f} dB" if gap >= 0 else f"short by {-gap:.1f} dB"))
    lp = bd["lo_plateau"]
    w(f"  the leakage's residue grows with the band: the shared LO cancels on a path {bd['leak_delay_s'] * 1e9:g} ns long as 4 sin^2(pi f tau), which rises as f^2"
      + ("" if lp is None else f", and the table's LO file is still at {lp['level_dbchz']:.1f} dBc/Hz {lp['to_hz'] / 1e9:.2f} GHz out ({lp['past_dbchz']:g} dBc/Hz past that: the column above).  "
         "That plateau is mmw60_trx's model of the multiplier (its input's far-out noise, multiplied), taken here as common to transmitter and receiver")
      + "; compression is the envelope's and does not move with the band (closed form only in this section)")
    w("  sensitivity: the noise figure on the wide channel worse than the table's by " + " / ".join(f"{x:g}" for x in bd["nf_extra_db"]) + " dB -- SNR of the cell at the communication limit: "
      + "; ".join(f"{r['name'].split(':')[0]} " + " / ".join(f"{v:.2f}" for _, v in r["readings"][0]["nf_extra"]) + " dB" for r in bd["rows"][1:]))
    w("  not built: the bistatic rows on bonded channels, three channels (no sequences of that length in the entries), the Golay pair of 1024 that four channels with TRN_BL = 256 want, "
      "the communication rate on a wide channel (the air share above is a share of time only), the scene of example 04 on the finer grid")
    return "\n".join(L) + "\n"
