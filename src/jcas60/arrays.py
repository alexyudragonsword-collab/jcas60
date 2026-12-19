"""Milestone 1, first step: a transmit array.

One element cannot reach the communication limit: 12 dBm into 3.5 dBi (a
lambda/2 package antenna's element, ``jcas60.array_element``) is 15.5 dBm of
EIRP against 40 dBm.  N elements on a line, each behind its own PA and
steered in phase, add 20 log10(N) on boresight -- and with that a beam
that has to be pointed.  This module answers, for each N and under both
regulatory readings: the EIRP and the back-off, the SNR of the rows of the
comparison table, the beam's width, how many directions cover the field of
view, what a sweep of them costs in air time, and what the phase steering
does to a waveform 2.2 GHz wide (the squint) -- and what N power amplifiers
beside the receiver do to the monostatic row's leakage.

The array itself is arraytx's (``geometry``, ``beam``; vendored through
mmw60_trx): its geometry, its array factor, its steering and its far field.
Two roads where a conclusion is drawn (law 4): the textbook closed forms
against arraytx's numerical array factor for the width and the count of
beams; the closed-form link budget against the waveform simulation for the
SNR; a band integral against the sensing waveform driven element by element
and summed in the far field for the squint; the three leakage mechanisms in
closed form against the simulated receiver for the leakage.

The receiver stays one element here, and the table's rows are not replaced:
this is the comparison table's question asked again with N as a variable.
The element's gain is the one number of the front end that changes (the
table's single antenna has 10 dBi, an aperture wider than lambda/2):
``frontend.array_element`` swaps it in and keeps every other number; the
other elements of ``jcas60.array_element`` are sensitivity rows (section 6).
The element's pattern is arraytx's cos; the half-power widths the element's
own datasheet lists are narrower, and stand beside it as sensitivity rows
(section 2, ``jcas60.array_pattern``; closed form only): the table's pattern
is not replaced by them.
"""
from __future__ import annotations

import math
from functools import lru_cache

import numpy as np
from scipy.optimize import brentq

from . import budget as B
from . import config
from . import frontend as FE
from . import regulatory as R
from . import sources as S
from . import table as T
from . import wavesim as W
from .physconst import db
from .sources import derive
from .studies import _leak, _with_leakage_closed
from .vendor.mmw60.arraytx import beam as BM
from .vendor.mmw60.arraytx import geometry as G

KEY = "jcas60.array"
SCAN = "antenna60.li2021_onchip9x9_scan"
PATTERN = "jcas60.array_pattern"
RX_KEY = "jcas60.rx_array"


@lru_cache(maxsize=None)
def setup(case: int = 0):
    """The comparison table's set-up with the array's element in the place of the single antenna (law 2: the front
    end's other numbers are the same object's); ``case`` picks a row of ``jcas60.array_element``, 0 the baseline."""
    import dataclasses
    s = config.setup()
    return dataclasses.replace(s, fe=FE.array_element(s.fe, case))


def half_power() -> float:
    """The half-power width of a uniform aperture's beam in units of lambda / aperture and in sin(theta): twice the x
    at which sin(pi x) / (pi x) has fallen to 1 / sqrt(2) -- the textbook's 0.886 (arraytx's width is the same level)."""
    return 2.0 * brentq(lambda x: np.sinc(x) - math.sqrt(0.5), 1e-9, 1.0 - 1e-9)


def geometry(s, n: int, element: str | None = None) -> G.ArrayGeometry:
    return G.LinearArray(int(n), S.num(KEY + "#spacing_lambda").value, s.carrier_hz.value, element or str(S.raw(KEY + "#element_pattern")))


def beamwidth_closed_deg(n: int, spacing_lambda: float, theta0_deg: float = 0.0) -> float:
    """Half-power width of a continuous aperture as long as ``n`` elements, steered to ``theta0``:
    0.886 lambda / (n d cos theta0), in degrees (small angles: the array's own width is wider at small n)."""
    return math.degrees(half_power() / (n * spacing_lambda * math.cos(math.radians(theta0_deg))))


def beams_closed(n: int, spacing_lambda: float, fov_deg: float) -> float:
    """How many beams, crossing at half power, cover +-fov: in sin(theta) every beam is 0.886 / (n d / lambda) wide."""
    return 2.0 * math.sin(math.radians(fov_deg)) * n * spacing_lambda / half_power()


def beam_half_width_u(geom: G.ArrayGeometry, mode: str) -> float:
    """Half the -3 dB width of the array's own beam in u = sin(theta), read on boresight from arraytx's array factor.
    With phase steering at the carrier the pattern depends on u - u0 alone, so this is the same wherever the beam points."""
    iso = G.LinearArray(geom.n, geom.spacing_lambda, geom.f0_hz, "isotropic")
    return math.sin(math.radians(0.5 * BM.beamwidth_3db_deg(iso, 0.0, mode)))


def beams_placed(geom: G.ArrayGeometry, fov_deg: float, mode: str) -> list[float]:
    """The beams' directions: evenly spaced in sin(theta) by one -3 dB width (so that neighbours cross at -3 dB),
    centred, as many as it takes to cover +-fov."""
    if geom.n < 2:
        return [0.0]
    du = beam_half_width_u(geom, mode)
    m = math.ceil(math.sin(math.radians(fov_deg)) / du - 1e-9)
    return [math.degrees(math.asin((2 * k - (m - 1)) * du)) for k in range(m)]


def squint_closed_db(s, geom: G.ArrayGeometry, theta0_deg: float, mode: str) -> float:
    """What the correlation peak loses in the beam's own direction to the steering's frequency response: the
    raised-cosine spectrum, under the setup's range window, weighted by arraytx's ``beam_response`` (1 everywhere for
    true time delay)."""
    f = np.linspace(-1.0, 1.0, 4001)
    g = B.rc_spectrum(f, s.rolloff.value) * B.range_window_gain(f, s.rolloff.value, s.range_window)
    h = BM.beam_response(geom, theta0_deg, f * s.chip_rate_hz.value, mode)
    return -2.0 * db(abs(np.trapezoid(g * h, f)) / np.trapezoid(g, f))


def squint_sim_db(s, sim: W.Simulator, geom: G.ArrayGeometry, theta0_deg: float, mode: str) -> float:
    """The same from the waveform: the sensing field driven element by element (arraytx's ``steer``), summed in the
    far field in the beam's direction (``far_field``), correlated; against the same array on boresight."""
    x = np.fft.ifft(sim.tx_f)
    j = -sim.lag_lo

    def peak(theta):
        e = BM.far_field(BM.steer(x, geom, theta, sim.fs, mode), geom, theta, sim.fs) / geom.element_gain(theta)
        return abs(sim.correlate(e)[j])
    return -2.0 * db(peak(theta0_deg) / peak(0.0))


def leakage(s, bench, rows, readings) -> dict:
    """The monostatic row's leakage with N power amplifiers beside the receiver.  Every element is taken to leak into
    the receive antenna at the isolation one antenna has; with phase steering the N leakages are one waveform N times,
    so they add as phasors whose phases this library has no model of: between nothing and all in phase (the table's
    own formula, EIRP - G_t - isolation), with the sum of their powers 10 log10(N) under that.  The criteria are the
    comparison table's (compression, ADC, LO phase noise), at the level each sum leaves; at one array and one reading
    both sums are simulated with all three mechanisms on."""
    fe, sim = s.fe, bench.sim
    env = sim.unit_envelope(s.leak_delay_s.value)
    label, iso = fe.isolation_db[-1]
    sums = (("sum of powers", 1.0), ("all in phase", 0.0))

    def effective(eirp, n, share):
        return derive(eirp.value - share * db(n), "EIRP - 10 log10(N) (the leakages' powers add)" if share else "EIRP (the leakages add in phase)", eirp, unit="dBm")
    out = []
    for r in rows:
        for p in r["readings"]:
            per, link = [], B.link(s, "monostatic", p["eirp_dbm"])
            for name, share in sums:
                cost = B.monostatic_cost(s, effective(p["eirp_dbm"], r["n"], share), env)
                leak = cost.conducted_dbm.value - iso.value
                per.append({"sum": name, "leak_dbm": leak, "need_db": cost.need_db.value, "binding": cost.binding, "shortfall_db": cost.need_db.value - iso.value,
                            "snr_closed_db": link.snr_grid_db.value + _with_leakage_closed(s, link, cost, env, leak)["snr_change_db"]})
            out.append({"n": r["n"], "limit": p["limit"], "eirp_dbm": p["eirp_dbm"].value, "snr_no_leak_db": link.snr_grid_db.value, "sums": per})
    nw, rd = int(S.num(KEY + "#simulated_elements").value), readings[0]
    eirp = next(p["eirp_dbm"] for r in rows if r["n"] == nw for p in r["readings"] if p["limit"] == rd.name)
    link = B.link(s, "monostatic", eirp)
    g, tgt, _ = bench.paths("monostatic", link, 0.0)
    near = int(round(g.delay_s * sim.fs))
    opt = bench.options("monostatic", adc_enob=s.adc_enob.value, lo="shared", rx_p1db_dbm=fe.p1db_inband_dbm.value)
    alone = bench.read([tgt], bench.options("monostatic"), near, strong=())
    roads = []
    for name, share in sums:
        cost = B.monostatic_cost(s, effective(eirp, nw, share), env)
        leak = cost.conducted_dbm.value - iso.value
        c = _with_leakage_closed(s, link, cost, env, leak)
        got = bench.read([tgt, _leak(s, leak)], opt, near)
        # the same with the target this much stronger: where the SNR is low the simulated peak reads high, the floor does not
        up = S.num(KEY + "#check_target_up_db").value
        loud = bench.read([W.Path(tgt.power_dbm + up, tgt.delay_s, tgt.path_rate_mps, tgt.name), _leak(s, leak)], opt, near)
        roads.append({"sum": name, "leak_dbm": leak, "snr_closed_db": link.snr_grid_db.value + c["snr_change_db"], "snr_sim_db": got["snr_db"],
                      "echo_db": c["echo_db"], "pn_over_thermal_db": c["pn_over_thermal_db"], "adc_over_thermal_db": c["adc_over_thermal_db"],
                      "floor_sim_dbm": got["floor_dbm"], "up_db": up, "loud_snr_closed_db": link.snr_grid_db.value + up + c["snr_change_db"],
                      "loud_snr_sim_db": loud["snr_db"], "loud_floor_sim_dbm": loud["floor_dbm"]})
    return {"rows": out, "roads": roads, "isolation_label": label, "isolation_db": iso.value, "n": nw, "limit": rd.name, "eirp_dbm": eirp.value,
            "snr_no_leak_closed_db": link.snr_grid_db.value, "snr_no_leak_sim_db": alone["snr_db"]}


def _above_rounding(loss_db: float) -> float:
    """A loss that is nothing but floating rounding (true time delay: the steering has no frequency response) is
    reported as zero, not as a reading: its last digits differ between numpy versions."""
    return loss_db if loss_db > 1e-9 else 0.0


def scan_loss(geom: G.ArrayGeometry) -> dict:
    """The element's pattern one way (the loss a large array's beam takes when scanned) against a 60 GHz array's own
    scanned peaks (li2021's 9 x 9 on-chip array, simulated: E and H planes), at the angles that entry has."""
    angles = [float(a) for a in S.raw(SCAN + "#scan_deg")]
    e, h = (np.asarray(S.raw(f"{SCAN}#{p}_peak_dbi"), dtype=float) for p in ("e", "h"))
    return {"angles_deg": angles, "cos_db": [0.0 - 2.0 * db(geom.element_gain(a)) for a in angles],
            "e_db": list(e[0] - e), "h_db": list(h[0] - h), "e_at_deg": [float(x) for x in S.raw(SCAN + "#e_peak_at_deg")],
            "h_at_deg": [float(x) for x in S.raw(SCAN + "#h_peak_at_deg")], "n": int(S.num(SCAN + "#n_elements").value),
            "spacing_lambda": S.num(SCAN + "#spacing_lambda").value}


def pattern_exponent(hpbw_deg: float) -> float:
    """m of the power pattern cos^m(theta) that is at half power ``hpbw / 2`` off broadside (arraytx's cos element,
    amplitude cos(theta), is m = 2: half power at 45 deg)."""
    return math.log(0.5) / math.log(math.cos(math.radians(0.5 * hpbw_deg)))


def pattern_loss_db(m: float, theta_deg: float) -> float:
    """One way, dB below broadside, of the power pattern cos^m(theta)."""
    return 0.0 - m * db(math.cos(math.radians(theta_deg)))


def _hpbw(reference: str) -> tuple[float, float, float]:
    """A half-power width's (min, picked column, max) by reference; the list's order is checked against the entry's unit."""
    columns = [str(c) for c in S.raw(PATTERN + "#columns")]
    key = reference.partition("#")[0]
    if "(" + ", ".join(columns) + ")" not in S.entry(key).unit:
        raise ValueError(f"{key}: its unit no longer says its lists are ({', '.join(columns)})")
    v = [float(x) for x in S.raw(reference)]
    return v[0], v[columns.index(str(S.raw(PATTERN + "#column")))], v[-1]


def pattern_sensitivity(geom: G.ArrayGeometry, widest: dict, angles: list[float]) -> dict:
    """The element's pattern as a sensitivity (closed form only).  The table's pattern is arraytx's cos; the datasheet
    that gave the element's gain lists half-power widths narrower than cos's.  Each is drawn here as the power pattern
    cos^m through its half-power point (``jcas60.array_pattern``): the point is the datasheet's, the shape past it this
    library's.  Per row: where half power is, the one-way loss at ``angles``, and how many of the widest array's placed
    beams lie inside half power; per plane, the loss both ways at example 03's target."""
    target = S.num(RX_KEY + "#target_angle_deg").value
    beams = widest["beam_directions_deg"]

    def inside(half_deg):
        return sum(1 for b in beams if abs(b) <= half_deg + 1e-9)
    half_cos = brentq(lambda th: 2.0 * db(geom.element_gain(th)) - db(0.5), 0.0, max(angles))
    rows = [{"name": f"{geom.element_pattern} (the rows above)", "half_deg": half_cos, "half_range_deg": None, "m": pattern_exponent(2.0 * half_cos),
             "loss_db": [0.0 - 2.0 * db(geom.element_gain(a)) for a in angles], "at_target_db": 0.0 - 2.0 * db(geom.element_gain(target)), "beams_inside": inside(half_cos)}]
    for c in S.raw(PATTERN + "#cases"):
        lo, at, hi = _hpbw(str(c["hpbw"]))
        m = pattern_exponent(at)
        rows.append({"name": str(c["name"]), "half_deg": 0.5 * at, "half_range_deg": (0.5 * lo, 0.5 * hi), "m": m,
                     "loss_db": [pattern_loss_db(m, a) for a in angles], "at_target_db": pattern_loss_db(m, target), "beams_inside": inside(0.5 * at)})
    by = {r["name"]: r for r in rows}
    two_way = [{"name": geom.element_pattern, "db": 2.0 * rows[0]["at_target_db"]}]
    for pair in S.raw(PATTERN + "#planes"):
        tx, rx = (str(x) for x in pair)
        two_way.append({"name": tx.partition(",")[0], "db": by[tx]["at_target_db"] + by[rx]["at_target_db"]})
    return {"entry": str(S.raw(PATTERN + "#cases")[0]["hpbw"]).partition("#")[0], "column": str(S.raw(PATTERN + "#column")), "model": str(S.raw(PATTERN + "#model")),
            "n": widest["n"], "beams": len(beams), "target_deg": target, "rows": rows, "two_way": two_way}


def element_sensitivity(readings) -> list[dict]:
    """Every element of ``jcas60.array_element`` (closed form only): one element's EIRP, the fewest elements that reach
    each regulatory limit, and row B's SNR(cell) at 5 m with one element and at the limit (the receiver one element)."""
    out = []
    for i, (name, tx, rx) in enumerate(FE.element_cases()):
        si = setup(i)
        one = si.fe.eirp_max_dbm
        per = []
        for rd in readings:
            n = max(1, math.ceil(undb_amp(rd.cap_dbm.value - one.value) - 1e-9))
            single = derive(min(one.value, rd.cap_dbm.value), "min(EIRP of one element, cap)", one, rd.cap_dbm, unit="dBm")
            per.append({"limit": rd.name, "n_reach": n, "snr_one_db": [B.link(si, "monostatic", single, field=f).snr_cell_db.value for f in (si.field, si.trn_field)],
                        "snr_limit_db": [B.link(si, "monostatic", rd.cap_dbm, field=f).snr_cell_db.value for f in (si.field, si.trn_field)]})
        out.append({"name": name, "tx_dbi": tx.value, "rx_dbi": rx.value, "tag": tx.tag, "one_element_eirp_dbm": one.value, "readings": per})
    return out


ISOLATION_PARTS = ("antenna60.bgt60atr24aip_aip", "antenna60.bgt60cutr13aip_aip", "antenna60.bgt60ltr11aip_aip")


def isolation_element() -> list[dict]:
    """The TX-to-RX isolation of single package-antenna parts (their datasheets, typical): one transmitting and one
    receiving element side by side, against the isolation section 5 takes (antenna arrays with EBG)."""
    return [{"part": k.split(".")[1].removesuffix("_aip"), "isolation_db": S.num(k + "#tx_rx_isolation_db_typ", "dB").value} for k in ISOLATION_PARTS]


def undb_amp(x_db: float) -> float:
    return 10.0 ** (x_db / 20.0)


@lru_cache(maxsize=1)
def build() -> dict:
    s = setup()
    fe = s.fe
    spacing, mode = S.num(KEY + "#spacing_lambda").value, str(S.raw(KEY + "#steering"))
    fov, readings, drop = S.num(KEY + "#field_of_view_deg").value, R.readings(s), S.num(KEY + "#crossover_db").value
    if drop != 3 or S.num(KEY + "#rx_elements").value != 1:
        raise ValueError("arraytx's beam width is the half-power one (3 dB), and the receiver here is one antenna")
    fields = (("L-CEF", s.field), ("TRN field", s.trn_field))
    rows = []
    for n in (int(x) for x in S.raw(KEY + "#tx_elements")):
        geom = geometry(s, n)
        full = derive(fe.eirp_max_dbm.value + 2.0 * db(n), "EIRP of one element + 20 log10(N)", fe.tx_power_dbm, fe.tx_gain_dbi, unit="dBm")
        beams = beams_placed(geom, fov, mode)
        per = []
        for rd in readings:
            eirp = derive(min(full.value, rd.cap_dbm.value), "min(EIRP of one element + 20 log10(N), cap)", full, rd.cap_dbm, unit="dBm")
            per.append({"limit": rd.name, "cap_dbm": rd.cap_dbm.value, "eirp_dbm": eirp, "backoff_db": full.value - eirp.value,
                        "fields": [{"field": name, "snr_cell_db": B.link(s, "monostatic", eirp, field=f).snr_cell_db.value,
                                    "air_one_beam": R.air_time(s, rd, f).fraction.value,
                                    "air_sweep": R.air_time(s, rd, f).fraction.value * len(beams)} for name, f in fields]})
        rows.append({"n": n, "eirp_full_dbm": full.value, "readings": per,
                     "width_closed_deg": beamwidth_closed_deg(n, spacing) if n > 1 else None,
                     "width_deg": BM.beamwidth_3db_deg(G.LinearArray(n, spacing, s.carrier_hz.value, "isotropic"), 0.0, mode) if n > 1 else None,
                     "beams_closed": beams_closed(n, spacing, fov) if n > 1 else 1.0,
                     "beams_array": math.sin(math.radians(fov)) / beam_half_width_u(geom, mode) if n > 1 else 1.0, "beams": len(beams), "beam_directions_deg": beams,
                     "sweeps_per_s_at_one_beams_air_time": s.frames_per_s.value / len(beams),
                     "scan_loss_edge_db": -2.0 * db(geom.element_gain(fov))})
    scan = scan_loss(geometry(s, 1))
    pattern = pattern_sensitivity(geometry(s, 1), rows[-1], scan["angles_deg"])
    # the squint, on the widest array: phase steering against true time delay, both roads
    ns = int(S.num(KEY + "#squint_elements").value)
    gs = geometry(s, ns)
    bench = T._Bench(s)
    squint = [{"field": name, "n": ns, "theta_deg": th, "mode": m, "closed_db": _above_rounding(squint_closed_db(s, gs, th, m)),
               "sim_db": _above_rounding(squint_sim_db(s, bench.sim_for(f), gs, th, m))}
              for name, f in fields for th in (0.5 * fov, fov) for m in (mode, "ttd")]
    edge_hz = 0.5 * (1.0 + s.rolloff.value) * s.chip_rate_hz.value
    # the SNR on the second road, at the array that reaches the communication limit (no leakage: the link alone)
    nw = int(S.num(KEY + "#simulated_elements").value)
    rd = readings[0]
    eirp = next(p["eirp_dbm"] for r in rows if r["n"] == nw for p in r["readings"] if p["limit"] == rd.name)
    roads = []
    for name, f in fields:
        sim = bench.sim_for(f)
        link = B.link(s, "monostatic", eirp, field=f)
        g, tgt, _ = bench.paths("monostatic", link, 0.0)
        got = bench.read([tgt], bench.options("monostatic"), int(round(g.delay_s * sim.fs)), strong=(), sim=sim)
        roads.append({"field": name, "n": nw, "limit": rd.name, "eirp_dbm": eirp.value, "snr_grid_db": link.snr_grid_db.value, "snr_sim_db": got["snr_db"]})
    return {"setup": s, "rows": rows, "squint": squint, "squint_band_edge_deg": math.degrees(math.tan(math.radians(fov)) * edge_hz / s.carrier_hz.value),
            "roads": roads, "leakage": leakage(s, bench, rows, readings), "fov_deg": fov, "air_limit": readings[0].name, "mode": mode, "spacing_lambda": spacing, "element": str(S.raw(KEY + "#element_pattern")),
            "one_element_eirp_dbm": fe.eirp_max_dbm.value, "element_dbi": (fe.tx_gain_dbi.value, fe.rx_gain_dbi.value), "frames_per_s": s.frames_per_s.value,
            "scan": scan, "pattern": pattern, "sensitivity": element_sensitivity(readings), "isolation_element": isolation_element()}


def render(t: dict | None = None) -> str:
    from . import ENGINE_BANNER, WORDING
    t = t or build()
    L: list[str] = []
    w = L.append
    w(ENGINE_BANNER)
    w(WORDING)
    w("")
    w(f"== 1. a transmit array of N elements (line, {t['spacing_lambda']:g} lambda apart, {t['element']} element pattern, {t['mode']} steering; one receive element; "
      f"an element of {t['element_dbi'][0]:g} dBi radiates {t['one_element_eirp_dbm']:g} dBm EIRP at full power) ==")
    lim = [p["limit"] for p in t["rows"][0]["readings"]]
    w(f"{'N':>4s} {'full EIRP':>11s} " + " ".join(f"{name + ': EIRP, back-off, SNR L-CEF / TRN':>58s}" for name in lim))
    for r in t["rows"]:
        cells = " ".join(f"{p['eirp_dbm'].value:22.2f} dBm {p['backoff_db']:6.2f} dB {p['fields'][0]['snr_cell_db']:8.2f} / {p['fields'][1]['snr_cell_db']:.2f} dB" for p in r["readings"])
        w(f"{r['n']:4d} {r['eirp_full_dbm']:7.2f} dBm {cells}")
    w("  SNR(cell) of row B at 5 m, closed form; the receiver is one element, so the array's gain is on the way out only")
    w(f"  the element: {t['sensitivity'][0]['name']}, {t['element_dbi'][0]:g} / {t['element_dbi'][1]:g} dBi transmit / receive; the table's single antenna is section 6's last row")
    w("")
    w(f"== 2. the beam, and how many of them cover +-{t['fov_deg']:g} deg (adjacent beams crossing at -3 dB) ==")
    w(f"{'N':>4s} {'-3 dB width on boresight: closed':>34s} {'arraytx':>10s} {'beams: closed':>15s} {'arraytx':>9s} {'placed':>8s} {'loss at the edge of view':>26s} "
      f"{'air time of a sweep, ' + format(t['frames_per_s'], 'g') + ' sweeps/s: L-CEF / TRN':>52s} {'sweeps/s at one beam’s air time':>34s}")
    for r in t["rows"]:
        a = r["readings"][0]["fields"]
        w(f"{r['n']:4d} " + (f"{r['width_closed_deg']:30.2f} deg {r['width_deg']:6.2f} deg" if r["width_deg"] is not None else f"{'—':>34s} {'—':>10s}")
          + f" {r['beams_closed']:15.2f} {r['beams_array']:9.2f} {r['beams']:8d} {r['scan_loss_edge_db']:23.2f} dB {a[0]['air_sweep'] * 100:41.2f} / {a[1]['air_sweep'] * 100:.2f} % "
          f"{r['sweeps_per_s_at_one_beams_air_time']:28.2f}")
    w("  closed: 0.886 lambda / (N d) wide, 2 sin(fov) N d / (0.886 lambda) of them; arraytx: the same from its array factor's own width; placed: evenly in sin(theta), one width apart, centred")
    w(f"  the loss at the edge of view is the element's pattern, one way; a sweep sends one sensing frame per beam (air time under the {t['air_limit']})")
    w("  closed is the continuous aperture's width: the array's own is wider at small N (two elements: 60 deg, not 50.8)")
    sc = t["scan"]
    w(f"  the element's pattern against a 60 GHz array's own scanned peak (li2021, {sc['n']} elements {sc['spacing_lambda']:g} lambda apart, simulated), dB below broadside:")
    w("    scanned to   " + " ".join(f"{a:6.0f}" for a in sc["angles_deg"]) + "  deg")
    w("    cos, one way " + " ".join(f"{v:6.2f}" for v in sc["cos_db"]))
    w("    li2021 E     " + " ".join(f"{v:6.2f}" for v in sc["e_db"]) + "   (peak at " + " / ".join(f"{a:g}" for a in sc["e_at_deg"]) + " deg)")
    w("    li2021 H     " + " ".join(f"{v:6.2f}" for v in sc["h_db"]) + "   (peak at " + " / ".join(f"{a:g}" for a in sc["h_at_deg"]) + " deg)")
    pt = t["pattern"]
    w(f"  sensitivity (closed form only): the half-power widths the element's own datasheet lists ({pt['entry']}, {pt['column']}), each drawn as a power pattern {pt['model']}; one way, dB below broadside")
    w(f"    {'':22s} {'half power at (min ... max)':>30s} {'m':>6s}   " + " ".join(f"{a:6.0f}" for a in sc["angles_deg"]) + f"  deg {'beams of N = ' + str(pt['n']) + ' inside half power':>34s}")
    for q in pt["rows"]:
        rng = f" ({q['half_range_deg'][0]:.1f} ... {q['half_range_deg'][1]:.1f})" if q["half_range_deg"] else ""
        w(f"    {q['name']:22s} {'+-' + format(q['half_deg'], '.1f') + ' deg' + rng:>30s} {q['m']:6.2f}   " + " ".join(f"{v:6.2f}" for v in q["loss_db"]) + f"      {q['beams_inside']:>28d} of {pt['beams']}")
    w(f"    both ways at {pt['target_deg']:g} deg (example 03's target): " + ", ".join(f"{q['name']} {q['db']:.2f} dB" for q in pt["two_way"]))
    w(f"    the half-power points are the datasheet's; past them the shape is this library's ({PATTERN}): one point per plane is all the datasheet gives, and the H plane's tens of dB at the edge of view are an extrapolation, not a measurement")
    w("    the table's pattern stays cos: these rows say how far the edge-of-view loss above and example 03's pattern loss would move, not which pattern is right")
    w("")
    sq = t["squint"]
    w(f"== 3. phase steering over the occupied band: the squint (N = {sq[0]['n']}; the band's edge points {t['squint_band_edge_deg']:.2f} deg off at the edge of view) ==")
    w(f"{'field':>12s} {'steered to':>12s} {'steering':>10s} {'peak lost: closed':>20s} {'waveform':>10s}")
    for q in sq:
        w(f"{q['field']:>12s} {q['theta_deg']:8.1f} deg {q['mode']:>10s} {q['closed_db']:17.4f} dB {q['sim_db']:7.4f} dB")
    win = t["setup"].range_window
    under = "" if win == "rect" else f", under the range window ({win}: the band's edges, where the squint is, weigh less)"
    w(f"  closed: the raised-cosine spectrum{under} weighted by the steering's response in the beam's direction; waveform: the field driven element by element and summed in the far field")
    w("")
    w("== 4. the link on the two roads at the array that reaches the communication limit (no leakage) ==")
    for q in t["roads"]:
        w(f"  {q['field']:10s} N = {q['n']}, {q['limit']}, EIRP {q['eirp_dbm']:.2f} dBm: closed on the grid {q['snr_grid_db']:.2f} dB, simulated {q['snr_sim_db']:.2f} dB, "
          f"difference {q['snr_sim_db'] - q['snr_grid_db']:+.2f} dB")
    w("")
    k = t["leakage"]
    w(f"== 5. the monostatic row: N power amplifiers beside the receiver (each element leaks at the isolation one antenna has; {k['isolation_label']}: {k['isolation_db']:g} dB) ==")
    w(f"{'N':>4s} {'limit':>22s} {'EIRP':>10s} {'SNR, no leakage':>16s} " + " ".join(f"{name + ': leakage, isolation needed, short by, SNR left':>62s}" for name in (q["sum"] for q in k["rows"][0]["sums"])))
    for r in k["rows"]:
        w(f"{r['n']:4d} {r['limit']:>22s} {r['eirp_dbm']:6.2f} dBm {r['snr_no_leak_db']:13.2f} dB " + " ".join(
            f"{q['leak_dbm']:22.2f} dBm {q['need_db']:8.2f} dB {q['shortfall_db']:+7.2f} dB {q['snr_closed_db']:8.2f} dB" for q in r["sums"]))
    w(f"  row B (L-CEF) at 5 m, SNR on the grid, closed form with the limiter, the LO's phase noise and the ADC at once; what binds the isolation everywhere: {', '.join(sorted({q['binding'] for r in k['rows'] for q in r['sums']}))}")
    w("  the N leakages are one waveform N times: they add as phasors, anywhere from nothing to all in phase, and the phases move with the beam; this library has no model of them")
    w(f"  both roads at N = {k['n']}, {k['limit']}, EIRP {k['eirp_dbm']:.2f} dBm, with the limiter, the LO's phase noise and the ADC on "
      f"(no leakage: closed {k['snr_no_leak_closed_db']:.2f} dB, simulated {k['snr_no_leak_sim_db']:.2f} dB):")
    for q in k["roads"]:
        w(f"    {q['sum']:14s} leakage {q['leak_dbm']:7.2f} dBm: closed {q['snr_closed_db']:.2f} dB, simulated {q['snr_sim_db']:.2f} dB, difference {q['snr_sim_db'] - q['snr_closed_db']:+.2f} dB "
          f"(closed: echo {q['echo_db']:+.2f} dB, phase noise {q['pn_over_thermal_db']:+.2f} dB and ADC {q['adc_over_thermal_db']:+.2f} dB against the thermal floor)")
    w(f"  the target {k['roads'][0]['up_db']:g} dB stronger, the same leakage: " + "; ".join(
        f"{q['sum']} closed {q['loud_snr_closed_db']:.2f} dB, simulated {q['loud_snr_sim_db']:.2f} dB ({q['loud_snr_sim_db'] - q['loud_snr_closed_db']:+.2f} dB; the floor moves {q['loud_floor_sim_dbm'] - q['floor_sim_dbm']:+.2f} dB)"
        for q in k["roads"]))
    w("  so where the SNR is near 12 dB the simulated peak reads high, the floor does not: the in-phase difference is the reading, not the closed form (cairn/LOG.md, 2026-12-04)")
    iso = t["isolation_element"]
    w("  one transmitting and one receiving package antenna side by side have less isolation than this section takes: "
      + ", ".join(f"{q['part']} {q['isolation_db']:g} dB" for q in iso) + " (datasheets, typ): every 'short by' above grows by " + " / ".join(f"{k['isolation_db'] - q['isolation_db']:g}" for q in iso) + " dB")
    w("")
    sen = t["sensitivity"]
    w("== 6. the element's gain (closed form only; the first row is the one above) ==")
    w(f"{'element':>32s} {'tx / rx':>13s} {'one element':>12s} " + " ".join(f"{p['limit'] + ': N to reach, SNR one element, at the limit (L-CEF / TRN)':>78s}" for p in sen[0]["readings"]))
    for e in sen:
        w(f"{e['name']:>32s} {e['tx_dbi']:5.1f} / {e['rx_dbi']:4.1f} dBi {e['one_element_eirp_dbm']:8.2f} dBm " + " ".join(
            f"{p['n_reach']:31d} {p['snr_one_db'][0]:9.2f} / {p['snr_one_db'][1]:.2f} dB {p['snr_limit_db'][0]:13.2f} / {p['snr_limit_db'][1]:.2f} dB" for p in e["readings"]))
    w("  N to reach: the fewest elements whose full-power EIRP meets the limit (any N, not only the rows of section 1); SNR(cell) of row B at 5 m, the receiver one element")
    w("  the 0.6 lambda patch's spacing is not this array's; the table's 10 dBi has an aperture wider than lambda/2 and does not fit the array")
    return "\n".join(L) + "\n"
