"""Milestone 1, second step: a receive array.

Example 02 put N power amplifiers on the transmit side: 20 log10(N) of EIRP,
capped by the rule, paid for with a beam that has to be swept.  This module
puts N receive chains behind N elements instead -- each with its own ADC,
all on one LO, the beams formed in arithmetic afterwards -- and asks:

1. what each way of spending N elements buys, under both regulatory readings
   and at the same air time: one transmit antenna with N receivers, N
   transmitters swept with one receiver, and both;
2. whether the simulated chains, combined, give the SNR the closed form says,
   and how well the combination tells the target's direction (against the
   Cramer-Rao bound);
3. what the transmit leakage does when it enters every chain: each chain
   compresses on its own, the phase-noise residue riding on the leakage is
   common to all of them (one LO, one waveform) and adds as the leakage's
   phases across the elements make it;
4. what a combiner that puts a null on the leakage gets back: the leakage is
   one waveform, so across the chains it is one complex vector whatever its
   phases are, and the data give it -- by projection (the vector read off
   the zero-Doppler ridge) and adaptively (the covariance of the map's floor);
5. the same with two leakage paths -- the direct one and a near reflector --
   which a single vector no longer holds: the leakage's subspace read off
   the ridge over a few lags, against the adaptive weights;
6. what a null does to the direction: the error of each combiner's angle
   estimate from one frame, against the Cramer-Rao bound;
7. the target in the adaptive weights' own training cells, with the beam
   pointed off it by a degree or two;
8. what the chains' gain and phase mismatch does to the direction (a bias
   that frames do not average away);
9. how sections 1 and 2 move with the element's gain.

The array is arraytx's geometry (vendored through mmw60_trx), the element and
the spacing are example 02's (``jcas60.array``, ``jcas60.array_element``: the
transmitting antenna is one such element too), and the receive chains are
the table's receiver N times.  Two roads where a conclusion is drawn (law 4);
the table's rows are not replaced.
"""
from __future__ import annotations

import math
from functools import lru_cache

import numpy as np
from scipy.optimize import brentq, minimize_scalar

from . import arrays as AR
from . import budget as B
from . import regulatory as R
from . import sources as S
from . import table as T
from . import wavesim as W
from .physconst import C0, db, undb
from .studies import _with_leakage_closed
from .vendor.fmcw_radar.processing import rd as _rd
from .vendor.mmw60.arraytx import beam as BM

KEY = "jcas60.rx_array"
MISMATCH = "jcas60.rx_mismatch"


# ----------------------------------------------------------------------------- the chains and their combination
def weights(s, geom, theta_deg: float) -> np.ndarray:
    """The combiner's weights for a look at ``theta``: each chain turned back by the carrier phase its element's
    position gives a wave from there (arraytx's ``delays_s``: element k hears it that much earlier)."""
    return np.exp(-2j * np.pi * s.carrier_hz.value * geom.delays_s(theta_deg))


def chains(s, sim: W.Simulator, geom, sources, index: int, **options) -> np.ndarray:
    """The correlator outputs of every chain for one frame, (elements, packets, lags).  ``sources`` is a list of
    (path, direction): each chain receives every path advanced by its element's position towards that direction.
    The chains share the frame's LO (one ``seed``); each has its own thermal noise (``noise_seed``)."""
    seed = int(s.sim["seed"])
    out = []
    for k in range(geom.n):
        paths = [W.Path(p.power_dbm, p.delay_s - float(geom.delays_s(th)[k]), p.path_rate_mps, p.name) for p, th in sources]
        out.append(sim.frame(paths, W.Options(seed=seed, noise_seed=seed + 1 + k, **options), index).cir)
    return np.array(out)


def combined(s, sim: W.Simulator, geom, cirs: np.ndarray, theta_deg: float) -> W.Frame:
    """The chains summed with the look's weights: one frame, as one receiver would have delivered it."""
    cir = np.tensordot(weights(s, geom, theta_deg), cirs, axes=1)
    return W.Frame(cir=cir, lags_per_chip=sim.osr, lag0=-sim.lag_lo, rd=_rd.doppler_fft(cir, s.doppler_window, 1))


def angle_bound_deg(s, geom, theta_deg: float, snr_element_db: float) -> float:
    """The Cramer-Rao bound on the direction of one target from one frame of a uniform line array: the phase step
    between neighbours is a frequency along the array, var >= 6 / (SNR N (N^2 - 1)), and d(step)/d(theta) is
    2 pi (d / lambda) cos(theta).  ``snr_element_db``: the target's SNR in its cell on one chain."""
    n = geom.n
    step = math.sqrt(6.0 / (undb(snr_element_db) * n * (n * n - 1)))
    return math.degrees(step / (2.0 * math.pi * geom.spacing_lambda * math.cos(math.radians(theta_deg))))


def angle_slope(s, geom, x: np.ndarray, metric: np.ndarray, theta_deg: float) -> float:
    """The sign and the zero of d/dtheta |a^H M x|^2 / (a^H M a): (2 Re(p^* a'^H M x) q - |p|^2 2 Re(a'^H M a)), with
    p = a^H M x and q = a^H M a > 0 -- the derivative times q^2, per degree.  The signature's phase is 2 pi fc times
    the element's delay, which goes as sin(theta); its derivative is that delay at 90 deg times cos(theta)."""
    a = np.conj(weights(s, geom, theta_deg))
    da = 1j * 2.0 * np.pi * s.carrier_hz.value * geom.delays_s(90.0) * math.cos(math.radians(theta_deg)) * math.radians(1.0) * a
    y, ma = metric @ x, metric @ a
    p, q = np.vdot(a, y), np.vdot(a, ma).real
    return float(2.0 * (np.conj(p) * np.vdot(da, y)).real * q - abs(p) ** 2 * 2.0 * np.vdot(da, ma).real)


def angle_estimate_deg(s, geom, x: np.ndarray, near_deg: float, half_width_deg: float, metric: np.ndarray | None = None) -> float:
    """The direction at which |a^H M x|^2 / (a^H M a) is largest inside the main lobe around ``near_deg``: maximum
    likelihood for one target in noise of covariance M^-1 -- M = I (None) conventional, the projector after a null,
    the inverse floor covariance adaptive.  A bounded search finds the peak, and the peak is then solved for as the
    root of the derivative: a maximum is flat, so the search alone leaves it uncertain by sqrt(eps) of the angle,
    and another floating-point path (another CPU's vector unit) moves it there; the root is good to the last bits."""
    m = np.eye(x.size) if metric is None else metric
    lo_b, hi_b = near_deg - half_width_deg, near_deg + half_width_deg

    def miss(th):
        a = np.conj(weights(s, geom, th))
        return -abs(np.vdot(a, m @ x)) ** 2 / np.vdot(a, m @ a).real
    th0 = float(minimize_scalar(miss, bounds=(lo_b, hi_b), method="bounded", options={"xatol": 1e-10}).x)
    for step in (1e-6, 1e-4, 1e-2):
        lo, hi = max(lo_b, th0 - step), min(hi_b, th0 + step)
        if angle_slope(s, geom, x, m, lo) > 0.0 > angle_slope(s, geom, x, m, hi):
            return float(brentq(lambda th: angle_slope(s, geom, x, m, th), lo, hi, xtol=1e-14, rtol=4.0 * np.finfo(float).eps))
    return th0


# ----------------------------------------------------------------------------- 1. three ways to spend N elements
def ways(s) -> list:
    mode, fov = str(S.raw(AR.KEY + "#steering")), S.num(AR.KEY + "#field_of_view_deg").value
    fields = (("L-CEF", s.field), ("TRN field", s.trn_field))
    lam, m, t_int = s.wavelength_m, s.n_packets.value, s.interval_s.value
    res = lam / (2.0 * m * t_int)
    rows = []
    for n in (int(x) for x in S.raw(KEY + "#rx_elements")):
        beams = len(AR.beams_placed(AR.geometry(s, n), fov, mode))
        per = []
        for rd in R.readings(s):
            one = rd.eirp_dbm.value                                   # one antenna under this reading: the table's row
            swept = min(s.fe.eirp_max_dbm.value + 2.0 * db(n), rd.cap_dbm.value)
            cells = []
            for name, f in fields:
                snr1 = B.link(s, "monostatic", rd.eirp_dbm, field=f).snr_cell_db.value
                cells.append({"field": name, "one_antenna_db": snr1,
                              "rx_only_db": snr1 + db(n),
                              "tx_swept_db": snr1 + swept - one,
                              "tx_swept_equal_air_db": snr1 + swept - one - db(beams),
                              "both_db": snr1 + swept - one + db(n)})
            per.append({"limit": rd.name, "eirp_one_dbm": one, "eirp_swept_dbm": swept, "fields": cells})
        rows.append({"n": n, "beams": beams, "readings": per, "velocity_res_mps": res, "velocity_res_equal_air_mps": res * beams,
                     "chains_rx_only": n, "chains_tx_swept": 1})
    return rows


# ----------------------------------------------------------------------------- 2. the combination on the second road
def combination(s, bench) -> dict:
    n, theta = int(S.num(KEY + "#simulated_elements").value), S.num(KEY + "#target_angle_deg").value
    trials = int(S.num(KEY + "#angle_trials").value)
    geom = AR.geometry(s, n)
    g = geom.element_gain(theta)
    eirp = R.readings(s)[0].eirp_dbm
    sim = bench.sim
    link = B.link(s, "monostatic", eirp)
    geo, tgt, _ = bench.paths("monostatic", link, 0.0)
    near = int(round(geo.delay_s * sim.fs))
    pattern_db = 4.0 * db(g)                                          # the element's pattern both ways, in power
    target = W.Path(tgt.power_dbm + pattern_db, tgt.delay_s, tgt.path_rate_mps, "target")
    half = 0.5 * BM.beamwidth_3db_deg(AR.geometry(s, n, "isotropic"), theta, "phase")
    snr_all, snr_one, got, xs = [], [], [], []
    for k in range(trials):
        cirs = chains(s, sim, geom, [(target, theta)], k)
        fr = combined(s, sim, geom, cirs, theta)
        r = sim.read(fr, near)
        snr_all.append((r["peak_mw"], r["floor_mw"]))
        one = sim.read(W.Frame(cir=cirs[0], lags_per_chip=sim.osr, lag0=-sim.lag_lo, rd=_rd.doppler_fft(cirs[0], s.doppler_window, 1)), near)
        snr_one.append((one["peak_mw"], one["floor_mw"]))
        x = np.array([_rd.doppler_fft(c, s.doppler_window, 1)[r["doppler_index"], r["lag"] - sim.lag_lo] for c in cirs])
        got.append(angle_estimate_deg(s, geom, x, theta, half))
        xs.append(x)

    def ratio(pairs):
        p, f = np.mean(pairs, axis=0)
        return db(float(p / f))
    err = np.asarray(got) - theta
    snr_el = link.snr_grid_db.value + pattern_db
    return {"n": n, "theta_deg": theta, "trials": trials, "pattern_db": pattern_db,
            "snr_one_closed_db": snr_el, "snr_one_sim_db": ratio(snr_one),
            "snr_closed_db": snr_el + db(n), "snr_sim_db": ratio(snr_all), "gain_closed_db": db(n), "gain_sim_db": ratio(snr_all) - ratio(snr_one),
            "angle_bound_deg": angle_bound_deg(s, geom, theta, snr_el), "angle_rms_deg": float(np.sqrt(np.mean(err ** 2))), "angle_mean_deg": float(np.mean(err)),
            "beamwidth_deg": 2.0 * half, "mismatch": mismatch(s, geom, xs, theta, half, angle_bound_deg(s, geom, theta, snr_el))}


# ----------------------------------------------------------------------------- 8. the chains' mismatch
def mismatch_bias_deg(geom, theta_deg: float, phase_rms_deg: float) -> float:
    """The rms of the direction's bias that a phase error of ``phase_rms_deg`` rms on each chain (independent) leaves,
    to first order: the estimate fits a phase slope across the elements, so the errors enter as the slope of their
    least-squares line, sigma / sqrt(sum (k - mean k)^2), and the slope is 2 pi (d / lambda) cos(theta) per radian.
    Gain errors leave no bias at all: with real errors the derivative's cross term is imaginary."""
    k = np.arange(geom.n) - 0.5 * (geom.n - 1)
    slope = math.radians(phase_rms_deg) / math.sqrt(float(np.sum(k * k)))
    return math.degrees(slope / (2.0 * math.pi * geom.spacing_lambda * math.cos(math.radians(theta_deg))))


def mismatch(s, geom, xs: list, theta_deg: float, half_width_deg: float, bound_deg: float) -> dict:
    """Section 2's frames again, each through an array of its own whose chains carry a fixed gain and phase error
    (``jcas60.rx_mismatch``: Gaussian, the quoted numbers taken as rms).  The bias on two roads, array by array:
    the first-order slope of the drawn phases against the estimator run on the target's noiseless signature through
    the same array (and through its gain errors alone: no bias).  With the noise: the same estimator on section 2's
    frames against sqrt(CRLB^2 + bias^2) -- 32 arrays, so that comparison carries about 13 % of scatter."""
    arrays = int(S.num(MISMATCH + "#arrays").value)
    if arrays != len(xs):
        raise ValueError(f"{MISMATCH}: one array per frame of section 2 ({len(xs)} frames)")
    seed = int(s.sim["seed"])
    out = []
    for i, c in enumerate(S.raw(MISMATCH + "#cases")):
        gdb, pdeg = S.num(c["gain_db"], "dB"), S.num(c["phase_deg"], "deg")
        rng = np.random.default_rng([seed, i])
        g = rng.standard_normal((arrays, geom.n)) * gdb.value
        ph = np.radians(rng.standard_normal((arrays, geom.n)) * pdeg.value)
        bias = mismatch_bias_deg(geom, theta_deg, pdeg.value)
        k = np.arange(geom.n) - 0.5 * (geom.n - 1)
        per_rad = 2.0 * math.pi * geom.spacing_lambda * math.cos(math.radians(theta_deg))
        first = np.degrees((ph @ k) / float(np.sum(k * k)) / per_rad)          # each drawn array's bias, first order
        a = np.conj(weights(s, geom, theta_deg))                                # the target's signature, no noise

        def through(gain, phase, x):
            return 10.0 ** (gain / 20.0) * np.exp(1j * phase) * x
        clean = np.array([angle_estimate_deg(s, geom, through(g[j], ph[j], a), theta_deg, half_width_deg) for j in range(arrays)]) - theta_deg
        gain_alone = np.array([angle_estimate_deg(s, geom, through(g[j], 0.0, a), theta_deg, half_width_deg) for j in range(arrays)]) - theta_deg
        noisy = np.array([angle_estimate_deg(s, geom, through(g[j], ph[j], xs[j]), theta_deg, half_width_deg) for j in range(arrays)]) - theta_deg
        out.append({"name": str(c["name"]), "gain_rms_db": gdb.value, "phase_rms_deg": pdeg.value, "bias_closed_deg": bias,
                    "bias_first_rms_deg": float(np.sqrt(np.mean(first ** 2))), "bias_sim_rms_deg": float(np.sqrt(np.mean(clean ** 2))),
                    "bias_largest_gap_deg": float(np.max(np.abs(clean - first))), "gain_alone_largest_deg": float(np.max(np.abs(gain_alone))),
                    "rms_closed_deg": math.hypot(bound_deg, bias), "rms_sim_deg": float(np.sqrt(np.mean(noisy ** 2))), "mean_sim_deg": float(np.mean(noisy)),
                    "drawn_gain_rms_db": float(np.sqrt(np.mean(g ** 2))), "drawn_phase_rms_deg": float(np.degrees(np.sqrt(np.mean(ph ** 2))))})
    k = np.arange(geom.n) - 0.5 * (geom.n - 1)
    even = math.degrees(math.radians(bound_deg) * 2.0 * math.pi * geom.spacing_lambda * math.cos(math.radians(theta_deg)) * math.sqrt(float(np.sum(k * k))))
    return {"arrays": arrays, "cases": out, "phase_even_deg": even}


# ----------------------------------------------------------------------------- 9. the element's gain
def element_sensitivity(s, n: int, theta_deg: float) -> list:
    """Sections 1 and 2 again for every element of ``jcas60.array_element`` (closed form only): one chain's SNR on
    the grid at the target's direction, N of them combined, the Cramer-Rao bound, and the phase mismatch whose bias
    equals it."""
    from . import frontend as FE
    out = []
    for i, (name, tx, rx) in enumerate(FE.element_cases()):
        si = AR.setup(i)
        geom = AR.geometry(si, n)
        rd = R.readings(si)[0]
        snr_el = B.link(si, "monostatic", rd.eirp_dbm).snr_grid_db.value + 4.0 * db(geom.element_gain(theta_deg))
        bound = angle_bound_deg(si, geom, theta_deg, snr_el)
        k = np.arange(n) - 0.5 * (n - 1)
        even = math.degrees(math.radians(bound) * 2.0 * math.pi * geom.spacing_lambda * math.cos(math.radians(theta_deg)) * math.sqrt(float(np.sum(k * k))))
        out.append({"name": name, "tx_dbi": tx.value, "rx_dbi": rx.value, "eirp_dbm": rd.eirp_dbm.value, "snr_one_db": snr_el, "snr_combined_db": snr_el + db(n),
                    "bound_deg": bound, "phase_even_deg": even})
    return out


# ----------------------------------------------------------------------------- 3. the leakage in every chain
def _direction_at(geom, look_deg: float, level: float, mode: str) -> float:
    """The direction on the main lobe's skirt, beyond the look, from which a wave comes through the combiner at
    ``level`` (power, 1 at the look): where the leakage's phases across the elements leave that much of it."""
    def af2(th):
        a = BM.array_factor_cw(geom, look_deg, 0.0, np.array([th, look_deg]), mode)
        return float((a[0] / a[1]) ** 2)
    null = math.degrees(math.asin(math.sin(math.radians(look_deg)) + 1.0 / (geom.n * geom.spacing_lambda)))
    if level <= 0.0:
        return null
    return brentq(lambda th: af2(th) - level, look_deg, null, xtol=1e-12)


def leakage(s, bench) -> dict:
    """One transmit antenna, N receive chains, the table's leakage in each (the best isolation found).  Combined
    for a look at the target: the echo adds in amplitude, each chain's thermal and ADC noise in power, and the
    leakage with what rides on it as its phases across the elements make it -- written here as the direction a wave
    with those phases would come from: the look itself, the skirt where 1 / N of it is left, and the first null."""
    n, theta = int(S.num(KEY + "#simulated_elements").value), S.num(KEY + "#target_angle_deg").value
    frames = int(S.num(KEY + "#leak_frames").value)
    geom, iso = AR.geometry(s, n), AR.geometry(s, n, "isotropic")
    eirp = R.readings(s)[0].eirp_dbm
    sim = bench.sim
    link = B.link(s, "monostatic", eirp)
    geo, tgt, _ = bench.paths("monostatic", link, 0.0)
    near = int(round(geo.delay_s * sim.fs))
    pattern_db = 4.0 * db(geom.element_gain(theta))
    target = W.Path(tgt.power_dbm + pattern_db, tgt.delay_s, tgt.path_rate_mps, "target")
    env = sim.unit_envelope(s.leak_delay_s.value)
    cost = B.monostatic_cost(s, eirp, env)
    label, isolation = s.fe.isolation_db[-1]
    level = cost.conducted_dbm.value - isolation.value
    c = _with_leakage_closed(s, link, cost, env, level)
    thermal = undb(c["thermal_db"])
    pn, adc = thermal * undb(c["pn_over_thermal_db"]), thermal * undb(c["adc_over_thermal_db"])
    no_leak = link.snr_grid_db.value + pattern_db
    on = {"adc_enob": s.adc_enob.value, "lo": "shared", "rx_p1db_dbm": s.fe.p1db_inband_dbm.value}
    leak = W.Path(level, s.leak_delay_s.value, 0.0, "leakage")

    def read(cirs, strong):
        return sim.read(combined(s, sim, geom, cirs, theta), near, strong)

    def mean_snr(sources, strong, **options):
        rs = [read(chains(s, sim, geom, sources, k, **options), strong) for k in range(frames)]
        return db(float(np.mean([r["peak_mw"] for r in rs]) / np.mean([r["floor_mw"] for r in rs])))
    cases = []
    for name, share in (("at the look", 1.0), ("on the skirt, 1 / N left", 1.0 / n), ("in the first null", 0.0)):
        th = _direction_at(iso, theta, share, "phase")
        closed = no_leak + db(n) + c["echo_db"] - db(thermal + n * share * pn + adc)
        cases.append({"name": name, "direction_deg": th, "share": share, "snr_closed_db": closed,
                      "snr_sim_db": mean_snr([(target, theta), (leak, th)], (0,), **on)})
    def one_chain(t):
        return np.mean([[r[k] for k in ("peak_mw", "floor_mw")] for r in
                        (sim.read(sim.frame([t, leak], W.Options(seed=int(s.sim["seed"]), noise_seed=int(s.sim["seed"]) + 1, **on), k), near, (0,)) for k in range(frames))], axis=0)
    one = one_chain(target)
    up = S.num(AR.KEY + "#check_target_up_db").value                # the same chain with the target this much stronger
    loud = one_chain(W.Path(target.power_dbm + up, target.delay_s, target.path_rate_mps, target.name))
    return {"n": n, "theta_deg": theta, "frames": frames, "isolation_label": label, "isolation_db": isolation.value, "leak_dbm": level,
            "need_db": cost.need_db.value, "binding": cost.binding, "need_compression_db": cost.need_compression_db.value, "need_pn_db": cost.need_pn_db.value,
            "one_chain_no_leak_db": no_leak, "one_chain_closed_db": no_leak + c["snr_change_db"], "one_chain_sim_db": db(float(one[0] / one[1])),
            "up_db": up, "one_chain_loud_closed_db": no_leak + up + c["snr_change_db"], "one_chain_loud_sim_db": db(float(loud[0] / loud[1])),
            "one_chain_floor_moves_db": db(float(loud[1] / one[1])),
            "no_leak_closed_db": no_leak + db(n), "no_leak_sim_db": mean_snr([(target, theta)], ()),
            "echo_db": c["echo_db"], "pn_over_thermal_db": c["pn_over_thermal_db"], "adc_over_thermal_db": c["adc_over_thermal_db"], "cases": cases}


# ----------------------------------------------------------------------------- 4. a null on the leakage
METHODS = ("conventional", "projected", "adaptive")


def leak_signature(sim: W.Simulator, cirs: np.ndarray, leak_delay_s: float) -> np.ndarray:
    """The leakage across the chains, from the data: it is static, so each chain's packets averaged at the leakage's
    lag hold its complex gain there (the echo and the noise average down, the phase-noise residue with them)."""
    return cirs[:, :, int(round(leak_delay_s * sim.fs)) - sim.lag_lo].mean(axis=1)


def floor_cells(s, sim: W.Simulator, shape: tuple, cell: tuple, keep_target: bool = False) -> np.ndarray:
    """The cells of a map that hold neither the zero-Doppler ridge, nor the leakage's own lags, nor the target and
    its neighbours, nor the lags past the clean zone: what the adaptive combiner learns the floor's covariance on.
    ``keep_target``: the target's cells are not taken out (section 7: what happens when it is not known where it is)."""
    m, n_lags = shape
    ex_d, ex_r = int(s.sim["exclude_doppler_bins"]), int(s.sim["exclude_range_lags"]) * sim.osr
    i, j = cell
    rows = np.abs(np.arange(m) - m // 2) > ex_d
    cols = (sim.lags > ex_r) & (sim.lags <= (sim.field.zero_sidelobe_chips - int(s.sim["exclude_range_lags"])) * sim.osr)
    if not keep_target:                                          # the target's rows and its lags, each whole
        rows &= np.abs(np.arange(m) - i) > ex_d
        cols &= np.abs(np.arange(n_lags) - j) > ex_r
    return rows[:, None] & cols[None, :]


def null_weights(s, sim: W.Simulator, geom, cirs: np.ndarray, theta_deg: float, how: str, cell: tuple) -> np.ndarray:
    """The combiner u (the output is u^H x) for a look at ``theta``.  ``conventional``: the look's own signature a.
    ``projected``: a with its part along the leakage's signature taken out -- a null on the leakage, whatever its
    phases.  ``adaptive``: R^-1 a with R the chains' covariance over the map's floor cells (thermal and ADC noise
    on the diagonal, the phase-noise residue along the leakage's signature): the most SNR any weights give."""
    a = np.conj(weights(s, geom, theta_deg))
    if how == "conventional":
        return a
    if how == "projected":
        v = leak_signature(sim, cirs, s.leak_delay_s.value)
        return a - v * (np.vdot(v, a) / np.vdot(v, v))
    if how == "subspace":
        u = subspace(cirs[:, :, ridge_lags(s, sim)].mean(axis=1), S.num(KEY + "#rank_floor_db").value)[0]
        return a - u @ (u.conj().T @ a)
    if how == "adaptive":
        return np.linalg.solve(floor_covariance(s, sim, cirs, cell), a)
    raise ValueError(how)


def floor_covariance(s, sim: W.Simulator, cirs: np.ndarray, cell: tuple, keep_target: bool = False) -> np.ndarray:
    """The chains' covariance over the maps' floor cells: what the adaptive weights invert."""
    rds = np.array([_rd.doppler_fft(c, s.doppler_window, 1) for c in cirs])
    x = rds[:, floor_cells(s, sim, rds.shape[1:], cell, keep_target)]
    return x @ x.conj().T / x.shape[1]


def ridge_lags(s, sim: W.Simulator) -> np.ndarray:
    """The lags (indices of the correlator's output) the leakage's subspace is read on: a few around the direct
    leakage's own, where every static path near it puts its pulse."""
    j0 = int(round(s.leak_delay_s.value * sim.fs)) - sim.lag_lo
    lo, hi = (int(x) for x in S.raw(KEY + "#ridge_lags"))
    return np.arange(j0 + lo, j0 + hi + 1)


def subspace(ridge: np.ndarray, floor_db: float) -> tuple:
    """The leakage's subspace from the ridge (chains x lags, each packet-averaged): the left singular vectors whose
    singular value is within ``floor_db`` of the largest -- one per static path that comes from its own direction --
    and every singular value in dB under the largest."""
    u, sv, _ = np.linalg.svd(ridge, full_matrices=False)
    rel = 20.0 * np.log10(np.maximum(sv / sv[0], 1e-300))
    return u[:, rel >= -floor_db], rel


def beam_shares(s, geom, v: np.ndarray) -> np.ndarray:
    """What share of a signature ``v`` each of the N orthogonal beams of the array receives.  They sum to one
    (Parseval), whatever v is: a null on the leakage costs one beam's worth of gain in all, spread as v spreads it."""
    n = geom.n
    looks = [math.degrees(math.asin(k / (n * geom.spacing_lambda))) for k in range(-(n // 2), n - n // 2)]
    return np.array([abs(np.vdot(np.conj(weights(s, geom, th)), v)) ** 2 for th in looks]) / (n * float(np.vdot(v, v).real))


def _level_db(sim: W.Simulator, share: float) -> float:
    """A share of power in dB as a reading: one that is the arithmetic's rounding is recorded as what it stands for --
    zero dB for a share of one, the simulator's rounding bound for a share of nothing."""
    level = db(max(share, undb(sim.rounding_dbc)))
    return 0.0 if abs(level) < 1e-9 else level


def nulling(s, bench) -> dict:
    """Section 3's set-up -- one transmit antenna, N chains, the table's leakage in each -- with the leakage coming
    through the conventional combiner at several shares of its power, and three combiners on the same frames."""
    n, theta = int(S.num(KEY + "#simulated_elements").value), S.num(KEY + "#target_angle_deg").value
    frames = int(S.num(KEY + "#leak_frames").value)
    geom, iso = AR.geometry(s, n), AR.geometry(s, n, "isotropic")
    eirp = R.readings(s)[0].eirp_dbm
    sim = bench.sim
    link = B.link(s, "monostatic", eirp)
    geo, tgt, _ = bench.paths("monostatic", link, 0.0)
    near = int(round(geo.delay_s * sim.fs))
    pattern_db = 4.0 * db(geom.element_gain(theta))
    target = W.Path(tgt.power_dbm + pattern_db, tgt.delay_s, tgt.path_rate_mps, "target")
    env = sim.unit_envelope(s.leak_delay_s.value)
    cost = B.monostatic_cost(s, eirp, env)
    level = cost.conducted_dbm.value - s.fe.isolation_db[-1][1].value
    c = _with_leakage_closed(s, link, cost, env, level)
    thermal = undb(c["thermal_db"])
    pn, own = thermal * undb(c["pn_over_thermal_db"]), thermal * (1.0 + undb(c["adc_over_thermal_db"]))     # the residue; each chain's own noise
    top = link.snr_grid_db.value + pattern_db + db(n) + c["echo_db"]                # the echo combined, over one chain's undisturbed floor
    on = {"adc_enob": s.adc_enob.value, "lo": "shared", "rx_p1db_dbm": s.fe.p1db_inband_dbm.value}
    leak = W.Path(level, s.leak_delay_s.value, 0.0, "leakage")
    a = np.conj(weights(s, geom, theta))
    rows = []
    for share in (float(x) for x in S.raw(KEY + "#null_shares")):
        th = theta if share >= 1.0 else _direction_at(iso, theta, share, "phase")
        v_true = np.conj(weights(s, geom, th))
        closed = {"conventional": top - db(own + n * share * pn),
                  "projected": None if share >= 1.0 else top + db(1.0 - share) - db(own),
                  "adaptive": top - db(own) + db(1.0 - share * n * pn / (own + n * pn))}
        got = {how: {"peak": [], "floor": [], "gain": [], "left": []} for how in METHODS}
        for k in range(frames):
            cirs = chains(s, sim, geom, [(target, theta), (leak, th)], k, **on)
            first = sim.read(combined(s, sim, geom, cirs, theta), near, (0,))
            cell = (first["doppler_index"], first["lag"] - sim.lag_lo)
            for how in METHODS:
                u = null_weights(s, sim, geom, cirs, theta, how, cell)
                cir = np.tensordot(np.conj(u), cirs, axes=1)
                r = sim.read(W.Frame(cir=cir, lags_per_chip=sim.osr, lag0=-sim.lag_lo, rd=_rd.doppler_fft(cir, s.doppler_window, 1)), near, (0,))
                norm = float(np.vdot(u, u).real) * n
                got[how]["peak"].append(r["peak_mw"])
                got[how]["floor"].append(r["floor_mw"])
                got[how]["gain"].append(abs(np.vdot(u, a)) ** 2 / norm)
                got[how]["left"].append(abs(np.vdot(u, v_true)) ** 2 / norm)
        methods = {}
        for how in METHODS:
            g = got[how]
            blind = closed[how] is None
            methods[how] = {"snr_closed_db": closed[how], "snr_sim_db": None if blind else db(float(np.mean(g["peak"]) / np.mean(g["floor"]))),
                            "look_gain_db": _level_db(sim, float(np.mean(g["gain"]))), "leak_left_db": _level_db(sim, float(np.mean(g["left"])))}
        rows.append({"share": share, "direction_deg": th, "methods": methods,
                     "look_gain_projected_closed_db": None if share >= 1.0 else db(1.0 - share)})
    rng = np.random.default_rng(int(s.sim["seed"]))
    random_v = rng.standard_normal(n) + 1j * rng.standard_normal(n)
    plane = np.conj(weights(s, geom, _direction_at(iso, theta, 1.0 / n, "phase")))
    sums = {"a plane wave's phases": beam_shares(s, geom, plane), "random gains and phases": beam_shares(s, geom, random_v)}
    return {"n": n, "theta_deg": theta, "frames": frames, "rows": rows, "no_leak_closed_db": link.snr_grid_db.value + pattern_db + db(n), "null_limit_closed_db": top - db(own),
            # what the ceiling is short of the undisturbed array by: the limiter takes the echo further down than the thermal floor; each chain's ADC noise lifts that floor
            "null_limit_parts_db": {"limiter": c["thermal_db"] - c["echo_db"], "adc": db(1.0 + undb(c["adc_over_thermal_db"]))},
            "floor_cells": int(floor_cells(s, sim, (int(s.n_packets.value), sim.lags.size), (0, 0)).sum()),
            "beam_sums": {k: {"sum": float(v.sum()), "largest": float(v.max()), "mean_gain_db": db(float(np.mean(1.0 - v)))} for k, v in sums.items()},
            "mean_gain_closed_db": db(1.0 - 1.0 / n)}


# ----------------------------------------------------------------------------- 5-7. the closed forms they share
COMBINERS = ("conventional", "projected", "subspace", "adaptive")


def _other_side(look_deg: float, direction_deg: float) -> float:
    """The direction as far from the look in sin(theta) as ``direction_deg``, on the other side of it."""
    return math.degrees(math.asin(2.0 * math.sin(math.radians(look_deg)) - math.sin(math.radians(direction_deg))))


def _pulse(s, tau_chips) -> np.ndarray:
    """The correlator's output for a static path ``tau_chips`` away from the lag read, in amplitude (1 at zero):
    Int G(f) cos(2 pi f tau) df / Int G(f) df, G the raised-cosine spectrum under the setup's range window."""
    f = np.linspace(-1.0, 1.0, 4001)
    g = B.rc_spectrum(f, s.rolloff.value) * B.range_window_gain(f, s.rolloff.value, s.range_window)
    tau = np.atleast_1d(np.asarray(tau_chips, dtype=float))
    return np.trapezoid(g[None, :] * np.cos(2.0 * np.pi * f[None, :] * tau[:, None]), f, axis=1) / np.trapezoid(g, f)


def leak_model(s, sim: W.Simulator, geom, link, leaks) -> dict:
    """The closed form of static leakage paths across the chains, ``leaks`` = ((level dBm, delay s, direction deg),
    ...), each chain receiving a path advanced by its element's position towards that direction, as ``chains`` does:
    the covariance of their phase-noise residues over the chains, relative to a chain's thermal noise (C[n, m] =
    sum_kl beta_kn beta_lm^* K(tau_kn, tau_lm), K the residue kernel of two delays off one LO), and the ridge the
    leakage leaves on the lags around it (chains x lags: what ``subspace`` reads)."""
    n0, fc = link.noise_chip_dbm.value, s.carrier_hz.value
    tau = np.array([d - geom.delays_s(th) for _, d, th in leaks])                       # (paths, chains)
    beta = np.array([math.sqrt(undb(lv - n0)) for lv, _, _ in leaks])[:, None] * np.exp(-2j * np.pi * fc * tau)
    paths, n = tau.shape
    z = np.zeros((n, paths * n), dtype=complex)
    for k in range(paths):
        z[np.arange(n), k * n + np.arange(n)] = beta[k]
    cov = z @ B.pn_residual_kernel(s, tau.ravel()) @ z.conj().T
    lags = sim.lags[ridge_lags(s, sim)] / sim.fs
    ridge = sum(beta[k][:, None] * _pulse(s, (lags[None, :] - tau[k][:, None]).ravel() * s.chip_rate_hz.value).reshape(n, lags.size)
                for k in range(paths))
    return {"cov": cov, "ridge": ridge, "leak_column": int(np.flatnonzero(ridge_lags(s, sim) == int(round(s.leak_delay_s.value * sim.fs)) - sim.lag_lo)[0])}


def closed_weights(model: dict, a: np.ndarray, how: str, floor_db: float) -> np.ndarray:
    """Each combiner's weights from the closed form of the leakage: the same rules ``null_weights`` applies to data."""
    if how == "conventional":
        return a
    if how == "projected":
        v = model["ridge"][:, model["leak_column"]]
        return a - v * (np.vdot(v, a) / np.vdot(v, v))
    if how == "subspace":
        u = subspace(model["ridge"], floor_db)[0]
        return a - u @ (u.conj().T @ a)
    if how == "adaptive":
        return np.linalg.solve(np.eye(a.size) + model["cov"], a)
    raise ValueError(how)


def closed_snr_db(snr: float, a: np.ndarray, cov: np.ndarray, u: np.ndarray) -> float:
    """The combined SNR of weights ``u``: the echo through them against each chain's thermal noise and the residue."""
    return db(snr * abs(np.vdot(u, a)) ** 2 / (np.vdot(u, u) + np.vdot(u, cov @ u)).real)


def _signature(s, geom, theta_deg: float) -> tuple:
    """The look's signature a and its derivative in theta (per radian)."""
    h = 1e-6
    d = (np.conj(weights(s, geom, theta_deg + math.degrees(h))) - np.conj(weights(s, geom, theta_deg - math.degrees(h)))) / (2.0 * h)
    return np.conj(weights(s, geom, theta_deg)), d


def angle_rms_closed_deg(snr: float, a: np.ndarray, adot: np.ndarray, r: np.ndarray, w: np.ndarray | None = None) -> float:
    """The rms error [deg], to first order, of the direction that maximises |a(theta)^H W^H W x|^2 / |W a(theta)|^2
    from one snapshot x = b a + n, n of covariance ``r`` and |b|^2 = ``snr`` (both relative to one chain's thermal
    noise): the derivative's part away from the look, through W, against the noise through W.  ``w`` None: the
    Cramer-Rao bound, which the adaptive estimator (W^H W = R^-1) reaches."""
    if w is None:
        ri = np.linalg.inv(r)
        info = (np.vdot(adot, ri @ adot) - abs(np.vdot(a, ri @ adot)) ** 2 / np.vdot(a, ri @ a)).real
        return math.degrees(math.sqrt(1.0 / (2.0 * snr * info)))
    wa, wd = w @ a, w @ adot
    perp = wd - wa * (np.vdot(wa, wd) / np.vdot(wa, wa))
    q = np.vdot(perp, w @ r @ w.conj().T @ perp).real
    return math.degrees(math.sqrt(q / (2.0 * snr * np.vdot(perp, perp).real ** 2)))


def _setup_pn(s, bench):
    """What sections 5-7 share: the target at its look, the direct leakage, the receiver linear and the ADC ideal,
    the LO shared -- the phase-noise residue is what a null is for (section 4: the limiter and the ADC are each
    chain's own and no combiner touches them)."""
    n, theta = int(S.num(KEY + "#simulated_elements").value), S.num(KEY + "#target_angle_deg").value
    geom, iso = AR.geometry(s, n), AR.geometry(s, n, "isotropic")
    eirp = R.readings(s)[0].eirp_dbm
    link = B.link(s, "monostatic", eirp)
    geo, tgt, _ = bench.paths("monostatic", link, 0.0)
    pattern_db = 4.0 * db(geom.element_gain(theta))
    target = W.Path(tgt.power_dbm + pattern_db, tgt.delay_s, tgt.path_rate_mps, "target")
    level = B.monostatic_cost(s, eirp, bench.sim.unit_envelope(s.leak_delay_s.value)).conducted_dbm.value - s.fe.isolation_db[-1][1].value
    return {"n": n, "theta": theta, "geom": geom, "iso": iso, "link": link, "target": target, "level": level,
            "near": int(round(geo.delay_s * bench.sim.fs)), "snr": undb(link.snr_grid_db.value + pattern_db), "snr_db": link.snr_grid_db.value + pattern_db}


def _read_with(s, sim, cirs, u, near) -> dict:
    cir = np.tensordot(np.conj(u), cirs, axes=1)
    return sim.read(W.Frame(cir=cir, lags_per_chip=sim.osr, lag0=-sim.lag_lo, rd=_rd.doppler_fft(cir, s.doppler_window, 1)), near, (0,))


# ----------------------------------------------------------------------------- 5. two leakage paths
def two_paths(s, bench) -> dict:
    """The direct leakage on the skirt (1 / N of it through the look, as section 4's) and a reflector near the antennas
    (example 01's: a few cm out, 10 dB weaker), from the same direction or from the other side of the look; four
    combiners on the same frames, against their closed forms."""
    sim, c = bench.sim, _setup_pn(s, bench)
    geom, theta, n = c["geom"], c["theta"], c["n"]
    frames, floor = int(S.num(KEY + "#leak_frames").value), S.num(KEY + "#rank_floor_db").value
    extra, rel = S.num("jcas60.studies#reflector_range_m").value, S.num("jcas60.studies#reflector_level_db").value
    tau1 = s.leak_delay_s.value
    tau2 = tau1 + 2.0 * extra / C0
    direct = _direction_at(c["iso"], theta, S.num(KEY + "#direct_share").value, "phase")
    a = np.conj(weights(s, geom, theta))
    k = B.pn_residual_kernel(s, [tau1, tau2])                   # the two residues on one antenna: their correlation and their ratio
    corr, ratio_db = float(k[0, 1] / math.sqrt(k[0, 0] * k[1, 1])), rel + db(float(k[1, 1] / k[0, 0]))
    cases = [("direct only", None), ("+ reflector, the same direction", direct)]
    cases += [(f"+ reflector, other side, {x:g} left", _other_side(theta, _direction_at(c["iso"], theta, x, "phase"))) for x in (float(v) for v in S.raw(KEY + "#reflector_shares"))]
    rows = []
    for name, refl in cases:
        leaks = [(c["level"], tau1, direct)] + ([] if refl is None else [(c["level"] + rel, tau2, refl)])
        model = leak_model(s, sim, geom, c["link"], leaks)
        closed = {how: closed_snr_db(c["snr"], a, model["cov"], closed_weights(model, a, how, floor)) for how in COMBINERS}
        span = subspace(model["ridge"], floor)
        got = {how: [] for how in COMBINERS}
        ranks, seconds = [], []
        for k in range(frames):
            cirs = chains(s, sim, geom, [(c["target"], theta)] + [(W.Path(lv, d, 0.0, "leakage"), th) for lv, d, th in leaks], k, lo="shared")
            first = sim.read(combined(s, sim, geom, cirs, theta), c["near"], (0,))
            cell = (first["doppler_index"], first["lag"] - sim.lag_lo)
            u, sv = subspace(cirs[:, :, ridge_lags(s, sim)].mean(axis=1), floor)
            ranks.append(u.shape[1])
            seconds.append(float(sv[1]))
            for how in COMBINERS:
                r = _read_with(s, sim, cirs, null_weights(s, sim, geom, cirs, theta, how, cell), c["near"])
                got[how].append((r["peak_mw"], r["floor_mw"]))
        rows.append({"name": name, "reflector_deg": refl, "rank_closed": int(span[0].shape[1]), "second_closed_db": float(span[1][1]),
                     "rank_sim": sorted(set(ranks)), "second_sim_db": float(np.mean(seconds)),
                     "methods": {how: {"snr_closed_db": closed[how], "snr_sim_db": db(float(np.mean([p for p, _ in got[how]]) / np.mean([f for _, f in got[how]])))}
                                 for how in COMBINERS}})
    return {"n": n, "theta_deg": theta, "frames": frames, "direct_deg": direct, "tau_direct_s": tau1, "tau_reflector_s": tau2,
            "reflector_db": rel, "reflector_range_m": extra, "rank_floor_db": floor, "ridge_lag_count": int(ridge_lags(s, sim).size),
            "residue_correlation": corr, "residue_ratio_db": ratio_db, "no_leak_db": c["snr_db"] + db(n), "rows": rows}


# ----------------------------------------------------------------------------- 6-7. the direction after a null; the target in its own training cells
def _target_share(s, sim, c, cell_shape) -> tuple:
    """How much of the target's power the training cells hold when its own cells are kept: its response over the
    map (the Doppler window's at its Doppler, the pulse's at its delay), as a sum of cells relative to its peak cell,
    and the number of cells it is spread over."""
    m, n_lags = cell_shape
    tgt = c["target"]
    nu = m / 2 + (-tgt.path_rate_mps / s.wavelength_m) * m * s.interval_s.value
    dop = B.doppler_response(np.arange(m) - nu, s.doppler_window, m)
    rng = _pulse(s, (sim.lags / sim.fs - tgt.delay_s) * s.chip_rate_hz.value) ** 2
    e = dop[:, None] * rng[None, :]
    cells = floor_cells(s, sim, cell_shape, (0, 0), keep_target=True)
    return float(e[cells].sum() / e.max()), int(cells.sum())


def after_null(s, bench) -> dict:
    """One leakage path where a null costs the most it can short of the look -- half of it through the conventional
    combiner, on the main lobe's edge -- and, from each frame, the direction by three estimators (section 6) and
    the SNR of adaptive weights trained with and without the target's cells, the beam on it or a degree or two off
    (section 7).  The frames are section 2's number of them."""
    sim, c = bench.sim, _setup_pn(s, bench)
    geom, theta, n = c["geom"], c["theta"], c["n"]
    trials = int(S.num(KEY + "#angle_trials").value)
    share = S.num(KEY + "#angle_share").value
    leak_deg = _direction_at(c["iso"], theta, share, "phase")
    model = leak_model(s, sim, geom, c["link"], [(c["level"], s.leak_delay_s.value, leak_deg)])
    cov = np.eye(n) + model["cov"]
    a, adot = _signature(s, geom, theta)
    v = model["ridge"][:, model["leak_column"]]
    proj = np.eye(n) - np.outer(v, v.conj()) / np.vdot(v, v)
    half = 0.5 * BM.beamwidth_3db_deg(c["iso"], theta, "phase")
    closed = {"no leakage": angle_rms_closed_deg(c["snr"], a, adot, np.eye(n), np.eye(n)),
              "conventional": angle_rms_closed_deg(c["snr"], a, adot, cov, np.eye(n)),
              "projected": angle_rms_closed_deg(c["snr"], a, adot, cov, proj),
              "adaptive": angle_rms_closed_deg(c["snr"], a, adot, cov)}
    offs = [float(x) for x in S.raw(KEY + "#mispoint_deg")]
    est = {k: [] for k in ("conventional", "projected", "adaptive")}
    reads = {(d, keep): [] for d in offs for keep in (False, True)}
    leak = W.Path(c["level"], s.leak_delay_s.value, 0.0, "leakage")
    for k in range(trials):
        cirs = chains(s, sim, geom, [(c["target"], theta), (leak, leak_deg)], k, lo="shared")
        first = sim.read(combined(s, sim, geom, cirs, theta), c["near"], (0,))
        i, j = first["doppler_index"], first["lag"] - sim.lag_lo
        x = np.array([_rd.doppler_fft(ch, s.doppler_window, 1)[i, j] for ch in cirs])
        r_ex, r_in = floor_covariance(s, sim, cirs, (i, j)), floor_covariance(s, sim, cirs, (i, j), keep_target=True)
        vh = leak_signature(sim, cirs, s.leak_delay_s.value)
        metrics = {"conventional": np.eye(n), "projected": np.eye(n) - np.outer(vh, vh.conj()) / np.vdot(vh, vh), "adaptive": np.linalg.inv(r_ex)}
        for how, mtx in metrics.items():
            est[how].append(angle_estimate_deg(s, geom, x, theta, half, mtx))
        for d in offs:
            look = np.conj(weights(s, geom, theta + d))
            for keep, rr in ((False, r_ex), (True, r_in)):
                r = _read_with(s, sim, cirs, np.linalg.solve(rr, look), c["near"])
                reads[(d, keep)].append((r["peak_mw"], r["floor_mw"]))
    energy, cells = _target_share(s, sim, c, (int(s.n_packets.value), sim.lags.size))
    p_t = c["snr"] * energy / cells
    mis = []
    for d in offs:
        look = np.conj(weights(s, geom, theta + d))
        row = {"offset_deg": d}
        for keep, rr in ((False, cov), (True, cov + p_t * np.outer(a, a.conj()))):
            u = np.linalg.solve(rr, look)
            got = reads[(d, keep)]
            row["with_target" if keep else "without_target"] = {
                "snr_closed_db": closed_snr_db(c["snr"], a, model["cov"], u),
                "snr_sim_db": db(float(np.mean([p for p, _ in got]) / np.mean([f for _, f in got])))}
        mis.append(row)
    angles = {how: {"rms_closed_deg": closed[how], "rms_sim_deg": float(np.sqrt(np.mean((np.asarray(e) - theta) ** 2))),
                    "mean_sim_deg": float(np.mean(np.asarray(e) - theta))} for how, e in est.items()}
    return {"n": n, "theta_deg": theta, "trials": trials, "share": share, "leak_deg": leak_deg, "beamwidth_deg": 2.0 * half,
            "residue_per_chain_db": db(float(np.real(np.trace(model["cov"]))) / n), "no_leak_rms_closed_deg": closed["no leakage"],
            "no_leak_bound_deg": angle_bound_deg(s, geom, theta, c["snr_db"]), "angles": angles,
            "target_energy_cells": energy, "training_cells": cells, "target_per_chain": p_t, "mispointing": mis}


# ----------------------------------------------------------------------------- all of it
@lru_cache(maxsize=1)
def build() -> dict:
    s = AR.setup()
    bench = T._Bench(s)
    if S.num(AR.KEY + "#crossover_db").value != 3:
        raise ValueError("arraytx's beam width is the half-power one (3 dB)")
    return {"setup": s, "ways": ways(s), "combination": combination(s, bench), "leakage": leakage(s, bench), "nulling": nulling(s, bench),
            "two_paths": two_paths(s, bench), "after_null": after_null(s, bench),
            "sensitivity": element_sensitivity(s, int(S.num(KEY + "#simulated_elements").value), S.num(KEY + "#target_angle_deg").value),
            "element_dbi": (s.fe.tx_gain_dbi.value, s.fe.rx_gain_dbi.value),
            "adc_fs_hz": s.adc_fs_hz.value, "adc_enob": s.adc_enob.value, "fov_deg": S.num(AR.KEY + "#field_of_view_deg").value,
            "spacing_lambda": S.num(AR.KEY + "#spacing_lambda").value, "element": str(S.raw(AR.KEY + "#element_pattern"))}


def _d(v, fmt: str = "{:.2f}") -> str:
    return "blind" if v is None else fmt.format(v)


def render(t: dict | None = None) -> str:
    from . import ENGINE_BANNER, WORDING
    t = t or build()
    L: list[str] = []
    w = L.append
    w(ENGINE_BANNER)
    w(WORDING)
    w("")
    w(f"== 1. three ways to spend N elements (line, {t['spacing_lambda']:g} lambda apart, {t['element']} element pattern; row B at 5 m, SNR(cell), closed form; L-CEF / TRN field) ==")
    w(f"  one element ({t['element_dbi'][0]:g} / {t['element_dbi'][1]:g} dBi transmit / receive, example 02's) is the unit throughout; the table's single antenna is section 9's last row")
    w("  rx only: one transmit element, N receive chains, beams formed afterwards -- every direction from one frame")
    w("  tx swept: N transmit elements, one receiver, a frame per beam (example 02); at the same air time each beam gets 1 / beams of the packets")
    w("  both: N transmit elements swept, N receive chains")
    for i, name in enumerate(p["limit"] for p in t["ways"][0]["readings"]):
        w(f"  {name}:")
        w(f"{'N':>6s} {'beams':>6s} {'one element':>18s} {'rx only':>18s} {'tx swept':>18s} {'tx swept, same air time':>26s} {'both':>18s}")
        for r in t["ways"]:
            a, b = r["readings"][i]["fields"]
            w(f"{r['n']:6d} {r['beams']:6d} " + " ".join(f"{a[k]:{wd}.2f} / {b[k]:.2f} dB" for k, wd in
                                                       (("one_antenna_db", 6), ("rx_only_db", 6), ("tx_swept_db", 6), ("tx_swept_equal_air_db", 14), ("both_db", 6))))
    r8 = next(r for r in t["ways"] if r["n"] == t["combination"]["n"])
    w(f"  air time: rx only x1, tx swept and both x beams.  Velocity resolution {r8['velocity_res_mps']:.2f} m/s; tx swept at the same air time, N = {r8['n']}: {r8['velocity_res_equal_air_mps']:.2f} m/s")
    w(f"  receive chains: rx only and both N, tx swept 1; each is the table's receiver and ADC ({t['adc_fs_hz'] / 1e9:g} GS/s complex, ENOB {t['adc_enob']:.2f})")
    w("")
    c = t["combination"]
    w(f"== 2. the chains combined, on the second road (N = {c['n']}, one transmit element, the target at {c['theta_deg']:g} deg; L-CEF, communication limit; {c['trials']} frames) ==")
    w(f"  one chain: closed on the grid {c['snr_one_closed_db']:.2f} dB (the element's pattern both ways: {c['pattern_db']:+.2f} dB), simulated {c['snr_one_sim_db']:.2f} dB")
    w(f"  combined:  closed {c['snr_closed_db']:.2f} dB, simulated {c['snr_sim_db']:.2f} dB; the gain: closed {c['gain_closed_db']:.2f} dB, simulated {c['gain_sim_db']:.2f} dB")
    w(f"  the direction from one frame (the combined cell at its largest, searched inside the {c['beamwidth_deg']:.2f} deg beam): rms error {c['angle_rms_deg']:.4f} deg, "
      f"mean {c['angle_mean_deg']:+.4f} deg; Cramer-Rao bound {c['angle_bound_deg']:.4f} deg")
    w("")
    k = t["leakage"]
    w(f"== 3. the leakage in every chain (one transmit element, N = {k['n']}; each chain at {k['isolation_db']:g} dB of isolation, {k['isolation_label']}: leakage {k['leak_dbm']:g} dBm; "
      f"limiter, LO phase noise and ADC on; {k['frames']} frames) ==")
    w(f"  each chain has its own limiter and ADC: alone it needs one antenna's isolation, {k['need_db']:.2f} dB ({k['binding']}); "
      + (f"no combiner relaxes that part; the LO phase noise on the leakage, which a combiner can reach, needs {k['need_pn_db']:.2f} dB alone"
         if k['need_db'] == k['need_compression_db'] else f"by compression alone {k['need_compression_db']:.2f} dB, and that part no combiner relaxes"))
    w(f"  one chain: without leakage {k['one_chain_no_leak_db']:.2f} dB; with it, closed {k['one_chain_closed_db']:.2f} dB, simulated {k['one_chain_sim_db']:.2f} dB "
      f"(echo {k['echo_db']:+.2f} dB, phase noise {k['pn_over_thermal_db']:+.2f} dB and ADC {k['adc_over_thermal_db']:+.2f} dB against the thermal floor)")
    w(f"  the same chain with the target {k['up_db']:g} dB stronger: closed {k['one_chain_loud_closed_db']:.2f} dB, simulated {k['one_chain_loud_sim_db']:.2f} dB "
      f"({k['one_chain_loud_sim_db'] - k['one_chain_loud_closed_db']:+.2f} dB; the floor moves {k['one_chain_floor_moves_db']:+.2f} dB): at 10 dB of SNR the simulated peak reads high, the floor does not")
    w(f"  combined, without leakage: closed {k['no_leak_closed_db']:.2f} dB, simulated {k['no_leak_sim_db']:.2f} dB")
    w(f"{'the leakage comes through the combiner':>42s} {'as if from':>12s} {'left of it':>12s} {'SNR closed':>12s} {'simulated':>11s} {'difference':>12s}")
    for q in k["cases"]:
        w(f"{q['name']:>42s} {q['direction_deg']:8.2f} deg {q['share']:12.3f} {q['snr_closed_db']:9.2f} dB {q['snr_sim_db']:8.2f} dB {q['snr_sim_db'] - q['snr_closed_db']:+9.2f} dB")
    w("  combined, the echo adds in amplitude; each chain's thermal and ADC noise in power; the phase-noise residue is the same in every chain (one LO, one waveform) and follows the leakage")
    w("  through the combiner.  The leakage's phases across the elements are not modelled: the three rows span what they can do")
    w("")
    z = t["nulling"]
    w("== 4. a null on the leakage (the same set-up and frames for three combiners; the leakage's vector across the chains is taken from the data, not from a model of its phases) ==")
    w("  conventional: the look's own weights.  projected: the look's weights with their part along the leakage taken out (the leakage read off each chain's zero-Doppler ridge)")
    w(f"  adaptive: R^-1 a, R the chains' covariance over the map's {z['floor_cells']} floor cells (no ridge, no leakage lags, no target)")
    w(f"{'leakage left by the':>22s} {'as if':>10s} {'conventional':>22s} {'projected':>22s} {'adaptive':>22s} {'gain at the look, projected':>30s} {'adaptive':>10s} {'leakage left: projected':>25s} {'adaptive':>10s}")
    w(f"{'conventional combiner':>22s} {'from':>10s} {'closed / simulated':>22s} {'closed / simulated':>22s} {'closed / simulated':>22s} {'closed / simulated':>30s}")
    for r in z["rows"]:
        m = r["methods"]
        cells = " ".join(f"{_d(m[h]['snr_closed_db']):>9s} / {_d(m[h]['snr_sim_db']):>6s} dB" for h in METHODS)
        w(f"{r['share']:22.3f} {r['direction_deg']:6.2f} deg {cells} {_d(r['look_gain_projected_closed_db']):>17s} / {m['projected']['look_gain_db']:6.2f} dB {m['adaptive']['look_gain_db']:7.2f} dB "
          f"{m['projected']['leak_left_db']:22.1f} dB {m['adaptive']['leak_left_db']:7.1f} dB")
    w(f"  without leakage {z['no_leak_closed_db']:.2f} dB; the most a null can give back {z['null_limit_closed_db']:.2f} dB "
      f"(each chain's limiter and ADC have already taken their parts -- the limiter takes the echo {z['null_limit_parts_db']['limiter']:.2f} dB further down than the thermal floor, "
      f"the ADC's noise lifts that floor {z['null_limit_parts_db']['adc']:.2f} dB -- and neither is undone)")
    w("  the projection is blind where the leakage sits at the look, and loses to the conventional combiner near it; the adaptive weights are never under either")
    b = z["beam_sums"]
    w("  whatever the leakage's vector, the shares its N orthogonal beams receive sum to one: " + "; ".join(f"{k}: sum {v['sum']:.6f}, largest {v['largest']:.3f}" for k, v in b.items()))
    w(f"  so a projected null costs one beam's worth of gain in all: {z['mean_gain_closed_db']:.2f} dB on the average beam (" + ", ".join(f"{v['mean_gain_db']:.2f}" for v in b.values()) + " dB counted)")
    w("")
    tp = t["two_paths"]
    w(f"== 5. two leakage paths: the direct one ({tp['tau_direct_s'] * 1e9:g} ns, from {tp['direct_deg']:.2f} deg) and a reflector {tp['reflector_range_m'] * 100:g} cm out ({tp['reflector_db']:g} dB, "
      f"{tp['tau_reflector_s'] * 1e9:.3f} ns); the LO shared, the receiver linear, the ADC ideal; {tp['frames']} frames ==")
    w(f"  subspace: the leakage read off each chain's zero-Doppler row on {tp['ridge_lag_count']} lags around it, "
      f"the singular vectors within {tp['rank_floor_db']:g} dB of the largest taken out; the other three combiners as in section 4")
    w(f"{'':>38s} {'rank':>10s} {'2nd singular value':>22s} " + " ".join(f"{h:>22s}" for h in COMBINERS))
    w(f"{'':>38s} {'closed/sim':>10s} {'closed / simulated':>22s} " + " ".join(f"{'closed / simulated':>22s}" for _ in COMBINERS))
    for r in tp["rows"]:
        m = r["methods"]
        w(f"{r['name']:>38s} {r['rank_closed']:4d} / {','.join(str(x) for x in r['rank_sim']):<3s} {r['second_closed_db']:9.1f} / {r['second_sim_db']:6.1f} dB "
          + " ".join(f"{m[h]['snr_closed_db']:9.2f} / {m[h]['snr_sim_db']:6.2f} dB" for h in COMBINERS))
    w(f"  without leakage {tp['no_leak_db']:.2f} dB.  On one antenna the reflector's residue is {tp['residue_ratio_db']:+.2f} dB against the direct one's and {tp['residue_correlation']:.3f} correlated with it "
      "(one LO): taking both directions out costs the look more")
    w("  gain than the reflector's residue costs it -- the subspace null loses to the one-vector projection; the adaptive weights take the balance, on top in every row")
    w("")
    an = t["after_null"]
    w(f"== 6. the direction after a null (one leakage path, {an['share']:g} of it through the conventional combiner: from {an['leak_deg']:.2f} deg, the main lobe's edge; "
      f"the residue {an['residue_per_chain_db']:+.2f} dB against a chain's thermal noise; {an['trials']} frames) ==")
    w(f"  without leakage: closed {an['no_leak_rms_closed_deg']:.4f} deg (section 2's Cramer-Rao bound: {an['no_leak_bound_deg']:.4f} deg)")
    w(f"{'estimator':>16s} {'rms error: closed':>20s} {'simulated':>11s} {'mean':>10s}")
    for how, q in an["angles"].items():
        w(f"{how:>16s} {q['rms_closed_deg']:16.4f} deg {q['rms_sim_deg']:7.4f} deg {q['mean_sim_deg']:+.4f} deg")
    w("  closed: first order, each estimator's metric applied to the derivative of the look and to the noise; the adaptive one (the inverse floor covariance) is the Cramer-Rao bound")
    w("  a hard null on the main lobe's edge takes the slope the direction is read on: the projected estimate is the worst, worse than ignoring the leakage")
    w("")
    w(f"== 7. the target in the adaptive weights' own training cells (the frames of section 6; its power spread over {an['target_energy_cells']:.2f} cells' worth of {an['training_cells']} "
      f"training cells: {an['target_per_chain']:.3f} of a chain's thermal noise) ==")
    w(f"{'beam off the target':>22s} {'trained without it: closed / simulated':>42s} {'with it: closed / simulated':>32s} {'what it costs: closed / simulated':>36s}")
    for r in an["mispointing"]:
        a0, a1 = r["without_target"], r["with_target"]
        w(f"{r['offset_deg']:18.1f} deg {a0['snr_closed_db']:29.2f} / {a0['snr_sim_db']:6.2f} dB {a1['snr_closed_db']:19.2f} / {a1['snr_sim_db']:6.2f} dB "
          f"{a1['snr_closed_db'] - a0['snr_closed_db']:23.2f} / {a1['snr_sim_db'] - a0['snr_sim_db']:+6.2f} dB")
    w("  pointed at the target the weights cannot cancel it (its own signature is the one they keep); pointed off it, they treat it as interference -- the more, the further off")
    w("")
    mm = c["mismatch"]
    w(f"== 8. the chains' gain and phase mismatch (section 2's {mm['arrays']} frames, each through an array of its own; Gaussian, fixed per chain; the target at {c['theta_deg']:g} deg) ==")
    w(f"{'mismatch, rms':>63s} {'bias, rms: expected':>21s} {'drawn, first order':>20s} {'estimator':>11s} {'largest gap':>13s} {'gain alone':>12s} "
      f"{'with noise: closed':>20s} {'simulated':>11s}")
    for q in mm["cases"]:
        w(f"{q['name'] + ': ' + format(q['gain_rms_db'], 'g') + ' dB, ' + format(q['phase_rms_deg'], 'g') + ' deg':>63s} {q['bias_closed_deg']:17.4f} deg {q['bias_first_rms_deg']:16.4f} deg "
          f"{q['bias_sim_rms_deg']:7.4f} deg {q['bias_largest_gap_deg']:9.1e} deg {q['gain_alone_largest_deg']:8.1e} deg {q['rms_closed_deg']:16.4f} deg {q['rms_sim_deg']:7.4f} deg")
    w("  bias: the estimator on the target's noiseless signature through each drawn array, against the slope of the drawn phases' least-squares line (first order); expected: the rms that")
    w("  slope has over all arrays.  Gain errors alone leave no bias (with real errors the derivative's cross term is imaginary).  With noise: section 2's frames through the same arrays,")
    w(f"  closed sqrt(bound^2 + bias^2) (without mismatch: bound {c['angle_bound_deg']:.4f} deg, simulated {c['angle_rms_deg']:.4f} deg); {mm['arrays']} arrays carry about 13 % of scatter")
    w(f"  the bias equals the noise's bound at {mm['phase_even_deg']:.2f} deg rms of phase error; it does not average away over frames: one array reads every direction off by its own amount")
    w("  neither case is a 57-71 GHz array's inter-channel mismatch (none found): a 77 GHz radar's after calibration, and one 60-70 GHz channel's own phase-shifter errors")
    w("  a 60-64 GHz package-antenna radar calibrated at boresight only reads ~8 deg off elsewhere (its errata: array60.iwr6843aop_aoa_mismatch): the mismatch moves with the angle of arrival")
    w("")
    w(f"== 9. the element's gain (closed form only; N = {c['n']}, the target at {c['theta_deg']:g} deg, communication limit; the first row is sections 1-2's) ==")
    w(f"{'element':>32s} {'tx / rx':>15s} {'EIRP':>10s} {'one chain':>10s} {'combined':>10s} {'Cramer-Rao bound':>18s} {'phase mismatch at the bound':>29s}")
    for e in t["sensitivity"]:
        w(f"{e['name']:>32s} {e['tx_dbi']:5.1f} / {e['rx_dbi']:4.1f} dBi {e['eirp_dbm']:6.2f} dBm {e['snr_one_db']:7.2f} dB {e['snr_combined_db']:7.2f} dB {e['bound_deg']:14.4f} deg {e['phase_even_deg']:25.2f} deg")
    w("  one element transmits at full power under both readings up to 20 dBm of EIRP: below that, rx only does not depend on the reading")
    return "\n".join(L) + "\n"
