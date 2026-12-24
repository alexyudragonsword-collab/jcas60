"""The closed-form path: the radar equation plus processing gain (law 4's first road).

One ay sensing frame is ``n_packets`` packets; in each the receiver
correlates the L-CEF's two 512-chip Golay sequences (1024 chips) against a
matched-filtered copy of what it received, and a windowed FFT across the
packets gives the Doppler axis.  With a root-raised-cosine pulse and its
matched filter the SNR of one chip at the peak is ``P_r / (N0 Rc)`` whatever
the roll-off, so

    SNR(cell) = P_r / (N0 Rc) x 1024 x n_packets / ENBW(window)

and what a sampled map shows is that less the straddling of the lag grid and
of the Doppler bins (``on_grid``: the window-weighted coherent sum of the
raised-cosine pulse over the packets, the target's range walk included).

Also here: what a monostatic receiver needs for the transmit leakage not
to cost sensitivity -- its in-band compression (fmcw_radar's small-signal
theory of a limiter, on the leakage's envelope), the ADC's quantisation
noise, and the LO phase noise the leakage carries after range correlation
-- each against the same allowed desensitisation.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.stats import gamma as _gamma

from .config import Setup
from .physconst import C0, db, undb
from .sources import Num, derive
from .vendor.fmcw_radar.link.compression import small_signal
from .vendor.fmcw_radar.processing import cfarstats as _cfarstats
from .vendor.fmcw_radar.processing.detection import ncx2_sf as _ncx2_sf
from .vendor.fmcw_radar.processing.detection import pd_swerling0, snr_for_pd
from .vendor.fmcw_radar.processing.windows import enbw_bins, window


# ----------------------------------------------------------------------------- the pulse
def rc(t, alpha: float):
    """Raised-cosine pulse at ``t`` chips (the root-raised-cosine pulse through its matched filter), 1 at t = 0."""
    t = np.asarray(t, dtype=float)
    den = 1.0 - (2.0 * alpha * t) ** 2
    safe = np.where(np.abs(den) < 1e-9, 1.0, den)
    out = np.sinc(t) * np.cos(np.pi * alpha * t) / safe
    return np.where(np.abs(den) < 1e-9, np.pi / 4.0 * np.sinc(1.0 / (2.0 * alpha)), out)


def rc_spectrum(f, alpha: float):
    """The raised-cosine spectrum at ``f`` in units of the chip rate: 1 in the flat part, 0 beyond (1 + alpha) / 2.
    The matched filter's power response, and the transmitted PSD's shape."""
    f = np.abs(np.asarray(f, dtype=float))
    lo, hi = (1.0 - alpha) / 2.0, (1.0 + alpha) / 2.0
    roll = 0.5 * (1.0 + np.cos(np.pi * (f - lo) / alpha))
    return np.where(f <= lo, 1.0, np.where(f >= hi, 0.0, roll))


def width_at_half_power_chips(alpha: float, name: str | None = None) -> float:
    """Full width of the pulse's main lobe at -3 dB, in chips."""
    lo, hi = 0.0, 1.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if float(pulse(mid, alpha, name)) ** 2 > 0.5 else (lo, mid)
    return 2.0 * lo


def range_window_gain(f, alpha: float, name: str | None):
    """A range window across the occupied band, at ``f`` in units of the chip rate: fmcw_radar's window ``name``
    (the one its range FFT uses) laid over |f| <= (1 + alpha) / 2, zero outside.  None or "rect": no window."""
    f = np.asarray(f, dtype=float)
    half = (1.0 + alpha) / 2.0
    if name in (None, "rect"):
        return (np.abs(f) <= half).astype(float)
    n = 4001
    w = window(name, n)                                       # periodic: one period over the band
    x = (f + half) / (2.0 * half)
    return np.where((x >= 0.0) & (x <= 1.0), np.interp(x, np.arange(n + 1) / n, np.append(w, w[0])), 0.0)


def pulse(tau_chips, alpha: float, name: str | None = None):
    """The correlator's output for a path ``tau_chips`` from the lag read, in amplitude, 1 at zero: the raised-cosine
    pulse itself, or with a range window h(tau) = Int RC(f) W(f) cos(2 pi f tau) df / Int RC(f) W(f) df."""
    if name in (None, "rect"):
        return rc(tau_chips, alpha)
    f = np.linspace(-1.0, 1.0, 4001)
    g = rc_spectrum(f, alpha) * range_window_gain(f, alpha, name)
    tau = np.asarray(tau_chips, dtype=float)
    h = np.trapezoid(g[None, :] * np.cos(2.0 * np.pi * f[None, :] * tau.reshape(-1, 1)), f, axis=1) / np.trapezoid(g, f)
    return h.reshape(tau.shape)


def pulse_nodes(alpha: float, name: str | None = None):
    """``pulse`` with a range window as the sum it is: (f, w) with pulse(tau) = sum w cos(2 pi f tau) -- the same
    trapezoid over the same frequencies, its two halves folded onto f >= 0 (the spectrum is even).  For sums over many
    paths, lags and packets at once.  None without a window: ``pulse`` is then the closed form."""
    if name in (None, "rect"):
        return None
    f = np.linspace(-1.0, 1.0, 4001)
    g = rc_spectrum(f, alpha) * range_window_gain(f, alpha, name)
    w = g * (f[1] - f[0])
    w[0], w[-1] = w[0] / 2.0, w[-1] / 2.0
    w, mid = w / np.trapezoid(g, f), f.size // 2
    folded = w[mid:].copy()
    folded[1:] += w[:mid][::-1]
    return f[mid:], folded


def noise_pulse(tau_chips, alpha: float, name: str | None = None):
    """How alike the correlator's noise is at two lags ``tau_chips`` apart, 1 at zero: the noise goes through the
    receive side only -- sqrt(RC) and the range window -- so its correlation is Int RC(f) W(f)^2 cos(2 pi f tau) df /
    Int RC(f) W(f)^2 df, where a target's response (``pulse``) has W once.  Without a window the two are the same."""
    if name in (None, "rect"):
        return rc(tau_chips, alpha)
    f = np.linspace(-1.0, 1.0, 4001)
    g = rc_spectrum(f, alpha) * range_window_gain(f, alpha, name) ** 2
    tau = np.asarray(tau_chips, dtype=float)
    h = np.trapezoid(g[None, :] * np.cos(2.0 * np.pi * f[None, :] * tau.reshape(-1, 1)), f, axis=1) / np.trapezoid(g, f)
    return h.reshape(tau.shape)


def range_cells(alpha: float, name: str | None, n: int) -> tuple[np.ndarray, np.ndarray]:
    """What a map's chip-spaced range cells are made of, as ``n`` weights across one chip rate of spectrum: the noise's
    amplitude weights -- sqrt of RC W^2 folded into the chip rate, whose transform is the cells' correlation -- and
    the signal's, RC W folded the same way, whose transform is a target's response on the cells.  Without a window
    both are ones: the Nyquist pulse leaves chip-spaced cells independent and a target in one cell."""
    if name in (None, "rect"):
        return np.ones(n), np.ones(n)
    f = (np.arange(n) - n // 2) / n
    fold = np.array([f - 1.0, f, f + 1.0])
    rcs, w = rc_spectrum(fold, alpha), range_window_gain(fold, alpha, name)
    return np.sqrt((rcs * w * w).sum(axis=0)), (rcs * w).sum(axis=0)


def range_response(tau_chips, alpha: float, name: str | None = None) -> np.ndarray:
    """|h(tau)|^2 / |h(0)|^2 of the correlation output with a range window: h(tau) = Int RC(f) W(f) e^{j 2 pi f tau} df."""
    f = np.linspace(-1.0, 1.0, 4001)
    g = rc_spectrum(f, alpha) * range_window_gain(f, alpha, name)
    tau = np.atleast_1d(np.asarray(tau_chips, dtype=float))
    h = np.trapezoid(g[None, :] * np.cos(2.0 * np.pi * f[None, :] * tau[:, None]), f, axis=1)
    return (h / np.trapezoid(g, f)) ** 2


def range_window_loss_db(alpha: float, name: str | None) -> float:
    """What the window costs in SNR against the matched filter: (Int RC W)^2 / (Int RC W^2 . Int RC)."""
    f = np.linspace(-1.0, 1.0, 4001)
    rcs, w = rc_spectrum(f, alpha), range_window_gain(f, alpha, name)
    return -db(np.trapezoid(rcs * w, f) ** 2 / (np.trapezoid(rcs * w * w, f) * np.trapezoid(rcs, f)))


def doppler_response(offset_bins, name: str, n: int) -> np.ndarray:
    """|W(k)|^2 / |W(0)|^2 of the slow-time window over ``n`` packets, ``k`` bins off the target (any real k)."""
    w = window(name, n)
    k = np.atleast_1d(np.asarray(offset_bins, dtype=float))
    z = (w[None, :] * np.exp(-2j * np.pi * k[:, None] * np.arange(n)[None, :] / n)).sum(axis=1)
    return np.abs(z / w.sum()) ** 2


# ----------------------------------------------------------------------------- geometry
@dataclass(frozen=True)
class Geometry:
    kind: str                # monostatic | bistatic
    r_tx_m: float
    r_rx_m: float
    baseline_m: float        # 0 for monostatic
    cos_half_beta: float     # cos of half the bistatic angle (1 for monostatic)

    @property
    def path_m(self) -> float:
        return self.r_tx_m + self.r_rx_m

    @property
    def delay_s(self) -> float:
        """The target's delay on the receiver's lag axis: the round trip, or (bistatic) the excess over the direct path."""
        return (self.path_m - self.baseline_m) / C0

    def path_rate(self, v_mps: float) -> float:
        """d(path)/dt for a target receding at ``v_mps`` (bistatic: along the bisector)."""
        return 2.0 * v_mps * self.cos_half_beta


def geometry(s: Setup, kind: str, range_m: float | None = None) -> Geometry:
    if kind == "monostatic":
        r = s.range_m.value if range_m is None else range_m
        return Geometry(kind, r, r, 0.0, 1.0)
    if kind != "bistatic":
        raise ValueError(kind)
    base = s.bi_baseline_m.value
    if range_m is None:
        rt, rr = s.bi_r_tx_m.value, s.bi_r_rx_m.value
    else:                                   # the target moved out along the bisector, both legs equal
        rt = rr = range_m
    cos_beta = (rt * rt + rr * rr - base * base) / (2.0 * rt * rr)
    return Geometry(kind, rt, rr, base, math.sqrt(0.5 * (1.0 + cos_beta)))


def spreading_loss_db(wavelength_m: float, g: Geometry) -> float:
    """(4 pi)^3 R_t^2 R_r^2 / lambda^2 in dB: the radar equation's geometric term."""
    return 3.0 * db(4.0 * math.pi) + 2.0 * db(g.r_tx_m) + 2.0 * db(g.r_rx_m) - 2.0 * db(wavelength_m)


def one_way_loss_db(wavelength_m: float, r_m: float) -> float:
    return 2.0 * db(4.0 * math.pi * r_m / wavelength_m)


# ----------------------------------------------------------------------------- the link
@dataclass(frozen=True)
class Link:
    kind: str
    eirp_dbm: Num
    spreading_db: Num
    oxygen_db: Num
    p_rx_dbm: Num            # the echo at the receiver input (after the receive antenna)
    noise_chip_dbm: Num      # thermal noise in the chip-rate bandwidth
    snr_chip_db: Num
    processing_gain_db: Num  # 10 log10(correlated chips x packets)
    window_loss_db: Num      # the Doppler window's and the range window's together
    snr_matched_db: Num      # chips x packets, no window (the matched filter in both dimensions)
    snr_cell_db: Num         # with the two windows, at the peak
    straddle_db: Num         # what the lag grid and the Doppler bins take off the peak (range walk included)
    snr_grid_db: Num         # what a sampled map is expected to show
    doppler_loss_db: Num     # the Doppler window's part of the window loss
    range_loss_db: Num       # the range window's part (zero without one)


def _window(s: Setup) -> np.ndarray:
    return window(s.doppler_window, int(s.n_packets.value))


def on_grid(s: Setup, g: Geometry, lags_per_chip: int) -> tuple[float, int, int]:
    """(amplitude, lag index, Doppler bin) of the strongest cell a sampled map shows for a unit-amplitude
    target: the window-weighted sum over the packets of the pulse at each packet's delay, turning at the
    Doppler.  Bins are ``fftfreq`` order (unshifted), the lag index is in 1 / lags_per_chip chips."""
    m = int(s.n_packets.value)
    t = np.arange(m) * s.interval_s.value
    rate = g.path_rate(s.velocity_mps.value)
    d = (g.delay_s + rate * t / C0) * s.chip_rate_hz.value                      # delay of each packet, chips
    phase = np.exp(-2j * np.pi * rate * t / s.wavelength_m)                   # carrier phase of each packet
    w = _window(s)
    centre = int(round(float(np.mean(d)) * lags_per_chip))
    best = (0.0, 0, 0)
    for lag in range(centre - 2, centre + 3):
        col = np.fft.fft(w * pulse(d - lag / lags_per_chip, s.rolloff.value, s.range_window) * phase) / w.sum()
        k = int(np.argmax(np.abs(col)))
        if abs(col[k]) > best[0]:
            best = (float(abs(col[k])), lag, k)
    return best


def link(s: Setup, kind: str, eirp: Num, range_m: float | None = None, field=None) -> Link:
    s = s.of(kind)                                                # the bistatic rows' packets follow the exchange's spacing
    g = geometry(s, kind, range_m)
    field = s.field if field is None else field
    fe = s.fe
    spread = derive(spreading_loss_db(s.wavelength_m, g), "(4 pi)^3 R_t^2 R_r^2 / lambda^2", s.carrier_hz, s.range_m, unit="dB")
    oxy = derive(s.oxygen_db_per_km.value * g.path_m / 1e3, "gamma_o (R_t + R_r)", s.oxygen_db_per_km, s.range_m, unit="dB")
    p_rx = derive(eirp.value + fe.rx_gain_dbi.value - spread.value - oxy.value + s.rcs_dbsm.value,
                  "EIRP + G_r - spreading - oxygen + RCS", eirp, fe.rx_gain_dbi, spread, oxy, s.rcs_dbsm, unit="dBm")
    n0 = fe.noise_density_dbm_hz
    noise = derive(n0.value + db(s.chip_rate_hz.value), "k T0 F Rc", n0, s.chip_rate_hz, unit="dBm")
    snr_chip = derive(p_rx.value - noise.value, "P_r / (N0 Rc)", p_rx, noise, unit="dB")
    pg = derive(db(field.n_correlated * s.n_packets.value), "10 log10(correlated chips x packets)", s.n_packets, s.chip_rate_hz,
                *((s.trn_units,) if field is s.trn_field else ()), unit="dB")
    wl_d = derive(db(enbw_bins(_window(s))), "10 log10(ENBW of the Doppler window)", s.n_packets, unit="dB")
    wl_r = derive(range_window_loss_db(s.rolloff.value, s.range_window), "what the range window costs against the matched filter: Int RC W^2 . Int RC / (Int RC W)^2",
                  s.rolloff, unit="dB")
    wl = wl_d if s.range_window in (None, "rect") else derive(wl_d.value + wl_r.value, "Doppler window + range window", wl_d, wl_r, unit="dB")
    matched = derive(snr_chip.value + pg.value, "SNR(chip) + processing gain", snr_chip, pg, unit="dB")
    cell = derive(matched.value - wl.value, "SNR(chip) + processing gain - window loss", matched, wl, unit="dB")
    amp, _, _ = on_grid(s, g, int(s.adc_osr.value))
    straddle = derive(-2.0 * db(amp), "-20 log10(sampled peak of a unit target)", s.rolloff, s.adc_osr, s.velocity_mps, s.interval_s, unit="dB")
    grid = derive(cell.value - straddle.value, "SNR(cell) - straddle", cell, straddle, unit="dB")
    return Link(kind, eirp, spread, oxy, p_rx, noise, snr_chip, pg, wl, matched, cell, straddle, grid, wl_d, wl_r)


# ----------------------------------------------------------------------------- detection
def snr_required_db(pd: float, pfa: float) -> float:
    """The cell SNR a steady target needs for ``pd`` at ``pfa`` with the noise level known (fmcw_radar's
    ``snr_for_pd``).  The table's criterion is what each row's own map's CA-CFAR needs instead (row A: its report's
    figure, 0.49 dB more; the ay rows: ``cfar_snr_required``, 0.06 dB more) and this figure is printed beside them."""
    return snr_for_pd(pd, pfa)


def cfar_statistics(s: Setup, pfa: float) -> dict:
    """What the ay rows' own range-Doppler map does to its CA-CFAR (fmcw_radar's ``cfar_statistics_2d``): the Doppler
    window along the packets, not padded; along range the chip-spaced lags the detector runs on.  The Nyquist pulse
    alone leaves them independent of one another; the range window does not, and ``range_cells`` hands the vendored
    function the weights whose transform is their correlation.  (It reads a target's leak into its training cells
    off the same weights, sqrt(RC) W where the signal's are RC W: past the guard both are under the window's
    sidelobes; ``table.cfar_check`` draws the target with its own.)  Guard and training cells are ``jcas60.sim``'s.

    ``form``: the same CA-CFAR's decision itself on the same cells (fmcw_radar's ``CfarForm``, made of the same
    arguments), for what stands on the map beside the noise (``cfar_pd_fields``)."""
    args = (_window(s), 1, range_cells(s.rolloff.value, s.range_window, s.field.zero_sidelobe_chips)[0], 1, int(s.sim["cfar_guard"]), int(s.sim["cfar_train"]), pfa)
    return {**_cfarstats.cfar_statistics_2d(*args), "form": _cfarstats.cfar_form_2d(*args)}


def cfar_snr_required(s: Setup, pfa: Num) -> Num:
    """The cell SNR a steady target needs for the table's Pd under that CA-CFAR (the threshold's own fluctuation and
    the target's leak into its training cells included): the ay rows' criterion, as the report's figure is row A's."""
    need = _cfarstats.cfar_snr_for_pd(s.pd.value, cfar_statistics(s, pfa.value))
    return derive(need, "the cell SNR this map's CA-CFAR needs for Pd at Pfa (fmcw_radar's cfarstats on the ay map)", s.pd, pfa, s.n_packets, unit="dB")


def cfar_pd_on_a_steady_level(snr_db: float, stats: dict, level: float = 0.0, ring: float = 0.0) -> float:
    """``cfarstats.cfar_pd`` for one look, with something steady that is not the target in the map: ``level`` its power in
    the target's own cell and ``ring`` its mean over the training cells, both over a cell's noise.

    The cell then holds the target, that level at whatever carrier phase it has against the target (any: averaged
    over) and the noise; the training mean has ``ring`` more in it.  Completing the square as ``cfar_pd`` does: the tail
    of a non-central chi-square, 2 degrees, non-centrality ``2 |a + d|^2 / (1 - alpha c)^2``, over
    ``2 [alpha (c_w S + ring + (1 - c) G) + |a + d|^2 alpha c / (1 - alpha c)] / (1 - alpha c)``, averaged over the
    training cells' Gamma ``G`` and the phase.

    This is the first-order form: the training mean taken as the target's leak, the cell's own correlated noise and a
    Gamma for the rest, added as powers.  With ``level = ring = 0`` it was ``cfar_pd`` until fmcw_radar 0.2.44; ``cfar_pd``
    is now the CFAR's decision itself (``CfarForm``), which also has the beat of the training cells' noise against the
    target's leak there.  On the ay rows' map (no padding: ``cut_correlation`` and ``tone_leak`` are under 1e-5) the two
    are the same to 1e-5; on row A's (a guard of half a range cell) this form reads 0.900 where ``cfar_pd`` reads 0.921 and asks
    0.21 dB more for the table's Pd.  It is kept for the one study that knows the training cells' steady level only as
    a mean power (``studies.sync_cfar``, on the ay rows' map); what stands on a map as a field goes through
    ``cfar_pd_fields`` (sections 8-12 of example 04, both rows)."""
    alpha, c, c_w, shape = stats["threshold_factor"], stats["cut_correlation"], stats["tone_leak"], stats["n_train_eff"]
    n = 400
    g = _gamma.ppf((np.arange(n) + 0.5) / n, a=shape, scale=1.0 / shape)        # equal-probability nodes
    turn = np.exp(2j * np.pi * (np.arange(40) + 0.5) / 40)
    snr = undb(snr_db)
    cell = np.abs(math.sqrt(snr) + math.sqrt(level) * turn) ** 2
    rhs = (alpha * (c_w * snr + ring + (1.0 - c) * g[None, :]) + cell[:, None] * alpha * c / (1.0 - alpha * c)) / (1.0 - alpha * c)
    return float(_ncx2_sf(2.0 * rhs, 2, np.maximum(2.0 * cell[:, None] / (1.0 - alpha * c) ** 2, 1e-9)).mean())


def cfar_pd_fields(coords, stats: dict, scale: float = 1.0) -> np.ndarray:
    """The detection probability of a cell under the CA-CFAR ``stats`` describes, with something steady standing on the
    cell and on its training cells: the CFAR's decision itself (fmcw_radar's ``CfarForm.pd``), not a function of two
    powers.  ``coords``: the four numbers of the steady complex field on those cells that the decision needs
    (``CfarForm.coords``; :class:`jcas60.body.Cells` makes them from a map's cells), one set a row -- a carrier phase
    set, a place; they are quadratic in the field, so ``scale`` is every echo's power raised together, the noise
    staying.  One probability a row."""
    return stats["form"].pd(scale * np.atleast_2d(np.asarray(coords, dtype=float)))


def pd_at(snr_db: float, pfa: float) -> float:
    return float(pd_swerling0(snr_db, pfa))


def range_for_snr(snr_of_range, snr_req_db: float, lo: float = 0.5, hi: float = 2000.0) -> float:
    """The range at which ``snr_of_range(R)`` falls to ``snr_req_db`` (it falls monotonically)."""
    if snr_of_range(hi) > snr_req_db:
        return hi
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if snr_of_range(mid) > snr_req_db else (lo, mid)
    return 0.5 * (lo + hi)


def detection_range_m(s: Setup, kind: str, eirp: Num, snr_req_db: Num, field=None) -> Num:
    """The range at which the cell SNR falls to ``snr_req_db`` (each row's own map's criterion)."""
    r = range_for_snr(lambda x: link(s, kind, eirp, x, field).snr_cell_db.value, snr_req_db.value)
    return derive(r, "SNR(cell)(R) = the required SNR", eirp, snr_req_db, s.pd, s.fe.nf_db, s.fe.rx_gain_dbi, s.rcs_dbsm, s.n_packets, unit="m")


# ----------------------------------------------------------------------------- phase noise through the correlator
def overlap_weight(f_hz, s: Setup) -> np.ndarray:
    """W(f): the share of a strong signal's power that, moved by ``f_hz``, still passes the matched filter --
    (1 / Rc) Int RC(v - f) RC(v) dv.  Phase noise at offset f on that signal reaches the correlator with this weight.
    With a range window G(v) behind the matched filter it is Int RC(v - f) RC(v) G^2(v) dv / Int RC(v) G^2(v) dv:
    what passes, in units of what the thermal noise in a chip rate leaves there, so that the residue still compares
    with ``noise_chip_dbm``."""
    f = np.atleast_1d(np.asarray(f_hz, dtype=float)) / s.chip_rate_hz.value
    v = np.linspace(-1.0, 1.0, 4001)
    a = s.rolloff.value
    if s.range_window in (None, "rect"):
        return np.trapezoid(rc_spectrum(v[None, :] - f[:, None], a) * rc_spectrum(v[None, :], a), v, axis=1)
    g2 = rc_spectrum(v, a) * range_window_gain(v, a, s.range_window) ** 2
    return np.trapezoid(rc_spectrum(v[None, :] - f[:, None], a) * g2[None, :], v, axis=1) / np.trapezoid(g2, v)


def _pn_grid(s: Setup) -> np.ndarray:
    top = (1.0 + s.rolloff.value) * s.chip_rate_hz.value
    return np.concatenate([np.linspace(0.0, 1e6, 2001)[1:], np.geomspace(1e6, top, 6001)[1:]])


def pn_residual_shared(s: Setup, tau_s: float) -> float:
    """Phase-noise power (rad^2, relative to the carrier) a path of delay ``tau_s`` carries into the correlator when
    transmitter and receiver share the LO: Int 4 sin^2(pi f tau) S_phi(f) W(f) df, both sidebands (range correlation)."""
    f = _pn_grid(s)
    y = 4.0 * np.sin(np.pi * f * tau_s) ** 2 * undb_arr(s.fe.pn_dbchz(f)) * overlap_weight(f, s)
    return 2.0 * float(np.trapezoid(y, f))


def pn_residual_paths(s: Setup, paths) -> float:
    """The same for several static paths that share the LO, ``paths`` = ((amplitude, carrier phase [rad], delay [s]),
    ...): their residues come from one phase process and add in amplitude --
    Int S_phi(f) W(f) |sum_i a_i e^{j theta_i} (e^{-j 2 pi f tau_i} - 1)|^2 df over both sidebands, in the units of
    the amplitudes squared (give the first path amplitude 1 to have it relative to that path)."""
    f = _pn_grid(s)
    w = undb_arr(s.fe.pn_dbchz(f)) * overlap_weight(f, s)
    total = 0.0
    for sign in (1.0, -1.0):
        z = sum(a * np.exp(1j * th) * (np.exp(-2j * np.pi * sign * f * tau) - 1.0) for a, th, tau in paths)
        total += float(np.trapezoid(np.abs(z) ** 2 * w, f))
    return total


def pn_residual_kernel(s: Setup, delays_s) -> np.ndarray:
    """K[a, b] = Int S_phi(f) W(f) (e^{-j 2 pi f tau_a} - 1) (e^{-j 2 pi f tau_b} - 1)^* df over both sidebands: how
    the phase-noise residues of two static paths of delays tau_a, tau_b, off one LO, are correlated in the correlator.
    The two sidebands make it real: 2 Int S W [1 - cos 2 pi f tau_a - cos 2 pi f tau_b + cos 2 pi f (tau_a - tau_b)] df.
    ``pn_residual_paths`` is its quadratic form, sum_ab z_a z_b^* K[a, b], and the diagonal is ``pn_residual_shared``;
    one matrix for many delays costs one evaluation of W instead of one per pair."""
    f = _pn_grid(s)
    w = undb_arr(s.fe.pn_dbchz(f)) * overlap_weight(f, s)
    tau = np.asarray(delays_s, dtype=float)
    c = np.cos(2.0 * np.pi * f[None, :] * tau[:, None])
    k = np.empty((tau.size, tau.size))
    for i in range(tau.size):
        y = 1.0 - c[i][None, :] - c + np.cos(2.0 * np.pi * f[None, :] * (tau[i] - tau)[:, None])
        k[i] = 2.0 * np.trapezoid(y * w[None, :], f, axis=1)
    return k


def inpacket_loss_db(s: Setup, field, path_rate_mps: float) -> float:
    """What a path whose length changes at ``path_rate_mps`` loses inside one packet: the carrier turns across the
    correlated chips, and their sum is no longer in phase -- |mean over the correlated chips of e^{j 2 pi f_d t}|^2,
    f_d = rate / lambda, summed over the field's correlation windows as they lie in time."""
    fd = path_rate_mps / s.wavelength_m
    acc = sum(np.exp(2j * np.pi * fd * (w0 + np.arange(len(ref))) / s.chip_rate_hz.value).sum() for w0, ref in field.windows)
    return 2.0 * db(abs(acc) / field.n_correlated)


def lag_estimate_rms_hz(rate_hz: float, period: float, products: float, snr_db: float) -> float:
    """The rms error of a carrier offset read off the phase of an autocorrelation one period apart, to first order in
    white noise: ``period`` samples a repetition, ``products`` lag products summed, ``snr_db`` a sample.

    ``rate / (2 pi period) sqrt(period / (products^2 SNR) + 1 / (2 products SNR^2))``: summed over consecutive periods
    the noise of the inner ones cancels in the phase and only the first and the last period's is left (the first term);
    the second is the noise-by-noise products.  The form mmw60_trx gives beside its own readings (mmw60_trx#97)."""
    x = undb(snr_db)
    return rate_hz / (2.0 * math.pi * period) * math.sqrt(period / (products ** 2 * x) + 1.0 / (2.0 * products * x ** 2))


def anew_sidelobes(s: Setup, field, rms_hz: float, lags_chips) -> tuple[np.ndarray, np.ndarray]:
    """``offset_sidelobes`` where the offset is drawn anew on every packet -- Gaussian, zero mean, ``rms_hz`` -- and
    each packet is turned back by the phase of its own peak (the bistatic rows' reference): the squared mean of the
    sidelobe at each lag and its variance about that mean, both against the path's own level.  The mean is the same in
    every packet, so it stays where a path that stands still is (Doppler cell 0 and the window's cells beside it); the
    rest differs from packet to packet and the slow-time window spreads its power over every cell alike.  The integral
    over the Gaussian is a Gauss-Hermite sum: no first-order step in the offset."""
    lags = np.asarray(lags_chips, dtype=int)
    x, w = np.polynomial.hermite_e.hermegauss(20)
    w = w / w.sum()
    seen = []
    for xi in x:
        v = offset_sidelobes(s, field, rms_hz * float(xi), np.concatenate(([0], lags)))
        seen.append(v[1:] * np.exp(-1j * np.angle(v[0])))
    seen = np.array(seen)
    mean = w @ seen
    return np.abs(mean) ** 2, w @ (np.abs(seen - mean[None, :]) ** 2)


def offset_sidelobes(s: Setup, field, cfo_hz: float, lags_chips) -> np.ndarray:
    """A static path's correlation ``lags_chips`` (whole chips) from its own lag with a carrier offset ``cfo_hz`` left on
    it: complex, 1 at its own lag without an offset.  The offset turns each chip by where it stands in the packet, so
    the pair's sidelobes no longer cancel in the sum over the correlation windows.  The turned chips are correlated
    against every window's reference at whole-chip lags, and the pulse under the range window (``pulse``) carries each
    of those onto the lag read.  A chip is turned in one piece (the offset is far under the chip rate); the turn from
    one packet to the next is not in here -- the bistatic rows take the phase per packet off this same path."""
    lags = np.asarray(lags_chips, dtype=int)
    tail = int(s.sim["exclude_range_lags"])                      # the pulse's tails: as far as the floor is read clear of a strong path
    # the path's own lag is always among the chips summed: its main lobe's skirt reaches the lags asked for, whichever they are
    q = np.arange(min(int(lags.min()), 0) - tail, max(int(lags.max()), 0) + tail + 1)
    pad = int(np.abs(q).max())
    turned = np.zeros(field.chips.size + 2 * pad, dtype=complex)
    turned[pad: pad + field.chips.size] = field.chips * np.exp(2j * np.pi * cfo_hz * np.arange(field.chips.size) / s.chip_rate_hz.value)
    at_chips = np.zeros(q.size, dtype=complex)
    for w0, ref in field.windows:
        at_chips += np.correlate(turned[pad + w0 + q[0]: pad + w0 + q[-1] + len(ref)], ref, "valid")
    d = np.arange(int(lags.min()) - int(q[-1]), int(lags.max()) - int(q[0]) + 1)
    h = pulse(d, s.rolloff.value, s.range_window)
    return h[lags[:, None] - q[None, :] - d[0]] @ (at_chips / field.n_correlated)


def pn_residual_independent(s: Setup, t_ref_s: float) -> float:
    """The same for two independent LOs (bistatic): Int 2 S_phi(f) (1 - sinc^2(f T)) W(f) df, both sidebands -- the
    phase noise less its mean over ``t_ref_s``.  T is one correlation window, not the whole field: a window's
    correlations cancel on their own (each is a complementary unit), so a phase that is constant over a window puts
    nothing off the peak whatever it is from window to window; only what moves inside a window does.  (The receiver's
    own referencing, the phase it reads on the direct path over the whole field, removes less than that and does not
    set the floor.)"""
    f = _pn_grid(s)
    y = 2.0 * undb_arr(s.fe.pn_dbchz(f)) * (1.0 - np.sinc(f * t_ref_s) ** 2) * overlap_weight(f, s)
    return 2.0 * float(np.trapezoid(y, f))


def undb_arr(x):
    return 10.0 ** (np.asarray(x, dtype=float) / 10.0)


# ----------------------------------------------------------------------------- the receiver's cost
def adc_noise_inband_dbm(p_in_dbm: float, enob: float, s: Setup) -> float:
    """Quantisation noise that reaches the correlator, for an input of ``p_in_dbm`` held ``adc_backoff_db`` under full
    scale on each rail: SQNR = 1.76 + 6.02 ENOB - back-off over the whole Nyquist band, of which the matched filter
    keeps 1 / (samples per chip)."""
    return p_in_dbm - (db(1.5) + 2.0 * db(2.0) * enob - s.adc_backoff_db.value) - db(s.adc_osr.value)


def enob_required(p_in_dbm: float, noise_chip_dbm: float, s: Setup) -> float:
    """The ENOB at which that noise sits ``desense_allowed_db`` of floor rise under the thermal noise."""
    allowed = noise_chip_dbm + db(undb(s.desense_allowed_db.value) - 1.0)
    return (p_in_dbm - allowed - db(1.5) + s.adc_backoff_db.value - db(s.adc_osr.value)) / (2.0 * db(2.0))


def floor_rise_db(extra_dbm: float, noise_chip_dbm: float) -> float:
    return db(1.0 + undb(extra_dbm - noise_chip_dbm))


def compression(env_unit: np.ndarray, strong_dbm: float, s: Setup, p: float | None = None) -> dict:
    """What the receiver's compression does to a weak echo and to the noise riding with a strong static path of
    ``strong_dbm`` whose envelope at unit mean power is ``env_unit``: fmcw_radar's small-signal result for a Rapp
    limiter whose input 1 dB point is the in-band P1dB (dB: ``signal``, ``noise``, ``snr``, ``image``, ``strong``)."""
    a1 = math.sqrt(undb(s.fe.p1db_inband_dbm.value))
    return small_signal(math.sqrt(undb(strong_dbm)) * np.asarray(env_unit), a1, s.rx_rapp_p.value if p is None else p)


def strong_level_for_snr_loss(env_unit: np.ndarray, s: Setup, loss_db: float, p: float | None = None) -> float | None:
    """The level [dBm] of the strong path at which the echo's SNR is down ``loss_db`` (it falls monotonically and
    stops at 3 dB, a hard limiter's figure); None when the limiter never costs that much."""
    lo, hi = s.fe.p1db_inband_dbm.value - 60.0, s.fe.p1db_inband_dbm.value + 60.0
    if compression(env_unit, hi, s, p)["snr"] > -loss_db:
        return None
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if compression(env_unit, mid, s, p)["snr"] > -loss_db else (lo, mid)
    return 0.5 * (lo + hi)


def strong_level_for_image(env_unit: np.ndarray, s: Setup, image_dbc: float) -> float | None:
    """The level [dBm] of the strong path at which the limiter's mirror image of the echo (at minus its Doppler)
    reaches ``image_dbc`` under the echo itself.  The small-signal image is an upper bound when the strong path is
    not a single tone, so this level is a lower bound; None when the image never gets that high."""
    rel = lambda lvl: (lambda c: c["image"] - c["signal"])(compression(env_unit, lvl, s))      # noqa: E731
    lo, hi = s.fe.p1db_inband_dbm.value - 60.0, s.fe.p1db_inband_dbm.value + 60.0
    if rel(hi) < image_dbc:
        return None
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if rel(mid) < image_dbc else (lo, mid)
    return 0.5 * (lo + hi)


@dataclass(frozen=True)
class Monostatic:
    conducted_dbm: Num
    noise_chip_dbm: Num
    allowed_extra_dbm: Num           # what one mechanism may add under the thermal floor (the allowed desensitisation)
    need_compression_db: Num         # isolation at which the receiver's compression costs the echo the allowed SNR
    need_compression_at_p1db_db: Num  # ... at which the leakage sits exactly at the in-band P1dB (for reference)
    compression_level_dbm: Num       # the leakage level of that criterion
    need_adc_db: Num                 # ... for the ADC's quantisation noise (the converter model's ENOB)
    need_pn_db: Num                  # ... for the leakage's residual LO phase noise
    pn_residual_dbc: Num
    need_db: Num                     # the largest of the three
    binding: str
    have: tuple                      # ((label, isolation Num, shortfall Num, leak dBm Num, ENOB needed Num), ...)


def monostatic_cost(s: Setup, eirp: Num, env_unit: np.ndarray) -> Monostatic:
    fe = s.fe
    cond = derive(eirp.value - fe.tx_gain_dbi.value, "EIRP - G_t", eirp, fe.tx_gain_dbi, unit="dBm")
    noise = derive(fe.noise_density_dbm_hz.value + db(s.chip_rate_hz.value), "k T0 F Rc", fe.nf_db, s.chip_rate_hz, unit="dBm")
    allowed = derive(noise.value + db(undb(s.desense_allowed_db.value) - 1.0), "N + 10 log10(10^(D/10) - 1)", noise, s.desense_allowed_db, unit="dBm")
    comp0 = derive(cond.value - fe.p1db_inband_dbm.value, "P_tx - P1dB(in band)", cond, fe.p1db_inband_dbm, unit="dB")
    level = strong_level_for_snr_loss(env_unit, s, s.desense_allowed_db.value)
    if level is None:
        raise ValueError("the limiter never costs the allowed desensitisation: the compression criterion has no level")
    comp_level = derive(level, "the leakage level at which the limiter's small-signal SNR is down by the allowed desensitisation",
                        fe.p1db_inband_dbm, s.rx_rapp_p, s.desense_allowed_db, s.rolloff, unit="dBm")
    comp = derive(cond.value - level, "P_tx - that level", cond, comp_level, unit="dB")
    enob = s.adc_enob
    # the leakage level at which the model ADC's in-band noise equals the allowance
    leak_max = allowed.value + (db(1.5) + 2.0 * db(2.0) * enob.value - s.adc_backoff_db.value) + db(s.adc_osr.value)
    adc = derive(cond.value - leak_max, "P_tx - (N_allowed + SQNR + 10 log10(samples per chip))", cond, allowed, enob, s.adc_backoff_db, s.adc_osr, unit="dB")
    res = pn_residual_shared(s, s.leak_delay_s.value)
    res_dbc = derive(db(res), "Int 4 sin^2(pi f tau) S_phi(f) W(f) df", fe.pn_basis, s.leak_delay_s, s.rolloff, unit="dBc")
    pn = derive(cond.value + res_dbc.value - allowed.value, "P_tx + residual PN - N_allowed", cond, res_dbc, allowed, unit="dB")
    needs = {"in-band compression": comp, "ADC quantisation": adc, "LO phase noise on the leakage": pn}
    binding = max(needs, key=lambda k: needs[k].value)
    have = []
    for label, iso in fe.isolation_db:
        leak = derive(cond.value - iso.value, "P_tx - isolation", cond, iso, unit="dBm")
        short = derive(needs[binding].value - iso.value, "isolation needed - isolation available", needs[binding], iso, unit="dB")
        b = derive(enob_required(leak.value, noise.value, s), "ENOB for the quantisation noise to cost the allowed desensitisation",
                   leak, noise, s.adc_backoff_db, s.adc_osr, s.desense_allowed_db, unit="bit")
        have.append((label, iso, short, leak, b))
    return Monostatic(cond, noise, allowed, comp, comp0, comp_level, adc, pn, res_dbc, needs[binding], binding, tuple(have))
