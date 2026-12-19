"""The waveform-level path (law 4's second road).

The L-CEF as transmitted -- the vendored Golay sequences, the standard's
layout, a root-raised-cosine pulse -- through a point-target channel, into a
correlation receiver, onto a range-Doppler map whose peak and floor are read
with fmcw_radar's own readers (vendored ``processing/rd.py``).

One packet is one buffer of ``buffer_chips`` chips at ``samples_per_chip``;
the field sits in its middle, the rest is silence (the STF before it and the
headers after it are not sent: for delays up to the cyclic prefix they never
enter a correlation window, and the pulse's tails from there are below
-100 dB).  Per packet:

1. chips -> impulses -> root-raised-cosine pulse (frequency domain, no
   truncation);
2. the LO's phase noise on the transmitter, if on;
3. each path: its delay (a phase ramp in frequency: any fraction of a
   sample), its carrier phase at that packet's time -- which is the Doppler
   across packets -- and the Doppler's turn inside the packet, which is what
   spoils a Golay pair's complementarity;
4. the receiver's LO (the same phase noise for a shared LO, another
   realisation for an independent one), thermal noise, the receiver's
   compression if on (fmcw_radar's memoryless Rapp limiter on the complex
   envelope, vendored), the ADC if on;
5. matched filter, then for each lag the two 512-chip cyclic correlations
   summed and divided by 1024: a path of power P reads P at its lag.

Across packets: the vendored Doppler FFT (window normalised to unit sum).
Bistatic: every packet is first turned back by the phase it reads at the
direct path's lag -- the two devices share no LO.

Amplitudes are in sqrt(mW): ``abs(x)**2`` is a power in mW.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .budget import Geometry, range_window_gain, rc_spectrum
from .config import Setup
from .physconst import C0, db, undb
from .vendor.fmcw_radar.link.compression import rapp as _rapp
from .vendor.fmcw_radar.processing import cfar as _cfar
from .vendor.fmcw_radar.processing import rd as _rd


@dataclass(frozen=True)
class Path:
    power_dbm: float          # at the receiver input
    delay_s: float            # at the frame's first packet
    path_rate_mps: float = 0.0   # d(path length)/dt: 2 v for a monostatic target receding at v; 0 for leakage / direct path
    name: str = ""
    path_accel_mps2: float = 0.0    # d2(path length)/dt2, constant over the frame; path_rate_mps is then the rate at the first packet


@dataclass
class Options:
    noise: bool = True
    adc_enob: float | None = None      # None: no quantiser
    adc_dither_lsb: float | None = None   # Gaussian noise of this many LSB rms on each rail ahead of the quantiser, not taken out again
    rx_p1db_dbm: float | None = None   # None: a linear receiver; else the input 1 dB point of a Rapp limiter ahead of the ADC
    lo: str | None = None              # None: no phase noise | "shared" | "independent"
    reference_lag: int | None = None   # bistatic: the lag (in samples) whose phase every packet is turned back by
    random_packet_phase: bool = False  # bistatic: an unknown carrier phase per packet (no common LO)
    cfo_hz: float = 0.0                # bistatic: what is left of the two devices' carrier offset, turning everything received
    cfo_packets_hz: tuple | None = None   # the same, one value per packet (an estimate made anew on every packet); in place of ``cfo_hz``
    seed: int = 1
    noise_seed: int | None = None      # a stream of its own for the thermal noise and the dither (default: the one stream of
    #                                    ``seed``): the chains of a receive array share the LO's phase noise and nothing else
    n_packets: int | None = None       # default: the setup's
    window_lags: tuple | None = None   # lags (samples) at which every correlation window's own sum is kept as well (``Frame.windows``)
    window_walk_mps: tuple | None = None   # with ``window_lags``: path rates [m/s]; the windows are kept once per rate, every packet read
    #                                        at those lags plus what a path growing at that rate has moved since the frame's middle
    keep_spectrum: bool = False        # keep every packet's matched-filter output as its spectrum (``Frame.spectrum``): what
    #                                    ``Simulator.keystone`` re-aligns row by row


@dataclass
class Frame:
    cir: np.ndarray            # (packets, lags) complex: the correlator's output, sqrt(mW)
    lags_per_chip: int
    lag0: int                  # index of lag 0 in ``cir``'s second axis
    rd: np.ndarray = field(default=None)   # (Doppler bins centred, lags) complex
    quant: dict = field(default=None)      # with the ADC on: its error over the field, split (see ``Simulator.frame``)
    mover_bin: float | None = None         # the (centred, fractional) Doppler bin the first moving path's rate puts it in
    windows: np.ndarray = field(default=None)   # with ``Options.window_lags``: (packets, correlation windows, those lags) complex;
    #                                             with ``Options.window_walk_mps`` as well: (rates, packets, windows, lags)
    spectrum: np.ndarray = field(default=None)  # with ``Options.keep_spectrum``: (packets, samples of the buffer) complex

    @property
    def power(self) -> np.ndarray:
        return np.abs(self.rd) ** 2


class Simulator:
    def __init__(self, s: Setup, field=None, analog_osr: int | None = None, range_window: str | None = None):
        """``analog_osr``: samples per chip of everything ahead of the ADC (default: the ADC's own rate).  A limiter is
        an analogue thing: at the ADC's two samples a chip the envelope it acts on is under-sampled.  With a higher
        rate the field, the paths, the noise and the limiter are computed there, an ideal low-pass at the ADC's
        Nyquist frequency follows, and the ADC samples as before.

        ``range_window``: a window across the occupied band on the receive side, after the matched filter (fmcw_radar's
        by name, as its range FFT has one): lower range sidelobes for a wider main lobe and some SNR.  None: the
        setup's (``jcas60.range_window``, the table's); "rect": none.  The window is scaled so that a unit target
        still peaks at 1 on its own lag: what it costs shows in the floor."""
        self.s = s
        self.field = f = s.field if field is None else field
        self.osr = int(s.adc_osr.value)
        self.n_chips = int(s.sim["buffer_chips"])
        while self.n_chips < f.chips.size + f.zero_sidelobe_chips + 2 * 64:        # a longer field gets the next power of two
            self.n_chips *= 2
        self.n = self.n_chips * self.osr
        self.fs = self.osr * s.chip_rate_hz.value
        self.start = (self.n_chips - f.chips.size) // 2          # chip index of the field's first chip in the buffer
        need = f.chips.size + f.zero_sidelobe_chips + 2 * 64
        if self.n_chips < need:
            raise ValueError(f"buffer of {self.n_chips} chips is too short for the field, the longest delay and the pulse tails ({need})")
        freq = np.fft.fftfreq(self.n, d=1.0 / self.fs)
        self.freq = freq
        self.rrc = np.sqrt(rc_spectrum(freq / s.chip_rate_hz.value, s.rolloff.value))    # unit gain in the flat part
        x = np.zeros(self.n, dtype=complex)
        x[self.start * self.osr: (self.start + f.chips.size) * self.osr: self.osr] = f.chips
        # a chip of unit amplitude -> a pulse whose matched-filter output peaks at 1: the impulse train carries
        # ``osr`` in its spectrum per unit chip amplitude, the two root filters multiply to the raised cosine
        self.tx_f = np.fft.fft(x) * self.rrc * math.sqrt(self.osr)
        self.range_window = s.range_window if range_window is None else range_window
        if self.range_window == "rect":
            self.rx = self.rrc
        else:
            gain = range_window_gain(freq / s.chip_rate_hz.value, s.rolloff.value, self.range_window)
            self.rx = self.rrc * gain * (float((self.rrc ** 2).sum()) / float((self.rrc ** 2 * gain).sum()))
        self.tx_power = float(np.mean(np.abs(np.fft.ifft(self.tx_f)[self.start * self.osr:(self.start + f.chips.size) * self.osr]) ** 2))
        self.t = np.arange(self.n) / self.fs
        # the rate ahead of the ADC: the same arrays when it is the ADC's, the band-limited interpolation otherwise
        self.up = 1 if analog_osr is None else int(analog_osr) // self.osr
        if self.up < 1 or (analog_osr is not None and self.up * self.osr != int(analog_osr)):
            raise ValueError(f"analog_osr must be a multiple of the ADC's {self.osr} samples a chip")
        self.g_n, self.g_fs, self.g_freq, self.g_t, self.g_tx_f = self.n, self.fs, self.freq, self.t, self.tx_f
        if self.up > 1:
            self.g_n, self.g_fs = self.n * self.up, self.fs * self.up
            self.g_freq = np.fft.fftfreq(self.g_n, d=1.0 / self.g_fs)
            self.g_t = np.arange(self.g_n) / self.g_fs
            self._keep = np.r_[0: self.n // 2, self.g_n - self.n // 2: self.g_n]      # the ADC's band in the analogue spectrum
            self.g_tx_f = np.zeros(self.g_n, dtype=complex)
            self.g_tx_f[self._keep] = self.tx_f * self.up                              # the pulse is band-limited well inside it
        # correlation: lags -8 chips .. zero-sidelobe zone + 8 chips, in samples
        self.lag_lo = -8 * self.osr
        self.lags = np.arange(self.lag_lo, (f.zero_sidelobe_chips + 8) * self.osr + 1)
        self._norm = f.n_correlated
        # two ways to the same sums: gathering every window at every lag (the L-CEF: two windows), or one FFT against
        # a template that holds the references at their places (a long field: its gathers would be millions of samples)
        self._by_fft = self.lags.size * f.n_correlated > 1_000_000
        if self._by_fft:
            tmpl = np.zeros(self.n, dtype=complex)
            for w0, ref in f.windows:
                tmpl[(self.start + w0) * self.osr: (self.start + w0 + len(ref)) * self.osr: self.osr] = ref
            self._tmpl_f = np.conj(np.fft.fft(tmpl))
        else:
            self._idx = [((self.start + w0) * self.osr + np.arange(len(ref))[None, :] * self.osr + self.lags[:, None], np.conj(ref))
                         for w0, ref in f.windows]

    # ------------------------------------------------------------------ pieces
    def _phase_noise(self, rng: np.random.Generator) -> np.ndarray:
        """One realisation of the LO phase over the buffer [rad]: Gaussian with the front end's PSD, synthesised on a
        grid 16 buffers long so that offsets down to fs / (16 N) are in it, of which one buffer is cut."""
        m = 16 * self.n
        f = np.fft.rfftfreq(m, d=1.0 / self.fs)
        psd = 10.0 ** (self.s.fe.pn_dbchz(f) / 10.0)                # rad^2/Hz, two-sided: S_phi(f) = L(f)
        psd[0] = 0.0
        # a real phi whose two-sided PSD is S(f): E|rfft bin|^2 = S fs m, so that var(phi) = Int S df over both sides
        amp = np.sqrt(psd * self.fs * m)
        spec = amp * (rng.standard_normal(f.size) + 1j * rng.standard_normal(f.size)) / math.sqrt(2.0)
        phi = np.fft.irfft(spec, m)
        return phi[: self.n]

    def _quantise(self, x: np.ndarray, full_scale: float, enob: float) -> np.ndarray:
        step = 2.0 * full_scale / (2.0 ** enob)

        def q(v):
            return np.clip((np.floor(v / step) + 0.5) * step, -full_scale + step / 2, full_scale - step / 2)
        return q(x.real) + 1j * q(x.imag)

    @property
    def rounding_dbc(self) -> float:
        """Relative to a peak, the level under which a result is the arithmetic's own rounding and not a reading:
        every sample of the buffer the transforms run on off by one unit in the last place, all of them the same
        way.  What is left of an exact cancellation sits far under it and differs between FFT implementations, so
        it is reported as this bound."""
        return 2.0 * db(float(np.finfo(float).eps) * self.n)

    def unit_envelope(self, delay_s: float = 0.0) -> np.ndarray:
        """The transmitted field's envelope at unit mean power, one value per sample of the field: what a strong
        static path (the leakage) looks like to the receiver's compression, up to its level.  ``delay_s`` is that
        path's delay: at ``samples_per_chip`` = 2 the envelope is under-sampled (its square reaches 1.25 chip rates),
        so the average of anything non-linear in it depends on where in the chip the samples fall, and the closed
        form has to take them where the simulated receiver does."""
        k = self.osr * self.up
        seg = slice(self.start * k, (self.start + self.field.chips.size) * k)
        return np.abs(np.fft.ifft(self.g_tx_f * np.exp(-2j * np.pi * self.g_freq * delay_s))[seg]) / math.sqrt(self.tx_power)

    def correlate(self, y: np.ndarray) -> np.ndarray:
        """Matched filter, then the summed cyclic correlations at every lag."""
        zf = np.fft.fft(y) * self.rx
        if self._by_fft:                                           # sum_n z[n + lag] conj(t[n]) at every lag, the wanted ones picked out
            return np.fft.ifft(zf * self._tmpl_f)[self.lags % self.n] / self._norm
        z = np.fft.ifft(zf)
        return sum(z[idx] @ ref for idx, ref in self._idx) / self._norm

    def correlate_windows(self, y: np.ndarray, lags, advance_s: float = 0.0) -> np.ndarray:
        """Each correlation window's own sum at ``lags`` (samples), divided by its own length: (windows, lags).  Over
        windows of one length their mean is ``correlate``'s value at that lag.  What turns inside a packet -- a fast
        target's carrier -- shows as a phase from one window to the next, which the summed correlation only loses.

        ``advance_s``: read ``advance_s`` later than each lag (any fraction of a sample: the matched filter's output is
        band-limited, the shift is a phase ramp across its spectrum).  A receiver that takes a target to have moved
        that far since the middle of the frame reads this packet there, and its packets add on one lag again."""
        zf = np.fft.fft(y) * self.rx
        z = np.fft.ifft(zf * np.exp(2j * np.pi * self.freq * advance_s) if advance_s else zf)
        lags = np.asarray(lags, dtype=int)
        return np.array([z[(self.start + w0) * self.osr + np.arange(len(ref))[None, :] * self.osr + lags[:, None]] @ np.conj(ref) / len(ref)
                         for w0, ref in self.field.windows])

    def keystone(self, spectrum: np.ndarray, folds=(0,), rows=None, lags=None) -> np.ndarray:
        """(folds, rows, lags): the range-Doppler map with every Doppler row re-aligned by its own velocity -- from
        ``Frame.spectrum``, the packets' matched-filter outputs.

        A cell of fold k on the row of Doppler f stands for a path whose length grows at -lambda (f + k / T), T the
        packets' spacing (k counts whole turns of the carrier a packet: a velocity that many folds past the map's).
        For that cell every packet is read where such a path has moved to since the middle of the frame (a phase ramp
        across the packet's spectrum: any fraction of a sample), every correlation window is turned back by that
        Doppler at the window's own time (folded into the reference), and the packets are put through the map's own
        Doppler transform, of which that row is kept.  The five maps of five folds are then one longer velocity axis,
        each of its cells aligned by its own velocity (a keystone transform, with the fold as well).

        ``rows``: the (centred) Doppler rows wanted, default all; ``lags``: in samples, default the map's.  A row and a
        fold cost one transform of the buffer each."""
        s = self.s
        m = spectrum.shape[0]
        interval = s.interval_s.value
        rows = np.arange(m) if rows is None else np.asarray(rows, dtype=int)
        lags = self.lags if lags is None else np.asarray(lags, dtype=int)
        doppler = _rd.doppler_fft(np.eye(m, dtype=complex), s.doppler_window, 1)         # (rows, packets): the map's own transform
        band = np.flatnonzero(self.rx)                                                   # where the matched filter passes anything
        freq = self.freq[band]
        kept = spectrum[:, band]
        starts = np.array([w0 for w0, _ in self.field.windows], dtype=float)
        t_w = (starts - starts[0]) / s.chip_rate_hz.value                                # each window's time in the packet
        out = np.empty((len(folds), rows.size, lags.size), dtype=complex)
        for a, i in enumerate(rows):
            weighted = doppler[i][:, None] * kept                                        # the row's transform, packet by packet
            for h, k in enumerate(folds):
                f_cell = (i - m // 2) / (m * interval) + k / interval
                later = -s.wavelength_m * f_cell * interval / C0                         # how much later each next packet is read [s]
                step = np.exp(2j * np.pi * freq * later)
                acc = weighted[m - 1].copy()                                             # sum over the packets of weighted[p] step^p
                for p in range(m - 2, -1, -1):
                    acc *= step
                    acc += weighted[p]
                acc *= np.exp(2j * np.pi * freq * (later * -(m - 1) / 2.0))              # ... counted from the frame's middle
                tmpl = np.zeros(self.n, dtype=complex)
                for (w0, ref), tw in zip(self.field.windows, t_w):
                    tmpl[(self.start + w0) * self.osr: (self.start + w0 + len(ref)) * self.osr: self.osr] += (
                        np.asarray(ref) * (np.exp(2j * np.pi * f_cell * tw) / (len(ref) * len(self.field.windows))))
                full = np.zeros(self.n, dtype=complex)
                full[band] = acc * np.conj(np.fft.fft(tmpl))[band]
                out[h, a] = np.fft.ifft(full)[lags % self.n]
        return out

    # ------------------------------------------------------------------ one frame
    def frame(self, paths: list[Path], opt: Options | None = None, frame_index: int = 0) -> Frame:
        s, opt = self.s, opt or Options()
        m = int(opt.n_packets or s.n_packets.value)
        rng = np.random.default_rng([int(opt.seed), int(frame_index)])
        rng_n = rng if opt.noise_seed is None else np.random.default_rng([int(opt.noise_seed), int(frame_index)])
        lam = s.wavelength_m
        sigma = math.sqrt(undb(s.fe.noise_density_dbm_hz.value) * self.g_fs / 2.0)      # per quadrature, per sample
        if self.up > 1 and opt.lo is not None:
            raise NotImplementedError("the LO phase noise is synthesised at the ADC's rate only")
        scale = 1.0 / math.sqrt(self.tx_power)                                           # the field at unit mean power
        cir = np.empty((m, self.lags.size), dtype=complex)
        wins = None if opt.window_lags is None else np.empty((m, len(self.field.windows), len(opt.window_lags)), dtype=complex)
        walks = None
        if opt.window_walk_mps is not None:
            if wins is None:
                raise ValueError("window_walk_mps reads the windows at moved lags: it needs window_lags")
            walks = [float(r) for r in opt.window_walk_mps]
            wins = np.empty((len(walks),) + wins.shape, dtype=complex)
        t_mid = (m - 1) / 2.0 * s.interval_s.value
        spec = np.empty((m, self.n), dtype=complex) if opt.keep_spectrum else None
        full_scale = None
        errors = []
        seg = slice(self.start * self.osr, (self.start + self.field.chips.size) * self.osr)
        for k in range(m):
            t_k = k * s.interval_s.value
            tx_f = self.g_tx_f
            phi_tx = phi_rx = None
            if opt.lo is not None:
                phi_tx = self._phase_noise(rng)
                phi_rx = phi_tx if opt.lo == "shared" else self._phase_noise(rng)
                tx_f = np.fft.fft(np.fft.ifft(self.tx_f) * np.exp(1j * phi_tx))
            y = np.zeros(self.g_n, dtype=complex)
            for p in paths:
                tau = p.delay_s + p.path_rate_mps * t_k / C0
                fd = -p.path_rate_mps / lam                                             # receding: negative Doppler
                if p.path_accel_mps2:                                                   # a path whose rate changes over the frame
                    tau += p.path_accel_mps2 * t_k * t_k / (2.0 * C0)
                    fd -= p.path_accel_mps2 * t_k / lam
                wave = np.fft.ifft(tx_f * np.exp(-2j * np.pi * self.g_freq * tau))
                y += (math.sqrt(undb(p.power_dbm)) * scale * np.exp(-2j * np.pi * s.carrier_hz.value * tau)) * wave * np.exp(2j * np.pi * fd * self.g_t)
            cfo = opt.cfo_hz if opt.cfo_packets_hz is None else float(opt.cfo_packets_hz[k])
            if cfo:
                y *= np.exp(2j * np.pi * cfo * (self.g_t + t_k))
            if opt.random_packet_phase:
                y *= np.exp(2j * np.pi * rng.uniform())
            if phi_rx is not None:
                y *= np.exp(-1j * phi_rx)
            if opt.noise:
                y += sigma * (rng_n.standard_normal(self.g_n) + 1j * rng_n.standard_normal(self.g_n))
            if opt.rx_p1db_dbm is not None:                                            # the receiver's compression, on signal and noise alike
                y = _rapp(y, math.sqrt(undb(opt.rx_p1db_dbm)), s.rx_rapp_p.value)
            if self.up > 1:                                                            # the anti-alias filter and the ADC's sampling
                y = np.fft.ifft(np.fft.fft(y)[self._keep]) / self.up
            if opt.adc_enob is not None:
                if full_scale is None:                                                  # the AGC sets the range once, on the first packet's field
                    full_scale = math.sqrt(float(np.mean(np.abs(y[seg]) ** 2))) * 10.0 ** (s.adc_backoff_db.value / 20.0)
                if opt.adc_dither_lsb:
                    lsb = 2.0 * full_scale / 2.0 ** opt.adc_enob
                    y = y + opt.adc_dither_lsb * lsb * (rng_n.standard_normal(self.n) + 1j * rng_n.standard_normal(self.n))
                yq = self._quantise(y, full_scale, opt.adc_enob)
                errors.append(yq[seg] - y[seg])
                y = yq
            cir[k] = self.correlate(y)
            if spec is not None:
                spec[k] = np.fft.fft(y) * self.rx
            if walks is not None:
                for h, rate in enumerate(walks):
                    wins[h, k] = self.correlate_windows(y, opt.window_lags, rate * (t_k - t_mid) / C0)
            elif wins is not None:
                wins[k] = self.correlate_windows(y, opt.window_lags)
        if opt.reference_lag is not None:
            ref = cir[:, opt.reference_lag - self.lag_lo]
            cir = cir * np.exp(-1j * np.angle(ref))[:, None]
            if wins is not None:
                wins = wins * np.exp(-1j * np.angle(ref))[:, None, None]       # (packets, windows, lags) last: the rates' axis leads
            if spec is not None:
                spec = spec * np.exp(-1j * np.angle(ref))[:, None]
        out = Frame(cir=cir, lags_per_chip=self.osr, lag0=-self.lag_lo, windows=wins, spectrum=spec)
        moving = [p for p in paths if p.path_rate_mps]
        if moving and m > 1:
            out.mover_bin = self.doppler_bin(moving[0].path_rate_mps, m)
        if errors:
            # the quantiser's error over the field: the part that is the same in every packet (it follows the static
            # path's waveform when the thermal noise is too small to dither it) and the part that is not
            err = np.array(errors)
            total = float(np.mean(np.abs(err) ** 2))
            vary = float(np.mean(np.abs(err - err.mean(axis=0)) ** 2)) * m / max(m - 1, 1)     # the mean is taken off the same m packets
            out.quant = {"total_mw": total, "varying_mw": vary, "repeating_share": max(0.0, 1.0 - vary / total),
                         "noise_lsb": sigma / (2.0 * full_scale / 2.0 ** opt.adc_enob)}
        out.rd = _rd.doppler_fft(cir, s.doppler_window, 1)
        return out

    # ------------------------------------------------------------------ reading a map
    def doppler_bin(self, path_rate_mps: float, m: int | None = None) -> float:
        """The centred Doppler bin (fractional) of a path whose length grows at ``path_rate_mps``: receding is under the
        middle bin.  Not folded: a rate past the unambiguous one gives a bin outside the map."""
        m = int(m or self.s.n_packets.value)
        return m // 2 - path_rate_mps / self.s.wavelength_m * m * self.s.interval_s.value

    def velocity_axis(self, g: Geometry, m: int | None = None) -> np.ndarray:
        """Velocity of each (centred) Doppler bin, receding positive (bistatic: along the bisector)."""
        m = int(m or self.s.n_packets.value)
        fd = np.fft.fftshift(np.fft.fftfreq(m, d=self.s.interval_s.value))
        return -fd * self.s.wavelength_m / (2.0 * g.cos_half_beta)

    def range_axis(self, g: Geometry) -> np.ndarray:
        """Range of each lag: monostatic c tau / 2; bistatic the target's distance from both devices (equal legs) at
        that excess delay."""
        tau = self.lags / self.fs
        return C0 * tau / 2.0 if g.kind == "monostatic" else (C0 * tau + g.baseline_m) / 2.0

    def read(self, fr: Frame, near_lag: int, strong_lags: tuple = ()) -> dict:
        """The peak near ``near_lag`` (samples) and the noise floor away from it.  The floor is read like fmcw_radar's
        time engine reads its own: the mean cell power away from the peak (``rd.noise_floor``).  With static paths at
        ``strong_lags`` (leakage, direct path) the map has a ridge along zero Doppler -- the pulse's skirt, which no
        sequence cancels -- and a spot at their lags; those rows and lags are left out of the floor, and the ridge's
        level at the peak's lag is returned on its own (``ridge_mw``)."""
        s = self.s
        p = fr.power
        m = p.shape[0]
        j0 = near_lag - self.lag_lo
        ex_d, ex_r = int(s.sim["exclude_doppler_bins"]), int(s.sim["exclude_range_lags"]) * self.osr
        rows, cols, search = np.ones(m, dtype=bool), np.ones(p.shape[1], dtype=bool), np.ones(m, dtype=bool)
        if strong_lags:
            off = np.abs(np.arange(m) - m // 2)                            # Doppler bins from zero (the map is centred)
            rows[off <= ex_d] = False                                      # the floor is read well away from the ridge ...
            search[off <= int(s.sim["ridge_doppler_bins"])] = False        # ... the peak only off the window's main lobe around it:
            # a slow target a few bins out is still a peak (row B's sits at 5.2 bins)
            if fr.mover_bin is not None and abs(fr.mover_bin - m // 2) <= int(s.sim["ridge_doppler_bins"]):
                # ... unless the target is itself inside that main lobe (the bistatic rows on the entry's exchange: the
                # packets follow at 28.8 us and 2 m/s is 1.3 bins from zero).  Doppler cannot tell it from the ridge
                # there; the peak is then looked for within one bin of where the path's rate puts it, and what the
                # static path leaves at the target's delay is read on its own (``table.row_ay``)
                search = np.abs(np.arange(m) - fr.mover_bin) <= 1.0
        win = np.where(search[:, None], p[:, j0 - 2 * self.osr: j0 + 2 * self.osr + 1], 0.0)
        i, dj = np.unravel_index(int(np.argmax(win)), win.shape)
        j = j0 - 2 * self.osr + int(dj)
        for lag in strong_lags:
            cols[max(0, lag - self.lag_lo - ex_r): lag - self.lag_lo + ex_r + 1] = False
        # the floor only where every correlation window lies inside the transmitted field, the pulse's tails included:
        # past the clean zone the windows slide off its end, and what the receiver does there (a limiter no longer held
        # down by the static path, a quantiser with nothing to quantise) is not what it does to the echo
        cols[self.lags > (self.field.zero_sidelobe_chips - int(s.sim["exclude_range_lags"])) * self.osr] = False
        r_idx, c_idx = np.flatnonzero(rows), np.flatnonzero(cols)
        sub = p[np.ix_(r_idx, c_idx)]
        floor = _rd.noise_floor(sub, (int(np.argmin(np.abs(r_idx - i))), int(np.searchsorted(c_idx, j))), (ex_d, ex_r))
        # the target's own Doppler row away from its peak (range sidelobes: what a gain that follows the strong path's
        # envelope scatters the echo into) and the mirrored Doppler at the target's lag (a limiter's image)
        far = cols & (np.abs(np.arange(p.shape[1]) - j) > ex_r)
        mirror = (m - i) % m if m % 2 == 0 else m - 1 - i
        return {"peak_mw": float(p[i, j]), "floor_mw": floor, "snr_db": 10.0 * math.log10(p[i, j] / floor),
                "doppler_index": int(i), "lag": int(j + self.lag_lo), "ridge_mw": float(p[m // 2, j]),
                "row_sidelobe_mw": float(p[i, far].max()), "image_mw": float(p[mirror, j])}

    def cfar(self, fr: Frame, pfa: float) -> np.ndarray:
        """fmcw_radar's CA-CFAR on the map's chip-spaced lags (independent cells)."""
        p = fr.power[:, (-self.lag_lo) % self.osr:: self.osr]
        _, det = _cfar.ca_cfar_2d(p, int(self.s.sim["cfar_guard"]), int(self.s.sim["cfar_train"]), pfa)
        return det
