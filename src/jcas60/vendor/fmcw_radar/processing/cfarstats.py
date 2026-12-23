# Vendored from fmcw_radar@d6ac375d932f42b7ea3ef9d69bb1b3675a71b262: src/fmcw_radar/processing/cfarstats.py
# Adapted-copy policy: see src/jcas60/vendor/__init__.py
"""What the windows and the zero-padding do to a CA-CFAR's statistics.

``cfar.threshold_factor`` assumes ``n`` independent exponential training
cells that are independent of the cell under test.  A range-Doppler map is
neither: a window makes neighbouring bins correlated and zero-padding
interpolates between them, so the cells are samples of a smooth field.  For
white noise through a window ``w`` and a pad factor ``p`` the complex
correlation between cells ``k`` padded bins apart is the spectrum of
``w^2``,

    R(k) = sum_n w_n^2 exp(-j 2 pi k n / (N p)) / sum_n w_n^2,

the powers' correlation is ``|R|^2``, and the two axes multiply.  Three
numbers follow, each a closed form checked against a Monte Carlo of the
CFAR itself (``tests/test_cfarstats.py``, example 06):

* **the training set's effective size** ``N_eff = N^2 / sum_ij rho_ij``:
  the mean of N correlated exponentials fluctuates like the mean of
  ``N_eff`` independent ones (a Gamma of that shape), so the threshold is
  noisier than designed and, alone, this *raises* the false-alarm rate;
* **the cell under test's correlation with its training cells**, mean
  ``c``: the guard is counted in padded cells, so with a x4 pad a guard of
  2 is half a bin and the nearest training cells sit on the test cell's
  own main lobe.  A noise peak lifts its own threshold: given the test
  cell's power X the training mean is ``c X + (1 - c) G``, the test
  ``X > alpha (c X + (1 - c) G)`` is ``X > alpha' G`` with
  ``alpha' = alpha (1 - c) / (1 - alpha c)``, and this *lowers* the rate;
* together, to first order, ``Pfa = (1 + alpha' / N_eff)^(-N_eff)`` per
  cell.  That form is the explanation, not the number: it breaks when
  ``alpha c`` nears 1 (a guard deep inside the main lobe on both axes).

The number is exact.  The test ``X > alpha mean(Y)`` asks whether the
Hermitian form ``Q = |x|^2 - (alpha / N) sum |y_i|^2`` of the jointly
Gaussian cells ``z = (x, y_1 .. y_N)`` is positive.  With ``Sigma`` their
covariance (the correlations above) and ``A = diag(1, -alpha / N, ...)``,
``Q`` is distributed as ``sum_k lambda_k E_k`` over the eigenvalues of
``Sigma^(1/2) A Sigma^(1/2)`` with independent unit exponentials ``E_k``;
exactly one eigenvalue is positive (the inertia of ``A``), so

    Pfa = P(lambda_+ E_0 > sum |lambda_j| E_j) = prod_j 1 / (1 + |lambda_j| / lambda_+).

For independent cells this is the textbook ``(1 + alpha / N)^(-N)``.

A map summed over ``K`` independent looks (the MIMO cube's virtual
channels, each with the same correlation) repeats every eigenvalue ``K``
times: the moment generating function of ``Q`` is ``prod (1 - s
lambda_k)^(-K)`` with a single positive pole of order ``K``, and the tail
is its residue,

    Pfa = (-1)^(K+1) / (K-1)!  d^(K-1)/du^(K-1) [ u^-1 prod_j (1 + u |lambda_j| / lambda_+)^(-K) ] at u = 1,

which for independent cells is the Beta(K, K N) tail ``threshold_factor``
inverts.

Detection.  The same Hermitian form with a mean.  A steady echo -- a
target, its skirt, other targets' skirts -- puts a complex field ``m`` on
the cells; ``z = m + noise`` and, in the basis that diagonalises the form,

    Q = lambda_+ |e_0 + b_0|^2  -  sum_j |lambda_j| |e_j + b_j|^2,     b = U^H Sigma^(-1/2) m,

with independent unit complex Gaussians ``e_k``: a non-central chi-square
for the one positive direction against a weighted sum ``T`` of non-central
chi-squares for the rest.  Nothing is approximated up to here
(``CfarForm.pd_by_inversion`` integrates ``Q``'s characteristic function
and is the reference).  The figure the library quotes takes ``T`` as a
shifted Gamma with ``T``'s own first three cumulants and integrates the
non-central chi-square over it (``CfarForm.pd``).  Against the inversion,
from Pd 0.4 up: 1e-5 on the default map (Hann x Hann, 64 chirps, range
padded x4), 3e-4 on 8 chirps, 2e-3 on 4.  Three moments say less of the
threshold's far tail, which is what the false-alarm end reads: 0.9 % low
there on the default map, 12 % on 8 chirps, a factor of four on 4 chirps or
with both axes padded (``alpha c`` above 1: a few directions carry the
threshold) -- ``pfa_cell`` is the number at that end, and a weak spur's
detection probability carries that error (``tests/test_cfarstats.py``).  ``T`` needs four numbers of the field --
``|b_0|^2`` and ``sum_j |lambda_j|^p |b_j|^2`` for p = 1, 2, 3
(``CfarForm.coords``) -- so a phase average costs what it did.

Until 0.2.44 this was done to first order: the training mean taken as
``c_w S + c |n|^2 + (1 - c) G`` -- the target's leak, the test cell's own
noise, and a Gamma for the rest.  That adds the leak and the noise as
powers.  They add as amplitudes: the noise in a training cell that is
correlated with the test cell's noise beats against the target's leak
there, ``2 Re(conj(a_i) r_i n)``, and it does so in step with the beat in
the test cell itself.  When the noise pulls the test cell down it pulls the
threshold down with it, so the dropped term always helped: 0.900 where the
default map gives 0.921 (12.26 dB; a Monte Carlo of the map 0.9205 +-
0.0035), "Pd 0.9 needs" 12.24 dB where it is 12.03.  A deterministic spur
-- a TDC ghost target -- is such a target and its detection probability is
what it adds to a frame's false alarms.

The count of false-alarm cells in a frame is ``cells x Pfa`` whatever the
correlation (an expectation); what the correlation changes is how they
come -- in clumps the size of a resolution cell -- and how many
independent looks a frame is: ``cells / (L_r L_d)`` with the correlation
length ``L = sum_k |R(k)|^2`` padded cells per axis (the pad factor times
1.94 for a Hann window, times 1 for a rectangular one).
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np
from scipy.signal import correlate2d
from scipy.integrate import quad
from scipy.special import gammaln
from scipy.stats import beta as _beta
from scipy.stats import chi2 as _chi2
from .detection import ncx2_sf as _ncx2_sf

from .cfar import cfar_window, threshold_factor
from .windows import range_window, window

if TYPE_CHECKING:                       # cfar_statistics(cfg)'s annotation only: nothing of the config layer is imported at
    from ..config.schema import RadarConfig     # load time, so the file can be vendored as it is (0.2.34, fmcw_radar#44)


def cell_correlation(w: np.ndarray, pad: int, lags) -> np.ndarray:
    """Complex correlation coefficient of white noise between two cells of
    a ``pad``-times zero-padded FFT under window ``w``, ``lags`` padded bins
    apart: the normalised spectrum of ``w^2`` (circular in ``n pad``)."""
    w2 = np.asarray(w, dtype=float) ** 2
    n = w2.size
    lags = np.atleast_1d(np.asarray(lags, dtype=float))
    ph = np.exp(-2j * np.pi * lags[:, None] * np.arange(n)[None, :] / (n * pad))
    return (ph @ w2) / w2.sum()


def tone_response(w: np.ndarray, pad: int, lags) -> np.ndarray:
    """The windowed, padded FFT's response to a tone sitting on a cell, read
    ``lags`` padded bins away, relative to the cell itself: the normalised
    spectrum of ``w`` (the deterministic counterpart of ``cell_correlation``)."""
    w = np.asarray(w, dtype=float)
    n = w.size
    lags = np.atleast_1d(np.asarray(lags, dtype=float))
    ph = np.exp(-2j * np.pi * lags[:, None] * np.arange(n)[None, :] / (n * pad))
    return (ph @ w) / w.sum()


def cfar_pd(snr_db, stats: dict) -> np.ndarray:
    """Detection probability of a steady target standing on a cell, under the
    CA-CFAR that ``stats`` (``cfar_statistics_2d``) describes.  ``snr_db`` is
    the SNR in the cell of one look; on a K-look map every look carries it.

    ``CfarForm.pd`` of the field a tone on the cell lays on its training
    cells (``tone_response``), whose four numbers ``stats`` carries
    (``form_tone_*``).  At no signal it is ``pfa_cell`` only as well as three
    moments give the threshold's far tail (the module docstring: 0.9 % low on
    the default map, more on short frames)."""
    k = int(stats["n_looks"])
    snr = 10.0 ** (np.atleast_1d(np.asarray(snr_db, dtype=float)) / 10.0)
    tone = np.array([stats["form_tone_cell"], stats["form_tone_k1"], stats["form_tone_k2"], stats["form_tone_k3"]])
    return _pd_form(stats["form_positive"], (stats["form_threshold_k1"], stats["form_threshold_k2"], stats["form_threshold_k3"]),
                    k, k * snr[:, None] * tone[None, :])


_GL_X, _GL_W = np.polynomial.legendre.leggauss(64)       # against 600 nodes: 3e-13 at worst (4 chirps; 48 nodes 2e-9)
_GL_X, _GL_W = 0.5 * (_GL_X + 1.0), 0.5 * _GL_W                          # on [0, 1]
_WH_SPAN = 9.0                          # standard deviations of the Gamma's cube root the quadrature covers each way


def _pd_form(lam_pos: float, kn, k: int, coords) -> np.ndarray:
    """P(lambda_+ X > T): ``X`` a non-central chi-square of ``2 k`` degrees (as a sum of ``k`` squared complex
    moduli) and non-centrality ``coords[..., 0]``; ``T`` with cumulants ``k kn[0] + c1``, ``k kn[1] + 2 c2``,
    ``2 (k kn[2] + 3 c3)`` taken as a shifted Gamma.  The Gamma is integrated in its cube root, which is nearly
    normal (Wilson-Hilferty): one fixed Gauss-Legendre rule for every shape."""
    c = np.asarray(coords, dtype=float)
    k1 = k * kn[0] + c[..., 1]
    k2 = k * kn[1] + 2.0 * c[..., 2]
    k3 = 2.0 * (k * kn[2] + 3.0 * c[..., 3])
    theta = k3 / (2.0 * k2)
    shape = k2 / theta ** 2
    t0 = k1 - shape * theta
    mid, half = 1.0 - 1.0 / (9.0 * shape), _WH_SPAN / (3.0 * np.sqrt(shape))
    lo = np.maximum(mid - half, 0.0)
    span = mid + half - lo
    u = lo[..., None] + span[..., None] * _GL_X
    g = shape[..., None] * u ** 3
    w = np.exp((shape[..., None] - 1.0) * np.log(g) - g - gammaln(shape)[..., None]) * 3.0 * shape[..., None] * u ** 2 * _GL_W
    x = 2.0 * np.maximum(t0[..., None] + theta[..., None] * g, 0.0) / lam_pos
    sf = np.clip(_ncx2_sf_where_open(x, 2 * k, np.broadcast_to(np.maximum(2.0 * c[..., 0], 1e-12)[..., None], x.shape)), 0.0, 1.0)
    # the weights sum to 1 only to the last place: divide the part over the threshold by the two parts' sum, so that
    # a target every node sees over it has probability exactly 1 (and one no node sees, exactly 0) on every machine
    over, under = np.sum(w * sf, axis=-1), np.sum(w * (1.0 - sf), axis=-1)
    return over / (over + under)


class CfarForm:
    """The CA-CFAR's test ``X > alpha mean(Y)`` on the cell under test and its training cells, diagonalised (the
    module docstring's ``Q``): what a steady field on those cells does to the detection probability.

    ``project(field)``: ``|b_k|^2`` of a complex field over the cells -- the cell under test first, then the
    training cells in ``np.nonzero(mask)`` order -- in units of one cell's noise amplitude; the positive direction
    first.  ``coords``: the four numbers of it ``pd`` needs.  Both take any leading shape (phase sets)."""

    def __init__(self, lam_pos: float, lam_neg: np.ndarray, proj: np.ndarray, back: np.ndarray, n_looks: int, alpha: float):
        self.lam_pos, self.lam_neg, self.n_looks, self.alpha = float(lam_pos), lam_neg, int(n_looks), float(alpha)
        self._proj, self._back = proj, back
        self.threshold_sums = tuple(float(np.sum(lam_neg ** p)) for p in (1, 2, 3))
        self._weights = np.stack([lam_neg, lam_neg ** 2, lam_neg ** 3], axis=1)

    @property
    def rank(self) -> int:
        """Independent directions the noise has on these cells (a padded map's cells are fewer than they look)."""
        return int(self._proj.shape[0])

    def project(self, field) -> np.ndarray:
        return np.abs(np.asarray(field) @ self._proj.T) ** 2

    def coords(self, field) -> np.ndarray:
        b2 = self.project(field)
        return np.concatenate([b2[..., :1], b2[..., 1:] @ self._weights], axis=-1)

    def outside(self, field) -> float:
        """The part of ``field`` the noise cannot make, over its norm.  A windowed, padded map's cells hold fewer
        independent directions than there are cells, and anything a frame can put on them lies in those; a field
        that does not (not this map's windows or padding) has no detection probability here."""
        f = np.asarray(field, dtype=complex)
        return float(np.linalg.norm(f - (f @ self._proj.T) @ self._back.T) / np.linalg.norm(f))

    def pd(self, coords) -> np.ndarray:
        """Detection probability for ``coords`` summed over the looks (one look: ``coords(field)``; ``K`` looks
        carrying the same field: ``K`` times it).  One probability per leading element."""
        return _pd_form(self.lam_pos, self.threshold_sums, self.n_looks, coords)

    def pd_by_inversion(self, b2) -> float:
        """The same probability with nothing approximated: ``1/2 + (1/pi) int_0^inf Im(phi(w)) / w dw`` over the
        characteristic function of ``Q`` (Gil-Pelaez), ``b2 = project(field)`` summed over the looks.  A numerical
        integral a point -- the reference ``pd`` is held to, not a road for a phase average."""
        b2 = np.asarray(b2, dtype=float)
        lam = np.concatenate([[self.lam_pos], -self.lam_neg])
        k = self.n_looks

        def integrand(w: float) -> float:
            z = 1.0 - 1j * w * lam
            return float(np.exp(-k * np.sum(np.log(z)) + np.sum(1j * w * lam * b2 / z)).imag) / w

        val, _ = quad(integrand, 0.0, np.inf, limit=4000, epsabs=1e-11, epsrel=1e-11)
        return 0.5 + val / math.pi


def _cells_form(sigma: np.ndarray, alpha: float, n_looks: int) -> CfarForm:
    """``CfarForm`` of cells with complex covariance ``sigma`` (the cell under test first, unit diagonal)."""
    n = sigma.shape[0] - 1
    ev, vec = np.linalg.eigh(sigma)
    keep = ev > 1e-10 * ev[-1]                                             # the directions the noise has
    root = vec[:, keep] * np.sqrt(ev[keep])[None, :]                       # Sigma = root root^H
    a = np.full(n + 1, -alpha / n)
    a[0] = 1.0
    lam, u = np.linalg.eigh(root.conj().T @ (a[:, None] * root))
    order = np.argsort(-lam)                                               # the one positive eigenvalue first
    lam, u = lam[order], u[:, order]
    proj = u.conj().T @ (vec[:, keep] / np.sqrt(ev[keep])[None, :]).conj().T     # b = U^H root^+ m
    return CfarForm(lam[0], np.maximum(-lam[1:], 0.0), proj, root @ u, n_looks, alpha)


def _cells_covariance(mask: np.ndarray, r_d: np.ndarray, r_r: np.ndarray) -> np.ndarray:
    """Complex noise covariance of the cell under test and the training cells of ``mask`` (in ``np.nonzero``
    order); ``r_d``, ``r_r`` the two axes' correlations at lags ``-2 h .. 2 h``."""
    h0, h1 = mask.shape[0] // 2, mask.shape[1] // 2
    dd, rr = np.nonzero(mask)
    dd = np.concatenate([[0], dd - h0])                                    # lags from the test cell
    rr = np.concatenate([[0], rr - h1])
    return r_d[(dd[:, None] - dd[None, :]) + 2 * h0] * r_r[(rr[:, None] - rr[None, :]) + 2 * h1]


def cfar_form_2d(w_doppler: np.ndarray, pad_doppler: int, w_range: np.ndarray, pad_range: int,
                 guard: int, train: int, pfa: float, n_looks: int = 1) -> CfarForm:
    """``CfarForm`` of the 2-D CA-CFAR on a windowed, padded map (the arguments of ``cfar_statistics_2d``)."""
    shape = (w_doppler.size * pad_doppler, w_range.size * pad_range)
    mask = training_mask(guard, train, shape)
    h0, h1 = mask.shape[0] // 2, mask.shape[1] // 2
    sigma = _cells_covariance(mask, cell_correlation(w_doppler, pad_doppler, np.arange(-2 * h0, 2 * h0 + 1)),
                              cell_correlation(w_range, pad_range, np.arange(-2 * h1, 2 * h1 + 1)))
    return _cells_form(sigma, threshold_factor(int(mask.sum()), pfa, int(n_looks)), int(n_looks))


def cfar_form(cfg: RadarConfig) -> CfarForm:
    """``cfar_form_2d`` for the config's map (the arguments ``cfar_statistics`` passes)."""
    p = cfg.processing
    return cfar_form_2d(window(p.window_doppler, cfg.chirp.n_chirps // cfg.mimo.n_tx), p.doppler_pad,
                        range_window(p.window_range, cfg.n_samples, cfg.n_blank), p.range_pad,
                        p.cfar_guard, p.cfar_train, p.cfar_pfa, cfg.mimo.n_virtual)


def _ncx2_sf_where_open(x: np.ndarray, df: int, nc: np.ndarray) -> np.ndarray:
    """``ncx2_sf`` evaluated only where it is not 0 or 1 to 1e-16.  A non-central chi-square is ``|a + n|^2`` with
    ``|a|^2 = nc`` and ``|n|^2`` a chi-square of ``df``, so ``|sqrt(x) - sqrt(nc)| <= |n|``: beyond the radius ``r``
    that ``|n|`` exceeds once in 1e16, the survival function is 1 (below) or 0 (above) to that.  At 40 dB of SNR
    nearly every point of a phase average is out there, and the series costs the square root of ``nc`` a point."""
    x, nc = np.broadcast_arrays(np.asarray(x, dtype=float), np.asarray(nc, dtype=float))
    r = math.sqrt(float(_chi2.isf(1e-16, df)))
    rx, rn = np.sqrt(np.maximum(x, 0.0)), np.sqrt(nc)
    out = np.where(rx <= rn - r, 1.0, 0.0)
    open_ = np.abs(rx - rn) < r
    if np.any(open_):
        out[open_] = _ncx2_sf(x[open_], df, nc[open_])
    return out


def cfar_snr_for_pd(pd: float, stats: dict) -> float:
    """The per-look cell SNR [dB] at which ``cfar_pd`` reaches ``pd`` (inf if
    the target's own leak into its training cells keeps it from getting there)."""
    lo, hi = -20.0, 80.0
    if float(cfar_pd(hi, stats)[0]) < pd:
        return float("inf")
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if float(cfar_pd(mid, stats)[0]) < pd:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def correlation_length(w: np.ndarray, pad: int) -> float:
    """``sum_k |R(k)|^2`` over every padded lag: how many padded cells one
    independent look spans along this axis (``pad N sum w^4 / (sum w^2)^2``)."""
    w2 = np.asarray(w, dtype=float) ** 2
    return float(pad * w2.size * np.sum(w2 ** 2) / np.sum(w2) ** 2)


def training_mask(guard: int, train: int, shape: tuple[int, int] | None = None) -> np.ndarray:
    """The 2-D CA-CFAR's training cells around the cell under test (centre):
    the window of half-width ``guard + train`` minus the guard block, each
    clipped to a map of ``shape`` the way ``ca_cfar_2d`` clips it."""
    if shape is None:
        (h0, g0), (h1, g1) = (guard + train, guard), (guard + train, guard)
    else:
        (h0, g0), (h1, g1) = cfar_window(shape, guard, train)
    m = np.ones((2 * h0 + 1, 2 * h1 + 1), dtype=bool)
    m[h0 - g0:h0 + g0 + 1, h1 - g1:h1 + g1 + 1] = False
    return m


def _tail_of_form(lam: np.ndarray, n_looks: int) -> float:
    """P(sum_k lambda_k G_k > 0) for independent Gamma(n_looks) ``G_k`` and
    eigenvalues with exactly one positive entry: the residue at its pole."""
    lam_pos = float(lam.max())
    if lam_pos <= 0.0:
        return 0.0
    mu = -lam[lam < 0.0] / lam_pos
    k = int(n_looks)
    if k == 1:
        return float(np.exp(-np.sum(np.log1p(mu))))
    # F(u) = exp(g(u)), g = -ln u - K sum ln(1 + u mu); derivatives of g at u = 1 in closed form,
    # those of F by Leibniz: F^(n+1) = sum_i C(n, i) g^(i+1) F^(n-i).  Everything is scaled by F(1).
    r = mu / (1.0 + mu)
    gd = [0.0] + [(-1.0) ** n * math.factorial(n - 1) * (1.0 + k * float(np.sum(r ** n))) for n in range(1, k)]
    f = [1.0]
    for n in range(k - 1):
        f.append(sum(math.comb(n, i) * gd[i + 1] * f[n - i] for i in range(n + 1)))
    log_f1 = -k * float(np.sum(np.log1p(mu)))
    return float((-1.0) ** (k + 1) * f[k - 1] / math.factorial(k - 1) * math.exp(log_f1))


def cfar_statistics_2d(w_doppler: np.ndarray, pad_doppler: int, w_range: np.ndarray, pad_range: int,
                       guard: int, train: int, pfa: float, n_looks: int = 1) -> dict:
    """Effective training size, test-cell correlation and the per-cell
    false-alarm probability a 2-D CA-CFAR really has on a windowed, padded
    map of white noise (axis 0 Doppler, axis 1 range), each cell the sum of
    ``n_looks`` independent looks."""
    shape = (w_doppler.size * pad_doppler, w_range.size * pad_range)
    mask = training_mask(guard, train, shape)
    h0, h1 = mask.shape[0] // 2, mask.shape[1] // 2
    n = int(mask.sum())
    lag0 = np.arange(-2 * h0, 2 * h0 + 1)
    lag1 = np.arange(-2 * h1, 2 * h1 + 1)
    r_d = cell_correlation(w_doppler, pad_doppler, lag0)                   # complex, indexed by lag + 2 h
    r_r = cell_correlation(w_range, pad_range, lag1)
    rho = (np.abs(r_d) ** 2)[:, None] * (np.abs(r_r) ** 2)[None, :]        # power correlation at every 2-D lag
    pairs = correlate2d(mask.astype(float), mask.astype(float), mode="full")   # training-cell pairs at every lag
    n_eff = n * n / float(np.sum(pairs * rho))
    c = float(np.sum(rho[h0:3 * h0 + 1, h1:3 * h1 + 1][mask]) / n)         # lags from the centre out to +-h
    tone = (np.abs(tone_response(w_doppler, pad_doppler, lag0[h0:3 * h0 + 1])) ** 2)[:, None] \
        * (np.abs(tone_response(w_range, pad_range, lag1[h1:3 * h1 + 1])) ** 2)[None, :]
    c_w = float(np.sum(tone[mask]) / n)                                    # a tone in the test cell, seen by its training cells
    k = int(n_looks)
    alpha = threshold_factor(n, pfa, k)
    out = {"n_train": n, "n_train_eff": n_eff, "cut_correlation": c, "tone_leak": c_w, "threshold_factor": alpha, "n_looks": k,
           "window_half_doppler": h0, "window_half_range": h1,
           "correlation_length_range": correlation_length(w_range, pad_range),
           "correlation_length_doppler": correlation_length(w_doppler, pad_doppler)}

    def independent(factor: float, cells: float) -> float:
        """Pfa of K-look cells under ``factor`` over the mean of ``cells`` independent ones."""
        if k == 1:
            return float((1.0 + factor / cells) ** (-cells))
        t = factor / cells
        return float(_beta.sf(t / (1.0 + t), k, k * cells))

    # the first-order closed form and each effect alone, for the attribution
    out["pfa_training_only"] = independent(alpha, n_eff)
    if alpha * c < 1.0:
        a_eff = alpha * (1.0 - c) / (1.0 - alpha * c)
        out.update({"threshold_factor_effective": a_eff, "pfa_first_order": independent(a_eff, n_eff),
                    "pfa_cut_only": independent(a_eff, n)})
    else:
        out.update({"threshold_factor_effective": float("inf"), "pfa_first_order": 0.0, "pfa_cut_only": 0.0})
    if k > 1:
        # what the exponential (single-look) factor would do on this map, and what it costs in threshold
        a1 = threshold_factor(n, pfa, 1)
        out["pfa_with_single_look_factor"] = independent(a1, n)
        out["single_look_factor_penalty_db"] = 10.0 * math.log10(a1 / alpha)
    # the exact value: the sign of a Hermitian form in the jointly Gaussian cells (test cell first)
    sigma = _cells_covariance(mask, r_d, r_r)
    a = np.full(n + 1, -alpha / n)
    a[0] = 1.0
    ev, vec = np.linalg.eigh(sigma)
    root = vec * np.sqrt(np.maximum(ev, 0.0))[None, :]                     # Sigma = root root^H
    lam = np.linalg.eigvalsh(root.conj().T @ (a[:, None] * root))
    out["pfa_cell"] = _tail_of_form(lam, k)
    # detection: the same form with a mean (CfarForm), and the four numbers of a tone standing on the cell
    form = _cells_form(sigma, alpha, k)
    field = np.concatenate([[1.0 + 0.0j], (tone_response(w_doppler, pad_doppler, lag0[h0:3 * h0 + 1])[:, None]
                                           * tone_response(w_range, pad_range, lag1[h1:3 * h1 + 1])[None, :])[mask]])
    t = form.coords(field)
    out.update({"form_rank": form.rank, "form_positive": form.lam_pos,
                "form_threshold_k1": form.threshold_sums[0], "form_threshold_k2": form.threshold_sums[1],
                "form_threshold_k3": form.threshold_sums[2],
                "form_tone_cell": float(t[0]), "form_tone_k1": float(t[1]), "form_tone_k2": float(t[2]), "form_tone_k3": float(t[3])})
    return out


def cfar_statistics(cfg: RadarConfig) -> dict:
    """``cfar_statistics_2d`` for the config's map (one TX's chirps along
    Doppler), plus the frame: cells inside the IF band on the positive-beat
    half, how many independent looks they are, and the false-alarm cells a
    noise-only frame should show."""
    p = cfg.processing
    m = cfg.chirp.n_chirps // cfg.mimo.n_tx
    n = cfg.n_samples
    out = cfar_statistics_2d(window(p.window_doppler, m), p.doppler_pad, range_window(p.window_range, n, cfg.n_blank), p.range_pad,
                             p.cfar_guard, p.cfar_train, p.cfar_pfa, cfg.mimo.n_virtual)
    n_if = int(cfg.rx.if_bw_hz * cfg.chirp.duration_s * p.range_pad)       # padded range cells inside the IF band, one sign
    cells = m * p.doppler_pad * min(n_if, n * p.range_pad // 2)
    looks = cells / (out["correlation_length_range"] * out["correlation_length_doppler"])
    out.update({"pfa_design": p.cfar_pfa, "cells_in_band": cells, "independent_looks": looks,
                "false_alarm_cells_per_frame": cells * out["pfa_cell"],
                "guard_bins_range": p.cfar_guard / p.range_pad, "guard_bins_doppler": p.cfar_guard / p.doppler_pad})
    return out


def noise_map(w_doppler: np.ndarray, pad_doppler: int, w_range: np.ndarray, pad_range: int, rng: np.random.Generator,
              n_looks: int = 1) -> np.ndarray:
    """One noise-only power map (white complex noise through the two
    windowed, padded FFTs, summed over ``n_looks`` independent looks): what
    the Monte Carlo checks run the CFAR on."""
    m, n = w_doppler.size, w_range.size
    out = 0.0
    for _ in range(n_looks):
        x = (rng.standard_normal((m, n)) + 1j * rng.standard_normal((m, n))) / math.sqrt(2.0)
        y = np.fft.fft(x * w_range[None, :], n * pad_range, axis=1)
        y = np.fft.fft(y * w_doppler[:, None], m * pad_doppler, axis=0)
        out = out + np.abs(y) ** 2
    return out


def count_clusters(det: np.ndarray) -> int:
    """Connected groups of detections (8-neighbour, circular on both axes)."""
    from scipy.ndimage import label

    lab, k = label(det, structure=np.ones((3, 3), dtype=int))
    if k == 0:
        return 0
    # merge across the wrap: union the labels that touch on opposite edges
    parent = list(range(k + 1))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for a, b in ((lab[0, :], lab[-1, :]), (lab[:, 0], lab[:, -1])):
        for d in (-1, 0, 1):
            bb = np.roll(b, d)
            for u, v in zip(a[(a > 0) & (bb > 0)], bb[(a > 0) & (bb > 0)]):
                parent[find(int(u))] = find(int(v))
    return len({find(i) for i in range(1, k + 1)})


__all__ = ["cell_correlation", "tone_response", "correlation_length", "training_mask", "cfar_statistics_2d", "cfar_statistics",
           "CfarForm", "cfar_form_2d", "cfar_form", "cfar_pd", "cfar_snr_for_pd", "noise_map", "count_clusters"]
