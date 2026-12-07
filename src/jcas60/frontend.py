"""The one set of front-end numbers every row of the table reads (law 2).

Transmit power, the back-off rule, receive noise figure, antenna gains, the
in-band compression point, the TX-RX isolation and the LO phase noise are
configured here and nowhere else: ``shared()`` builds one frozen instance and
hands the same object to every budget and simulation.  Row A is fmcw_radar's
own report; a test holds its inputs equal to this instance, field by field.

Milestone 0's boundary: the same *numbers*, not mmw60_trx's ``Frontend60``
object (which stands on its whole wifitrx chain and is not vendored).

The LO is one file for every row (``jcas60.lo_phase_noise``): mmw60_trx's x10
LO, vendored, read here for the ay rows; row A is fmcw_radar's report of its
config on the same file.  What the rows still do not share is what making a
chirp adds: an FMCW radar's chirp comes out of a modulated synthesiser, and
fmcw_radar lays its generator's TDC and DCO quantisation over the file.  The
table says so.  The model the ay rows stood on until 2026-12-05
(``tgad_em.pn_params``) stays in the instance for the row put beside
(``with_model_lo``).
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

from . import sources as S
from .physconst import KT0_DBM_HZ
from .sources import Num, derive


@dataclass(frozen=True)
class FrontEnd:
    tx_power_dbm: Num          # what the transmitter can put out, conducted
    tx_gain_dbi: Num
    rx_gain_dbi: Num
    nf_db: Num
    rx_gain_db: Num            # the receiver's gain setting ...
    p1db_inband_dbm: Num       # ... and the in-band input compression point at that setting
    isolation_db: tuple        # ((label, Num), ...): what the literature offers for TX-RX isolation
    pn_psd0_dbchz: Num         # the model put beside the table's LO: PSD0 (1 + (f/fz)^2) / (1 + (f/fp)^2)
    pn_f_pole_hz: Num
    pn_f_zero_hz: Num
    pn_profile: tuple | None = None   # ((offsets [Hz]), (L(f) [dBc/Hz])): the table's LO, a tabulated file; None reads the model
    pn_file: Num | None = None        # ... and what it rests on: L(f) at the offset the table quotes it at, tagged as the choice is
    pn_name: str = ""                 # the file's name ...
    pn_origin: str = ""               # ... and what the file says it is (its ``source`` line), for the table and for law 2

    @property
    def eirp_max_dbm(self) -> Num:
        return derive(self.tx_power_dbm.value + self.tx_gain_dbi.value, "tx_power_dbm + tx_gain_dbi",
                      self.tx_power_dbm, self.tx_gain_dbi, unit="dBm")

    def eirp_dbm(self, cap: Num) -> Num:
        """The EIRP under a regulatory cap: full power, or backed off to the cap -- the one rule for every row."""
        return derive(min(self.eirp_max_dbm.value, cap.value), "min(tx_power_dbm + tx_gain_dbi, cap)",
                      self.tx_power_dbm, self.tx_gain_dbi, cap, unit="dBm")

    def backoff_db(self, cap: Num) -> Num:
        return derive(max(0.0, self.eirp_max_dbm.value - cap.value), "max(0, tx_power_dbm + tx_gain_dbi - cap)",
                      self.tx_power_dbm, self.tx_gain_dbi, cap, unit="dB")

    @property
    def noise_density_dbm_hz(self) -> Num:
        return derive(KT0_DBM_HZ + self.nf_db.value, "k T0 F", self.nf_db, unit="dBm/Hz")

    @property
    def pn_basis(self) -> Num:
        """What the LO's phase noise rests on (the file, or the model's PSD0): an input of whatever is derived from it."""
        return self.pn_psd0_dbchz if self.pn_profile is None else self.pn_file

    def pn_dbchz(self, f_hz):
        """The LO's phase-noise PSD at offset ``f_hz`` (array or scalar), dBc/Hz: the file, or tgad_em.pn_model_shape."""
        import numpy as np
        f = np.abs(np.asarray(f_hz, dtype=float))
        if self.pn_profile is not None:                      # log-frequency interpolation, held flat past either end
            fp, lp = (np.asarray(x, dtype=float) for x in self.pn_profile)
            return np.interp(np.log10(np.maximum(f, fp[0])), np.log10(fp), lp)
        return self.pn_psd0_dbchz.value + 10.0 * np.log10((1.0 + (f / self.pn_f_zero_hz.value) ** 2)
                                                          / (1.0 + (f / self.pn_f_pole_hz.value) ** 2))


@lru_cache(maxsize=1)
def shared() -> FrontEnd:
    gain = S.num("jcas60.rx_gain_db")
    return FrontEnd(
        tx_power_dbm=S.num("rx60.radar_iwr6843#tx_power_dbm", "dBm"),
        tx_gain_dbi=S.num("jcas60.antenna_gain_dbi#tx", "dBi"),
        rx_gain_dbi=S.num("jcas60.antenna_gain_dbi#rx", "dBi"),
        nf_db=S.num(f"rx60.radar_iwr6843_fig7_2#nf_db@gain_db={gain.value:g}", "dB"),
        rx_gain_db=gain,
        p1db_inband_dbm=S.num(f"rx60.radar_iwr6843_fig7_2#p1db_inband_dbm@gain_db={gain.value:g}", "dBm"),
        isolation_db=(("antenna arrays without EBG (low end)", S.num("isolation.tx_rx_tue2018_no_ebg_min_db", "dB")),
                      ("antenna arrays with EBG", S.num("isolation.tx_rx_tue2018#with_ebg_db", "dB"))),
        pn_psd0_dbchz=S.num("tgad_em.pn_params#psd0_dbchz", "dBc/Hz"),
        pn_f_pole_hz=S.num("tgad_em.pn_params#f_pole_hz", "Hz"),
        pn_f_zero_hz=S.num("tgad_em.pn_params#f_zero_hz", "Hz"),
        **_lo_file(),
    )


LO = "jcas60.lo_phase_noise"


def _lo_file() -> dict:
    """The table's LO: the vendored profile the entry names -- L(f) as tabulated, its spurs left out (this engine draws
    no spur conclusions) -- and its level at the offset the table quotes it at, as a number that carries the choice's tag."""
    from pathlib import Path

    import numpy as np
    import yaml
    path = Path(__file__).resolve().parent / "vendor" / str(S.raw(LO + "#profile"))
    d = yaml.safe_load(path.read_text(encoding="utf-8"))
    f, l = tuple(float(x) for x in d["f_hz"]), tuple(float(x) for x in d["l_dbc_hz"])
    at = S.num(LO + "#quoted_at_hz", "Hz")
    n = Num(float(np.interp(np.log10(at.value), np.log10(f), l)), S.entry(LO).source, f"{LO}#profile: L(f) at {at.value:g} Hz", "dBc/Hz")
    S.TRACE[n.ref] = n
    return {"pn_profile": (f, l), "pn_file": n, "pn_name": path.name, "pn_origin": str(d["source"])}


ELEMENT = "jcas60.array_element"


def _gain(reference: str, column: str | None) -> Num:
    """One gain by reference; a (min, typ, max) list is read at ``column``, its order checked against the entry's unit."""
    if column is None:
        return S.num(reference, "dBi")
    columns = [str(c) for c in S.raw(ELEMENT + "#columns")]
    key = reference.partition("#")[0]
    if "(" + ", ".join(columns) + ")" not in S.entry(key).unit:
        raise ValueError(f"{key}: its unit no longer says its lists are ({', '.join(columns)})")
    v = S.raw(reference)[columns.index(column)]
    n = Num(float(v), S.entry(key).source, f"{reference}[{column}]", "dBi")
    S.TRACE[n.ref] = n
    return n


def element_cases() -> tuple:
    """((name, tx gain, rx gain), ...): the array's element, the baseline first and then the sensitivity rows."""
    return tuple((str(c["name"]), _gain(c["tx"], c.get("column")), _gain(c["rx"], c.get("column"))) for c in S.raw(ELEMENT + "#cases"))


def array_element(fe: FrontEnd, case: int = 0) -> FrontEnd:
    """The same front end with the antenna gains of one element of the array (``jcas60.array_element``) in the place
    of the single antenna's: every other number -- power, noise figure, compression, isolation, LO -- is ``fe``'s."""
    import dataclasses
    _, tx, rx = element_cases()[case]
    return dataclasses.replace(fe, tx_gain_dbi=tx, rx_gain_dbi=rx)


def with_model_lo(fe: FrontEnd) -> FrontEnd:
    """The same front end on the phase-noise model the ay rows used until 2026-12-05 (``tgad_em.pn_params``) in the
    place of the table's file: the row the studies put beside."""
    import dataclasses
    return dataclasses.replace(fe, pn_profile=None, pn_file=None, pn_name="", pn_origin="")
