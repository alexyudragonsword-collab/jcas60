"""Which EIRP limit each row is held to, and what else the rule asks (law 3).

47 CFR 15.255 has two sets of limits in 57-71 GHz: paragraph (c)(1) for
"devices other than field disturbance sensors" (the communication limit, an
average and a peak EIRP, no off-time), and (c)(2) for field disturbance
sensors / radars (tiers by band, some with an off-time).  Row A is a radar:
(c)(2), as fmcw_radar's own check reports.  Whether a communication device
that senses with its own waveform is one or the other is not settled here
(spec_sources#54), so each ay row is computed under both readings and both
are printed.  No row is ever compared at a limit that is not its own.

The radar reading runs fmcw_radar's own check (vendored
``link/compliance.py``, verbatim: it holds the rule's structure and takes
the function that looks a limit up as an argument, here
``jcas60.sources.fcc_number``) on the ay burst as explicit numbers: the
channel as the occupied band, one sensing packet where the radar has one
chirp (``check_emission``, fmcw_radar#42).
"""
from __future__ import annotations

from dataclasses import dataclass

from . import sources as S
from .config import Setup
from .sources import Num, derive
from .vendor.fmcw_radar.link import compliance as _compliance


@dataclass(frozen=True)
class Reading:
    name: str                    # "communication limit" | "radar limit"
    rule: str
    cap_dbm: Num                 # the EIRP limit this reading holds the row to
    cap_kind: str                # "average EIRP" | "peak EIRP"
    eirp_dbm: Num                # what the shared front end radiates under it
    backoff_db: Num
    off_time: str                # what the rule asks besides
    off_time_required_s: Num | None
    off_time_window_s: Num | None
    off_time_have_s: float | None
    tier: str
    detail: object = None        # the vendored check's result (radar reading)


def communication(s: Setup) -> Reading:
    kind = str(S.raw("jcas60.comm_limit_kind"))
    cap = S.num(f"fcc15255.eirp_{'avg' if kind == 'average' else 'peak'}_dbm", "dBm")
    return Reading("communication limit", "47 CFR 15.255(c)(1)(i)", cap, f"{kind} EIRP", s.fe.eirp_dbm(cap), s.fe.backoff_db(cap),
                   "none in the rule", None, None, None, "devices other than field disturbance sensors")


def radar_check(band_hz, n_bursts: int, burst_s: float, pri_s: float, frame_period_s: float, tx_dbm: Num, gain: Num,
                occupied_band_hz=None):
    """fmcw_radar's check on explicit numbers (``check_emission``), run twice: at full power to learn the governing
    tier's cap, then backed off to it.  The on-intervals are handed over unmerged: which gaps count as transmitting
    is each tier's own number.  ``occupied_band_hz``: a measured occupied band (47 CFR 2.1049), reported beside the
    verdict and never part of it (fmcw_radar 0.2.35); the ay rows hand none -- theirs has not been measured that way."""
    lo, hi = band_hz
    on = _compliance.frame_intervals(n_bursts, burst_s, pri_s)
    tags = {"tx_power_dbm": tx_dbm.tag, "tx_gain_dbi": gain.tag, "tx_backoff_db": "derived"}

    def run(backoff_db: float):
        return _compliance.check_emission(lo, hi, tx_dbm.value, gain.value, on, number=S.fcc_number, tx_backoff_db=backoff_db,
                                          frame_period_s=frame_period_s, sources=tags, occupied_band_hz=occupied_band_hz)
    first = run(0.0)
    if first.eirp_cap_dbm is None:
        return first
    return run(max(0.0, tx_dbm.value + gain.value - first.eirp_cap_dbm))


def radar(s: Setup, field=None) -> Reading:
    """The radar reading of one device's sensing burst.  On the bistatic view that is the initiator's: its sounding
    packets at the exchange's spacing (``s.interval_s``); the frame that comes back is the other device's emission."""
    res = radar_check(s.band_hz, int(s.n_packets.value), s.packet_seconds(field or s.field).value, s.interval_s.value, 1.0 / s.frames_per_s.value,
                      s.fe.tx_power_dbm, s.fe.tx_gain_dbi)
    g = res.tier
    if g is None or not g.compliant:
        raise ValueError(f"the ay sensing burst has no usable tier of {res.rule}: {res.verdict}")
    cap, kind = S.num(f"fcc15255.{g.tier}#peak_eirp_dbm", "dBm"), "peak EIRP"
    if g.conducted_limit_dbm is not None:                       # the tier limits the conducted power too: the lower of the two governs
        cond = S.num(f"fcc15255.{g.tier}#peak_conducted_dbm", "dBm")
        if cond.value + s.fe.tx_gain_dbi.value < cap.value:
            cap = derive(cond.value + s.fe.tx_gain_dbi.value, "the tier's peak conducted limit + G_t", cond, s.fe.tx_gain_dbi, unit="dBm")
            kind = "peak EIRP, through the tier's conducted limit"
    if abs(s.fe.eirp_dbm(cap).value - res.eirp_dbm) > 1e-9:
        raise ValueError(f"the row's EIRP under {g.tier} ({s.fe.eirp_dbm(cap).value} dBm) is not what fmcw_radar's check was passed at ({res.eirp_dbm} dBm)")
    need = None if g.off_time_required_s is None else S.num(f"fcc15255.{g.tier}#off_time_sum_min_s", "s")
    win = None if g.off_time_required_s is None else S.num(f"fcc15255.{g.tier}#off_time_window_s", "s")
    return Reading("radar limit", res.rule, cap, kind, s.fe.eirp_dbm(cap), s.fe.backoff_db(cap),
                   g.off_time, need, win, g.off_time_have_s, g.label, res)


def readings(s: Setup, field=None) -> tuple[Reading, Reading]:
    return communication(s), radar(s, field)


# ----------------------------------------------------------------------------- air time
@dataclass(frozen=True)
class AirTime:
    fraction: Num                # share of the time the front end is not available to communication
    fraction_upper: Num | None   # radar reading: if the off-time governs every emission of the device
    rate_mbps: Num               # the communication rate that share is taken from
    loss_mbps: Num
    loss_upper_mbps: Num | None


#: the one row of mmw60_trx's comparison table read here (its section 1b): the ay_sc row on channel 2, whose eighth and
#: ninth columns are the cap on the calibrated chain and the rate at it.  Since mmw60_trx 0.4.0 the table has three
#: lines that start with the row's name; the other two do not go on with three numbers and an MCS in the eighth column
COMM_RATE_ROW = r"ay_sc EDMG channel 2 @60\.48 GHz\s+[\d.]+\s+[\d.]+\s+[\d.]+\s+\S+\s+\S+\s+\S+\s+\S+\s+(MCS\d+)\s+(\d+)\s"


def comm_rate_rows() -> list[str]:
    """Every line of the vendored table that ``COMM_RATE_ROW`` matches: one, or the table is not the one read here."""
    import re
    from .vendor.mmw60 import COMPARISON_TABLE
    return [line for line in COMPARISON_TABLE.read_text(encoding="utf-8").splitlines() if re.match(COMM_RATE_ROW, line)]


def comm_rate_mbps() -> Num:
    """mmw60_trx's comparison table, the ay_sc row on channel 2: the rate at the cap its calibrated chain allows.
    Exactly one line may match: none, or a second one, is refused rather than read."""
    import re
    rows = comm_rate_rows()
    if not rows:
        raise ValueError("mmw60_trx's comparison table no longer has the ay_sc row in the form read here")
    if len(rows) > 1:
        raise ValueError(f"mmw60_trx's comparison table has {len(rows)} lines in the form of the ay_sc row read here; one is expected")
    m = re.match(COMM_RATE_ROW, rows[0])
    return Num(float(m.group(2)), "derived", f"mmw60_trx examples/expected/04_comparison_table.txt: ay_sc EDMG channel 2, calibrated cap {m.group(1)}",
               "Mb/s", "assumed")


def exchange_seconds(s: Setup) -> Num:
    """How long one bistatic measurement exchange holds the medium (``s`` is the bistatic view): the sounding packets
    back to back at SIFS, the spacing before the other device's frame, that frame -- which is the packet without its
    TRN field -- and the SIFS ``jcas60.packet_overhead`` counts after anything that was on the air."""
    if not s.on_exchange:
        raise ValueError("exchange_seconds wants the bistatic view of the setup")
    n, x = s.n_packets.value, s.bi_exchange
    sound = s.packet_seconds(s.trn_field)
    t = n * sound.value + (n - 1) * s.sifs_s.value + x.reply_after_s.value + s.packet_s.value + S.num("jcas60.packet_overhead#sifs_per_packet").value * s.sifs_s.value
    return derive(t, "n sounding packets at SIFS + the spacing before the reply + the reply + SIFS", sound, s.n_packets, s.sifs_s, x.reply_after_s, s.packet_s, unit="s")


def air_share(s: Setup, field=None) -> Num:
    """The share of the time the sensing holds the medium: one exchange a frame on the bistatic view, else every
    packet of the burst and the SIFS ``jcas60.packet_overhead`` counts after it."""
    if s.on_exchange:
        whole = exchange_seconds(s)
        return derive(whole.value * s.frames_per_s.value, "one exchange x frames per second", whole, s.frames_per_s)
    packet = s.packet_seconds(field or s.field)
    per_packet = packet.value + S.num("jcas60.packet_overhead#sifs_per_packet").value * s.sifs_s.value
    return derive(per_packet * s.n_packets.value * s.frames_per_s.value, "(packet + SIFS) x packets x frames per second",
                  packet, s.sifs_s, s.n_packets, s.frames_per_s)


def air_time(s: Setup, reading: Reading, field=None) -> AirTime:
    rate = comm_rate_mbps()
    frac = air_share(s, field)
    upper = None
    if reading.off_time_required_s is not None:
        upper = derive(reading.off_time_required_s.value / reading.off_time_window_s.value, "off-time required / window",
                       reading.off_time_required_s, reading.off_time_window_s, S.num("jcas60.sensing_burst#frames_per_s"))
    loss = derive(frac.value * rate.value, "fraction x rate", frac, rate, unit="Mb/s")
    loss_up = None if upper is None else derive(upper.value * rate.value, "fraction x rate", upper, rate, unit="Mb/s")
    return AirTime(frac, upper, rate, loss, loss_up)
