"""The studies beside the table (example 01): what each concluded, held."""
from __future__ import annotations

import math
from pathlib import Path

import pytest

from jcas60 import ENGINE_BANNER, studies
from jcas60.physconst import db

REPO = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def st():
    return studies.build()


def test_example_01_prints_the_expected_output(st):
    want = (REPO / "examples" / "expected" / "01_receiver_and_window.txt").read_text(encoding="utf-8")
    assert want.splitlines()[0] == ENGINE_BANNER and studies.render(st) == want


# ----------------------------------------------------------------------------- 1. the limiter
def test_the_limiter_in_continuous_time_is_where_the_table_put_it(st):
    """Law 4 at every rate; and the answer to 'what is it in continuous time': converged by 4 samples a chip, 0.04 dB
    from the table's two (37.94 against 37.90 dB at the table's knee, 1.618; 39.28 / 39.24 dB at the placeholder; 4 dB
    less at the 36 dB gain setting than at the 40 dB one, the 4 dB the in-band P1dB moved)."""
    by = {r["analog"]: r for r in st["limiter"]["by_rate"]}
    assert set(by) == {2, 4, 8}
    assert abs(by[4]["need_closed_db"] - by[8]["need_closed_db"]) < 0.01 and abs(by[4]["inverse_envelope_mean"] - by[8]["inverse_envelope_mean"]) < 1e-3
    assert 0.0 < by[8]["need_closed_db"] - by[2]["need_closed_db"] < 0.1
    assert by[2]["inverse_envelope_mean"] < by[8]["inverse_envelope_mean"]        # the ADC-rate samples sit where the envelope is high
    for r in by.values():
        assert abs(r["need_sim_db"] - r["need_closed_db"]) < 0.3 and r["image_sim_dbc"] < r["image_bound_dbc"]
    assert by[8]["need_closed_db"] == pytest.approx(37.94, abs=0.006) and by[2]["need_closed_db"] == pytest.approx(37.90, abs=0.006)


def test_the_knee_moves_the_sensitivity_criterion_and_hardly_the_ghost(st):
    knees = st["limiter"]["by_knee"]
    assert [r["knee"] for r in knees] == [1.0, 2.0, 3.0]
    need = [r["need_closed_db"] for r in knees]
    assert need == sorted(need) and need[2] - need[0] > 7.0                        # a soft knee is 8 dB kinder to the sensitivity ...
    ghost = [r["ghost_sim_db"] for r in knees]
    assert max(ghost) - min(ghost) == pytest.approx(2.46, abs=0.02)                # ... and 2.5 dB kinder to the ghost (2.4 at the 40 dB gain setting)
    for r in knees:
        assert abs(r["need_sim_db"] - r["need_closed_db"]) < 0.3
        assert r["image_sim_dbc"] < r["image_bound_dbc"] and r["ghost_sim_db"] < r["ghost_closed_db"]     # the closed form bounds the image
        assert r["image_sim_dbc"] > r["floor_dbc"]                                 # at 40 dB of isolation the ghost shows, whatever the knee
    assert [round(x, 1) for x in need] == [33.0, 39.3, 41.0] and [round(x, 1) for x in ghost] == [41.6, 43.6, 44.0]


# ----------------------------------------------------------------------------- 2. the gain setting
def test_the_gain_setting_with_the_leakage_there_both_roads(st):
    gs = st["gains"]
    rows = gs["rows"]
    assert [r["gain_db"] for r in rows] == [30.0, 36.0, 40.0, 44.0, 48.0]
    for r in rows:
        lo, hi = r["have"]
        assert (lo["isolation_db"], hi["isolation_db"]) == (20.0, 40.0)
        assert abs(hi["snr_sim_db"] - hi["snr_closed_db"]) < 0.5                    # law 4 where a design could sit
        # where less than 10 dB is left the closed form over-states the undithered ADC and the peak search reads high
        assert lo["snr_closed_db"] < 10.0 and 0.0 < lo["snr_sim_db"] - lo["snr_closed_db"] < 5.0
        # riding on the leakage, the phase-noise residue and the ADC's noise lose less to the limiter than the thermal noise does
        assert r["need_db"] == max(r["need_compression_db"], r["need_pn_db"], r["need_adc_db"])
    best = rows[gs["best"][1]]
    # on the table's LO (the x10 file); on the model the ay rows stood on before, 25.99 dB at the same setting
    assert best["gain_db"] == 36.0 and best["have"][1]["snr_closed_db"] == pytest.approx(26.65, abs=0.006)
    assert gs["snr_no_leak_max_db"] - best["have"][1]["snr_closed_db"] == pytest.approx(4.30, abs=0.006)
    assert rows[2]["have"][1]["snr_closed_db"] == pytest.approx(25.89, abs=0.006)                # the table's own setting: 0.76 dB under the best
    # the thresholds flatter a noisy setting: 30 dB of gain passes all three at 40 dB of isolation and still is not
    # the best.  The 36 dB setting passes all three too (37.9 / 37.2 / 39.7 dB: the ADC's is the tightest); the 40 dB
    # setting does not, by compression
    assert rows[0]["need_db"] < rows[1]["need_db"] < 40.0 < rows[2]["need_db"] and rows[0]["have"][1]["snr_closed_db"] < best["have"][1]["snr_closed_db"]
    assert rows[1]["need_db"] == pytest.approx(39.7, abs=0.06) and rows[1]["binding"] == "ADC quantisation"
    assert rows[2]["binding"] == "in-band compression"


# ----------------------------------------------------------------------------- 3. beyond the window
def test_a_target_beyond_the_window_lands_where_the_chips_say(st):
    lcef, trn = st["beyond"]["fields"]
    assert (lcef["name"], trn["name"]) == ("L-CEF", "TRN field")
    s = st["setup"]
    for f, field in ((lcef, s.field), (trn, s.trn_field)):
        rows = {r["delay_chips"]: r for r in f["rows"]}
        for r in rows.values():                                                     # two roads: the chips alone and the waveform simulation
            assert db(r["level_sim"]) == pytest.approx(db(r["level_closed"]), abs=0.01)
            if r["lag_sim"] != r["lag_closed"]:
                # the same lag unless the chips tie: at 384 chips the 256-chip field leaves 861 of 20480 at lags
                # 19, 25 and 37 alike, and which of them a road names is its own rounding
                prof = studies._chip_profile(st["setup"], field, r["delay_chips"] + field.zero_sidelobe_chips)
                at_sim_lag = prof[r["lag_sim"] - r["delay_chips"] + prof.size - 1]
                assert at_sim_lag == pytest.approx(r["level_closed"], rel=1e-12), (f["name"], r)
        inside = min(rows)                                                          # the first delay of each list is inside the window
        assert inside < f["window_chips"] and rows[inside]["lag_sim"] == inside and db(rows[inside]["level_sim"]) == pytest.approx(0.0, abs=0.01)
        edge = f["window_chips"]
        # at the window's far edge the sequences cancel exactly -- the chips alone, as example 00's section 7 reads them --
        bare = studies._chip_profile(s, field, edge + field.zero_sidelobe_chips, bare=True)
        assert studies._ghost(bare, edge, f["read_to_chips"])[0] < 1e-20
        # and what is read there under the range window is a pulse's skirt: the target's own, 9 chips from the last lags
        # read (the L-CEF), or its sidelobes' just outside the zone, laid on lag 0 (the TRN field)
        assert rows[edge]["lag_sim"] == rows[edge]["lag_closed"] == {"L-CEF": 119, "TRN field": 0}[f["name"]]
        assert db(rows[edge]["level_sim"]) == pytest.approx({"L-CEF": -65.5, "TRN field": -61.9}[f["name"]], abs=0.06)
    # the table's TRN field is on TRN_BL = 256 (2026-12-05): its window is twice the L-CEF's, and a target at 128 chips is inside it
    assert (lcef["window_chips"], trn["window_chips"]) == (128, 256) and trn["window_m"] == pytest.approx(21.80, abs=0.006)
    t = {r["delay_chips"]: r for r in trn["rows"]}
    assert t[128]["lag_sim"] == 128 and db(t[128]["level_sim"]) == pytest.approx(0.0, abs=0.01)
    # two blocks farther: three of the four correlated blocks meet their like, one its opposite -- half the amplitude
    # (59 / 120 over the table's 30 subfields, 39 / 80 over 2 units' 20: the first one has no subfield ahead of it to
    # supply its first block; a whole subfield farther it is 29 / 30, 19 / 20 on 2 units)
    assert db(t[512]["level_sim"]) == pytest.approx(20 * math.log10(59 / 120), abs=0.01) and t[512]["lag_sim"] == 0
    assert t[640]["lag_sim"] == 128 and db(t[640]["level_sim"]) == pytest.approx(db(t[512]["level_sim"]), abs=0.01)
    assert db(t[1536]["level_sim"]) == pytest.approx(20 * math.log10(29 / 30), abs=0.01) and t[1536]["lag_sim"] == 0   # one subfield farther: the whole target ...
    assert db(t[1600]["level_sim"]) > -0.5 and t[1600]["lag_sim"] == 64                                                 # ... at the wrong range
    assert db(trn["worst_level"]) > -0.5 and max(db(t[d]["level_sim"]) for d in (314, 384, 768, 1024, 1280)) < -17.0
    c = {r["delay_chips"]: r for r in lcef["rows"]}
    for d in (256, 512, 768):                                                       # the L-CEF: one unpaired 128-chip block of 1024
        assert db(c[d]["level_sim"]) == pytest.approx(20 * math.log10(128 / 1024), abs=0.1)
    assert db(lcef["worst_level"]) == pytest.approx(-18.1, abs=0.1)


def test_inside_the_window_the_two_roads_agree_out_to_its_edge(st):
    rs = st["beyond"]["ranges"]
    # the TRN field's window now reaches 21.8 m: read at 15 and 20 m too (SNR 23.6 and 18.9 dB, where one reading
    # of 4 frames scatters by about 0.2 dB: over six seeds the 15 m gap is +0.04 dB in the mean, +-0.15)
    assert [r["range_m"] for r in rs if r["field"] == "TRN field"] == [2.0, 5.0, 8.0, 10.0, 15.0, 20.0]
    assert [r["range_m"] for r in rs if r["field"] == "L-CEF"] == [2.0, 5.0, 8.0, 10.0]
    read_to = {f["name"]: f["read_to_chips"] for f in st["beyond"]["fields"]}
    assert read_to == {"L-CEF": 120, "TRN field": 248}
    for r in rs:
        # the L-CEF at 10 m (17.2 dB of SNR, 2.6 chips from the last lag read) reads +0.60 dB on the table's seed (+0.59
        # at the 40 dB gain setting): one reading of 4 frames.  Over 8 seeds it is +0.18 dB in the mean, +-0.17 (8 m:
        # -0.14 +- 0.06) -- cairn/LOG.md 2026-12-06; inside law 4's 1 dB, held as measured
        if (r["field"], r["range_m"]) == ("L-CEF", 10.0):
            assert r["snr_sim_db"] - r["snr_closed_db"] == pytest.approx(0.60, abs=0.01), r
        else:
            assert abs(r["snr_sim_db"] - r["snr_closed_db"]) < 0.4, r
        assert r["delay_chips"] < read_to[r["field"]]


# ----------------------------------------------------------------------------- 4. fast targets
def test_the_in_packet_loss_is_a_closed_form(st):
    lcef, trn = st["fast"]["fields"]
    for f in (lcef, trn):
        for r in f["rows"]:
            # under the range window the pulse is wider than a chip, and what the Doppler leaves of the pair's sidelobes on
            # the neighbouring lags comes into the peak: 0.0010 dB at 200 m/s on either field, as the velocity squared
            assert r["loss_sim_db"] - r["loss_closed_db"] == pytest.approx(1.0e-3 * (r["velocity_mps"] / 200.0) ** 2, abs=2e-4), (f["name"], r)
    assert st["fast"]["v_unambiguous_mps"] == pytest.approx(12.4, abs=0.05)
    by = {round(r["velocity_mps"], 1): r["loss_closed_db"] for r in trn["rows"]}
    # on the table's 3 units (2026-12-07); 0.109 / 1.848 dB on 2 units: the loss grows faster than the span, as the
    # Doppler phase across it squared while it is small
    assert by[2.0] < 0.01 and by[12.4] == pytest.approx(0.246, abs=0.001) and by[50.0] == pytest.approx(4.430, abs=0.001)
    assert max(r["loss_closed_db"] for r in lcef["rows"]) < 0.05                    # the L-CEF is 45 times shorter
    assert trn["span_s"] > 40 * lcef["span_s"]


# ----------------------------------------------------------------------------- 5. the ADC that nothing dithers
def test_the_undithered_adc_as_a_statistic_and_what_a_dither_costs(st):
    plain, quarter, half = st["adc"]["cases"]
    assert st["adc"]["isolation_db"] == 20.0 and plain["noise_lsb"] < 0.1 and (plain["dither_lsb"], quarter["dither_lsb"], half["dither_lsb"]) == (0.0, 0.25, 0.5)
    # one cell's reading was never the quantity: over the target's delay the ridge under it spans 18 dB
    rg = plain["ridge_under_target_db"]
    assert rg["max"] - rg["min"] > 10.0 and rg["max"] > 0.0 and -6.0 < rg["median"] < 0.0
    # and the quantiser's gain on the echo is not 1 for this leakage: the peak reads high at every delay
    assert 0.3 < plain["peak_change_db"]["min"] and plain["peak_change_db"]["max"] < 2.0
    assert plain["repeating_share"] > 0.5 and plain["rise_db"]["mean"] < plain["rise_closed_db"] - 3.0
    # a dither makes the error noise -- the closed form holds again -- and the noise is worse than what it replaced
    for c in (quarter, half):
        assert c["repeating_share"] < 0.1 and abs(c["rise_db"]["mean"] - c["rise_closed_db"]) < 0.4
        assert c["snr_change_db"]["mean"] < plain["snr_change_db"]["mean"] - 5.0
    assert half["repeating_share"] < 0.01


# ----------------------------------------------------------------------------- 6. the leakage's delay
def test_the_phase_noise_residue_against_the_leakage_delay_and_a_second_path(st):
    lk = st["leak"]
    rows = lk["rows"]
    assert [round(r["delay_s"] * 1e9, 2) for r in rows] == [0.1, 0.2, 0.5, 1.0]
    for r in rows:
        assert abs(r["rise_sim_db"] - r["rise_closed_db"]) < 0.2                     # law 4
    need = [r["need_pn_db"] for r in rows]
    assert need == sorted(need) and need[1] - need[0] == pytest.approx(5.66, abs=0.1)
    assert need[3] - need[2] < 0.5 and need[3] == pytest.approx(48.85, abs=0.06)     # it saturates: beyond 0.5 ns the residue is the LO's own noise twice
    rf = lk["reflector"]
    assert rf["need_pn_min_db"] < rf["need_pn_alone_db"] < rf["need_pn_average_db"] < rf["need_pn_db"] <= rf["need_pn_max_db"]
    assert rf["need_pn_db"] == pytest.approx(41.4, abs=0.06) and rf["need_pn_average_db"] == pytest.approx(38.9, abs=0.06)
    # the reflector adds 0.78 dB of floor rise (1.33 against 0.55 dB; 0.81 at the 40 dB gain setting, where the noise
    # it rises over was 0.2 dB lower; under the range window both are smaller)
    assert abs(rf["rise_sim_db"] - rf["rise_closed_db"]) < 0.3 and rf["rise_closed_db"] - rf["rise_alone_closed_db"] == pytest.approx(0.78, abs=0.01)


def test_two_paths_off_one_lo_reduce_to_one():
    """The several-path residue with one path is the one-path residue; with two equal paths at the same delay and
    opposite phase it is nothing."""
    from jcas60 import budget, config
    s = config.setup()
    tau = s.leak_delay_s.value
    one = budget.pn_residual_shared(s, tau)
    assert budget.pn_residual_paths(s, ((1.0, 0.3, tau),)) == pytest.approx(one, rel=1e-12)
    assert budget.pn_residual_paths(s, ((1.0, 0.0, tau), (1.0, math.pi, tau))) < 1e-20 * one + 1e-30
    assert budget.pn_residual_paths(s, ((1.0, 0.0, tau), (1.0, 0.0, tau))) == pytest.approx(4.0 * one, rel=1e-12)


# ----------------------------------------------------------------------------- 7. one LO for every row
def test_every_row_is_on_one_lo_and_the_former_ones_stand_beside(st):
    lo = st["lo"]
    a, own = lo["row_a"]["table"], lo["row_a"]["adpll"]
    assert lo["row_a"]["inputs_equal"] and "x10" in a["lo_source"] and "ADPLL" in own["lo_source"]
    assert a["snr_cell_db"] == pytest.approx(own["snr_cell_db"], abs=0.01)         # row A is thermal-noise limited at 5 m: its LO does not show
    # the file is quieter than its ADPLL, but not by much in rms: in band the chirp generator's quantisation is the floor
    assert own["lo_rms_rad"] == pytest.approx(0.319, abs=0.001) and a["lo_rms_rad"] == pytest.approx(0.273, abs=0.001)
    # a cell of the map is another matter since fmcw_radar 0.2.47: it counts only the part of the LO's noise that changes
    # from chirp to chirp (the quantisation that repeats on every ramp is a pattern in the target's row), and of row A's
    # LO that part is small -- -75.2 / -89.4 dBc where its own ADPLL has -66.4 / -81.8 (until then -66.6 / -81.8
    # against -65.0 / -80.5: 1.6 dB apart on the map's mean, 8.8 dB now)
    assert (a["pn_mean_cell_dbc"], a["pn_local_cell_dbc"]) == (pytest.approx(-75.18, abs=0.05), pytest.approx(-89.39, abs=0.05))
    assert (own["pn_mean_cell_dbc"], own["pn_local_cell_dbc"]) == (pytest.approx(-66.41, abs=0.05), pytest.approx(-81.83, abs=0.05))
    # ... and the example says both: "only a little quieter" is the rms, the map's floor is 8-9 dB apart
    said = [line for line in studies.render(st).splitlines() if line.startswith("  A and A' are one radar")]
    assert len(said) == 1 and "only a little quieter than A' (0.273 against 0.319 rad)" in said[0]
    assert "8.8 dB lower on average and 7.6 dB lower at the target" in said[0]
    x10, model = lo["rows"]
    assert x10["lo"].startswith("the table's") and model["lo"].startswith("beside")
    assert (x10["at_1mhz_dbchz"], model["at_1mhz_dbchz"]) == (pytest.approx(-98.71, abs=0.05), pytest.approx(-93.0, abs=0.05))       # -98.52 until mmw60_trx 4a52a1b (the profile re-exported)
    assert model["need_pn_db"] == pytest.approx(41.2, abs=0.06) and x10["need_pn_db"] == pytest.approx(37.2, abs=0.06)       # 0.2 dB under the 40 dB setting's, with the NF
    # at the 36 dB gain setting the ADC binds row B on the table's LO, 39.68 dB, and 40 dB is enough by 0.32 dB; on the
    # model the phase noise binds, 41.20 dB, 1.20 dB short.  (At the 40 dB setting compression bound on both LOs, 41.90
    # dB; without the range window the model's phase noise bound it, 42.98 dB -- what the ay rows stood on until 2026-12-05.)
    assert (x10["binding"], model["binding"]) == ("ADC quantisation", "LO phase noise on the leakage")
    assert x10["need_db"] == pytest.approx(39.68, abs=0.006) and model["need_db"] == model["need_pn_db"] == pytest.approx(41.20, abs=0.006)
    assert model["need_pn_db"] > x10["need_db"] > x10["need_pn_db"]
    for r in (x10, model):
        assert abs(r["rise_sim_db"] - r["rise_closed_db"]) < 0.2                   # law 4, monostatic
        lcef, trn = r["bistatic"]
        assert abs(lcef["rise_sim_db"] - lcef["rise_closed_db"]) < 0.3, lcef      # ... and bistatic, on the L-CEF
        # on the TRN field the closed form is the residue's mean over every lag, and the floor is read on lags 8-248
        # chips from the direct path, where the residue is thinner (0.09 of the noise close in, 0.37 at 128-192 chips,
        # 0.34 in the mean: measured 2026-12-05 on the model, six seeds).  The simulation reads under the closed form
        # in the mean -- by 0.26 dB over six seeds on the model; on the table's LO 0.204 dB against 0.329 over eight
        # seeds, the same mean on 2 and 3 TRN units (sd 0.10 / 0.12, 2026-12-07) -- but one frame scatters past it:
        # the table's seed reads 0.426 on 3 units, the highest of the eight (0.085 on 2).  Law 4's line is 1 dB
        assert abs(trn["rise_sim_db"] - trn["rise_closed_db"]) < 0.3, trn
    # row C's floor rise from the direct path's phase noise: 0.20 / 0.32 dB on the table's LO, 0.94 / 1.27 dB on the model
    # (0.21 / 0.33 until the x10 LO's profile was re-exported, mmw60_trx 4a52a1b: 0.2 dB lower between 1 and 10 MHz, where
    # this residue is made; 0.22 / 0.34 and 0.98 / 1.32 at the 40 dB gain setting: the same residue over 0.2 dB more noise)
    lcef, trn = x10["bistatic"]
    assert (lcef["rise_closed_db"], trn["rise_closed_db"]) == (pytest.approx(0.205, abs=0.004), pytest.approx(0.317, abs=0.004))
    # one window of the table's TRN field is four blocks of 256 chips: twice the L-CEF's, and the residue is 1.5 dB more
    lcef, trn = model["bistatic"]
    assert trn["reference_s"] == pytest.approx(2 * lcef["reference_s"]) and trn["residual_dbc"] - lcef["residual_dbc"] == pytest.approx(1.5, abs=0.1)
    assert (lcef["rise_closed_db"], trn["rise_closed_db"]) == (pytest.approx(0.94, abs=0.006), pytest.approx(1.27, abs=0.006))
    # what the closed form said while it referenced over the whole correlated span: still above the simulation on the TRN field
    # (1.88 against 1.15 dB on 3 TRN units, 1.87 against 0.90 on 2: the simulation's side is one frame, see the band above)
    assert trn["rise_whole_field_closed_db"] - trn["rise_closed_db"] > 0.5 and trn["span_s"] > 25 * trn["reference_s"]
    assert trn["rise_whole_field_closed_db"] - trn["rise_sim_db"] > 0.5


def test_the_tables_lo_is_the_vendored_profile_and_the_model_is_the_row_beside():
    import numpy as np

    from jcas60 import config, frontend
    fe = config.setup().fe
    assert fe.pn_profile is not None and fe is frontend.shared()                   # law 2: the table's one instance
    assert float(fe.pn_dbchz(1e6)) == pytest.approx(-98.71, abs=0.05) and float(fe.pn_dbchz(1e8)) == pytest.approx(-133.5, abs=0.1)
    assert float(fe.pn_dbchz(1.0)) == float(fe.pn_dbchz(100.0)) and np.all(np.diff(fe.pn_profile[0]) > 0)      # held flat below the file's first offset
    m = frontend.with_model_lo(fe)
    assert m.pn_profile is None and m.pn_basis is fe.pn_psd0_dbchz and float(m.pn_dbchz(1e6)) == pytest.approx(-93.0, abs=0.05)
    assert dataclass_fields_equal(fe, m) and frontend.shared() is fe               # the instance itself is untouched


def dataclass_fields_equal(a, b) -> bool:
    import dataclasses
    return all(getattr(a, f.name) == getattr(b, f.name) for f in dataclasses.fields(a) if not f.name.startswith("pn_") or f.name in ("pn_psd0_dbchz", "pn_f_pole_hz", "pn_f_zero_hz"))


# ----------------------------------------------------------------------------- 8. the bistatic rows' synchronisation
def test_the_leftover_carrier_offset_is_the_fast_targets_loss(st):
    lcef, trn = st["sync"]["fields"]
    left = st["sync"]["estimate"][0]["rms_hz"]      # the first offset is what the estimate leaves (mmw60_trx's entry), not a number of this library's
    for f in (lcef, trn):
        assert [r["cfo_hz"] for r in f["rows"]] == [left, 50000.0, 2420000.0]
        rows = {round(r["cfo_hz"]): r for r in f["rows"][1:]}
        assert abs(f["rows"][0]["loss_sim_db"] - f["rows"][0]["loss_closed_db"]) < 0.002
        assert abs(rows[50000]["loss_sim_db"] - rows[50000]["loss_closed_db"]) < 0.01
        assert abs(rows[2420000]["loss_sim_db"] - rows[2420000]["loss_closed_db"]) < 0.1 and rows[2420000]["loss_closed_db"] > 10.0
    # 1.59 kHz across the table's TRN field: 0.003 dB (the 5 kHz borrowed before mmw60_trx#97 read 0.18 dB).  The loss
    # is what the offset adds to the target's own: the two rotate against each other here (the target's path closes at
    # 3.46 m/s, the offset is 7.87 m/s of path rate the other way), so it does not go as the offset squared
    assert trn["rows"][0]["loss_closed_db"] == pytest.approx(0.0029, abs=0.0003) and abs(lcef["rows"][0]["loss_closed_db"]) < 1e-4
    # uncompensated, the loss follows where the windows sit, not only how long the field is: 34.6 dB on the table's
    # TRN field (33.7 dB on 2 units; 29.3 dB on 128-chip blocks of that span); and past a turn across the field the
    # loss is no longer monotonic in the offset's size -- 50 kHz (1.31 turns) loses 14.2 dB, 2 units' 0.87 turns 16.1
    rows = {round(r["cfo_hz"]): r for r in trn["rows"]}
    assert rows[2420000]["loss_closed_db"] == pytest.approx(34.64, abs=0.05) and rows[50000]["loss_closed_db"] == pytest.approx(14.17, abs=0.05)
    assert st["sync"]["equivalent_mps_per_hz"] * left == pytest.approx(3.93, abs=0.01)


def test_law4_what_the_estimate_leaves_is_mmw60s_entry_and_the_first_order_form_beside_it(st):
    """mmw60_trx#97.  The first offset of section 8 (and two rows of section 15) is read off mmw60_trx's entry at the
    direct path's SNR a chip, per reading of the limit; the second road is the first-order form of a lag estimate on the
    training field that entry was read on (128 chips a period, 14 periods of products)."""
    from jcas60 import budget as B, config
    from jcas60 import sources as S
    est = st["sync"]["estimate"]
    assert [e["reading"] for e in est] == ["communication limit", "radar limit"]
    assert [e["snr_chip_db"] for e in est] == pytest.approx([19.19, 17.19], abs=0.01)
    assert [e["rms_hz"] for e in est] == pytest.approx([1587, 2049], abs=1) and [e["p95_hz"] for e in est] == pytest.approx([3126, 4027], abs=2)
    for e in est:
        assert e["between_db"] == [15.0, 20.0] and e["between_rms_hz"] == [2710.0, 1430.0] and 1430.0 < e["rms_hz"] < 2710.0
        assert (e["period_chips"], e["products"]) == (128, 1792)
        assert e["rms_closed_hz"] == pytest.approx(e["rms_hz"], rel=0.01)                   # 0.4 / 0.7 % apart
        assert e["rms_with_its_lo_hz"] == pytest.approx(11.7e3, abs=200)                     # printed as not taken: seven times the white-noise set here
    assert [e["rms_closed_hz"] for e in est] == pytest.approx([1580, 2034], abs=1)
    # the form against the entry's own six points (mmw60_trx: within 2 %)
    rate = config.setup().chip_rate_hz.value
    for snr, rms in zip(S.raw(studies.ESTIMATE + "#snr_db"), S.raw(studies.ESTIMATE + "#rms_hz")):
        assert B.lag_estimate_rms_hz(rate, 128, 1792, snr) == pytest.approx(rms, rel=0.02)
    # section 15 reads the communication limit's, the reading its direct path is at
    assert st["sync_cfar"]["estimate"] == {k: v for k, v in est[0].items() if k != "reading"}
    assert "derived.ay_sc_cfo_residual_hz" in studies.render(st)


def test_on_the_exchanges_burst_the_target_reads_on_hanns_null_for_the_direct_path(st):
    """Not in the expectation of 2026-12-05, nor of 2026-12-07.  Row C's packets follow one another at their own length:
    37.51 us on the table's 3 TRN units, so the target at 2 m/s is 1.68 Doppler cells from zero and its peak is read in
    cell 2 -- where the Hann window puts an exact null on a path that stands still.  The direct path, 35 dB over the
    target, then leaves only the rounding bound in the target's cell, whatever carrier offset is left: the offset turns
    its chips inside a packet, but between packets it stays on zero Doppler.  That is where the grid fell, not a cost
    gone: on 2 units (28.78 us, 1.29 cells, read in cell 1) the same columns read -78.6 dBc without an offset and
    -48.6 / -28.4 / +0.9 dBc (L-CEF), -48.7 / -45.3 / -27.1 dBc (TRN field) at 5 / 50 / 2420 kHz (cairn/comparison-table.md, the table under the 2026-12-05 correction).
    Spread out at a packet every 100 us the target is in cell 4, where a static path leaves nothing either."""
    lcef, trn = st["sync"]["fields"]
    for f in (lcef, trn):
        assert f["target_bins"] == pytest.approx(1.678, abs=1e-3) and f["spread"]["target_bins"] == pytest.approx(4.473, abs=1e-3)
        assert f["direct_over_target_db"] == pytest.approx(35.05, abs=0.01)
        # nothing at all is reported as the simulator's rounding bound, referred to the target: what an exact
        # cancellation leaves is the processor's, and two CI runners had it differ in the sixth digit
        for side in (f, f["spread"]):
            assert side["rounding_dbc"] < -170 and side["direct_clean_dbc"] == side["rounding_dbc"]
        assert all(r["direct_at_target_dbc"] == f["rounding_dbc"] and r["direct_at_target_spread_dbc"] == f["spread"]["rounding_dbc"] for r in f["rows"])
    # the Hann window's null on cell 2 for a static path, the one the target's cell sits on
    from jcas60 import budget
    import numpy as np
    assert budget.doppler_response(np.array([2.0]), "hann", 64)[0] < 1e-25 and round(lcef["target_bins"]) == 2


# ----------------------------------------------------------------------------- 9. a range window
def test_the_range_window_trades_sidelobes_for_width_on_both_roads(st):
    rw = st["window"]
    hann, plain = rw["cases"]                                                       # the table's own, then the pulse alone beside it
    assert (rw["window"], hann["window"], plain["window"]) == ("hann", "hann", "none")          # row A's own window, by name
    assert rw["the_tables"] == "hann" and hann["the_tables"] and not plain["the_tables"]
    for c in (plain, hann):
        assert c["sim"]["width_chips"] == pytest.approx(c["closed"]["width_chips"], rel=1e-3)
        assert c["sim"]["sidelobe_db"] == pytest.approx(c["closed"]["sidelobe_db"], abs=0.05)
        assert abs(c["loss_sim_db"] - c["loss_grid_closed_db"]) < 0.15
        for m in c["masks"]:
            assert m["sim_db"] == pytest.approx(m["closed_db"], abs=0.05)
    assert plain["closed"]["width_chips"] == pytest.approx(0.8726, abs=1e-3) and plain["closed"]["sidelobe_db"] == pytest.approx(-14.3, abs=0.06)
    assert hann["closed"]["width_chips"] == pytest.approx(1.197, abs=1e-3) and hann["closed"]["sidelobe_db"] == pytest.approx(-27.3, abs=0.06)
    assert hann["loss_closed_db"] == pytest.approx(0.95, abs=0.006) and plain["loss_closed_db"] == pytest.approx(0.0, abs=1e-9)
    assert hann["straddle_db"] < plain["straddle_db"]                               # the wider lobe straddles the lag grid better
    wide = hann["sim"]["width_chips"] * rw["chip_m"]
    assert wide / rw["row_a_width_m"] == pytest.approx(1.91, abs=0.01)             # like for like, not the 2.27 of the bandwidths
    # past the main lobe the window buys 6-11 dB against a second target; inside 1.5 chips it costs
    by = lambda c: {m["offset_chips"]: m["closed_db"] for m in c["masks"]}          # noqa: E731
    assert by(hann)[1.5] > by(plain)[1.5] and all(by(hann)[k] < by(plain)[k] - 6.0 for k in (2.5, 3.5, 5.0, 8.0))


def test_the_range_window_closed_forms():
    import numpy as np

    from jcas60 import budget
    a = 0.25
    assert budget.range_response(0.0, a)[0] == pytest.approx(1.0) and budget.range_response(1.0, a)[0] < 1e-6      # the raised cosine: zero at a chip
    assert budget.range_response(np.array([0.3, 0.7]), a) == pytest.approx(budget.rc(np.array([0.3, 0.7]), a) ** 2, abs=1e-5)
    assert budget.range_window_loss_db(a, None) == pytest.approx(0.0, abs=1e-9) and budget.range_window_loss_db(a, "hann") > 0.5
    # the slow-time window: Hann's nulls on every bin past the first, its first sidelobe between bins 2 and 3
    d = budget.doppler_response(np.array([0.0, 1.0, 2.0, 5.0, 2.5]), "hann", 64)
    assert d[0] == pytest.approx(1.0) and d[1] == pytest.approx(0.25, abs=1e-9) and d[2] < 1e-25 and d[3] < 1e-25
    assert 10 * np.log10(d[4]) == pytest.approx(-32.3, abs=0.3)


# ----------------------------------------------------------------------------- 10. a second target
def test_what_a_strong_target_leaves_in_doppler_and_a_static_reflector(st):
    sec = st["second"]
    static, moving = sec["doppler"]
    assert static["off_bin"] == 0.0 and abs(moving["off_bin"]) > 0.1
    for r in static["rows"]:                                                        # a static path: the rounding bound, on both roads
        assert r["sim_db"] == r["closed_db"] < -200.0
    for r in moving["rows"]:
        assert abs(r["sim_db"] - r["closed_db"]) < 0.5
    lv = [r["closed_db"] for r in moving["rows"]]
    assert lv == sorted(lv, reverse=True) and lv[0] > -32.0 and lv[1] < -48.0     # the window's sidelobes, falling away
    cl = sec["clutter"]
    assert abs(cl["rise_sim_db"] - cl["rise_closed_db"]) < 0.2 and cl["rise_closed_db"] == pytest.approx(0.23, abs=0.006)
    assert abs(cl["snr_linear_db"] - cl["snr_alone_db"]) < 0.1                     # an ideal LO: the reflector costs the mover nothing
    # the simulated rise is one floor reading less another; the same two readings without the reflector say how fine it reads
    assert 0.0 < cl["rise_sim_alone_db"] < 0.15 and abs(cl["rise_sim_db"] - cl["rise_sim_alone_db"] - cl["rise_closed_db"]) < 0.08
    assert cl["mirror_there_db"] == pytest.approx(33.4, abs=0.1) and cl["mirror_there_db"] < cl["over_target_db"]     # no smooth wall there is that strong
    walls = sec["walls"]                                                           # a wall facing the radar instead (jcas60.multipath)
    assert [q["label"] for q in walls] == ["plasterboard, TE", "mirror"] and walls[0]["over_target_db"] == pytest.approx(15.17, abs=0.01)
    for q in walls:
        assert q["rise_closed_db"] < 0.02 and abs(q["rise_sim_db"] - q["rise_sim_alone_db"] - q["rise_closed_db"]) < 0.01


# ----------------------------------------------------------------------------- 11. a waveform made for sensing
def test_the_designed_waveform_against_the_standard_subfield(st):
    dw = st["designed"]
    std, new = dw["rows"]
    # every block between the guards, a whole number of periods; the clean zone is the table's subfield's since that is on TRN_BL = 256
    assert (std["correlated_chips"], new["correlated_chips"]) == (30720, 44 * 1024) and dw["gain_db"] == pytest.approx(1.66, abs=0.006)   # 1.61 on 2 units (29 periods)
    assert (std["clean_chips"], new["clean_chips"]) == (256, 256) and new["clean_m"] == pytest.approx(21.80, abs=0.006)
    # the ghost is read through the pulse under the range window: a few parts in a million off the chips' own (59 / 120)^2
    assert dw["table"] == {"trn_bl": 256, "ghost_delay_chips": 512, "ghost_level": pytest.approx((59 / 120) ** 2, rel=1e-5), "fold_chips": 1536}
    for r in (std, new):
        assert abs(r["snr_sim_db"] - r["snr_grid_db"]) < 0.15                       # law 4
        assert r["sidelobe_rest_dbc"] < -200.0 and r["sidelobe_moving_dbc"] < -75.0
    assert new["snr_cell_db"] - std["snr_cell_db"] == pytest.approx(dw["gain_db"], abs=1e-9)
    # the entry's four conditions: three fit, the spectral one does not.  Against the table's 256-chip subfield the excess
    # is 0.79 dB (it was 1.86 dB against 128-chip blocks: that field's spectrum dips deeper), so backing off to meet it
    # leaves +0.87 dB of the 1.66 (+0.83 of 1.61 on 2 units; it left -0.25 against the 128-chip field)
    cd = dw["conditions"]
    assert cd["length_chips"][0] == cd["length_chips"][1] and cd["modulus_max_error"] < 1e-12 and cd["consecutive_same_sequence"][0] <= cd["consecutive_same_sequence"][1]
    assert cd["psd_average_hz"] == 10e6 and cd["psd_excess_max_db"] == pytest.approx(0.79, abs=0.006) and abs(cd["psd_total_db"]) < 1e-9
    assert dw["gain_db"] - cd["psd_excess_max_db"] == pytest.approx(0.87, abs=0.011)
    # either side of a target: nothing out to two blocks, noise-like from there to six, the whole target again at eight
    clean, noisy, fold = dw["zones"]
    assert (clean["from_chips"], clean["to_chips"]) == (1, 256) and db(clean["level"]) < -200.0
    assert -22.0 < db(noisy["level"]) < -20.0 and db(fold["level"]) > -0.5 and fold["from_chips"] == 1024
    rows = {r["delay_chips"]: r for r in dw["beyond"]}
    for r in rows.values():                                                         # the chips alone and the waveform simulation
        assert db(r["level_sim"]) == pytest.approx(db(r["level_closed"]), abs=0.01)
    for d in (58, 128, 160, 192):                                                   # inside the window: each target where it is
        assert rows[d]["lag_sim"] == d and db(rows[d]["level_sim"]) == pytest.approx(0.0, abs=0.01)
    # at the zone's edge the sequences cancel exactly (the first zone above, on the chips alone); what a target there
    # shows under the range window is its pulse's skirt, 8 chips from the last lag read
    assert db(rows[256]["level_sim"]) == pytest.approx(-56.0, abs=0.06) and all(db(rows[d]["level_sim"]) < -20.0 for d in (314, 384, 512, 640, 768, 826))


def test_the_designed_pattern_is_built_on_the_perfect_sequence():
    """The sign pattern's two halves: each a length-4 sequence whose periodic autocorrelation is zero off the peak,
    and whose cross-correlation is zero at the two shifts that neighbouring blocks meet at."""
    import numpy as np

    from jcas60 import sources as S_
    items = list(S_.raw("jcas60.sensing_waveform#pattern"))
    assert [x.strip("+-") for x in items] == ["Ga_N", "Gb_N"] * 4
    sign = np.array([1 if x[0] == "+" else -1 for x in items])
    e, o = sign[0::2], sign[1::2]
    acf = lambda x, m: int(np.sum(x * np.roll(x, m)))                              # noqa: E731
    assert [acf(e, m) for m in range(4)] == [4, 0, 0, 0] and [acf(o, m) for m in range(4)] == [4, 0, 0, 0]
    assert int(np.sum(e * o)) == 0 and int(np.sum(e * np.roll(o, 1))) == 0


# ----------------------------------------------------------------------------- 12. the knee from measured curves
def test_both_measured_curves_bend_more_gently_than_the_placeholder(st):
    """spec_sources#59: two 60 GHz compression curves.  The Rapp model fits each within its reading error, and both
    knees are under the placeholder of 2 the table had until 2026-12-05; one point 3 dB over P1dB (the other road)
    says the same."""
    kn = st["knee"]
    amp, rx = kn["rows"]
    assert (amp["points"], rx["points"]) == (16, 11) and kn["placeholder"]["p"] == 2.0
    assert amp["fixed"]["p"] == pytest.approx(0.898, abs=2e-3) and rx["fixed"]["p"] == pytest.approx(1.618, abs=2e-3)
    assert amp["fixed"]["rms_db"] < 0.02 and rx["fixed"]["rms_db"] < 0.1                  # the figures were read to +-0.02 and +-0.1 dB
    for r in kn["rows"]:
        assert r["fixed"]["p"] < kn["placeholder"]["p"] and r["p_one_point"] < kn["placeholder"]["p"] and r["free"]["p"] < kn["placeholder"]["p"]
        assert abs(r["p_one_point"] - r["fixed"]["p"]) < 0.15 and abs(r["free"]["ip1db_dbm"] - r["ip1db_dbm"]) < 1.0
        assert r["free"]["rms_db"] <= r["fixed"]["rms_db"] + 1e-9 and r["compression_over_db"] < kn["placeholder"]["compression_over_db"]
    assert (amp["compression_over_db"], rx["compression_over_db"]) == (pytest.approx(1.69, abs=0.006), pytest.approx(2.22, abs=0.006))
    assert kn["placeholder"]["compression_over_db"] == pytest.approx(2.61, abs=0.006)
    assert kn["table"]["compression_over_db"] == pytest.approx(2.33, abs=0.006) and kn["table"]["compression_over_db"] < kn["placeholder"]["compression_over_db"]


def test_law4_on_the_tables_lo_the_adc_binds_at_every_knee(st):
    """At the 36 dB gain setting the ADC needs 39.68 dB and binds at every knee: the placeholder's (compression 39.24
    dB), the table's own, the receiver curve's (37.90), and the amplifier curve's (31.45); the phase noise needs 37.20
    dB.  (At the 40 dB setting compression bound at the placeholder's knee, 43.24 dB, and at the table's, 41.90; only
    the amplifier curve's left the ADC binding.  On the model the ay rows stood on until 2026-12-05 the phase noise,
    42.98 dB, bound every row but the placeholder's.)  The table's row is the receiver curve's knee at the ADC's rate
    (37.90 dB); the curve's own row is the same knee at 4 samples a chip (37.93 dB) -- 0.03 dB of rate, section 1."""
    kn = st["knee"]
    ph, tb = kn["placeholder"], kn["table"]
    assert ph["binding"] == "ADC quantisation" and ph["need_db"] == pytest.approx(39.68, abs=0.006) and ph["need_compression_db"] == pytest.approx(39.24, abs=0.006)
    assert tb["binding"] == "ADC quantisation" and tb["need_db"] == pytest.approx(39.68, abs=0.006) and tb["need_compression_db"] == pytest.approx(37.90, abs=0.006)
    assert tb["need_pn_db"] == ph["need_pn_db"] == pytest.approx(37.20, abs=0.006)
    for r, want in zip(kn["rows"], (31.45, 37.93)):
        q = r["roads"]
        assert q["need_closed_db"] == pytest.approx(want, abs=0.006) and abs(q["need_sim_db"] - q["need_closed_db"]) < 0.3      # law 4
        assert r["binding"] == "ADC quantisation" and r["need_db"] == pytest.approx(39.68, abs=0.006)
        assert q["ghost_sim_db"] < q["ghost_closed_db"] and q["ghost_sim_db"] > kn["isolation_best_db"]     # the bound; and 40 dB still shows the ghost
    assert abs(kn["rows"][1]["roads"]["need_closed_db"] - tb["need_compression_db"]) < 0.05
    assert kn["chip2"]["isolation_db"] == 50.0 and kn["chip2"]["spare_db"] == pytest.approx(10.32, abs=0.006)


def test_the_tables_knee_is_the_measured_receivers_the_one_fmcw_radar_reads(st):
    """Law 2: rows A and B stand on one knee.  fmcw_radar 0.2.36 reads rx60.rx_moody2023_rapp_p#p_free_gain; so does
    the table, by reference, and the placeholder both had before stays in the entry as a row to compare with."""
    from jcas60 import sources as S
    p = st["setup"].rx_rapp_p
    assert str(S.raw("jcas60.rx_rapp_p#knee")) == p.ref == "rx60.rx_moody2023_rapp_p#p_free_gain"
    assert p.value == 1.618 and p.tag == "derived" and S.num("jcas60.rx_rapp_p#placeholder").value == 2.0
    assert st["knee"]["table"]["p"] == p.value and [float(x) for x in S.raw("jcas60.rx_rapp_p#others")] == [1.0, 2.0, 3.0]


# ----------------------------------------------------------------------------- 13. the long TRN subfield
def test_the_long_golay_pair_is_its_recursion_and_complementary(st):
    import numpy as np

    from jcas60 import field as F
    pair = st["trn_lengths"]["pair"]
    assert pair == {"length": 256, "recursion_equals_table": True, "acf_peak": 512.0, "acf_worst_sidelobe": 0.0}
    for n in (256, 512):
        ga, gb = F.tabulated(f"ga{n}"), F.tabulated(f"gb{n}")
        ra, rb = F.from_recursion(n)
        assert np.array_equal(ga, ra) and np.array_equal(gb, rb) and set(np.unique(ga)) == {-1.0, 1.0}
    assert np.array_equal(F.from_recursion(128)[0], F.tabulated("ga128"))                # the DMG pair is still found where it was


def test_law4_the_two_sequence_lengths_differ_in_the_window_not_in_length_or_snr(st):
    lt = st["trn_lengths"]
    tab, beside = lt["rows"]                                                             # the table's TRN_BL = 256, and TRN_BL = 128 beside it
    assert (tab["trn_bl"], beside["trn_bl"], lt["beside_units"], lt["beside_trn_bl"]) == (256, 128, 6, 128)
    assert tab["field_chips"] == beside["field_chips"] == 46080 and tab["correlated_chips"] == beside["correlated_chips"] == 30720
    assert tab["clean_chips"] == 2 * beside["clean_chips"] == 256 and tab["snr_cell_db"] == beside["snr_cell_db"] and tab["range_snr_m"] == beside["range_snr_m"]
    assert tab["window_chips"] == 2 * beside["window_chips"] == 1024                    # ... and in how long one correlation window is (section 7)
    for r in lt["rows"]:
        assert abs(r["snr_sim_db"] - r["snr_grid_db"]) < 0.3 and r["sidelobe_rest_dbc"] < -200.0
    assert tab["sidelobe_moving_dbc"] - beside["sidelobe_moving_dbc"] == pytest.approx(4.19, abs=0.05)    # expected 6 dB: see the log (2026-11-26)
    by = {r["delay_chips"]: r for r in lt["beyond"]}                                     # the 128-chip field past its window
    for r in lt["beyond"]:                                                               # the chips and the waveform, lag by lag
        assert abs(db(r["level_sim"]) - db(r["level_closed"])) < 0.01
    # clean to the window's edge on the chips alone (rounding, as section 7 of example 00 reads it); under the range
    # window a target there shows the skirts of its sidelobes just past the zone, on lag 0
    from jcas60 import field as F
    from jcas60 import sources as S
    beside_field = F.trn(lt["beside_units"], tuple(int(b) for b in S.raw("jcas60.trn_sensing#correlated_blocks")), "normal")
    assert studies._ghost(studies._chip_profile(st["setup"], beside_field, 128 + 128, bare=True), 128, 120)[0] < 1e-20
    assert by[128]["lag_closed"] == 0 and db(by[128]["level_closed"]) == pytest.approx(-55.9, abs=0.06)
    # the levels are read through the pulse under the window: about one part in 100 000 off the chips' own
    assert by[256]["level_closed"] == pytest.approx((119 / 240) ** 2, rel=1e-4) and by[256]["lag_closed"] == 0      # the ghost, half as far as the table's field's
    assert by[768]["level_closed"] == pytest.approx((59 / 60) ** 2, rel=1e-4) and lt["subfield_chips"] == 768      # folds back whole
    assert max(db(by[d]["level_closed"]) for d in (160, 192, 384, 512, 640)) < -15.0       # -15.5 dB at 512 chips through the windowed pulse; -16.1 on the chips alone


def test_the_field_beside_the_table_must_be_of_the_tables_length(monkeypatch):
    """Half the block length with the same number of units is half the field: not the same air time, so not a row to put beside."""
    from jcas60 import config, table
    s = config.setup()
    real = studies.S.raw

    def raw(key):
        return {"units": 2, "seq_length": "normal"} if key == "jcas60.trn_sensing#beside" else real(key)
    monkeypatch.setattr(studies.S, "raw", raw)
    with pytest.raises(ValueError, match="not a field of the table's length"):
        studies.trn_lengths(s, table._Bench(s))


# ----------------------------------------------------------------------------- 14. the bistatic exchange
def test_row_c_is_one_exchange_a_frame_and_two_layouts_stand_beside_it(st):
    """The table's row C is laid on the entry's exchange since 2026-12-05: 64 BRP frames at SIFS and one frame back.
    That fixes the packet interval at the packet's length (a velocity cell 3.1 times coarser on the table's 3 TRN units;
    3.5 on 2) for 7.36 % of the time; one exchange a packet keeps the Doppler axis and holds the medium 16.7 %; the
    one-way burst the table had until then (6.19 %) is not an exchange.  (On 2 units: 5.68 / 15.0 / 4.51 %.)"""
    from jcas60 import regulatory, table
    ex = st["exchange"]
    a, b, w = ex["one_exchange_a_frame"], ex["one_exchange_a_packet"], ex["one_way"]
    assert ex["layout"] == "one exchange a frame" and (ex["data_blocks"], ex["data_chips"], ex["body_octets"]) == (18, 9280.0, 33)
    assert ex["sounding_s"] - w["packet_s"] == pytest.approx(ex["data_s"]) == pytest.approx(5.2727e-6, rel=1e-4)
    assert (ex["sifs_s"], ex["brpifs_s"]) == (3e-6, 4.4e-5)
    assert a["air"] == pytest.approx(0.0736, abs=5e-5) and b["air"] == pytest.approx(0.1667, abs=5e-5)
    assert w["air"] == pytest.approx(0.0619, abs=5e-5) and w["air_l_cef"] == pytest.approx(0.0116, abs=5e-5)
    # the exchange on the medium: the soundings a SIFS apart, BRPIFS, the frame back, and the SIFS after anything on the air
    assert a["frame_s"] == pytest.approx(64 * ex["sounding_s"] + 63 * ex["sifs_s"] + ex["brpifs_s"] + ex["reply_s"] + ex["sifs_s"]) == pytest.approx(2.4529e-3, rel=1e-4)
    assert a["air"] == pytest.approx(a["frame_s"] * 30.0) and a["air_min"] == pytest.approx((a["frame_s"] - 4.1e-5) * 30.0) and a["air_min"] < a["air"]
    assert a["interval_s"] == pytest.approx(ex["sounding_s"] + ex["sifs_s"]) and a["velocity_res_mps"] / w["velocity_res_mps"] == pytest.approx(w["interval_s"] / a["interval_s"])
    assert a["velocity_res_mps"] == pytest.approx(1.192, abs=1e-3) and a["velocity_max_mps"] == pytest.approx(38.15, abs=0.01)
    assert a["target_bins"] == pytest.approx(1.678, abs=1e-3) and w["target_bins"] == b["target_bins"] == pytest.approx(4.473, abs=1e-3)
    assert b["fits_the_interval"] and b["velocity_res_mps"] == w["velocity_res_mps"] and b["air_emitted"] == pytest.approx(0.0822, abs=5e-5)
    # ... and it is the table's row, not a figure beside it
    t = table.build()
    s = t["setup"]
    for r in (t["rows"][3], t["rows"][4], t["rows"][7], t["rows"][8]):
        assert r["air_fraction"].value == a["air"] and r["velocity_res_mps"].value == pytest.approx(a["velocity_res_mps"]) and r["packet_s"].value == pytest.approx(ex["sounding_s"])
    assert regulatory.exchange_seconds(s.bistatic).value == a["frame_s"]
    with pytest.raises(ValueError, match="bistatic view"):
        regulatory.exchange_seconds(s)


def test_the_data_field_ahead_of_the_trn_field_stays_out_of_the_windows(st):
    """A BRP frame's data field stands right ahead of the TRN field.  Inside the clean zone the guard block holds it
    off every window (what is left, -124 dBc on 3 TRN units, -118 on 2, is the tail of its pulses and the longer
    buffer's rounding); past the zone it comes in, 52 dB under the pair's own ghost (48 dB on 2 units: the data field
    is one per packet, the subfields it leaks into 1.5 times as many)."""
    da = st["exchange"]["data_ahead"]
    rows = {r["delay_chips"]: r for r in da["rows"]}
    assert (da["blocks"], da["data_chips"], da["guard_chips"]) == (18, 9280, 256) and list(rows) == [58, 248, 320, 512]
    assert [r["inside"] for r in rows.values()] == [True, True, False, False]
    for d in (58, 248):
        assert rows[d]["added_dbc"] < -110 and abs(rows[d]["with_data_dbc"]) < 1e-3 and abs(rows[d]["bare_dbc"]) < 1e-9
    assert rows[512]["bare_dbc"] == pytest.approx(-6.2, abs=0.1) and rows[512]["added_dbc"] == pytest.approx(-57.9, abs=0.5)
    assert rows[512]["with_data_dbc"] == pytest.approx(rows[512]["bare_dbc"], abs=0.05)
    assert rows[320]["added_dbc"] < rows[320]["bare_dbc"] - 30


def test_the_data_field_is_built_from_the_entrys_blocks():
    import numpy as np

    from jcas60 import config
    from jcas60 import field as F
    s = config.setup()
    f = F.behind_data(s.trn_field, 18, np.random.default_rng(1))
    assert f.n0 == 18 * 512 + 64 == 9280 and f.chips.size == 9280 + s.trn_field.chips.size and f.zero_sidelobe_chips == s.trn_field.zero_sidelobe_chips
    assert np.array_equal(f.chips[f.n0:], s.trn_field.chips) and np.allclose(np.abs(f.chips), 1.0)
    turn = np.exp(1j * np.pi * np.arange(64) / 2)                                  # the rotation counts from the packet: a block is a multiple of four chips
    for k in range(19):                                                            # every block opens with Ga64, and one more closes the field
        assert np.allclose(f.chips[k * 512: k * 512 + 64], F.tabulated("ga64") * turn)
    assert [(a - f.n0, np.array_equal(r, q)) for (a, r), (_, q) in zip(f.windows, s.trn_field.windows)] == [(a0, True) for a0, _ in s.trn_field.windows]
    for start, ref in f.windows:
        assert np.array_equal(f.chips[start: start + len(ref)], ref)


def test_the_frame_that_comes_back_has_margin():
    """The frame back crosses the baseline the direct path crosses, at the same EIRP: 17.9 dB over the sensitivity the
    entry gives for MCS 1 (15.9 dB at the radar reading's EIRP)."""
    ex = studies.build()["exchange"]["reply"]
    assert ex["mcs"] == 1 and ex["sensitivity_dbm"] == -68.0
    assert [(r["reading"], round(r["level_dbm"], 1), round(r["margin_db"], 1)) for r in ex["readings"]] == [("communication limit", -50.1, 17.9), ("radar limit", -52.1, 15.9)]


def test_the_direct_paths_cost_in_the_targets_cell_goes_by_the_cell_the_target_is_read_in(st):
    """ROADMAP item 9, 2026-12-11.  The table's target (1.68 cells) is read in cell 2, the window's null for a path that
    stands still; a target within 1.5 cells of zero is not.  Each half has two roads: the direct path across the cells
    is the slow-time window's response, and the target's peak off a cell's centre is the same response."""
    cells = (0.25, 0.75, 1.0, 1.25, 1.45, 1.55, 2.0, 2.45)
    for f in st["sync"]["fields"]:
        sw = f["sweep"]
        rows = {round(r["cells"], 2): r for r in sw["rows"]}
        assert [rows[c]["read_cell"] for c in cells] == [0, 1, 1, 1, 1, 2, 2, 2] and sw["cell_mps"] == pytest.approx(1.192, abs=1e-3)
        table = next(r for r in sw["rows"] if r["the_tables"])
        assert table["cells"] == pytest.approx(1.678, abs=1e-3) and table["read_cell"] == 2 and table["velocity_mps"] == pytest.approx(2.0)
        # what the section's own table reads at the table's speed is this sweep's row: one reading, not two
        assert table["direct_dbc"] == pytest.approx([f["direct_clean_dbc"]] + [r["direct_at_target_dbc"] for r in f["rows"]], abs=1e-9)
        # law 4, the target: off a cell's centre by 0.25 / 0.45 of a cell it is 0.35 / 1.15 dB lower, both roads
        assert all(abs(r["peak_closed_db"] - r["peak_sim_db"]) < 0.06 for r in sw["rows"])
        assert (rows[1.25]["peak_closed_db"], rows[1.45]["peak_closed_db"]) == (pytest.approx(-0.35, abs=0.006), pytest.approx(-1.15, abs=0.01))
        # law 4, the direct path: in cell 1 it is the window's -6.02 dB under cell 0 at every offset, and nothing past it
        assert sw["filled_closed_db"] == [pytest.approx(-6.02, abs=0.005)] and sw["clear_from_cell"] == 2
        for b in sw["by_cell"]:
            assert b["filled_db"] == [pytest.approx(sw["filled_closed_db"][0], abs=0.005)] and b["clear_dbc"] == [sw["rounding_dbc"]] * 2
        assert all(v == sw["rounding_dbc"] for r in sw["rows"] if r["read_cell"] >= 2 for v in r["direct_dbc"])
        assert all(v > sw["rounding_dbc"] + 50 for r in sw["rows"] if r["read_cell"] <= 1 for v in r["direct_dbc"])
        # a target in cell 0 is on the direct path's own row: the 6.02 dB back, and its own straddle
        assert [a - b for a, b in zip(rows[0.25]["direct_dbc"], rows[1.0]["direct_dbc"])] == pytest.approx([6.02 - rows[0.25]["peak_sim_db"]] * 4, abs=0.01)
    lcef, trn = ({round(r["cells"], 2): r["direct_dbc"] for r in f["sweep"]["rows"]} for f in st["sync"]["fields"])
    # no offset / the estimate's 1.59 kHz / 50 kHz / 2.42 MHz.  With the 5 kHz borrowed before mmw60_trx#97 the second
    # column read 10.4 to 10.5 dB higher everywhere: the offsets' ratio is 10.0 dB, the rest is the no-offset floor of the
    # first column adding nearly in antiphase to what the offset brings
    assert lcef[1.0] == pytest.approx([-79.1, -59.63, -28.8, 0.4], abs=0.06) and trn[1.0] == pytest.approx([-79.1, -59.66, -42.7, -28.6], abs=0.06)
    assert lcef[1.45] == pytest.approx([-77.9, -58.50, -27.7, 1.6], abs=0.06) and trn[1.45] == pytest.approx([-77.9, -58.52, -41.6, -27.5], abs=0.06)
    assert lcef[0.25] == pytest.approx([-72.7, -53.24, -22.4, 6.8], abs=0.06) and trn[0.25] == pytest.approx([-72.7, -53.26, -36.3, -22.2], abs=0.06)
    # against the thermal noise of a cell the direct path's level does not go by the target (cell 0, cell 1; offsets as
    # above).  With the estimate's rms left the L-CEF's is 24 dB under the noise; the TRN field's is 9 dB under it in cell
    # 0 and 15 dB in cell 1 -- at the target's lag: over the lags the CFAR reads it is not (section 15)
    want = ([[-43.6, -49.6], [-24.14, -30.16], [6.7, 0.65], [35.9, 29.9]], [[-28.8, -34.8], [-9.39, -15.41], [7.5, 1.5], [21.6, 15.6]])
    for f, per_offset, ref in zip(st["sync"]["fields"], want, (29.47, 44.24)):
        sw = f["sweep"]
        assert sw["snr_reference_db"] == pytest.approx(ref, abs=0.01)      # row C on the grid (28.88 / 43.66 dB) and the 0.59 dB its target loses between two cells
        for b, w in zip(sw["by_cell"], per_offset):
            assert b["over_noise_db"] == pytest.approx(w, abs=0.06)
            assert b["over_noise_db"][0] - b["over_noise_db"][1] == pytest.approx(6.02, abs=0.001)
        one = [x["by_read_cell"][1] for x in sw["worst"]]
        assert all(x["cells"] == 1.45 for x in one)
    text = studies.render(st)
    assert "its peak is read in cell 2" in text and "so its peak is in cell 1" not in text


def test_law4_a_leftover_offset_puts_the_direct_paths_sidelobes_under_the_cfar(st):
    """2026-12-11 (what was left of ROADMAP item 9).  The direct path with a carrier offset left on it, on the lags and
    in the Doppler cells the table's CA-CFAR runs on.  Three readings, two roads each: its sidelobes over a cell's noise
    (``budget.offset_sidelobes`` / the simulator's frame), the false alarms (a non-central chi-square over a raised
    threshold / the CFAR counted on maps), what a slow target needs (``budget.cfar_pd_on_a_steady_level`` / counted)."""
    lcef, trn = st["sync_cfar"]["fields"]
    assert (lcef["read_lags_chips"], trn["read_lags_chips"]) == ([18, 118], [18, 246]) and lcef["target_lag_chips"] == trn["target_lag_chips"] == 29
    assert (lcef["direct_over_noise_db"], trn["direct_over_noise_db"]) == (pytest.approx(64.64, abs=0.01), pytest.approx(79.41, abs=0.01))
    khz = [0, 1, 2, 5, 10, 20, 50]
    for f in (lcef, trn):
        assert [r["cfo_hz"] / 1e3 for r in f["levels"]] == khz and f["allowed_db"] == pytest.approx(-5.87, abs=0.005)
        # the level, lag by lag: the two roads within 0.02 dB wherever it matters; cells +-1 the window's 6.02 dB under
        assert all(r["roads_db"] < 0.02 for r in f["levels"])
        assert all(abs(r[k][0] - r[k][1]) < 0.02 for r in f["levels"] for k in ("at_target_db", "worst_db", "mean_db"))
        assert all(r["beside_db"] == pytest.approx(f["beside_closed_db"], abs=0.005) for r in f["levels"]) and f["beside_closed_db"] == pytest.approx(-6.02, abs=0.005)
        # the closed form's threshold offsets: the simulator run there sits on the level
        found = [x for k in ("cell0", "beside") for x in f["thresholds_hz"][k].values() if x["hz"]]
        assert len(found) >= 3 and all(abs(x["sim_over_db"]) < 0.01 for x in found)
        cf = f["cfar"]
        for r in cf["rows"]:
            # cells a training ring off zero Doppler see nothing of it, at any offset
            assert r["elsewhere"][0] == pytest.approx(cf["pfa_cell_closed"], rel=0.01) and r["elsewhere"][1] == pytest.approx(cf["pfa_cell_closed"], rel=0.15)
            # wherever at least a hundred false alarms were counted the closed form is within 15 % of the count
            for k in ("cell0", "beside"):
                if r[k][1] * cf["cells"][k] >= 100:
                    assert r[k][0] == pytest.approx(r[k][1], rel=0.15), (f["name"], r["cfo_hz"], k)
        sl = f["slow"]
        assert all(r["read_cell"] == 1 and r["lag_chips"] == 29 for r in sl["rows"]) and sl["velocity_mps"] == pytest.approx(1.192, abs=1e-3)
        # without an offset: the table's own closed form, on both roads; with one: the two roads within 0.2 dB
        assert sl["rows"][0]["need_db"] == pytest.approx([sl["need_table_db"]] * 2, abs=0.1)
        assert all(abs(r["need_db"][0] - r["need_db"][1]) < 0.2 and abs(r["loss_db"][0] - r["loss_db"][1]) < 0.2 for r in sl["rows"])
    at = lambda f: [r["at_target_db"][0] for r in f["levels"]]      # noqa: E731
    assert at(lcef) == pytest.approx([-34.00, -22.86, -18.13, -11.06, -5.35, 0.50, 8.36], abs=0.02)
    assert at(trn) == pytest.approx([-19.22, -8.10, -3.40, 3.47, 8.42, 10.93, 9.21], abs=0.02)
    # the worst lag read: 95 chips on the L-CEF (3 dB over the target's lag), 91 on the TRN field (9 to 12 dB over it)
    assert [r["worst_lag_chips"] for r in lcef["levels"]][2:] == [95] * 5 and [r["worst_lag_chips"] for r in trn["levels"]][1:] == [91] * 6
    assert [r["worst_db"][0] for r in lcef["levels"]][3:] == pytest.approx([-8.08, -2.06, 3.96, 11.92], abs=0.02)
    assert [r["worst_db"][0] for r in trn["levels"]] == pytest.approx([-4.59, 1.00, 6.98, 14.72, 19.99, 22.66, 21.04], abs=0.02)
    # the offset that lifts a cell's floor by the 1 dB the table allows [kHz]: cell 0 / cells +-1, at the target's lag /
    # at the worst lag read.  On the TRN field the worst lag is over it in cell 0 before any offset (the window's skirt)
    kHz = lambda f: [f["thresholds_hz"][k][w]["hz"] / 1e3 for k in ("cell0", "beside") for w in ("at_target", "worst")]      # noqa: E731
    assert kHz(lcef) == pytest.approx([9.40, 6.45, 19.19, 12.90], abs=0.01) and kHz(trn) == pytest.approx([1.41, 0.0, 3.23, 0.91], abs=0.01)
    assert trn["thresholds_hz"]["cell0"]["worst"]["sim_over_db"] == pytest.approx(1.28, abs=0.01)
    # false alarms a cell over the lags read, closed (design 1e-4, 1.2e-4 a cell without the direct path)
    rates = lambda f, k: [r[k][0] for r in f["cfar"]["rows"]]      # noqa: E731
    assert rates(lcef, "cell0") == pytest.approx([1.20e-4, 1.21e-4, 1.25e-4, 1.53e-4, 3.22e-4, 2.72e-3, 1.02e-1], rel=0.02)
    assert rates(lcef, "beside")[3:] == pytest.approx([1.26e-4, 1.46e-4, 2.62e-4, 2.78e-3], rel=0.02)
    assert rates(trn, "cell0") == pytest.approx([1.20e-4, 3.48e-4, 4.05e-3, 6.93e-2, 1.47e-1, 1.96e-1, 1.65e-1], rel=0.02)
    assert rates(trn, "beside") == pytest.approx([1.18e-4, 1.43e-4, 2.82e-4, 4.88e-3, 2.81e-2, 4.53e-2, 3.48e-2], rel=0.02)
    # at the lag the sidelobe is highest at (the levels' own) every map alarms: the TRN field's cell 0, lag 91, 5 kHz left
    five = trn["cfar"]["rows"][3]
    assert [r["worst"]["lag_chips"] for r in trn["cfar"]["rows"]] == [r["worst_lag_chips"] for r in trn["levels"]] and five["worst"]["lag_chips"] == 91
    assert five["worst"]["cell0"] == pytest.approx([1.0, 1.0], abs=0.005) and five["worst"]["beside"] == pytest.approx([0.18, 0.17], abs=0.03)
    # nothing is kept that rounding decides: no "worst lag" where every lag is alike (the cells further off)
    assert all(set(r) == {"cfo_hz", "cell0", "beside", "elsewhere", "worst", "at_target_closed"} for f in (lcef, trn) for r in f["cfar"]["rows"])
    assert five["at_target_closed"] == pytest.approx([2.20e-2, 1.31e-3], rel=0.02)
    # what the target on cell 1 needs more than without an offset, closed [dB]: the ring's rise is the small part of it
    loss = lambda f: [r["loss_db"][0] for r in f["slow"]["rows"]]      # noqa: E731
    assert loss(lcef) == pytest.approx([0.0, 0.001, 0.003, 0.018, 0.068, 0.257, 1.286], abs=0.005) and loss(trn) == pytest.approx([0.0, 0.033, 0.102, 0.483, 1.291, 1.985, 1.489], abs=0.005)
    assert [r["ring_db"] for r in trn["slow"]["rows"]] == pytest.approx([0.006, 0.010, 0.019, 0.077, 0.233, 0.410, 0.282], abs=0.002)
    # ---- the two rows at what the estimate leaves (mmw60_trx's entry at the direct path's 19.19 dB a chip): its rms and
    # its 95 % point, held over the burst.  Same three readings, same two roads; the sweep's own rows are as they were
    est = st["sync_cfar"]["estimate"]
    for f in (lcef, trn):
        ae = f["at_estimate"]
        for part in ("levels", "cfar", "slow"):
            assert [(r["which"], r["cfo_hz"]) for r in ae[part]] == [("rms", est["rms_hz"]), ("p95", est["p95_hz"])]
        assert all(r["roads_db"] < 0.02 and r["beside_db"] == pytest.approx(-6.02, abs=0.005) for r in ae["levels"])
        for r in ae["cfar"]:
            assert r["elsewhere"][0] == pytest.approx(f["cfar"]["pfa_cell_closed"], rel=0.01)
            for k in ("cell0", "beside"):
                if r[k][1] * f["cfar"]["cells"][k] >= 100:
                    assert r[k][0] == pytest.approx(r[k][1], rel=0.15), (f["name"], r["which"], k)
        assert all(abs(r["need_db"][0] - r["need_db"][1]) < 0.2 and abs(r["loss_db"][0] - r["loss_db"][1]) < 0.2 for r in ae["slow"])
        # 1.59 kHz lies between the sweep's 1 and 2 kHz rows, 3.13 kHz between its 2 and 5 kHz rows: so do the readings
        for (lo, hi), r in zip(((1, 2), (2, 3)), ae["cfar"]):
            assert f["cfar"]["rows"][lo]["cell0"][0] < r["cell0"][0] < f["cfar"]["rows"][hi]["cell0"][0]
        for (lo, hi), r in zip(((1, 2), (2, 3)), ae["levels"]):
            assert f["levels"][lo]["at_target_db"][0] < r["at_target_db"][0] < f["levels"][hi]["at_target_db"][0]
    le, te = lcef["at_estimate"], trn["at_estimate"]
    # the L-CEF: sidelobes 18 / 12 dB under a cell's noise at the worst lag, false alarms a cell within 10 % of no direct path
    assert [r["worst_db"][0] for r in le["levels"]] == pytest.approx([-18.02, -12.15], abs=0.02) and [r["worst_lag_chips"] for r in le["levels"]] == [95, 95]
    assert [r["cell0"][0] for r in le["cfar"]] == pytest.approx([1.23e-4, 1.32e-4], rel=0.02) and [r["loss_db"][0] for r in le["slow"]] == pytest.approx([0.002, 0.008], abs=0.002)
    # the TRN field: at the worst lag (91) the sidelobe is 5 / 11 dB over a cell's noise; cell 0 alarms 13 / 200 times as
    # often as a cell without the direct path, cells +-1 1.7 / 7.6 times; the slow target needs 0.07 / 0.22 dB more
    assert [r["at_target_db"][0] for r in te["levels"]] == pytest.approx([-5.04, -0.10], abs=0.02)
    assert [r["worst_db"][0] for r in te["levels"]] == pytest.approx([4.99, 10.80], abs=0.02) and [r["worst_lag_chips"] for r in te["levels"]] == [91, 91]
    assert [r["cell0"][0] for r in te["cfar"]] == pytest.approx([1.53e-3, 2.37e-2], rel=0.02) and [r["beside"][0] for r in te["cfar"]] == pytest.approx([2.00e-4, 9.08e-4], rel=0.02)
    assert [r["worst"]["cell0"][0] for r in te["cfar"]] == pytest.approx([4.88e-2, 0.690], rel=0.02)
    assert [r["loss_db"][0] for r in te["slow"]] == pytest.approx([0.069, 0.219], abs=0.005)
    # ---- the estimate made anew on every packet (the case mmw60_trx's entry was read on; ROADMAP item 9 (8), 2026-12-12):
    # every packet its own Gaussian draw of the estimate's rms, turned back by its own peak.  Law 4 for the level in the
    # cells off zero Doppler: budget.anew_sidelobes against the simulator with an offset per packet, 16 frames
    for f in (lcef, trn):
        an = f["at_estimate"]["every_packet_anew"]
        assert an["spread_db"] == pytest.approx(-16.30, abs=0.01) and an["frames"] == 16 and an["rms_hz"] == est["rms_hz"] and an["target_lag_chips"] == 29
        # 976 cells a lag share the 1024 draws' own scatter (3 %: 0.14 dB at one sigma); the same draws on both fields
        assert an["elsewhere"]["cells_averaged"] == 976 and an["elsewhere"]["roads_db"] < 0.4
        assert all(abs(an["elsewhere"][k][0] - an["elsewhere"][k][1]) < 0.4 for k in ("worst_db", "at_target_db", "mean_db"))
        # what is alike in every packet stays in cell 0 and beside it: at the worst lag of the spread part there is none of
        # it, so all three kinds of cell read alike there; cell 0 has 16 samples a lag, cells +-1 32
        assert an["cell0"]["worst_db"][0] == pytest.approx(an["elsewhere"]["worst_db"][0], abs=0.01) and an["beside"]["worst_db"][0] == pytest.approx(an["elsewhere"]["worst_db"][0], abs=0.01)
        assert all(abs(an[name][k][0] - an[name][k][1]) < 1.5 for name in ("cell0", "beside") for k in ("worst_db", "at_target_db", "mean_db"))
        # the first-order step it replaces (no turn back by the peak) was 0.05 dB off: the peak's own skirt turns with the peak
        assert an["first_order_db"]["worst"] == pytest.approx(an["elsewhere"]["worst_db"][0], abs=0.06) and an["first_order_db"]["mean"] == pytest.approx(an["elsewhere"]["mean_db"][0], abs=0.06)
    la, ta = lcef["at_estimate"]["every_packet_anew"], trn["at_estimate"]["every_packet_anew"]
    assert ta["worst_lag_chips"] == 91 and la["worst_lag_chips"] == 95
    assert ta["elsewhere"]["worst_db"] == pytest.approx([-11.38, -11.21], abs=0.02) and ta["elsewhere"]["mean_db"] == pytest.approx([-22.55, -22.38], abs=0.02)
    assert ta["elsewhere"]["at_target_db"][0] == pytest.approx(-23.27, abs=0.02) and la["elsewhere"]["worst_db"] == pytest.approx([-34.36, -34.19], abs=0.02)
    # the TRN field's cell 0 at the target's lag: the level without an offset (-19.2 dB) and the spread part (-23.3 dB) by power
    assert ta["cell0"]["at_target_db"][0] == pytest.approx(db(10 ** -1.922 + 10 ** -2.327), abs=0.03)
    # so every cell's floor is up 0.31 dB at the worst lag and 0.02 dB at the target's and over the lags -- not three cells alarming
    assert [ta["rise_db"][k] for k in ("worst", "at_target", "mean")] == pytest.approx([0.305, 0.020, 0.024], abs=0.003) and max(la["rise_db"].values()) < 0.002
    # false alarms a cell, closed form only: the slow cells as without an offset (1.20e-4 / 1.18e-4), not the held offset's
    # 1.53e-3 / 2.00e-4; every other cell 1.6 times at the worst lag, where 8200 cells of the maps would hold 1.6 alarms
    fa = ta["false_alarms"]
    assert (fa["cell0"], fa["beside"], fa["elsewhere"]) == (pytest.approx(1.21e-4, rel=0.01), pytest.approx(1.19e-4, rel=0.01), pytest.approx(1.20e-4, rel=0.01))
    assert fa["elsewhere_worst"] == pytest.approx(1.90e-4, rel=0.01) and fa["cells_at_worst_lag"] == 8200 and fa["elsewhere_worst"] * fa["cells_at_worst_lag"] < 2
    assert all(v == pytest.approx(1.20e-4, rel=0.01) for k, v in la["false_alarms"].items() if k != "cells_at_worst_lag")
    text = studies.render(st)
    assert "== 15. row C: the direct path with a carrier offset left on it" in text and "already without an offset" in text
    assert "the estimate's rms: 1.59 kHz" in text and "its 95 % point: 3.13 kHz" in text and "the estimate made anew on every packet" in text
    assert "closed form only (1.20e-04 without the direct path)" in text and "too few to count" in text


def test_the_closed_forms_under_the_offset_study_reduce_to_the_ones_they_extend():
    """``offset_sidelobes`` without an offset is the path itself; ``cfar_pd_on_a_steady_level`` with nothing steady in the
    map is fmcw_radar's ``cfar_pd`` on the ay rows' map.  On row A's it is not, since fmcw_radar 0.2.44: ``cfar_pd`` is
    the CFAR's decision itself there, this is the first-order form it replaced (0.900 against 0.921 at 12.24 dB)."""
    import numpy as np

    from jcas60 import body, budget as B, config
    from jcas60.vendor.fmcw_radar.processing import cfarstats
    s = config.setup()
    sb = s.bistatic
    for field, own_db in ((s.field, -0.0115), (s.trn_field, -13.93)):
        assert abs(B.offset_sidelobes(sb, field, 0.0, [0])[0]) == pytest.approx(1.0, abs=1e-12)
        # 50 kHz turns the chips inside a packet: nothing on the L-CEF's 1024 chips, past the first null of the TRN field's 46080
        assert 20 * math.log10(abs(B.offset_sidelobes(sb, field, 5e4, [0])[0])) == pytest.approx(own_db, abs=0.005)
        # inside the zero-sidelobe zone, without an offset, only the window's skirt is left
        inside = np.abs(B.offset_sidelobes(sb, field, 0.0, np.arange(30, field.zero_sidelobe_chips - 10)))
        assert inside.max() < 1e-4
        # the form does not go by which lags are asked for: the path's own main lobe is in the sum whichever they are
        whole = B.offset_sidelobes(sb, field, 5e3, np.arange(-8, field.zero_sidelobe_chips))
        assert abs(B.offset_sidelobes(sb, field, 5e3, [18])[0] - whole[18 + 8]) < 1e-6 < abs(whole[18 + 8])
        # an offset drawn anew on every packet: with no spread it is the path without an offset, nothing varying; a small
        # spread varies the sidelobe in proportion to it (a tenth of the spread: a hundredth of the variance), and where
        # the pair cancels without an offset (91 chips on the TRN field, 95 on the L-CEF) nothing is alike from packet to packet
        lags = np.arange(-8, field.zero_sidelobe_chips)
        mean2, var = B.anew_sidelobes(sb, field, 0.0, lags)
        assert np.allclose(mean2, np.abs(B.offset_sidelobes(sb, field, 0.0, lags)) ** 2, atol=1e-18) and var.max() < 1e-30
        (m1, v1), (_, v2) = B.anew_sidelobes(sb, field, 1e3, lags), B.anew_sidelobes(sb, field, 1e2, lags)
        k = int(np.argmax(v1[26:])) + 26
        assert v1[k] / v2[k] == pytest.approx(100.0, rel=0.01) and m1[k] < v1[k] / 10
        # turned back by its own peak, the path's own lag does not vary: a hundredth of a percent of its power at 1 kHz
        assert v1[8] < 1e-4 and m1[8] == pytest.approx(1.0, abs=0.01)
    stats = B.cfar_statistics(sb, 1e-4)
    for snr_db in (8.0, 12.0, 14.0):
        assert B.cfar_pd_on_a_steady_level(snr_db, stats) == pytest.approx(float(cfarstats.cfar_pd(snr_db, stats)[0]), abs=1e-4)
    assert stats["cut_correlation"] < 1e-6 and stats["tone_leak"] < 1e-5                      # no padding, a guard past the main lobe: next to nothing for the two forms to differ on
    # row A's map (cells padded four times, a guard of half a range cell): the test cell's noise is in the training cells
    # and so is the target's own main lobe.  The first-order form adds those as powers; the decision has their beat too
    st_a = body.cfar_a(1e-4)[0]
    assert st_a["cut_correlation"] > 0.01 and st_a["tone_leak"] > 0.005
    first, now = [B.cfar_pd_on_a_steady_level(x, st_a) for x in (8.0, 12.0, 12.24, 14.0)], [float(cfarstats.cfar_pd(x, st_a)[0]) for x in (8.0, 12.0, 12.24, 14.0)]
    assert [round(x, 3) for x in first] == [0.256, 0.875, 0.900, 0.991] and [round(x, 3) for x in now] == [0.243, 0.896, 0.921, 0.996]
    assert float(cfarstats.cfar_snr_for_pd(0.9, st_a)) == pytest.approx(12.03, abs=0.005)       # 12.24 by the first-order form: 0.21 dB more
    # a level in the cell at any phase costs detections near Pd 0.9.  A ring 1 dB up costs less than 1 dB of SNR: the
    # threshold is 1 dB up and the cell's own noise is not
    assert B.cfar_pd_on_a_steady_level(12.0, stats, level=1.0) < B.cfar_pd_on_a_steady_level(12.0, stats) - 0.02
    assert B.cfar_pd_on_a_steady_level(12.0, stats) + 0.01 < B.cfar_pd_on_a_steady_level(13.0, stats, ring=10 ** 0.1 - 1) < B.cfar_pd_on_a_steady_level(13.0, stats) - 0.01


def test_an_offset_per_packet_is_the_one_simulator_and_fills_every_doppler_cell():
    """``Options.cfo_packets_hz``: with the same value on every packet it is ``cfo_hz`` bit for bit (one line of the
    simulator, not a second one); with a draw per packet the direct path's sidelobe leaves the three cells a path that
    stands still fills (law 4's simulated road for the estimate made anew on every packet)."""
    import numpy as np

    from jcas60 import budget as B, config
    from jcas60 import regulatory as R
    from jcas60 import table as T
    s = config.setup()
    sb, bench = s.bistatic, studies._bench(s)
    sim, eirp = bench.sim_for(s.field, "bistatic"), R.readings(s.bistatic)[0].eirp_dbm
    _, _, st = bench.paths("bistatic", B.link(sb, "bistatic", eirp, field=s.field), T.strong_path_dbm(sb, "bistatic", eirp).value)
    m = int(sb.n_packets.value)
    mid, col = m // 2, 95 * sim.osr - sim.lag_lo                                   # the L-CEF's worst lag read
    held = sim.frame([st], bench.options("bistatic", noise=False, cfo_hz=2e3), 0).rd
    alike = sim.frame([st], bench.options("bistatic", noise=False, cfo_packets_hz=(2e3,) * m), 0).rd
    assert np.array_equal(held, alike)
    draws = tuple(float(x) for x in np.random.default_rng(1).standard_normal(m) * 2e3)
    anew = np.abs(sim.frame([st], bench.options("bistatic", noise=False, cfo_packets_hz=draws), 0).rd[:, col]) ** 2
    held = np.abs(held[:, col]) ** 2
    far = np.abs(np.arange(m) - mid) > 1
    assert held[far].max() < 1e-12 * held[mid]                                     # the window's nulls: nothing but rounding
    # spread over the cells 16.3 dB under the variance: one frame's 61 cells average within 2 dB of that
    assert db(float(anew[far].mean()) / float(held[mid])) == pytest.approx(-16.3, abs=2.0)


def test_a_reading_of_0_db_prints_the_same_on_every_platform():
    """The data-ahead table's 0 dB cells are the target's own peak, ~1e-13 dB either side of 0 depending on the FFT
    build: on Python 3.10 / numpy 2.2.6 it printed 0.0 where 3.13 / numpy 2.5.3 printed -0.0 (PR #27's first CI run)."""
    assert {f"{studies._no_signed_zero(x):.1f}" for x in (-1e-13, 0.0, -0.0, 1e-13)} == {"0.0"}
    assert f"{studies._no_signed_zero(-0.26):.1f}" == "-0.3"


# ----------------------------------------------------------------------------- 16. the TRN row on bonded channels
def test_law4_on_bonded_channels_the_cell_is_n_times_finer_and_the_two_roads_agree(st):
    b = st["bonded"]
    rows = b["rows"]
    assert [r["channels"] for r in rows] == [[2], [1, 2], [2, 3], [1, 2, 3, 4]]
    one = rows[0]
    for r in rows:
        n = r["n_cb"]
        assert n == len(r["channels"]) and r["chip_rate_hz"] == n * b["single_chip_rate_hz"]
        assert r["cell_m"] == pytest.approx(one["cell_m"] / n, rel=1e-12)
        assert r["field_s"] == pytest.approx(one["field_s"], rel=1e-12)                 # the field lasts as long on any number of channels
        assert r["golay_length"] == r["trn_bl"] * n == (256 if n == 1 else 512)
        # law 4: SNR on the grid, and the -3 dB width at rest and moving, by the closed form and by the simulation
        assert abs(r["paths_delta_db"]) < 0.1, (r["name"], r["paths_delta_db"])
        assert r["width_sim_m"] == pytest.approx(r["width_m"], rel=2e-3)
        assert r["width_moving_sim_m"] == pytest.approx(r["width_moving_m"], rel=2e-3)
        assert r["width_moving_m"] >= r["width_m"]
        # the cell's SNR at an equal EIRP does not go by the number of channels: more chips, as much more noise
        assert r["readings"][0]["snr_cell_db"] == pytest.approx(one["readings"][0]["snr_cell_db"], abs=0.2)
    assert [round(r["cell_m"] * 100, 2) for r in rows] == [8.52, 4.26, 4.26, 2.13]
    assert [round(r["width_m"] * 100, 2) for r in rows] == [10.19, 5.09, 5.09, 2.55]
    assert [round(r["width_moving_m"] * 100, 2) for r in rows] == [10.19, 5.10, 5.10, 2.57]
    a = b["row_a"]
    # two channels: as processed the lobe is narrower than row A's, though c / 2B is not; four channels are finer either way
    assert rows[1]["width_m"] < a["width_m"] < one["width_m"] and rows[1]["cell_m"] > a["cell_m"] > rows[3]["cell_m"]
    # four channels take TRN_BL = 128 (no pair of 1024 in the entries): the clean range is half the table's
    assert rows[3]["clean_m"] == pytest.approx(one["clean_m"] / 2) and rows[1]["clean_m"] == pytest.approx(one["clean_m"])
    # the wide channel's preamble is longer: the air share is up a little, the same for every placement
    assert one["air_share"] < rows[1]["air_share"] == rows[2]["air_share"] == rows[3]["air_share"] < 1.1 * one["air_share"]


def test_law3_each_bonded_placement_is_held_to_the_tier_its_own_band_falls_in(st):
    b = st["bonded"]
    rows = b["rows"]
    comm, radar = [r["readings"][0] for r in rows], [r["readings"][1] for r in rows]
    assert [c["name"] for c in comm] == ["communication limit"] * 4 and [d["name"] for d in radar] == ["radar limit"] * 4
    assert [c["eirp_dbm"] for c in comm] == [22.0] * 4
    # channels 1+2 end at 61.56 GHz: the tier the single channel has; 2+3 reach 63.72: row A's tier and cap; four
    # channels pass 64 GHz and are left with the default tier, whose conducted limit governs through the antenna gain
    assert [d["eirp_dbm"] for d in radar] == [20.0, 20.0, 14.0, 0.0]
    assert radar[1]["tier"] == radar[0]["tier"] and radar[2]["tier"] == b["row_a"]["tier"] and radar[2]["eirp_dbm"] == b["row_a"]["eirp_dbm"]
    assert radar[3]["tier"].startswith("default") and radar[3]["cap_kind"] == "peak EIRP, through the tier's conducted limit"
    assert [d["cap_kind"] for d in radar[:3]] == ["peak EIRP"] * 3 and radar[3]["backoff_db"] == 22.0
    for d in radar[:3]:
        assert d["off_time_have_s"] >= d["off_time_required_s"]
    assert radar[3]["off_time_required_s"] is None
    assert [round(d["snr_cell_db"], 2) for d in radar] == [42.36, 42.53, 36.23, 22.23]
    assert [round(d["range_snr_m"], 1) for d in radar] == [27.9, 28.2, 20.0, 9.1]
    # at the same tier and cap the ay field on channels 2+3 is under row A's SNR
    assert radar[2]["snr_cell_db"] < b["row_a"]["snr_db"] - 6.0
    # the sensitivity row: a dB of noise figure is a dB of SNR
    for r in rows:
        assert [x for x, _ in r["readings"][0]["nf_extra"]] == b["nf_extra_db"]
        assert all(v == pytest.approx(r["readings"][0]["snr_cell_db"] - x) for x, v in r["readings"][0]["nf_extra"])


def test_law4_on_bonded_channels_the_leakages_phase_noise_sets_the_isolation(st):
    b = st["bonded"]
    rows = b["rows"]
    one = rows[0]
    assert one["binding"] == "ADC quantisation" and all(r["binding"] == "LO phase noise on the leakage" for r in rows[1:])
    for r in rows:
        octaves = math.log2(r["n_cb"])
        # the converter model loses half a bit an octave: its noise in the band grows as the band does, the isolation stays;
        # at a bit an octave every doubling costs 3 dB more
        assert r["need_adc_db"] == pytest.approx(one["need_adc_db"], abs=1e-9)
        assert r["need_adc_worse_db"] - one["need_adc_worse_db"] == pytest.approx(db(2.0) * octaves, abs=1e-9)
        assert r["need_compression_db"] == pytest.approx(one["need_compression_db"], abs=0.05)      # the envelope's: not the band's
        # both roads on what the ADC and the LO add to the floor at the isolation there is
        assert abs(r["adc_rise_sim_db"] - r["adc_rise_closed_db"]) < 0.1, r["name"]
        assert abs(r["pn_rise_sim_db"] - r["pn_rise_closed_db"]) < 0.3, r["name"]
        assert (r["isolation_db"] >= r["need_db"]) == (r["n_cb"] == 1)
    assert [round(r["need_pn_db"], 1) for r in rows] == [37.2, 42.8, 42.8, 44.1]
    assert [round(r["need_db"] - r["isolation_db"], 1) for r in rows] == [-0.3, 2.8, 2.8, 4.1]
    # inside the LO file's plateau the residue goes as the band cubed (the cancellation rises as f^2): 9 dB an octave,
    # less once the band reaches past the plateau
    lp = b["lo_plateau"]
    assert lp["to_hz"] == pytest.approx(2.91e9, rel=0.01) and lp["level_dbchz"] == pytest.approx(-133.9, abs=0.05) and lp["past_dbchz"] == -150.0
    assert rows[1]["pn_residual_dbc"] - one["pn_residual_dbc"] == pytest.approx(8.57, abs=0.05)
    assert rows[3]["pn_residual_dbc"] - rows[1]["pn_residual_dbc"] == pytest.approx(4.33, abs=0.05)
    assert one["lo_at_half_rate_dbchz"] == pytest.approx(lp["level_dbchz"], abs=0.01) and rows[3]["lo_at_half_rate_dbchz"] == lp["past_dbchz"]


def test_the_trn_field_on_bonded_channels_keeps_its_clean_zone():
    """N_CB channels: every block is a Golay sequence TRN_BL x N_CB long; inside one block either way the correlated
    blocks leave nothing but the peak."""
    import numpy as np

    from jcas60 import field as F
    f = F.trn(1, (2, 3, 4, 5), "long", 2)
    assert f.zero_sidelobe_chips == 512 and f.chips.size == F.trn_r_subfields_per_unit() * 6 * 512 and f.n_correlated == f.chips.size * 4 // 6
    assert np.array_equal(F.trn(1, (2, 3, 4, 5), "long").chips, F.trn(1, (2, 3, 4, 5), "long", 1).chips)
    for delay in (0, 1, 200, 511, 512):
        got = sum(np.vdot(ref, f.chips[start - delay: start - delay + len(ref)]) for start, ref in f.windows)
        assert abs(got - (f.n_correlated if delay == 0 else 0.0)) < 1e-9, delay
