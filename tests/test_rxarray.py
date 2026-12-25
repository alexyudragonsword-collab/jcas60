"""Milestone 1's second step, a receive array (example 03): what it concluded, held."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from jcas60 import ENGINE_BANNER, arrays, config, rxarray, table
from jcas60 import wavesim as W
from jcas60.physconst import db

REPO = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def rx():
    return rxarray.build()


def _cell(rx, n, limit, field):
    return next(f for r in rx["ways"] if r["n"] == n for p in r["readings"] if p["limit"] == limit for f in p["fields"] if f["field"] == field)


def test_example_03_prints_the_expected_output(rx):
    want = (REPO / "examples" / "expected" / "03_receive_array.txt").read_text(encoding="utf-8")
    assert want.splitlines()[0] == ENGINE_BANNER and rxarray.render(rx) == want


def test_one_element_is_example_02s_and_the_swept_column_is_example_02(rx):
    """Law 2: the receive array stands on example 02's front end (the table's, with one element's gains); N = 1 is
    example 02's one element in every column, and the transmit-swept column is example 02's SNR."""
    t, ar = table.build(), arrays.build()
    assert rx["setup"] is ar["setup"] is arrays.setup() and rx["element_dbi"] == (3.5, 3.5)
    for p, q in zip(rx["ways"][0]["readings"], next(x for x in ar["rows"] if x["n"] == 1)["readings"]):
        for f, g in zip(p["fields"], q["fields"]):
            for k in ("rx_only_db", "tx_swept_db", "tx_swept_equal_air_db", "both_db"):
                assert f[k] == pytest.approx(f["one_antenna_db"], abs=1e-9), k
            assert f["one_antenna_db"] == pytest.approx(g["snr_cell_db"], abs=1e-9)
    # with the table's single antenna the closed forms are the table's: section 9's last row
    single = rx["sensitivity"][-1]
    row_b = next(r for r in t["rows"] if r.get("limit") == rx["ways"][0]["readings"][0]["limit"] and r.get("field") == "L-CEF" and r["kind"] == "monostatic")
    assert single["snr_one_db"] == pytest.approx(row_b["link"].snr_grid_db.value + 4.0 * db(math.cos(math.radians(20.0))), abs=1e-9)
    for r in rx["ways"]:
        a = next(x for x in ar["rows"] if x["n"] == r["n"])
        assert r["beams"] == a["beams"]
        for p, q in zip(r["readings"], a["readings"]):
            for f, g in zip(p["fields"], q["fields"]):
                assert f["tx_swept_db"] == pytest.approx(g["snr_cell_db"], abs=1e-9)


def test_law3_receive_gain_is_not_capped_and_transmit_gain_is(rx):
    """The receive array adds 10 log10(N) under both readings; the transmit array nothing past either limit (one
    element of 3.5 dBi is under both: the radar limit is reached at two)."""
    comm, radar = (p["limit"] for p in rx["ways"][0]["readings"])
    for r in rx["ways"]:
        for limit in (comm, radar):
            for field in ("L-CEF", "TRN field"):
                f = _cell(rx, r["n"], limit, field)
                assert f["rx_only_db"] - f["one_antenna_db"] == pytest.approx(db(r["n"])) == pytest.approx(f["both_db"] - f["tx_swept_db"])
                assert f["tx_swept_equal_air_db"] == pytest.approx(f["tx_swept_db"] - db(r["beams"]))
        if r["n"] > 1:
            assert _cell(rx, r["n"], radar, "L-CEF")["tx_swept_db"] == _cell(rx, 2, radar, "L-CEF")["tx_swept_db"]
    assert _cell(rx, 8, comm, "L-CEF")["rx_only_db"] == _cell(rx, 8, radar, "L-CEF")["rx_only_db"] == pytest.approx(25.62, abs=0.006)
    assert _cell(rx, 8, comm, "TRN field")["both_db"] == pytest.approx(58.45, abs=0.006) and _cell(rx, 16, comm, "L-CEF")["tx_swept_db"] == pytest.approx(40.67, abs=0.006)


def test_at_the_same_air_time_sweeping_buys_what_receiving_buys_and_costs_the_doppler_axis(rx):
    """Until the cap: N transmitters swept, each beam given 1 / N of the packets, come to the receive array's SNR
    (with 3.5 dBi elements no N of section 1 reaches the communication limit) with N times coarser velocity
    resolution; under the radar reading the sweep falls behind from two elements on."""
    comm, radar = (p["limit"] for p in rx["ways"][0]["readings"])
    for n in (2, 4, 8, 16):
        f = _cell(rx, n, comm, "L-CEF")
        assert f["tx_swept_equal_air_db"] == pytest.approx(f["rx_only_db"], abs=1e-9)
    r8 = _cell(rx, 8, radar, "L-CEF")
    assert r8["rx_only_db"] - r8["tx_swept_equal_air_db"] == pytest.approx(2.0 * db(8) - 4.5, abs=1e-9)    # 18 dB less the 4.5 the cap leaves
    row = next(r for r in rx["ways"] if r["n"] == 8)
    assert row["velocity_res_equal_air_mps"] == pytest.approx(8 * row["velocity_res_mps"]) == pytest.approx(3.10, abs=0.006)


def test_law4_the_combined_chains_give_the_closed_forms_snr(rx):
    c = rx["combination"]
    assert c["n"] == 8 and c["theta_deg"] == 20.0 and c["pattern_db"] == pytest.approx(4.0 * db(math.cos(math.radians(20.0))))
    assert abs(c["snr_one_sim_db"] - c["snr_one_closed_db"]) < 0.3 and abs(c["snr_sim_db"] - c["snr_closed_db"]) < 0.3
    assert c["gain_closed_db"] == pytest.approx(9.03, abs=0.006) and abs(c["gain_sim_db"] - c["gain_closed_db"]) < 0.3


def test_law4_the_direction_from_one_frame_meets_the_cramer_rao_bound(rx):
    """Maximum likelihood on the combined cell against the bound: the rms error within the scatter of 32 frames
    (about 13 %) above it, no bias, and a small fraction of the beam (2.6 % with 3.5 dBi elements; 0.6 % at 10 dBi)."""
    c = rx["combination"]
    assert c["angle_bound_deg"] == pytest.approx(0.3779, abs=5e-4)          # 0.3693 at the 40 dB gain setting (0.20 dB more SNR); 0.3438 without the range window
    assert 0.8 < c["angle_rms_deg"] / c["angle_bound_deg"] < 1.35
    assert abs(c["angle_mean_deg"]) < 3.0 * c["angle_bound_deg"] / math.sqrt(c["trials"]) and c["angle_rms_deg"] < c["beamwidth_deg"] / 30.0
    s = rx["setup"]
    g = arrays.geometry(s, 8)
    assert rxarray.angle_bound_deg(s, g, 20.0, 30.0) / rxarray.angle_bound_deg(s, g, 20.0, 36.0) == pytest.approx(10 ** 0.3, rel=1e-9)


def test_law4_the_leakage_in_every_chain(rx):
    """Each chain has its own limiter and ADC, so alone it needs one antenna's isolation (39.68 dB, by the ADC at the
    36 dB gain setting; compression alone 37.90 dB -- the part no combiner relaxes -- and the LO's phase noise alone
    37.20 dB.  At the 40 dB setting compression bound, 41.90 dB); combined, the phase-noise residue follows the
    leakage through the combiner.  Closed form against the simulated chains in three cases."""
    k = rx["leakage"]
    t = table.build()
    cost = t["monostatic"][0]["cost"]
    assert k["need_db"] == cost.need_db.value == pytest.approx(39.68, abs=0.006) and k["binding"] == cost.binding == "ADC quantisation"
    assert k["need_compression_db"] == cost.need_compression_db.value == pytest.approx(37.90, abs=0.006) and k["need_compression_db"] < k["need_db"]
    assert k["need_pn_db"] == cost.need_pn_db.value == pytest.approx(37.20, abs=0.006)
    assert abs(k["no_leak_sim_db"] - k["no_leak_closed_db"]) < 0.3
    # one chain with the leakage sits at 12.6 dB of SNR, where the simulated peak reads high (+0.79 dB here, +0.80 until
    # the x10 LO's profile was re-exported, mmw60_trx 4a52a1b; +0.52 at the 40 dB gain setting, +0.84 before the range
    # window, +1.03 on the former LO at 10 dB of SNR: cairn/LOG.md 2026-12-04); with the target 20 dB up the roads agree
    # and the floor does not move
    assert k["one_chain_sim_db"] - k["one_chain_closed_db"] == pytest.approx(0.79, abs=0.01)
    assert abs(k["one_chain_loud_sim_db"] - k["one_chain_loud_closed_db"]) < 0.2 and abs(k["one_chain_floor_moves_db"]) < 0.05
    look, skirt, null = k["cases"]
    # law 4's line.  The three cases average 4 frames (per-frame scatter about 0.6 dB): +0.55 / -0.24 / +0.06 dB here
    # (+0.09 / -0.03 / -0.11 at the 40 dB gain setting; +0.51 / -0.03 / -0.17 before the range window; +0.92 / -0.52
    # / -0.37 on the former LO, 4 dB more phase noise on the leakage: cairn/LOG.md 2026-12-06)
    for q in k["cases"]:
        assert abs(q["snr_sim_db"] - q["snr_closed_db"]) < 1.0, q["name"]
    assert [round(q["snr_sim_db"] - q["snr_closed_db"], 2) for q in k["cases"]] == [0.55, -0.24, 0.06]
    assert (look["share"], skirt["share"], null["share"]) == (1.0, 1.0 / 8, 0.0) and look["direction_deg"] == 20.0 < skirt["direction_deg"] < null["direction_deg"]
    assert look["snr_closed_db"] < skirt["snr_closed_db"] < null["snr_closed_db"] < k["no_leak_closed_db"]
    gain = [q["snr_closed_db"] - k["one_chain_closed_db"] for q in k["cases"]]
    assert gain == pytest.approx([6.23, 9.03, 9.64], abs=0.02)              # the array's 9.03 dB: less, all of it, more
    assert skirt["snr_closed_db"] - k["one_chain_closed_db"] == pytest.approx(db(8), abs=1e-6)
    # the skirt's direction is where arraytx's array factor has fallen to 1 / N
    from jcas60.vendor.mmw60.arraytx import beam as BM
    iso = arrays.geometry(rx["setup"], 8, "isotropic")
    a = BM.array_factor_cw(iso, 20.0, 0.0, np.array([skirt["direction_deg"], null["direction_deg"], 20.0]), "phase")
    assert (a[0] / a[2]) ** 2 == pytest.approx(1.0 / 8, rel=1e-6) and (a[1] / a[2]) ** 2 < 1e-20


def test_the_chains_share_the_lo_and_nothing_else():
    """The simulator's second noise stream: with it unset a frame is what it was; two chains with the same seed and
    different noise seeds have the same phase noise and different thermal noise."""
    s = config.setup()
    sim = W.Simulator(s)
    p = [W.Path(-60.0, 3.0e-8, 0.0)]
    quiet = [sim.frame(p, W.Options(seed=1, noise_seed=k, lo="shared", noise=False, n_packets=2)).cir for k in (2, 3)]
    assert np.array_equal(quiet[0], quiet[1])
    noisy = [sim.frame(p, W.Options(seed=1, noise_seed=k, n_packets=2)).cir for k in (2, 3)]
    assert not np.allclose(noisy[0], noisy[1])
    assert np.array_equal(sim.frame(p, W.Options(seed=1, n_packets=2)).cir, sim.frame(p, W.Options(seed=1, noise_seed=None, n_packets=2)).cir)


# ----------------------------------------------------------------------------- 4. a null on the leakage
def _null_row(rx, share):
    return next(r for r in rx["nulling"]["rows"] if r["share"] == share)


def test_law4_three_combiners_on_the_same_frames(rx):
    """Closed form against the simulated chains for every combiner at every share of the leakage: within law 4's 1 dB
    but one cell, named below.  At the 36 dB gain setting the other 13 read from -0.24 to +0.61 dB, the most where
    the leakage sits at the look (18.8 dB of SNR, 4 frames).  (At the 40 dB setting all 14 read -0.36 to +0.15 dB;
    without the range window the most +0.53 dB; on the former LO, with 4 dB more phase noise on the leakage, 0.35
    to 0.70 dB low: that part went with the phase noise, LOG 2026-12-06.)"""
    z = rx["nulling"]
    assert [r["share"] for r in z["rows"]] == [1.0, 0.9, 0.5, 0.125, 0.0] and z["floor_cells"] > 1000 * z["n"]
    gaps = {}
    for r in z["rows"]:
        for how, m in r["methods"].items():
            if m["snr_closed_db"] is None:
                assert (how, r["share"], m["snr_sim_db"]) == ("projected", 1.0, None)
                continue
            gap = m["snr_sim_db"] - m["snr_closed_db"]
            gaps[(r["share"], how)] = gap
    # law 4's line, with the one cell that crosses it named: the projected combiner at 0.9 sits at 12 dB of SNR and
    # its 4 frames read +1.35 dB (+1.36 until the x10 LO's profile was re-exported, mmw60_trx 4a52a1b).  Looked into,
    # not tuned (cairn/LOG.md 2026-12-07, on the profile before): the same cell on 16 frames was -0.06 dB, and its four
    # sets of 4 frames read 13.56 / 12.16 / 11.51 / 10.85 dB -- the examples print the first set (13.55 now).
    # leak_frames stays 4; the ROADMAP holds it.
    assert len(gaps) == 14 and gaps.pop((0.9, "projected")) == pytest.approx(1.35, abs=0.01)
    assert all(abs(g) < 1.0 for g in gaps.values())
    assert min(gaps.values()) == pytest.approx(-0.24, abs=0.01) and max(gaps, key=gaps.get) == (1.0, "adaptive")
    assert all(-0.25 < g < 0.62 for g in gaps.values())
    conv = [_null_row(rx, x)["methods"]["conventional"]["snr_closed_db"] for x in (1.0, 0.5, 0.125, 0.0)]
    assert conv == pytest.approx([18.79, 20.17, 21.60, 22.20], abs=0.006)
    # section 3's cases are these rows' conventional column
    for q in rx["leakage"]["cases"]:
        assert _null_row(rx, q["share"])["methods"]["conventional"]["snr_closed_db"] == pytest.approx(q["snr_closed_db"], abs=1e-9)
        assert _null_row(rx, q["share"])["methods"]["conventional"]["snr_sim_db"] == pytest.approx(q["snr_sim_db"], abs=1e-9)


def test_the_projected_null_takes_the_leakage_out_and_pays_in_gain_at_the_look(rx):
    """The leakage read off the zero-Doppler ridge is good to better than 40 dB; what the null costs is the share of
    the look that lay along the leakage -- 10 log10(1 - share) -- so it is blind at the look and loses near it."""
    for r in rx["nulling"]["rows"]:
        m = r["methods"]["projected"]
        assert m["leak_left_db"] < -40.0
        if r["share"] < 1.0:
            assert m["look_gain_db"] == pytest.approx(db(1.0 - r["share"]), abs=0.01) == pytest.approx(r["look_gain_projected_closed_db"], abs=0.01)
        else:
            assert m["look_gain_db"] < -40.0 and r["look_gain_projected_closed_db"] is None
        assert r["methods"]["conventional"]["look_gain_db"] == 0.0
    gain = {x: _null_row(rx, x)["methods"]["projected"]["snr_closed_db"] - _null_row(rx, x)["methods"]["conventional"]["snr_closed_db"] for x in (0.9, 0.5, 0.125, 0.0)}
    assert gain[0.9] == pytest.approx(-6.83, abs=0.02) and gain[0.5] == pytest.approx(-0.98, abs=0.02) and gain[0.125] == pytest.approx(0.025, abs=0.005)
    assert gain[0.0] == pytest.approx(0.0, abs=1e-9)


def test_the_adaptive_combiner_is_never_under_the_other_two(rx):
    """R^-1 a is the best any weights do: on both roads it is at least the conventional and the projected figure
    (the simulated ones within the frames' scatter), and at the look, where no null can be placed, it is the
    conventional combiner."""
    for r in rx["nulling"]["rows"]:
        m = r["methods"]
        others = [m[h]["snr_closed_db"] for h in ("conventional", "projected") if m[h]["snr_closed_db"] is not None]
        assert m["adaptive"]["snr_closed_db"] >= max(others) - 1e-9
        assert m["adaptive"]["snr_sim_db"] >= max(m[h]["snr_sim_db"] for h in ("conventional", "projected") if m[h]["snr_sim_db"] is not None) - 0.1
        assert m["adaptive"]["snr_closed_db"] <= rx["nulling"]["null_limit_closed_db"] + 1e-9 < rx["nulling"]["no_leak_closed_db"]
    look = _null_row(rx, 1.0)["methods"]
    assert look["adaptive"]["snr_closed_db"] == pytest.approx(look["conventional"]["snr_closed_db"], abs=1e-9)
    assert _null_row(rx, 0.5)["methods"]["adaptive"]["snr_closed_db"] == pytest.approx(20.82, abs=0.006)


def test_what_a_null_cannot_give_back_is_the_limiters_and_the_adcs(rx):
    """The ceiling under a perfect null is short of the undisturbed array by two things in every chain, ahead of any
    combiner: the limiter takes the echo further down than the thermal floor, and the ADC's noise lifts that floor.
    On the table's 36 dB gain setting the ADC's is the larger part (the same ADC that binds the isolation, section 3)."""
    z, k = rx["nulling"], rx["leakage"]
    parts = z["null_limit_parts_db"]
    assert parts["limiter"] > 0.0 and parts["adc"] > 0.0
    assert z["no_leak_closed_db"] - z["null_limit_closed_db"] == pytest.approx(parts["limiter"] + parts["adc"], abs=1e-9)
    assert parts["limiter"] == pytest.approx(0.47, abs=0.006) and parts["adc"] == pytest.approx(1.33, abs=0.006)
    assert parts["adc"] > parts["limiter"] and k["need_db"] > k["need_compression_db"]


def test_a_null_costs_one_beams_worth_whatever_the_leakage_looks_like(rx):
    """Parseval over the N orthogonal beams: the shares of any vector sum to one, so the projected null's gain,
    averaged over the beams, is 1 - 1 / N -- no model of the leakage's phases needed."""
    z = rx["nulling"]
    assert z["mean_gain_closed_db"] == pytest.approx(db(1.0 - 1.0 / 8)) == pytest.approx(-0.58, abs=0.006)
    assert set(z["beam_sums"]) == {"a plane wave's phases", "random gains and phases"}
    for v in z["beam_sums"].values():
        assert v["sum"] == pytest.approx(1.0, abs=1e-12) and v["mean_gain_db"] == pytest.approx(z["mean_gain_closed_db"], abs=1e-9) and 0.0 < v["largest"] < 1.0
    s = rx["setup"]
    g = arrays.geometry(s, 8)
    one_beam = np.conj(rxarray.weights(s, g, 0.0))                                 # a vector that is one of the beams: all of it in that beam
    shares = rxarray.beam_shares(s, g, one_beam)
    assert shares.max() == pytest.approx(1.0, abs=1e-12) and np.sort(shares)[-2] < 1e-20


# ----------------------------------------------------------------------------- 5. two leakage paths
def test_the_residue_kernel_is_the_residue_functions_own_form():
    """budget.pn_residual_kernel: real, symmetric, its diagonal pn_residual_shared, its quadratic form
    pn_residual_paths -- one evaluation instead of one per pair."""
    from jcas60 import budget
    s = config.setup()
    taus = [1.0e-10, 2.334e-10, 0.87e-10]
    k = budget.pn_residual_kernel(s, taus)
    assert np.allclose(k, k.T, rtol=1e-12, atol=0.0) and k[0, 0] == pytest.approx(budget.pn_residual_shared(s, taus[0]), rel=1e-12)
    z = np.array([1.0, 0.316 * np.exp(0.7j), 0.2j])
    form = float((z[:, None] * z.conj()[None, :] * k).sum().real)
    assert form == pytest.approx(budget.pn_residual_paths(s, tuple((abs(v), float(np.angle(v)), tau) for v, tau in zip(z, taus))), rel=1e-12)


def test_law4_two_leakage_paths(rx):
    """Four combiners on the same frames, closed form against simulation within 0.5 dB; the rank read off the
    ridge the same on both roads, with the threshold between what one path and what a second one leave."""
    tp = rx["two_paths"]
    assert tp["residue_correlation"] == pytest.approx(0.928, abs=0.001) and tp["residue_ratio_db"] == pytest.approx(-3.17, abs=0.01)
    one, same, side, half = tp["rows"]
    for r in tp["rows"]:
        for how, m in r["methods"].items():
            assert abs(m["snr_sim_db"] - m["snr_closed_db"]) < 0.5, (r["name"], how)
        assert r["rank_sim"] == [r["rank_closed"]] and abs(r["second_sim_db"] - r["second_closed_db"]) < 0.5
    assert [r["rank_closed"] for r in tp["rows"]] == [1, 1, 2, 2]
    margin = tp["rank_floor_db"]
    # one path leaves its second singular value 10.5 dB under the threshold; a second path from the other side stands
    # 2.3 dB over it.  It was 5.9 dB over before both sides read range through one window: the two paths are 0.23 chip
    # apart and the wider pulse makes their lags more alike (-18.1 -> -21.7 dB).  The rank still comes out the same on
    # both roads; the threshold's margin is in the ROADMAP
    assert -max(one["second_closed_db"], same["second_closed_db"]) - margin > 10.0
    assert margin + max(side["second_closed_db"], half["second_closed_db"]) == pytest.approx(2.26, abs=0.02)
    # a reflector from the same direction is one vector more: the projection does not care, the conventional combiner does
    assert same["methods"]["conventional"]["snr_closed_db"] < one["methods"]["conventional"]["snr_closed_db"] - 0.8   # 0.86 dB; 1.08 without the range window, 1.9 on the former LO
    assert abs(same["methods"]["projected"]["snr_closed_db"] - one["methods"]["projected"]["snr_closed_db"]) < 0.15


def test_taking_both_directions_out_costs_more_than_the_reflector_does(rx):
    """What was not expected: with the reflector from the other side the subspace null loses to the one-vector
    projection on both roads -- the reflector's residue rides with the direct one's (0.93 correlated) and costs less
    than the look gain a second null takes; the adaptive weights are on top in every row."""
    for r in rx["two_paths"]["rows"]:
        m = r["methods"]
        for road in ("snr_closed_db", "snr_sim_db"):
            assert m["adaptive"][road] >= max(m[h][road] for h in ("conventional", "projected", "subspace")) - 1e-9
        if r["rank_closed"] == 2:
            for road in ("snr_closed_db", "snr_sim_db"):
                assert m["subspace"][road] < m["projected"][road]
    half = rx["two_paths"]["rows"][3]["methods"]
    assert half["projected"]["snr_closed_db"] - half["subspace"]["snr_closed_db"] == pytest.approx(4.34, abs=0.02)
    assert half["adaptive"]["snr_closed_db"] == pytest.approx(22.33, abs=0.006)


# ----------------------------------------------------------------------------- 6. the direction after a null
def test_law4_the_direction_after_a_null(rx):
    """The first-order closed form of each estimator against 32 frames: within 30 %, no bias; with no leakage it
    is section 2's bound.  A hard null on the main lobe's edge more than doubles the error; the adaptive estimator
    reaches the bound and is never worse than ignoring the leakage."""
    an = rx["after_null"]
    assert an["no_leak_rms_closed_deg"] == pytest.approx(an["no_leak_bound_deg"], rel=1e-6) == pytest.approx(rx["combination"]["angle_bound_deg"], rel=1e-6)
    for how, q in an["angles"].items():
        assert 0.7 < q["rms_sim_deg"] / q["rms_closed_deg"] < 1.3, how
        assert abs(q["mean_sim_deg"]) < 3.0 * q["rms_closed_deg"] / math.sqrt(an["trials"]), how
    c = {how: q["rms_closed_deg"] for how, q in an["angles"].items()}
    assert c == pytest.approx({"conventional": 0.4590, "projected": 1.0581, "adaptive": 0.4540}, abs=5e-4)
    assert c["adaptive"] <= c["conventional"] < c["projected"] and c["projected"] / c["adaptive"] > 1.7
    assert an["residue_per_chain_db"] == pytest.approx(-8.64, abs=0.01)             # -8.44 at the 40 dB gain setting; -6.83 without the range window


# ----------------------------------------------------------------------------- 7. the target in its own training cells
def test_law4_the_target_in_its_own_training_cells(rx):
    """On the target the weights keep it whatever the training holds; a degree or two off they cancel part of it.
    Closed form (the target's map summed over the training cells) against the same frames within 0.3 dB.  With
    3.5 dBi elements the target is 0.010 of a chain's noise, so the cost is hundredths of a dB (at 10 dBi it was
    0.188 and -0.12 / -0.50 dB): the closed form still falls with the offset, the frames within 0.05 dB of it.
    Under the range window its power lies over 3.78 cells' worth (3.05 without: the lobe is wider)."""
    an = rx["after_null"]
    assert an["target_per_chain"] == pytest.approx(rx["after_null"]["target_energy_cells"] * 10 ** (rx["combination"]["snr_one_closed_db"] / 10) / an["training_cells"], rel=1e-9)
    assert an["target_energy_cells"] == pytest.approx(3.78, abs=0.006) and an["training_cells"] == 12320
    costs = []
    for r in an["mispointing"]:
        for side in ("without_target", "with_target"):
            assert abs(r[side]["snr_sim_db"] - r[side]["snr_closed_db"]) < 0.3
        costs.append((r["with_target"]["snr_closed_db"] - r["without_target"]["snr_closed_db"], r["with_target"]["snr_sim_db"] - r["without_target"]["snr_sim_db"]))
    assert [r["offset_deg"] for r in an["mispointing"]] == [0.0, 1.0, 2.0]
    assert abs(costs[0][0]) < 1e-6 and abs(costs[0][1]) < 0.1
    assert an["target_per_chain"] == pytest.approx(0.010, abs=0.0005)
    assert -0.015 < costs[1][0] < 0.0 and costs[2][0] == pytest.approx(-0.03, abs=0.01)
    for (c, _), (c2, _) in zip(costs, costs[1:]):
        assert c2 < c
    for c, s_ in costs:
        assert abs(s_ - c) < 0.05


# ----------------------------------------------------------------------------- 8. the chains' mismatch
def test_law4_the_chains_mismatch_on_two_roads(rx):
    """The bias array by array: the first-order slope of the drawn phases against the estimator on the noiseless
    signature -- within 0.05 deg, 2 % in rms; gain errors alone none; with the noise, sqrt(bound^2 + bias^2) within
    the 32 arrays' scatter."""
    mm = rx["combination"]["mismatch"]
    awr, ch = mm["cases"]
    for q in mm["cases"]:
        assert q["gain_alone_largest_deg"] < 1e-9 and q["bias_largest_gap_deg"] < 0.05
        assert q["bias_sim_rms_deg"] / q["bias_first_rms_deg"] == pytest.approx(1.0, abs=0.02)
        assert q["drawn_phase_rms_deg"] / q["phase_rms_deg"] == pytest.approx(1.0, abs=0.3) and q["bias_first_rms_deg"] / q["bias_closed_deg"] == pytest.approx(1.0, abs=0.3)
        assert 0.8 < q["rms_sim_deg"] / q["rms_closed_deg"] < 1.2
    assert (awr["gain_rms_db"], awr["phase_rms_deg"], ch["gain_rms_db"], ch["phase_rms_deg"]) == (0.5, 3.0, 0.4, 6.0)
    assert awr["bias_closed_deg"] == pytest.approx(0.1568, abs=5e-5) and ch["bias_closed_deg"] == pytest.approx(2.0 * awr["bias_closed_deg"], rel=1e-12)
    assert mm["phase_even_deg"] == pytest.approx(7.23, abs=0.006)                    # 7.07 at the 40 dB gain setting
    g = arrays.geometry(rx["setup"], 8)
    assert rxarray.mismatch_bias_deg(g, 20.0, mm["phase_even_deg"]) == pytest.approx(rx["combination"]["angle_bound_deg"], rel=1e-9)


# ----------------------------------------------------------------------------- 9. the element's gain
def test_the_elements_gain_moves_the_receive_array_as_the_closed_form_says(rx):
    """Section 9's first row is sections 1-2's; the bound goes as 10^(-gain/10) of both ways' gain (each dB of
    element gain is 2 dB of SNR); the table's 10 dBi puts it back at 0.083 deg and the phase mismatch that
    matters at 1.6 deg."""
    sen, c = rx["sensitivity"], rx["combination"]
    assert sen[0]["snr_one_db"] == pytest.approx(c["snr_one_closed_db"], abs=1e-9) and sen[0]["bound_deg"] == pytest.approx(c["angle_bound_deg"], rel=1e-12)
    for e in sen:
        assert e["snr_one_db"] - sen[0]["snr_one_db"] == pytest.approx(e["tx_dbi"] + e["rx_dbi"] - 7.0, abs=1e-9)
        assert e["bound_deg"] / sen[0]["bound_deg"] == pytest.approx(10.0 ** (-(e["snr_one_db"] - sen[0]["snr_one_db"]) / 20.0), rel=1e-9)
    assert sen[-1]["bound_deg"] == pytest.approx(0.0846, abs=5e-5) and sen[-1]["phase_even_deg"] == pytest.approx(1.62, abs=0.006)


def test_the_angle_estimate_is_the_peak_to_the_last_bits():
    """The estimator's peak is the root of its derivative, not where a bounded search stopped: the slope there is
    zero to rounding (the search alone leaves it off by sqrt(eps) of the angle -- which another CPU's vector unit
    moved past the fingerprint's tolerance), and it is the search's peak to the search's precision, for the three
    metrics."""
    from scipy.optimize import minimize_scalar
    s = config.setup()
    g = arrays.geometry(s, 8)
    rng = np.random.default_rng(3)
    a = np.conj(rxarray.weights(s, g, 20.3))
    x = 10.0 * a + (rng.standard_normal(8) + 1j * rng.standard_normal(8))
    v = np.conj(rxarray.weights(s, g, 27.0))
    h = rng.standard_normal((8, 8)) + 1j * rng.standard_normal((8, 8))
    for m in (np.eye(8), np.eye(8) - np.outer(v, v.conj()) / 8.0, np.linalg.inv(np.eye(8) + h @ h.conj().T / 8.0)):
        th = rxarray.angle_estimate_deg(s, g, x, 20.0, 6.8, m)
        scale = abs(rxarray.angle_slope(s, g, x, m, th + 1e-3))
        assert abs(rxarray.angle_slope(s, g, x, m, th)) < 1e-9 * scale
        miss = lambda t_: -abs(np.vdot(np.conj(rxarray.weights(s, g, t_)), m @ x)) ** 2 / np.vdot(np.conj(rxarray.weights(s, g, t_)), m @ np.conj(rxarray.weights(s, g, t_))).real  # noqa: E731
        assert abs(th - minimize_scalar(miss, bounds=(13.2, 26.8), method="bounded", options={"xatol": 1e-10}).x) < 1e-6
