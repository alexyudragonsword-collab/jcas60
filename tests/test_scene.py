"""Milestone 2's first step, velocity ambiguity (example 04): what it concluded, held."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from jcas60 import ENGINE_BANNER, config, scene
from jcas60 import budget as B
from jcas60 import fmcw_row as A
from jcas60 import regulatory as R
from jcas60 import sources as S
from jcas60 import wavesim as W
from jcas60.physconst import undb

REPO = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def sc():
    return scene.build()


def test_example_04_prints_the_expected_output(sc):
    want = (REPO / "examples" / "expected" / "04_scene.txt").read_text(encoding="utf-8")
    got = scene.render(sc)
    assert got.splitlines()[0] == ENGINE_BANNER
    assert got == want


# ----------------------------------------------------------------------------- 1. where the folds are
def test_every_rows_unambiguous_velocity_is_its_own(sc):
    s = sc["setup"]
    a, b, c = sc["unambiguous"]
    assert a["v_unambiguous_mps"] == A.get("radar.max_velocity_mps") and a["fold_mps"] is None          # row A: the report's figure, nothing computed
    assert b["v_unambiguous_mps"] == pytest.approx(s.wavelength_m / (4.0 * s.interval_s.value)) and b["fold_mps"] == pytest.approx(2.0 * b["v_unambiguous_mps"])
    g = B.geometry(s.bistatic, "bistatic")
    assert c["v_unambiguous_mps"] == pytest.approx(s.wavelength_m / (4.0 * s.bistatic.interval_s.value * g.cos_half_beta))
    assert c["interval_s"] == s.bistatic.interval_s.value != b["interval_s"]


def test_a_target_on_the_unambiguous_velocity_is_not_folded(sc):
    s = sc["setup"]
    g = B.geometry(s, "monostatic")
    step = scene.fold_spacing_mps(s, g)
    assert scene.folded(s, g, 0.5 * step) == (pytest.approx(0.5 * step), 0)
    assert scene.folded(s, g, 30.0) == (pytest.approx(30.0 - step), 1)
    assert scene.folded(s, g, -30.0) == (pytest.approx(step - 30.0), -1)
    assert scene.folded(s, g, 2.0) == (2.0, 0)


# ----------------------------------------------------------------------------- 2. a fast target on the map
def test_a_fast_target_on_the_map_by_two_roads(sc):
    """Law 4: the closed form (the pulse at every packet's delay under the Doppler window, read on the lag grid, and the
    turn inside a packet) against the waveform, on both fields, to a few hundredths of a dB."""
    f = sc["fast"]
    for fl in f["fields"]:
        for r in fl["rows"]:
            assert abs(r["sim_db"] - r["closed_db"]) < 0.03, (fl["name"], r)
            assert r["closed_db"] == pytest.approx(r["inpacket_db"] + r["sum_db"]) and r["same_lag"]
            assert abs(r["sim_reads_mps"] - r["reads_mps"]) <= 0.5 * f["velocity_res_mps"] + 1e-9 or abs(abs(r["reads_mps"]) - 0.5 * f["fold_mps"]) < 1e-6
    lcef, trn = (fl["rows"] for fl in f["fields"])
    # the walk is the same on both fields, the turn inside a packet is the long field's alone
    assert all(a["sum_db"] == pytest.approx(b["sum_db"]) for a, b in zip(lcef, trn))
    assert all(abs(r["inpacket_db"]) < 0.01 for r in lcef) and trn[-1]["inpacket_db"] < -4.0
    # what the roadmap had for the turn inside a packet (example 01, section 4): 0.25 dB at the unambiguous velocity, 4.43 dB at 50 m/s
    assert trn[2]["inpacket_db"] == pytest.approx(-0.25, abs=0.005) and trn[-1]["inpacket_db"] == pytest.approx(-4.43, abs=0.005)


def test_the_packets_summed_are_three_things_and_only_the_walk_grows_with_the_velocity(sc):
    """A correction (2026-12-19): this test used to say that at 30 m/s "the packets summed lose 2 dB more than at rest"
    and the page called all of it the walk.  2.07 dB more it is -- but 1.24 dB of it is where a target at 30 m/s happens
    to fall between two Doppler rows (the Hann window's scalloping), and the walk is 0.90 dB.  The split is closed form;
    the total is the two roads' (``test_a_fast_target_on_the_map_by_two_roads``)."""
    f = sc["fast"]
    rows = f["fields"][0]["rows"]
    for r in rows:
        q = r["parts"]
        assert q["lag_db"] + q["rows_db"] + q["walk_db"] == pytest.approx(r["sum_db"], abs=1e-9) and q["sum_db"] == pytest.approx(r["sum_db"], abs=1e-12)
        assert -0.6 < q["lag_db"] <= 1e-9 and -1.5 < q["rows_db"] <= 1e-9         # the grid's luck: half a chip of lag, a Hann window between two rows
    rest, at30 = rows[0], next(r for r in rows if r["velocity_mps"] == 30.0)
    assert 1.1 < f["width_chips"] < 1.3 and 2.0 < at30["walk_chips"] < 2.4
    assert abs(rest["parts"]["walk_db"]) < 1e-9 and rest["parts"]["rows_db"] == pytest.approx(0.0, abs=1e-9)
    assert 1.8 < rest["sum_db"] - at30["sum_db"] < 2.3                              # the total that was taken for the walk
    assert at30["parts"]["walk_db"] == pytest.approx(-0.90, abs=0.01) and at30["parts"]["rows_db"] == pytest.approx(-1.24, abs=0.01)
    walk = [-r["parts"]["walk_db"] for r in rows]
    assert all(b >= a - 1e-3 for a, b in zip(walk, walk[1:])) and walk[-1] == pytest.approx(3.07, abs=0.01)
    assert [r["parts"] for r in rows] == [r["parts"] for r in f["fields"][1]["rows"]]       # the same on either field


# ----------------------------------------------------------------------------- 3. the fold, decided inside the packet
def test_each_windows_own_output_averages_to_the_correlator(sc):
    s = sc["setup"]
    sim = W.Simulator(s, s.trn_field)
    g = B.geometry(s, "monostatic")
    paths = [W.Path(-70.0, g.delay_s, g.path_rate(30.0))]
    lags = (100, 117, 118, 240)
    plain = sim.frame(paths, W.Options(n_packets=4))
    kept = sim.frame(paths, W.Options(n_packets=4, window_lags=lags))
    assert plain.windows is None and np.array_equal(plain.cir, kept.cir) and np.array_equal(plain.rd, kept.rd)     # asking for them moves nothing else
    assert kept.windows.shape == (4, len(s.trn_field.windows), len(lags))
    assert np.allclose(kept.windows.mean(axis=1), kept.cir[:, [lag - sim.lag_lo for lag in lags]], rtol=1e-9, atol=1e-18)


def test_the_receiver_is_linear_here_so_signal_and_noise_may_be_drawn_apart(sc):
    """The counted road adds the simulator's noise-only frames to its noiseless target.  With no limiter, no ADC and no
    phase noise a frame is exactly that sum."""
    s = sc["setup"]
    sim = W.Simulator(s, s.trn_field)
    g = B.geometry(s, "monostatic")
    paths, lags = [W.Path(-70.0, g.delay_s, g.path_rate(30.0))], (117, 118)
    both = sim.frame(paths, W.Options(seed=5, n_packets=4, window_lags=lags))
    alone = sim.frame(paths, W.Options(noise=False, n_packets=4, window_lags=lags))
    noise = sim.frame([], W.Options(seed=5, n_packets=4, window_lags=lags))
    scale = float(np.abs(both.windows).max())
    assert np.allclose(both.windows, alone.windows + noise.windows, rtol=0.0, atol=1e-9 * scale)
    assert np.allclose(both.cir, alone.cir + noise.cir, rtol=0.0, atol=1e-9 * float(np.abs(both.cir).max()))


def test_the_pairwise_error_at_its_two_ends_and_against_a_draw():
    for snr in (3.0, 10.0, 16.0):
        assert scene.pair_error(snr, 0.0) == pytest.approx(0.5 * math.exp(-0.5 * undb(snr)), rel=1e-6)      # orthogonal: the textbook's
        assert scene.pair_error(snr, 1.0) == pytest.approx(0.5, abs=1e-6)                                   # the same signal: a coin
    assert scene.pair_error(14.0, 0.9) < scene.pair_error(11.0, 0.9) < scene.pair_error(11.0, 0.95)
    rng = np.random.default_rng(3)
    n, w = 40000, 30
    s0, s1 = np.ones(w, dtype=complex), np.exp(2j * np.pi * 0.008727 * np.arange(w))
    r = abs(np.vdot(s1, s0)) / w
    x = math.sqrt(undb(12.0) / w) * s0 + (rng.standard_normal((n, w)) + 1j * rng.standard_normal((n, w))) / math.sqrt(2.0)
    wrong = float(np.mean(np.abs(x @ s1.conj()) > np.abs(x @ s0.conj())))
    p = scene.pair_error(12.0, r)
    assert abs(wrong - p) < 4.0 * math.sqrt(p * (1.0 - p) / n)


def test_the_fold_decision_by_two_roads(sc):
    """Law 4.  The closed form is a union bound: the counted rate lies under it (within the draw) and joins it where the
    errors are rare; at one wrong in ten the two are within 0.7 dB of SNR."""
    for r in sc["fold"]["rows"]:
        assert r["map_matches"] and r["cells"] >= 2000 and r["folds"] == 1
        for q in r["rows"]:
            sd = math.sqrt(max(q["closed"], 1.0 / r["cells"]) / r["cells"])
            assert q["rate"] <= q["closed"] + 4.0 * sd, (r["row"], q)
            if q["closed"] < 0.15:
                assert q["rate"] >= 0.6 * q["closed"] - 4.0 * sd, (r["row"], q)
        assert -0.7 < r["snr_at_sim_db"] - r["snr_at_closed_db"] < 0.2
        assert abs(r["back_sim_db"] - r["back_closed_db"]) < 0.03 and r["back_closed_db"] > 1.0


def test_what_the_packet_can_tell_of_the_fold(sc):
    """The ROADMAP's item 1 had the TRN field unable to resolve the 24.8 m/s ambiguity -- by its Doppler resolution inside
    a packet (96 m/s).  As a decision at the detected cell it can: about 18 dB for one wrong in a hundred on row B, and on
    row C (folds three times farther apart) about what detection needs anyway.  The L-CEF cannot at any SNR its rows reach."""
    d = sc["fold"]
    s = sc["setup"]
    b_trn, c_trn = d["rows"]
    b_lcef, c_lcef = d["closed_only"]
    assert b_trn["r1"] == pytest.approx(0.8911, abs=5e-4) and c_trn["r1"] == pytest.approx(0.371, abs=2e-3) and b_lcef["r1"] > 0.9999
    one_in_100 = [r["needs"][0]["snr_db"] for r in (b_trn, c_trn, b_lcef, c_lcef)]
    assert 17.0 < one_in_100[0] < 18.5 and 10.0 < one_in_100[1] < 12.0 and min(one_in_100[2:]) > 40.0
    assert all(r["needs"][0]["p"] == 1e-2 and r["needs"][1]["snr_db"] > r["needs"][0]["snr_db"] for r in d["rows"] + d["closed_only"])
    # against what each row has at 5 m under the communication limit (closed form): the TRN rows have it, the L-CEF rows are 20 dB short
    eirp = R.readings(s)[0].eirp_dbm
    assert B.link(s, "monostatic", eirp, field=s.trn_field).snr_cell_db.value > one_in_100[0] + 20.0
    assert B.link(s, "monostatic", eirp).snr_cell_db.value < one_in_100[2] - 20.0
    # in range: the decision reaches three quarters of the fast target's own detection range on row B, all of it on row C
    assert 0.7 < b_trn["range_fraction"][0] < 0.85 and b_trn["range_fraction"][1] < b_trn["range_fraction"][0]
    assert c_trn["range_fraction"] == [1.0, 1.0]
    assert abs(c_trn["margin_db"][0]) < 1.0 and d["need_db"] == pytest.approx(11.82, abs=0.01)


def test_the_decision_refuses_a_target_outside_its_hypotheses():
    assert scene.hypotheses(-1, 2) == [-2, -1, 0, 1, 2]
    with pytest.raises(ValueError):
        scene.hypotheses(3, 2)


# ----------------------------------------------------------------------------- 4. two packet intervals
def test_two_readings_have_one_velocity_between_them():
    s = config.setup()
    g = B.geometry(s, "monostatic")
    step1 = scene.fold_spacing_mps(s, g)
    step2 = step1 * 4.0 / 5.0
    for v in np.arange(-49.0, 49.5, 3.7):
        u1, u2 = v - round(v / step1) * step1, v - round(v / step2) * step2
        got = scene.resolve_two(u1, step1, u2, step2, 2.0 * step1)
        assert got["velocity_mps"] == pytest.approx(v, abs=1e-9) and got["mismatch_mps"] < 1e-9
    off = scene.resolve_two(5.2 + 0.4, step1, 30.0 - 2 * step2 - 0.4, step2, 2.0 * step1)          # the readings 0.8 m/s apart: still the right fold
    assert off["velocity_mps"] == pytest.approx(30.0, abs=0.5) and off["mismatch_mps"] == pytest.approx(0.8, abs=0.05)


def test_two_intervals_resolve_the_fold_and_cost_a_fast_target_less_than_half_the_packets(sc):
    g = sc["stagger"]
    s = sc["setup"]
    assert g["ratio"] == [4, 5] and g["packets"] == s.n_packets.value // 2 and g["intervals_s"][1] == pytest.approx(1.25 * g["intervals_s"][0])
    assert g["v_unambiguous_mps"] == pytest.approx(4.0 * sc["unambiguous"][1]["v_unambiguous_mps"]) and g["lattice_mps"] == pytest.approx(g["fold_mps"][0] / 5.0)
    assert g["snr_cost_db"] == pytest.approx(3.0103, abs=1e-4) and g["frame_s"] == pytest.approx(7.2e-3) and g["frame_whole_s"] == pytest.approx(6.4e-3)
    for r in g["rows"]:
        assert abs(r["resolved_mps"] - r["velocity_mps"]) < 0.5 * max(g["velocity_res_mps"])               # to half a velocity row
        assert r["mismatch_mps"] < 0.25 * g["lattice_mps"]
        for q, step in zip([r["whole"]] + r["subs"], [g["fold_mps"][0]] + g["fold_mps"]):
            assert abs(q["snr_sim_db"] - q["snr_closed_db"]) < 0.4, (r["velocity_mps"], q)                  # law 4
            # the peak's row against the folded velocity, a fold apart being the same row (the map's top row is +- the unambiguous velocity)
            assert abs((q["reads_mps"] - q["folded_mps"] + 0.5 * step) % step - 0.5 * step) <= 0.5 * max(g["velocity_res_mps"]) + 1e-9
        # a fast target is not 3 dB down in either; its walk is shorter in a sub-burst (the rest is the grid's luck)
        assert all(-q["parts"]["walk_db"] < -r["whole"]["parts"]["walk_db"] for q in r["subs"])
        assert all(-g["snr_cost_db"] + 0.4 < q["snr_closed_db"] - r["whole"]["snr_closed_db"] < 0.0 for q in r["subs"])


# ----------------------------------------------------------------------------- 5. one map per fold
def test_the_windows_read_where_a_path_has_walked_to(sc):
    """``Options.window_walk_mps``: a rate of zero is the plain reading, bit for bit; at the target's own rate every packet
    of a noiseless target reads the same magnitude on one lag; asked for without the lags, it refuses."""
    s = sc["setup"]
    sim = W.Simulator(s)
    g = B.geometry(s, "monostatic")
    rate = g.path_rate(50.0)
    centre = scene.mean_lag(s, sim, g, 50.0)
    lags = (centre - 1, centre, centre + 1)
    paths = [W.Path(-70.0, g.delay_s, rate)]
    plain = sim.frame(paths, W.Options(noise=False, window_lags=lags))
    walked = sim.frame(paths, W.Options(noise=False, window_lags=lags, window_walk_mps=(0.0, rate)))
    assert walked.windows.shape == (2,) + plain.windows.shape and np.array_equal(walked.windows[0], plain.windows)
    assert np.array_equal(walked.cir, plain.cir) and np.array_equal(walked.rd, plain.rd)                    # nothing else moves
    still, moving = np.abs(walked.windows[1].mean(axis=1)), np.abs(plain.windows.mean(axis=1))              # (packets, lags)
    assert np.ptp(still, axis=0).max() < 1e-6 * still.max()                                                 # no walk left
    assert np.ptp(moving[:, 1]) > 0.5 * moving.max()                                                        # 3.7 chips of it before
    with pytest.raises(ValueError, match="window_lags"):
        sim.frame(paths, W.Options(noise=False, window_walk_mps=(rate,)))


def test_one_fold_more_walks_the_same_on_either_row(sc):
    s = sc["setup"]
    want = (s.n_packets.value - 1.0) * s.chip_rate_hz.value / s.carrier_hz.value
    assert scene.fold_walk_chips(s) == pytest.approx(want) and scene.fold_walk_chips(s.bistatic) == pytest.approx(want)
    assert s.bistatic.interval_s.value != s.interval_s.value and 1.8 < want < 1.9
    assert sc["aligned"]["walk_per_fold_chips"] == pytest.approx(want)


def test_a_fast_target_adds_up_again_on_the_map_of_its_own_fold(sc):
    """Law 4, section 5: the closed form against the waveform on every hypothesis's map, both fields, six velocities."""
    a = sc["aligned"]
    for fl in a["fields"]:
        for r in fl["rows"]:
            assert r["same_cell"] and abs(r["own_sim_db"] - r["own_closed_db"]) < 0.03, (fl["name"], r)
            assert np.allclose(r["off_sim_db"], r["off_closed_db"], atol=0.03), (fl["name"], r)
            assert abs(r["before_sim_db"] - r["before_db"]) < 0.03
            # what is left is the grid's and the row's own walk, which whole folds do not re-align
            q = scene.summed_parts(sc["setup"], B.geometry(sc["setup"], "monostatic"), r["velocity_mps"], 2)
            assert -a["row_walk_db"] - 0.03 < r["own_closed_db"] - (q["lag_db"] + q["rows_db"]) < 0.01
            assert max(r["off_closed_db"]) < 0.1                    # no other map shows it stronger (at the map's edge the next one ties)
    lcef, trn = ({r["velocity_mps"]: r for r in fl["rows"]} for fl in a["fields"])
    assert lcef[50.0]["own_closed_db"] - lcef[50.0]["before_db"] == pytest.approx(3.07, abs=0.02)             # the walk, back
    assert trn[50.0]["own_closed_db"] - trn[50.0]["before_db"] == pytest.approx(7.49, abs=0.02)               # and the turn inside the packet
    assert lcef[30.0]["own_closed_db"] - lcef[30.0]["before_db"] == pytest.approx(0.88, abs=0.02)             # not the 2.07 dB once called the walk
    slow = sc["setup"].velocity_mps.value
    assert abs(lcef[slow]["own_closed_db"] - lcef[slow]["before_db"]) < 0.005 and abs(trn[slow]["own_closed_db"] - trn[slow]["before_db"]) < 0.02
    # the copy one fold away is within a dB or so on the L-CEF: a cell has to report the largest of its maps
    assert all(-1.7 < x for r in lcef.values() for x in r["off_closed_db"][1:3])
    assert 0.2 < a["row_walk_db"] < 0.3


# ----------------------------------------------------------------------------- 6. detecting on the fold maps
def test_the_general_pairwise_error_is_the_matched_one_where_it_should_be_and_holds_against_a_draw():
    for snr, r in ((8.0, 0.3), (12.0, 0.9), (16.0, 0.96)):
        a1 = math.sqrt(undb(snr))
        for turn in (1.0, 1j, np.exp(2.1j)):
            assert scene.pair_error_general(a1, a1 * np.conj(r * turn), r * turn) == pytest.approx(scene.pair_error(snr, r), rel=1e-6)
    # a response and a noise correlation that are two numbers, with a phase between them
    rng = np.random.default_rng(7)
    n = 200000
    a1, a2, rho = 3.2, 2.9 * np.exp(0.4j), 0.8 * np.exp(-0.3j)
    n1 = (rng.standard_normal(n) + 1j * rng.standard_normal(n)) / math.sqrt(2.0)
    e = (rng.standard_normal(n) + 1j * rng.standard_normal(n)) / math.sqrt(2.0)
    n2 = np.conj(rho) * n1 + math.sqrt(1.0 - abs(rho) ** 2) * e                    # E[n1 conj(n2)] = rho
    assert abs(np.mean(n1 * np.conj(n2)) - rho) < 0.01
    wrong = float(np.mean(np.abs(a2 + n2) > np.abs(a1 + n1)))
    p = scene.pair_error_general(a1, a2, rho)
    assert 0.05 < p < 0.5 and abs(wrong - p) < 4.0 * math.sqrt(p * (1.0 - p) / n)
    assert abs(scene.pair_error_general(a1, a2, np.conj(rho)) - p) > 0.02          # the phase between the two matters


def test_two_noise_cells_both_over_a_threshold():
    for thr in (2.3, 4.6, 9.2):
        assert scene.both_exceed(thr, 0.0) == pytest.approx(math.exp(-2.0 * thr), rel=1e-6)                 # independent
        assert scene.both_exceed(thr, 1.0) == pytest.approx(math.exp(-thr), rel=1e-3)                       # one cell
        assert scene.both_exceed(thr, 0.5) < scene.both_exceed(thr, 0.9) < math.exp(-thr)
    rng = np.random.default_rng(11)
    n, r, thr = 400000, 0.9, 3.0
    n1 = (rng.standard_normal(n) + 1j * rng.standard_normal(n)) / math.sqrt(2.0)
    n2 = r * n1 + math.sqrt(1.0 - r * r) * (rng.standard_normal(n) + 1j * rng.standard_normal(n)) / math.sqrt(2.0)
    both = float(np.mean((np.abs(n1) ** 2 > thr) & (np.abs(n2) ** 2 > thr)))
    p = scene.both_exceed(thr, r)
    assert abs(both - p) < 4.0 * math.sqrt(p / n)
    rho = np.array([[1.0, r, r * r], [r, 1.0, r], [r * r, r, 1.0]])
    b = scene.false_alarm_bounds(thr, rho)
    largest = float(np.mean(np.maximum(np.abs(n1) ** 2, np.abs(n2) ** 2) > thr))                            # two of the three: under either bound's upper
    assert b["one"] <= b["lower"] <= b["upper"] <= b["union"] and largest < b["upper"]
    each = scene.per_map_rate(1e-4, rho)
    assert 1e-4 / 3.0 < each < 1e-4 and scene.false_alarm_bounds(-math.log(each), rho)["upper"] == pytest.approx(1e-4, rel=1e-6)


def test_the_fold_maps_noise_is_as_alike_as_the_closed_form_says(sc):
    """Two roads for the noise between two maps: ``budget.noise_pulse`` under the squared Doppler window times the windows'
    turns, against the sample correlation of the simulator's noise cells."""
    for r in sc["maps"]["rows"]:
        for got, want in zip(r["alike_sim"], r["alike_closed"]):          # a sample correlation's scatter is (1 - rho^2) / sqrt(cells)
            assert abs(got - want) < 3.0 * (1.0 - want * want) / math.sqrt(r["cells"]) + 0.002, (r["row"], got, want)
    lcef, trn = sc["maps"]["rows"][0], sc["maps"]["rows"][1]
    assert lcef["alike_closed"][0] == pytest.approx(0.9597, abs=1e-3) and trn["alike_closed"][0] == pytest.approx(0.8552, abs=1e-3)
    # the L-CEF's two windows turn by nothing between two folds; the TRN field's by the correlation section 3 has
    assert trn["alike_closed"][0] == pytest.approx(lcef["alike_closed"][0] * sc["fold"]["rows"][0]["r1"], abs=2e-3)


def test_the_noise_of_other_rows_stands_in_for_a_row_re_aligned_by_its_own_velocity(sc):
    """The own-row variant counts on cells of other rows read with the target's row's re-alignment.  White noise does not
    know its row: the maps' noise is as alike, and as strong, as with whole folds."""
    s = sc["setup"]
    sim = W.Simulator(s)
    ks = [-2, -1, 0, 1, 2]
    whole = scene.noise_on_fold_maps(sim, ks, 4, 4, 4, 3)
    own = scene.noise_on_fold_maps(sim, ks, 4, 4, 4, 3, scene.row_rate_mps(s, 2000.0))
    assert whole.shape == own.shape == (4 * 32 * 16, 5) and not np.allclose(whole, own)
    for x in (whole, own):
        cov = x.T @ x.conj() / x.shape[0]
        rho = np.abs(cov) / np.sqrt(np.outer(np.diag(cov).real, np.diag(cov).real))
        assert rho[0, 1] == pytest.approx(sc["maps"]["rows"][0]["alike_closed"][0], abs=0.01)
    assert np.mean(np.abs(own) ** 2) == pytest.approx(np.mean(np.abs(whole) ** 2), rel=0.05)


def test_searching_the_fold_maps_costs_every_target_some_threshold(sc):
    d = sc["maps"]
    for r in d["rows"]:
        assert d["pfa"] / r["maps"] < r["per_map_rate"] < d["pfa"] and r["need_db"] == pytest.approx(d["need_db"] + r["cost_db"])
        assert 0.3 < r["cost_db"] < 0.65                           # under the 0.70 dB of five independent maps' threshold
        assert r["range_slow"] == pytest.approx(undb(-r["cost_db"] / 4.0)) and 0.96 < r["range_slow"] < 0.985
        for q in r["alarms"]:                                      # counted, within the closed form's two bounds and the count's own scatter
            assert abs(q["one"] - q["one_closed"]) < 4.0 * math.sqrt(q["one_closed"])
            assert q["lower"] - 4.0 * math.sqrt(q["lower"]) < q["largest"] < q["upper"] + 4.0 * math.sqrt(q["upper"]), (r["row"], q)
            assert q["one"] <= q["largest"]
    # maps more alike share more of their false alarms: the L-CEF's cost the least
    assert d["rows"][0]["cost_db"] < d["rows"][1]["cost_db"] < d["rows"][3]["cost_db"]
    # what it buys: the fast target on the TRN field is detected further out, the L-CEF's at 30 m/s hardly
    assert d["rows"][1]["range_after"] - d["rows"][1]["range_before"] > 0.08 and d["rows"][3]["range_after"] - d["rows"][3]["range_before"] > 0.14
    assert abs(d["rows"][0]["range_after"] - d["rows"][0]["range_before"]) < 0.04


def test_which_fold_on_the_maps_by_two_roads(sc):
    """Law 4, section 6: the pairwise error between two maps added over the other maps (a union bound: a little high
    where errors are common) against the count on the simulator's noise.  Where one in ten is wrong the two roads are
    within half a dB of SNR on every row -- the bistatic TRN row, whose maps are nearly orthogonal, the furthest."""
    d = sc["maps"]
    for r in d["rows"]:
        assert r["same_cell"] and abs(r["own_sim_db"] - r["own_db"]) < 0.03
        assert np.allclose(r["response_sim_db"], r["response_closed_db"], atol=0.03)
        assert -0.5 < r["snr_at_sim_db"] - r["snr_at_closed_db"] < 0.3, r["row"]
        for q in r["rows"]:
            if 0.002 < q["closed"] < 0.2:                           # where the bound is tight and there is something to count
                assert abs(q["rate"] - q["closed"]) < 4.0 * math.sqrt(q["closed"] * (1.0 - q["closed"]) / r["cells"]) + 0.1 * q["closed"], (r["row"], q)
        o = r["own_row"]
        if o["snr_at_sim_db"] is not None:
            assert o["same_cell"] and abs(o["snr_at_sim_db"] - o["snr_at_closed_db"]) < 0.3 and np.allclose(o["response_sim_db"], o["response_closed_db"], atol=0.03)
    assert [r["own_row"]["snr_at_sim_db"] is None for r in d["rows"]] == [False, True, False, True]         # the TRN rows' variant: closed form only


def test_the_walk_tells_the_folds_apart_so_the_lcef_can(sc):
    """Section 3 had the L-CEF unable to tell the folds apart (52.01 / 43.49 dB for one in a hundred wrong): inside the
    packet.  Over the frame the folds walk differently, and on the fold maps the L-CEF needs 20 to 24 dB -- 15 to 17 dB
    where every row is re-aligned by its own velocity too.  The TRN field has both and needs less than with the turn alone."""
    d = sc["maps"]
    lb, tb, lc, tc = d["rows"]
    inpacket = {r["row"]: r["needs"][0]["snr_db"] for r in sc["fold"]["rows"] + sc["fold"]["closed_only"]}
    for r in d["rows"]:
        assert r["needs"][0]["snr_db"] < inpacket[r["row"]]
        assert r["own_row"]["needs"][0]["snr_db"] <= r["needs"][0]["snr_db"] + 1e-6
    assert lb["needs"][0]["snr_db"] == pytest.approx(20.05, abs=0.02) and lc["needs"][0]["snr_db"] == pytest.approx(23.75, abs=0.02)
    assert lb["own_row"]["needs"][0]["snr_db"] == pytest.approx(17.30, abs=0.02) and lc["own_row"]["needs"][0]["snr_db"] == pytest.approx(14.77, abs=0.02)
    assert tb["needs"][0]["snr_db"] == pytest.approx(15.69, abs=0.02) and tc["needs"][0]["snr_db"] == pytest.approx(10.76, abs=0.02)
    # whole folds leave the row's own walk in: the next fold's map is nearly as good a fit on one side, and that side decides
    assert max(lc["response_closed_db"]) > -0.3 and abs(lc["own_row"]["response_closed_db"][0] - lc["own_row"]["response_closed_db"][1]) < 0.05
    # the fold is right out to a part of the range the target is detected in
    assert all(0.4 < x <= 1.0 for r in d["rows"] for x in r["range_fold_right"]) and tc["range_fold_right"][0] == 1.0


# ----------------------------------------------------------------------------- 7. every row by its own velocity
def test_the_keystone_map_is_the_one_row_reading_on_every_row(sc):
    """``Simulator.keystone`` against the reading sections 5-6 stand on (``Options.window_walk_mps`` with one row's rate,
    then ``fold_maps``): on that row the two are one number, with noise in the frame and a target.  Fold 0 on the
    zero-Doppler row is the table's map; keeping the spectrum moves nothing else."""
    s = sc["setup"]
    sim = W.Simulator(s)
    g = B.geometry(s, "monostatic")
    m = int(s.n_packets.value)
    ks = [-2, -1, 0, 1]
    lags = tuple(range(200, 260, 7))
    paths = [W.Path(-60.0, g.delay_s, g.path_rate(30.0))]
    plain = sim.frame(paths, W.Options(seed=5))
    for row in (0, 19, 40):
        rate = scene.row_rate_mps(s, (row - m // 2) / (m * s.interval_s.value))
        fr = sim.frame(paths, W.Options(seed=5, keep_spectrum=True, window_lags=lags, window_walk_mps=scene.map_rates_mps(s, ks, rate)))
        assert fr.spectrum.shape == (m, sim.n) and np.array_equal(fr.cir, plain.cir) and np.array_equal(fr.rd, plain.rd)
        want = scene.fold_maps(sim, fr.windows, ks)[:, row, :]
        got = sim.keystone(fr.spectrum, ks, [row], lags)[:, 0, :]
        assert np.abs(got - want).max() < 1e-9 * np.abs(want).max(), row
        other = sim.keystone(fr.spectrum, ks, [(row + 9) % m], lags)[:, 0, :]          # another row is another reading
        assert np.abs(other - want).max() > 1e-3 * np.abs(want).max()
    whole = sim.keystone(fr.spectrum, [0])
    assert whole.shape == (1, m, sim.lags.size)
    assert np.abs(whole[0, m // 2] - fr.rd[m // 2]).max() < 1e-9 * np.abs(fr.rd[m // 2]).max()
    assert plain.spectrum is None
    # a bistatic frame is turned back packet by packet by the direct path's phase: the kept spectrum with it
    direct = [W.Path(-40.0, 0.0, 0.0)] + paths
    bi = sim.frame(direct, W.Options(seed=5, keep_spectrum=True, random_packet_phase=True, reference_lag=0))
    row = sim.keystone(bi.spectrum, [0], [m // 2])[0, 0]
    assert np.abs(row - bi.rd[m // 2]).max() < 1e-9 * np.abs(bi.rd[m // 2]).max()


def test_a_target_on_the_keystone_maps_by_two_roads(sc):
    """Law 4, section 7's levels: the closed form with every row re-aligned by its own velocity against the waveform's
    keystone maps, 12 cells and the cell one fold either side of each.  What comes back over whole folds is the walk of
    the row's own velocity -- most at the map's edge, nothing where the target sits on a slow row."""
    k = sc["keystone"]
    edge = sc["aligned"]["row_walk_db"]
    for fl in k["fields"]:
        for r in fl["rows"]:
            assert r["same_cell"], (fl["name"], r["velocity_mps"])
            assert abs(r["own_sim_db"] - r["own_closed_db"]) < 0.02 and np.allclose(r["next_sim_db"], r["next_closed_db"], atol=0.02)
            assert -0.005 < r["own_closed_db"] - r["folds_only_db"] < edge + 0.01
            # the cell one fold along is as far off on either side: the edge's twin of section 5 (+0.04 dB) is gone
            assert abs(r["next_closed_db"][0] - r["next_closed_db"][1]) < 0.1 and max(r["next_closed_db"]) < -0.6
            assert r["largest_is_own"] and abs(r["largest"]["velocity_mps"] - r["velocity_mps"]) <= k["row_mps"]
        at_edge = fl["rows"][2]
        assert at_edge["own_closed_db"] - at_edge["folds_only_db"] == pytest.approx(edge, abs=0.01) and edge == pytest.approx(0.24, abs=0.01)
        assert max(at_edge["next_folds_only_db"]) > -1.0 and abs(at_edge["next_folds_only_db"][0] - at_edge["next_folds_only_db"][1]) > 1.5
    assert k["fields"][0]["rows"][0]["rows_computed"] == int(sc["setup"].n_packets.value) and k["fields"][1]["rows"][0]["rows_computed"] == 5


def test_the_noise_does_not_know_it_was_re_aligned(sc):
    """Every row read at its own shifts is still the same white noise: the keystone maps' floor is the table's map's, and
    two folds' noise is as alike as section 6's closed form has it -- so the threshold costs what it cost there, and the
    false alarms of the largest map fall between the same bounds."""
    for r, r6 in zip(sc["keystone_maps"]["rows"], sc["maps"]["rows"]):
        trn = "TRN" in r["row"]
        assert r["cells"] == r6["cells"] and r["alike_closed"] == pytest.approx(r6["alike_closed"], abs=1e-9) and r["cost_db"] == pytest.approx(r6["cost_db"], abs=1e-6)
        assert max(abs(x) for x in r["floors"]["maps_db"]) < (0.25 if trn else 0.1), (r["row"], r["floors"])
        for got, want in zip(r["alike_sim"], r["alike_closed"]):
            assert abs(got - want) < 3.0 * (1.0 - want * want) / math.sqrt(r["cells"]) + 0.002, (r["row"], got, want)
        for q in r["alarms"]:
            assert abs(q["one"] - q["one_closed"]) < 4.0 * math.sqrt(q["one_closed"])
            assert q["lower"] - 4.0 * math.sqrt(q["lower"]) < q["largest"] < q["upper"] + 4.0 * math.sqrt(q["upper"]), (r["row"], q)


def test_which_fold_on_the_keystone_maps_by_two_roads(sc):
    """Law 4, section 7's decision: all four rows counted on noise re-aligned row by row -- the TRN field's too, which
    section 6 had in closed form only.  The L-CEF rows agree with section 6's count, where another row's noise stood in."""
    d, d6 = sc["keystone_maps"], sc["maps"]
    for r, r6 in zip(d["rows"], d6["rows"]):
        o = r6["own_row"]
        assert r["same_cell"] and r["largest_is_own"] and abs(r["own_sim_db"] - r["own_db"]) < 0.02
        assert np.allclose(r["response_sim_db"], r["response_closed_db"], atol=0.02)
        assert [q["snr_db"] for q in r["needs"]] == [q["snr_db"] for q in o["needs"]] and r["snr_at_closed_db"] == o["snr_at_closed_db"]
        assert -0.5 < r["snr_at_sim_db"] - r["snr_at_closed_db"] < 0.3, r["row"]
        for q in r["rows"]:
            if 0.002 < q["closed"] < 0.2:
                assert abs(q["rate"] - q["closed"]) < 4.0 * math.sqrt(q["closed"] * (1.0 - q["closed"]) / r["cells"]) + 0.1 * q["closed"], (r["row"], q)
        if o["snr_at_sim_db"] is not None:
            assert abs(r["snr_at_sim_db"] - o["snr_at_sim_db"]) < 0.2, r["row"]
    assert [round(r["needs"][0]["snr_db"], 2) for r in d["rows"]] == [17.30, 15.16, 14.77, 10.71]


def test_the_keystone_maps_get_the_fold_right_further_out(sc):
    """What re-aligning every row buys: the fold is right out to more of the detection range (the bistatic L-CEF row most:
    its target sits near the fold's edge, where whole folds leave the next map nearly as good a fit), and the target's own
    cell loses nothing against whole folds."""
    d, d6 = sc["keystone_maps"]["rows"], sc["maps"]["rows"]
    for r, r6 in zip(d, d6):
        assert r["own_db"] > r6["own_db"] - 0.005 and r["range_after"] > r6["range_after"] - 1e-3 and r["range_slow"] == pytest.approx(r6["range_slow"], abs=1e-6)
        assert all(x >= y - 1e-9 for x, y in zip(r["range_fold_right"], r6["range_fold_right"]))
    assert [round(r["range_fold_right"][0], 2) for r in d] == [0.75, 0.85, 0.86, 1.0]
    assert d[2]["range_fold_right"][0] - d6[2]["range_fold_right"][0] > 0.3


def test_the_scenes_choices_are_one_assumed_entry(sc):
    e = S.entry(scene.KEY)
    assert e.source == "assumed" and "换了会动什么" in e.note
    assert [r["velocity_mps"] for r in sc["stagger"]["rows"]] == list(S.raw(scene.KEY + "#stagger_velocities_mps"))
    assert [r["velocity_mps"] for r in sc["fast"]["fields"][0]["rows"]][3:] == list(S.raw(scene.KEY + "#fast_velocities_mps"))
    assert [r["velocity_mps"] for r in sc["aligned"]["fields"][0]["rows"]][3:] == list(S.raw(scene.KEY + "#fast_velocities_mps"))
    assert [q["p"] for q in sc["maps"]["rows"][0]["alarms"]] == list(S.raw(scene.KEY + "#false_alarm_at"))
    frames = S.raw(scene.KEY + "#map_noise_frames")
    assert [r["cells"] for r in sc["maps"]["rows"]] == [frames["lcef"] * 512, frames["trn"] * 1024] * 2
    assert [r["cells"] for r in sc["keystone_maps"]["rows"]] == [r["cells"] for r in sc["maps"]["rows"]]
    assert [r["velocity_mps"] for r in sc["keystone"]["fields"][1]["rows"]][3:] == list(S.raw(scene.KEY + "#fast_velocities_mps"))
