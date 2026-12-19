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


def test_the_walk_in_range_costs_about_as_much_as_the_turn_inside_the_packet(sc):
    """Not expected beforehand (the LOG's V2 took the pulse for 1.9 chips wide; it is 1.2): at 30 m/s the packets summed
    lose 2 dB more than at rest, on the L-CEF as on the TRN field."""
    f = sc["fast"]
    rows = f["fields"][0]["rows"]
    rest, at30 = rows[0], next(r for r in rows if r["velocity_mps"] == 30.0)
    assert 1.1 < f["width_chips"] < 1.3 and 2.0 < at30["walk_chips"] < 2.4
    assert 1.8 < rest["sum_db"] - at30["sum_db"] < 2.3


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
        # the walk is shorter in a sub-burst: a fast target is not 3 dB down in either
        assert all(-g["snr_cost_db"] + 0.4 < q["snr_closed_db"] - r["whole"]["snr_closed_db"] < 0.0 for q in r["subs"])


def test_the_scenes_choices_are_one_assumed_entry(sc):
    e = S.entry(scene.KEY)
    assert e.source == "assumed" and "换了会动什么" in e.note
    assert [r["velocity_mps"] for r in sc["stagger"]["rows"]] == list(S.raw(scene.KEY + "#stagger_velocities_mps"))
    assert [r["velocity_mps"] for r in sc["fast"]["fields"][0]["rows"]][3:] == list(S.raw(scene.KEY + "#fast_velocities_mps"))
