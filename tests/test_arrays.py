"""Milestone 1's first step, a transmit array (example 02): what it concluded, held."""
from __future__ import annotations

import dataclasses
import math
from pathlib import Path

import numpy as np
import pytest

from jcas60 import ENGINE_BANNER, arrays, config, table
from jcas60 import sources as S
from jcas60.physconst import db
from jcas60.vendor.mmw60.arraytx import beam as BM

REPO = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def ar():
    return arrays.build()


def _row(ar, n):
    return next(r for r in ar["rows"] if r["n"] == n)


def _cell(ar, n, limit, field):
    return next(f for p in _row(ar, n)["readings"] if p["limit"] == limit for f in p["fields"] if f["field"] == field)


def test_example_02_prints_the_expected_output(ar):
    want = (REPO / "examples" / "expected" / "02_transmit_array.txt").read_text(encoding="utf-8")
    assert want.splitlines()[0] == ENGINE_BANNER and arrays.render(ar) == want


def test_law2_the_arrays_front_end_is_the_tables_but_for_the_antenna_gains(ar):
    """Law 2: the array's front end is the table's object with the two antenna gains of one element in place (read in
    frontend.py, nowhere else); every other number is the same object's."""
    fe, el = config.setup().fe, ar["setup"].fe
    for f in dataclasses.fields(fe):
        if f.name in ("tx_gain_dbi", "rx_gain_dbi"):
            continue
        assert getattr(el, f.name) is getattr(fe, f.name), f.name
    assert (el.tx_gain_dbi.value, el.rx_gain_dbi.value) == (3.5, 3.5) and el.tx_gain_dbi.tag == "spec"
    assert el.tx_gain_dbi.ref == "antenna60.bgt60tr13c_aip#gain_tx_dbi[typ]" and el.rx_gain_dbi.ref == "antenna60.bgt60tr13c_aip#gain_rx_dbi[typ]"
    assert ar["setup"].field is config.setup().field and _row(ar, 1)["eirp_full_dbm"] == el.eirp_max_dbm.value == 15.5


def test_with_the_tables_antenna_one_element_is_the_comparison_tables_row(ar):
    """The sensitivity row with the table's single antenna is the table: the same closed-form SNR, both readings."""
    t = table.build()
    single = ar["sensitivity"][-1]
    assert single["name"] == "the table's single antenna" and single["one_element_eirp_dbm"] == config.setup().fe.eirp_max_dbm.value
    for p in single["readings"]:
        rows = [r for r in t["rows"] if r.get("limit") == p["limit"] and "field" in r and r["kind"] == "monostatic"]
        assert len(rows) == 2                                                            # L-CEF and TRN field
        assert sorted(p["snr_one_db"]) == pytest.approx(sorted(r["link"].snr_cell_db.value for r in rows), abs=1e-9)


def test_the_elements_gain_rows(ar):
    """Section 6: the fewest elements to reach each limit and the SNR there move with the element as the closed form says."""
    by = {e["name"]: e for e in ar["sensitivity"]}
    assert [e["name"] for e in ar["sensitivity"]][0] == "lambda/2 package antenna, typ"
    assert [by[k]["readings"][0]["n_reach"] for k in ("lambda/2 package antenna, min", "lambda/2 package antenna, typ", "lambda/2 package antenna, max",
                                                     "the table's single antenna")] == [20, 17, 15, 8]
    for e in ar["sensitivity"]:
        comm = e["readings"][0]
        assert comm["snr_limit_db"][0] == pytest.approx(41.09 + (e["rx_dbi"] - 3.5), abs=0.006)
        n = comm["n_reach"]
        assert e["one_element_eirp_dbm"] + 2.0 * db(n) >= 40.0 > e["one_element_eirp_dbm"] + 2.0 * db(n - 1)
    with pytest.raises(ValueError, match="no longer says"):
        from jcas60 import frontend
        frontend._gain("antenna60.li2021_onchip9x9_scan#e_peak_dbi", "typ")


def test_law3_each_reading_caps_the_array_at_its_own_limit(ar):
    """The array of 3.5 dBi elements reaches the communication limit at 32 elements (16 fall 0.42 dB short); under the
    radar reading it buys EIRP up to two elements and then only back-off: 20 log10(N) more of it on every PA."""
    for r in ar["rows"]:
        assert r["eirp_full_dbm"] == pytest.approx(ar["one_element_eirp_dbm"] + 2.0 * db(r["n"]))
        for p in r["readings"]:
            assert p["eirp_dbm"].value == min(r["eirp_full_dbm"], p["cap_dbm"]) and p["eirp_dbm"].tag == "derived"
            assert p["backoff_db"] == pytest.approx(r["eirp_full_dbm"] - p["eirp_dbm"].value) and p["backoff_db"] >= 0.0
    comm, radar = (p["limit"] for p in ar["rows"][0]["readings"])
    assert [r["n"] for r in ar["rows"] if any(p["limit"] == comm and p["backoff_db"] > 0 for p in r["readings"])] == [32]
    assert 40.0 - _row(ar, 16)["eirp_full_dbm"] == pytest.approx(0.42, abs=0.005)
    assert _cell(ar, 32, comm, "L-CEF")["snr_cell_db"] == pytest.approx(41.09, abs=0.006)                # 0.95 dB to the range window, 0.20 to the 36 dB gain setting
    assert _cell(ar, 32, comm, "TRN field")["snr_cell_db"] == pytest.approx(55.86, abs=0.006)        # the table's 3 TRN units (54.10 on 2)
    assert _cell(ar, 1, comm, "L-CEF")["snr_cell_db"] == _cell(ar, 1, radar, "L-CEF")["snr_cell_db"] == pytest.approx(16.59, abs=0.006)
    assert len({_cell(ar, r["n"], radar, "L-CEF")["snr_cell_db"] for r in ar["rows"] if r["n"] > 1}) == 1
    assert _cell(ar, 32, comm, "L-CEF")["snr_cell_db"] - _cell(ar, 32, radar, "L-CEF")["snr_cell_db"] == pytest.approx(20.0)


def test_law4_the_beam_and_the_count_of_beams_on_two_roads(ar):
    """The continuous aperture's closed form against arraytx's array factor: within 1 % from 8 elements up, and the
    array's own beam is the wider one at small N (two elements: 60 deg)."""
    for r in ar["rows"]:
        if r["n"] == 1:
            assert r["beams"] == 1 and r["width_deg"] is None
            continue
        # arraytx reads its width on a grid of 4001 points across three widths: up to two steps (0.15 %) short; the
        # discrete array's beam is wider than the aperture's by less than that from 32 elements up (0.09 %)
        assert r["width_deg"] >= r["width_closed_deg"] * (1.0 - 2.0 * 3.0 / 4000.0)
        if r["n"] >= 8:
            assert r["width_deg"] / r["width_closed_deg"] - 1.0 < 0.01
        assert r["beams"] == math.ceil(r["beams_closed"]) == math.ceil(r["beams_array"]) == r["n"]
        assert r["beams_array"] <= r["beams_closed"] * (1.0 + 2.0 * 3.0 / 4000.0)       # the same grid
        d = r["beam_directions_deg"]
        assert d[0] > -ar["fov_deg"] and d == sorted(d) and np.allclose(d, -np.asarray(d[::-1]), atol=1e-9)
    assert _row(ar, 2)["width_deg"] == pytest.approx(60.0, abs=0.1) and _row(ar, 8)["width_deg"] == pytest.approx(12.79, abs=0.006)
    assert arrays.half_power() == pytest.approx(0.886, abs=5e-4)


def test_adjacent_beams_cross_where_the_entry_says(ar):
    """Each pair of neighbours meets at -3 dB of both (arraytx's array factor, evaluated between them), and the outermost
    beams' -3 dB edges are outside the field of view."""
    s = ar["setup"]
    drop = S.num("jcas60.array#crossover_db").value
    for n in (2, 8, 32):
        g = arrays.geometry(s, n, "isotropic")
        d = _row(ar, n)["beam_directions_deg"]
        u = np.sin(np.radians(d))
        for a, b, ua, ub in zip(d, d[1:], u, u[1:]):
            mid = np.array([math.degrees(math.asin(0.5 * (ua + ub)))])
            for th in (a, b):
                af = abs(BM.array_factor_cw(g, th, 0.0, mid, ar["mode"]))[0] / abs(BM.array_factor_cw(g, th, 0.0, np.array([th]), ar["mode"]))[0]
                assert 2.0 * db(af) == pytest.approx(-drop, abs=0.05)
        assert u[-1] + arrays.beam_half_width_u(g, ar["mode"]) >= math.sin(math.radians(ar["fov_deg"]))


def test_a_sweep_costs_one_frame_per_beam(ar):
    for r in ar["rows"]:
        for p in r["readings"]:
            for f in p["fields"]:
                assert f["air_sweep"] == pytest.approx(f["air_one_beam"] * r["beams"])
        assert r["sweeps_per_s_at_one_beams_air_time"] == pytest.approx(ar["frames_per_s"] / r["beams"])
        assert r["scan_loss_edge_db"] == pytest.approx(6.02, abs=0.006)
    assert _row(ar, 32)["readings"][0]["fields"][1]["air_sweep"] > 1.0                  # 32 beams of the TRN field do not fit 30 sweeps a second
    assert _row(ar, 16)["readings"][0]["fields"][1]["air_sweep"] == pytest.approx(0.9903, abs=5e-5)     # 16 only just do, on the table's 3 TRN units (0.7222 on 2)
    comm = ar["rows"][0]["readings"][0]["limit"]
    assert _cell(ar, 8, comm, "TRN field")["air_sweep"] == pytest.approx(0.4952, abs=5e-5)
    assert _cell(ar, 8, comm, "L-CEF")["air_sweep"] == pytest.approx(0.0930, abs=5e-5)


def test_law4_the_squint_on_two_roads(ar):
    """The band integral against the waveform driven element by element: the same to 1e-3 dB; 0.11 dB at 32
    elements and 60 deg, nothing with true time delay, and as the tangent squared.  (0.20 dB without the range
    window: Hann across the occupied band weighs the band's edges, where the squint is, less.)"""
    for q in ar["squint"]:
        assert abs(q["closed_db"] - q["sim_db"]) < 1e-3
        assert (q["closed_db"] < 1e-6) if q["mode"] == "ttd" else (0.0 < q["closed_db"] < 0.25)
    by = {(q["field"], q["theta_deg"]): q["closed_db"] for q in ar["squint"] if q["mode"] == "phase"}
    assert by[("L-CEF", 60.0)] == pytest.approx(0.1091, abs=5e-5) and by[("TRN field", 60.0)] == pytest.approx(by[("L-CEF", 60.0)], abs=1e-4)
    assert by[("L-CEF", 60.0)] / by[("L-CEF", 30.0)] == pytest.approx((math.tan(math.radians(60.0)) / math.tan(math.radians(30.0))) ** 2 / 3.0, rel=0.02)


def test_law4_the_link_on_two_roads_at_the_communication_limit(ar):
    for q in ar["roads"]:
        assert q["n"] == 32 and q["eirp_dbm"] == 40.0 and abs(q["snr_sim_db"] - q["snr_grid_db"]) < 0.3


def test_the_leakage_takes_most_of_the_arrays_gain_back(ar):
    """With N PAs beside the receiver the monostatic row keeps +0.8 dB (leakages in phase) to +15.6 dB (their powers
    add) of the array's 24.5 dB at the communication limit, and both roads say so.  (At the 40 dB gain setting
    +2.2 / +16.7 dB: one element then kept less, 12.33 against 13.65 dB, the in-phase bound the same 14.48 dB;
    +1.8 / +16.4 dB without the range window; +0.7 / +15.5 dB while the table's LO was the TGad evaluation model.)"""
    k = ar["leakage"]
    row = {(r["n"], r["limit"]): r for r in k["rows"]}
    comm, radar = k["limit"], next(r["limit"] for r in k["rows"] if r["limit"] != k["limit"])
    one, eight = row[(1, comm)], row[(32, comm)]
    assert one["sums"][0] == {**one["sums"][1], "sum": "sum of powers"}                  # one element: the two sums are one
    assert one["sums"][0]["need_db"] == pytest.approx(39.68, abs=0.006)                  # the comparison table's own figure (the ADC's)
    assert eight["snr_no_leak_db"] - one["snr_no_leak_db"] == pytest.approx(24.5, abs=0.006)
    gain = [q["snr_closed_db"] - one["sums"][0]["snr_closed_db"] for q in eight["sums"]]
    assert gain[0] == pytest.approx(15.56, abs=0.02) and gain[1] == pytest.approx(0.83, abs=0.02)
    # the needed isolation follows the conducted power: +10 log10(N) (powers) or +20 log10(N) (in phase) at full power
    assert eight["sums"][0]["need_db"] - one["sums"][0]["need_db"] == pytest.approx(eight["eirp_dbm"] - 15.5 - db(32), abs=0.01)
    assert eight["sums"][1]["need_db"] - one["sums"][0]["need_db"] == pytest.approx(eight["eirp_dbm"] - 15.5, abs=0.01)
    # under the radar reading the array only backs the PAs off: the leakage falls by up to 10 log10(N) and the 40 dB
    # found are enough from four elements on; at the 36 dB setting one element is enough too (by 0.32 dB), two are not
    assert row[(8, radar)]["sums"][0]["shortfall_db"] < 0.0 and row[(4, radar)]["sums"][0]["shortfall_db"] < 0.0
    assert row[(1, radar)]["sums"][0]["shortfall_db"] == pytest.approx(-0.32, abs=0.006) and row[(2, radar)]["sums"][0]["shortfall_db"] > 0.0
    assert len({row[(n, radar)]["sums"][1]["need_db"] for n in (2, 4, 8, 16, 32)}) == 1          # in phase, capped: one leakage whatever N
    assert all(q["binding"] == "ADC quantisation" for r in k["rows"] for q in r["sums"])      # at the 36 dB setting; compression bound everywhere at 40 dB
    powers, phase = k["roads"]
    for q, r in zip(k["roads"], eight["sums"]):                                          # law 4
        assert q["snr_closed_db"] == r["snr_closed_db"]
    assert abs(powers["snr_sim_db"] - powers["snr_closed_db"]) < 0.5
    # the in-phase bound sits at an SNR of 14 dB and reads +0.95 dB, just inside law 4's line (+1.01 dB before both
    # sides read range through one window).  Looked into, not tuned (cairn/LOG.md 2026-12-06): 0.66 dB is the
    # simulated peak reading high at this SNR -- with
    # the target 20 dB up the floor does not move -- and 0.29 dB is the closed form, which stays with the loud target:
    # it over-states the ADC's noise where only the phase noise dithers it and under-states the phase-noise residue
    # behind the limiter; on the former LO the two cancelled (-0.11 dB).  Held as measured; the closed form is in the
    # ROADMAP
    assert phase["snr_sim_db"] - phase["snr_closed_db"] == pytest.approx(0.95, abs=0.02)
    assert phase["loud_snr_sim_db"] - phase["loud_snr_closed_db"] == pytest.approx(0.29, abs=0.03)
    assert abs(phase["loud_floor_sim_dbm"] - phase["floor_sim_dbm"]) < 0.05
    assert abs(k["snr_no_leak_sim_db"] - k["snr_no_leak_closed_db"]) < 0.3


def test_the_entry_is_read_and_its_limits_are_refused():
    assert S.raw("jcas60.array#steering") == "phase" and S.num("jcas60.array#rx_elements").value == 1
    assert arrays.beams_placed(arrays.geometry(config.setup(), 1), 60.0, "phase") == [0.0]


def test_the_elements_pattern_against_a_60_ghz_arrays_own_scan(ar):
    """The cos element's one-way loss lies between li2021's E and H planes out to 50 deg and within 2 dB of either at
    the edge of view (6.02 against 7.9 and 5.8 dB at 60 deg)."""
    sc = ar["scan"]
    assert sc["angles_deg"][-1] == 60.0 and sc["cos_db"][-1] == pytest.approx(6.02, abs=0.006)
    for a, c, e, h in zip(sc["angles_deg"], sc["cos_db"], sc["e_db"], sc["h_db"]):
        assert abs(c - e) < 2.0 and abs(c - h) < 2.0, a
        if 20.0 <= a <= 60.0:
            assert h <= c <= e, a


def test_the_datasheets_half_power_widths_are_narrower_than_cos(ar):
    """The sensitivity rows of section 2 (closed form only).  The table's pattern stays arraytx's cos; the datasheet
    that gave the element's gain lists half-power widths narrower than cos's 90 deg.  Each row is cos^m through its
    half-power point: 3.01 dB there by construction, the cos row is m = 2 and is the scan table's own cos row, and a
    narrower width loses more at every angle and keeps fewer of the widest array's beams inside half power."""
    pt, sc = ar["pattern"], ar["scan"]
    cos, rows = pt["rows"][0], pt["rows"][1:]
    assert cos["name"].startswith("cos") and cos["half_deg"] == pytest.approx(45.0, abs=1e-9) and cos["m"] == pytest.approx(2.0, abs=1e-12)
    assert cos["loss_db"] == sc["cos_db"]                                   # the same numbers the table's rows stand on
    assert [arrays.pattern_loss_db(cos["m"], a) for a in sc["angles_deg"]] == pytest.approx(cos["loss_db"], abs=1e-12)   # the family holds the baseline
    assert [r["name"] for r in rows] == ["E plane, tx", "E plane, rx", "H plane, tx", "H plane, rx"]
    entry = S.entry(pt["entry"]).value
    for r, field in zip(rows, ("hpbw_tx_e_deg", "hpbw_rx_e_deg", "hpbw_tx_h_deg", "hpbw_rx_h_deg")):
        lo, typ, hi = entry[field]
        assert (r["half_range_deg"][0], r["half_deg"], r["half_range_deg"][1]) == (0.5 * lo, 0.5 * typ, 0.5 * hi)
        assert arrays.pattern_loss_db(r["m"], r["half_deg"]) == pytest.approx(-db(0.5), abs=1e-12)
        assert r["half_deg"] < cos["half_deg"] and r["m"] > cos["m"]
        assert all(x >= c for x, c in zip(r["loss_db"], cos["loss_db"])) and r["loss_db"][-1] > 2.0 * cos["loss_db"][-1]
        assert r["beams_inside"] == sum(1 for b in _row(ar, pt["n"])["beam_directions_deg"] if abs(b) <= r["half_deg"]) < cos["beams_inside"] < pt["beams"]
    e_tx, e_rx, h_tx, h_rx = rows
    assert e_tx["loss_db"][-1] == pytest.approx(12.25, abs=0.006) and (cos["beams_inside"], e_tx["beams_inside"], h_tx["beams_inside"], h_rx["beams_inside"]) == (26, 20, 12, 10)
    # both ways at example 03's target: the pair of rows of each plane, added
    assert pt["target_deg"] == S.num("jcas60.rx_array#target_angle_deg").value
    two = {q["name"]: q["db"] for q in pt["two_way"]}
    assert two["cos"] == pytest.approx(-4.0 * db(math.cos(math.radians(pt["target_deg"]))), abs=1e-12)
    assert two["E plane"] == e_tx["at_target_db"] + e_rx["at_target_db"] and two["H plane"] == h_tx["at_target_db"] + h_rx["at_target_db"]
    assert two["cos"] == pytest.approx(1.08, abs=0.006) and two["E plane"] == pytest.approx(2.20, abs=0.006) and two["H plane"] == pytest.approx(6.96, abs=0.006)
    # the table's own rows do not read these: the edge-of-view loss is still cos's
    assert all(r["scan_loss_edge_db"] == cos["loss_db"][-1] for r in ar["rows"])
