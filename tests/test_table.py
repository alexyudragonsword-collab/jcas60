"""Acceptance of milestone 0's table: row A is fmcw_radar's report item by item; the example prints what is kept."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from jcas60 import ENGINE_BANNER, budget, config, regulatory, table
from jcas60 import fmcw_row as A

REPO = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def t():
    return table.build()


#: the table's cell -> where fmcw_radar's report has it (a path, or a function of the report)
ROW_A = {
    "bandwidth_hz": lambda g: g("radar.sweep_ghz") * 1e9,
    "range_res_m": "radar.range_res_rect_m", "range_width_m": "radar.range_res_m", "range_sidelobe_db": "radar.window_sidelobe_db",
    "range_max_m": "radar.max_range_m", "velocity_res_mps": "radar.velocity_res_mps", "velocity_max_mps": "radar.max_velocity_mps",
    "eirp_dbm": "compliance.eirp_dbm", "snr_db": "detection.snr_cell_db", "pd": "detection.pd", "pfa": "detection.pfa",
    "snr_required_db": "detection.range_at_pd.snr_required_db", "range_pd_m": "detection.range_at_pd.snr_limited_range_m",
    "range_actual_m": "detection.range_at_pd.range_m",
    "cap_dbm": "compliance.limit_dbm", "backoff_db": "compliance.tx_backoff_db", "off_time_required_s": "compliance.off_time_required_s",
    "adc_fs_hz": lambda g: g("radar.adc_fs_msps") * 1e6, "adc_bits": "radar.adc_bits",
    "air_fraction": lambda g: g("compliance.frame_on_s") / g("compliance.frame_period_s"),
}


def test_row_a_equals_fmcw_radars_report_item_by_item(t):
    a = t["rows"][0]
    for cell, where in ROW_A.items():
        want = where(A.get) if callable(where) else A.get(where)
        assert a[cell].value == want, cell
    assert a["window_loss_db"].value == next(r["value"] for r in A.get("budget") if r["term"] == "window loss")
    assert a["rule"] == A.get("compliance.rule") and a["range_window"] == A.get("radar.range_window")
    assert a["off_time_have_s"].value == A.governing_tier()["off_time_have_s"] and a["tier"] == A.governing_tier()["label"]
    assert a["leakage"] is None and A.get("leakage") is None
    # fmcw_radar's example 00 as printed, on row A's config since 0.2.39 (fmcw_radar#53); its default config's line beside it.
    # 0.2.41: its statistical engine moves the target during the frame, so the expected value has the walk in (42.82 ->
    # 42.81 dB) and the two engines differ by +0.12 dB where they differed by +0.10 (the default config: +0.05 -> +0.07)
    # 0.2.46: its LO spectrum is the loop's continuous-time output and the chirp generator's quantisation is added over the whole
    # grid of the x10 LO file: the statistical side reads 42.82 dB again (per-look SNR +0.0094 dB) and the difference is +0.11
    # 0.2.47: a cell's phase-noise floor counts only what changes from chirp to chirp; its example 00 expects 42.83 dB: +0.09
    # (0.2.48, the x10 LO's profile re-exported, does not move the line)
    assert a["paths_delta_db"].value == 0.09 and A.provenance()["config"] in a["paths_delta_db"].ref
    assert A.engines_difference_db("default").value == 0.06                 # +0.07 until 0.2.47


def test_row_as_engine_difference_is_found_by_its_configs_name():
    """The line is looked up by the config's name: a config example 00 does not print raises rather than falling back
    on the default config's line (which is what the table read until fmcw_radar#53 was answered)."""
    with pytest.raises(ValueError, match="no two engines' difference"):
        A.engines_difference_db("configs/radar_60g_subarray_g36.yaml")


def test_row_a_cells_not_in_the_report_are_derived_from_it_and_say_so(t):
    a = t["rows"][0]
    for cell in ("processing_gain_db", "loss_mbps"):
        assert a[cell].tag == "derived" and "fmcw_radar report" not in a[cell].ref
    # the range at Pd 0.9 is read from the report since fmcw_radar#42; this library's old extrapolation -- the report's
    # SNR carried out by R^4 and the oxygen term -- lands on the same figure (row A's config has no IF high-pass)
    r = a["range_pd_m"].value
    snr_there = a["snr_db"].value - 40 * __import__("math").log10(r / 5.0) - A.get("inputs.oxygen_db_per_km.value") * 2 * (r - 5.0) / 1e3
    assert snr_there == pytest.approx(a["snr_required_db"].value, abs=1e-6)
    assert a["range_limited_by"] == "if_band" and a["range_actual_m"].value == a["range_max_m"].value


def test_every_row_is_held_to_one_criterion_on_its_own_map(t):
    """One criterion for the three ways -- Pd at Pfa under the CA-CFAR of the row's own map: row A's is its report's
    figure, the ay rows' is fmcw_radar's cfarstats on the ay map; each ay row's range is where its closed-form cell
    SNR falls to it."""
    req = t["rows"][0]["snr_required_db"]
    assert req.value == t["snr_required_db"] == pytest.approx(12.03, abs=0.005)        # 12.24 until fmcw_radar 0.2.44: the first-order form it replaced asked 0.21 dB too much
    assert t["snr_required_db"] - t["snr_required_known_noise_db"] == pytest.approx(0.28, abs=0.005) == pytest.approx(t["rows"][0]["cfar_loss_db"].value, abs=0.005)
    s = t["setup"]
    need = budget.cfar_snr_required(s, t["rows"][0]["pfa"])
    assert need.value == t["snr_required_ay_db"] == pytest.approx(11.815, abs=5e-4) and need.tag == "derived"
    assert t["snr_required_known_noise_db"] < need.value < req.value                   # the ay map costs its CFAR less than row A's does
    for r in t["rows"][1:]:
        assert r["snr_required_db"].value == need.value
        field = s.trn_field if r["field"] == "TRN field" else s.field
        at = budget.link(s, r["kind"], r["eirp_dbm"], r["range_pd_m"].value, field).snr_cell_db.value
        assert at == pytest.approx(need.value, abs=1e-6), (r["name"], r["limit"])


def test_row_as_cfar_figure_recomputed_with_the_vendored_functions():
    """fmcw_radar#44's acceptance: its report's 12.03 dB (12.24 until 0.2.44) comes out of the vendored cfarstats on row A's map -- Hann on
    both axes, the range axis padded as the report says, the guard and training cells the report implies."""
    import numpy as np

    from jcas60.vendor.fmcw_radar.processing import cfarstats as CS
    from jcas60.vendor.fmcw_radar.processing.windows import range_window, window
    g = A.get
    pad = int(g("cfar.range_pad"))
    guard = int(round(g("cfar.guard_bins_range") * pad))
    train = int(g("cfar.window_half_range")) - guard
    n = int(round(g("radar.adc_fs_msps") * g("radar.chirp_us")))
    st = CS.cfar_statistics_2d(window("hann", int(g("radar.n_chirps"))), 1, range_window(g("radar.range_window"), n, 0), pad, guard, train, g("detection.pfa"))
    assert (pad, guard, train, n) == (4, 2, 8, 1000)
    assert CS.cfar_snr_for_pd(g("detection.range_at_pd.pd"), st) == pytest.approx(g("cfar.snr_pd90_db"), abs=1e-9) == pytest.approx(12.032926, abs=1e-6)
    assert st["n_train_eff"] == pytest.approx(g("cfar.n_train_eff"), rel=1e-9) and st["pfa_cell"] == pytest.approx(g("cfar.pfa_cell"), rel=1e-9)
    # no windows at all (the reply's second figure): 0.048 dB over the known-noise 11.749 dB
    plain = CS.cfar_statistics_2d(np.ones(64), 1, np.ones(512), 1, guard, train, g("detection.pfa"))
    assert CS.cfar_snr_for_pd(0.9, plain) == pytest.approx(11.797, abs=5e-4)


def test_law4_the_ay_maps_cfar_on_two_roads(t):
    """The closed form (fmcw_radar's exact Hermitian form) against the CA-CFAR run on maps of the ay map's shape:
    the false-alarm rate and the detection probability at the required SNR, each within three standard errors."""
    c = t["cfar"]
    assert c["n_train"] == 416 and c["n_train_eff"] == pytest.approx(144.52, abs=0.01) and c["loss_db"] == pytest.approx(0.0657, abs=5e-4)
    assert abs(c["pfa_cell_sim"] - c["pfa_cell_closed"]) < 3.0 * c["pfa_cell_sim_sigma"] and c["pfa_cell_sim_sigma"] < 0.06 * c["pfa_cell_closed"]
    assert abs(c["pd_sim"] - t["setup"].pd.value) < 3.0 * c["pd_sim_sigma"] and c["pd_sim_sigma"] < 0.005
    assert c["pfa_cell_closed"] == pytest.approx(1.199e-4, rel=1e-3)                   # 20 % over the design: correlated training cells (9 % before the range window correlated the lags)


def test_row_as_leakage_is_the_leakage_reports_item_by_item(t):
    """Row A's leakage block is read, not computed: every number equals fmcw_radar's report of row A's radar with the
    leakage model and its IF high-pass on, whose inputs equal row A's (fmcw_radar#44, #50)."""
    rep, base = A.variant("leakage")["report"], A.report()
    al, k = t["a_leakage"], rep["leakage"]
    assert al["inputs_equal_row_a"] and rep["inputs"] == base["inputs"] == A.variant("adpll")["report"]["inputs"]
    assert base["leakage"] is None and A.variant("adpll")["report"]["leakage"] is None
    # since fmcw_radar#50 the leakage config is row A's with the model on, on the same x10 LO (until then it was on
    # fmcw_radar's own ADPLL, and the table said so); the table says which beside the lines it reads
    assert al["on_row_a_lo"] and al["lo_source"] == A.get("radar.lo_source") != A.variant("adpll")["report"]["radar"]["lo_source"]
    assert "on row A's LO, the table's" in table.render(t)
    for section in ("radar", "inputs", "target", "chirp", "nonlinearity", "angle"):
        assert rep[section] == base[section], section
    assert A.variant("leakage")["_provenance"]["sha"] == A.provenance()["sha"]
    assert (al["level_rx_dbm"].value, al["isolation_db"].value, al["isolation_db"].tag, al["path_delay_s"].tag) == (k["level_rx_dbm"], k["isolation_db"], "spec", "assumed")
    assert al["conducted_dbm"].value == rep["compliance"]["conducted_dbm"] == base["compliance"]["conducted_dbm"]
    for c, src in zip(al["cases"], (k, k["without_hpf"])):
        assert (c["need_db"].value, c["spare_db"].value, c["snr_loss_db"].value, c["p1db_kind"]) == \
            (src["isolation_needed_db"], src["isolation_spare_db"], src["snr_loss_db"], src["p1db_kind"])
        assert c["leak_allowed_dbm"].value == al["conducted_dbm"].value - c["need_db"].value and c["leak_allowed_dbm"].tag == "derived"
    hpf, bare = al["cases"]
    assert (hpf["p1db_kind"], bare["p1db_kind"]) == ("out of band", "in band")
    assert hpf["need_db"].value == pytest.approx(12.89, abs=0.006) and bare["need_db"].value == pytest.approx(30.89, abs=0.006)
    # the same front end without a filter, the same knee: compression allows about the same leakage whichever
    # waveform.  At the 40 dB setting row A allowed 0.49 dB less than row B's compression alone; at 36 dB it is 0.99:
    # both of row A's cases need 0.51 dB more than the 4 dB the in-band P1dB moved (12.39 -> 12.89, 34.39 -> 30.89),
    # the share of its criterion that does not follow the compression point -- its 12-bit ADC sees the echo 4 dB lower.
    # (row B on p = 2 needs 39.2 dB for compression, allows -27.2 dBm: the gap turns +0.31 and this goes red.)
    b = t["monostatic"][0]["cost"]
    gap = bare["leak_allowed_dbm"].value - (b.conducted_dbm.value - b.need_compression_db.value)
    assert -1.0 < gap < 0.0 and gap == pytest.approx(-0.99, abs=0.006)
    # row B's whole need is the ADC's since the 36 dB setting (compression 37.9, phase noise 37.2 dB)
    assert b.binding == "ADC quantisation" and max(b.need_pn_db.value, b.need_compression_db.value) < b.need_db.value == b.need_adc_db.value
    assert hpf["leak_allowed_dbm"].value - bare["leak_allowed_dbm"].value == pytest.approx(18.0, abs=0.05)


def test_the_recorded_report_is_what_the_pinned_fmcw_radar_writes():
    """Regenerates the report from the pinned commit when the sibling checkout is there (CI checks it out)."""
    import upstream_report as U
    if U.sibling() is None:
        pytest.skip("fmcw_radar checkout not present")
    assert U.main(["check", "--strict"]) == 0
    assert A.provenance() == U.UPSTREAM


def test_the_numbers_the_conclusions_quote(t):
    """cairn/comparison-table.md quotes these; a change that moves one has to revisit the conclusions."""
    rows = t["rows"]
    got = {"A snr": rows[0]["snr_db"].value, "B comm snr": rows[1]["snr_db"].value, "B radar snr": rows[2]["snr_db"].value,
           "B comm range": rows[1]["range_pd_m"].value, "A range": rows[0]["range_pd_m"].value,
           "B res cm": rows[1]["range_res_m"].value * 100, "A res cm": rows[0]["range_res_m"].value * 100,
           "B width cm": rows[1]["range_width_m"].value * 100, "B clean": rows[1]["range_max_m"].value,
           "need": t["monostatic"][0]["cost"].need_db.value, "ghost": t["monostatic"][0]["ghost"]["need_sim_db"],
           "B trn snr": rows[5]["snr_db"].value, "B trn clean": rows[5]["range_max_m"].value, "B trn range": rows[5]["range_pd_m"].value, "B trn radar snr": rows[6]["snr_db"].value, "air trn": rows[5]["air_fraction"].value * 100,
           "comp 40": t["monostatic"][0]["checks"][1]["comp_snr_closed_db"], "image 40": t["monostatic"][0]["checks"][1]["comp_image_sim_dbc"], "need adc": t["monostatic"][0]["cost"].need_adc_db.value,
           "need pn": t["monostatic"][0]["cost"].need_pn_db.value, "air": rows[1]["air_fraction"].value * 100, "air A": rows[0]["air_fraction"].value * 100}
    want = {"A snr": 43.05, "B comm snr": 29.59, "B radar snr": 27.59, "B comm range": 13.70, "A range": 28.64, "B res cm": 8.52, "A res cm": 3.75,
            "B width cm": 10.19, "B clean": 10.90, "need": 39.68, "ghost": 43.4, "B trn snr": 44.36, "B trn clean": 21.80, "B trn range": 31.12, "B trn radar snr": 42.36, "air trn": 6.19, "comp 40": -0.47, "image 40": -21.2, "need adc": 39.68, "need pn": 37.2, "air": 1.16, "air A": 19.20}
    for k, v in want.items():
        assert got[k] == pytest.approx(v, abs=0.006 if (abs(v) < 20 and k not in ("ghost", "image 40")) or "snr" in k or "range" in k else 0.06), k
    assert regulatory.comm_rate_mbps().value == 4620.0
    assert budget.snr_required_db(config.setup().pd.value, 1e-4) == pytest.approx(11.749, abs=1e-3)


def test_golay_sidelobes_rise_with_velocity_from_exact_cancellation(t):
    g = t["golay"]
    # at rest the pair cancels exactly: what is left is under the arithmetic's rounding, and is reported as that bound
    assert g[0][0] == 0.0 and g[0][1] == t["rounding_dbc"]["l_cef"] < -200.0 and g[1][1] > g[0][1] + 100.0
    assert g[1][0] == 2.0 and -90.0 < g[1][1] < -85.0
    levels = [x[1] for x in g]
    assert levels == sorted(levels)
    # 20 dB a decade: the sidelobe goes as the carrier's turn over the field
    assert (g[4][1] - g[3][1]) == pytest.approx(20 * __import__("math").log10(g[4][0] / g[3][0]), abs=0.3)


def test_example_prints_the_expected_output_with_the_banner_first(t):
    want = (REPO / "examples" / "expected" / "00_comparison_table.txt").read_text(encoding="utf-8")
    assert want.splitlines()[0] == ENGINE_BANNER
    assert table.render(t) == want                                # in process
    got = subprocess.run([sys.executable, str(REPO / "examples" / "00_comparison_table.py")], capture_output=True, text=True, check=True).stdout
    assert got == want                                            # and as a script (tools/example_drift.py compare does the same)


def test_every_number_cell_of_the_table_carries_a_tag(t):
    from jcas60.sources import TAGS, Num
    n = 0
    for r in t["rows"]:
        for k, v in r.items():
            if isinstance(v, Num):
                n += 1
                assert v.tag in TAGS and v.ref, (r["name"], k)
    assert n > 100


def test_the_trn_field_is_built_from_the_entry_and_is_clean_on_blocks_2_to_5(t):
    """The TRN rows' field: a TRN-R packet's units from edmg.trn_field, correlated on blocks 2-5 of every subfield."""
    import numpy as np

    from jcas60 import field as F
    from jcas60 import sources as S
    s = t["setup"]
    f = s.trn_field
    # the table's TRN rows are on the long sequence since 2026-12-05 (jcas60.trn_sensing#seq_length), on 3 units of
    # TRN_BL = 256 since 2026-12-07 (the user's decision)
    per_unit, n = F.trn_r_subfields_per_unit(), int(s.trn_bl.value)
    assert s.trn_seq_length == S.raw("jcas60.trn_sensing#seq_length") == "long" and s.trn_bl.tag == "spec" and int(s.trn_units.value) == 3
    assert (per_unit, n) == (10, 256) and f.chips.size == int(s.trn_units.value) * per_unit * 6 * n == 46080
    assert f.n_correlated == int(s.trn_units.value) * per_unit * 4 * n == 30720 and len(f.windows) == 30
    assert f.zero_sidelobe_chips == n and t["rows"][5]["range_max_m"].value == pytest.approx(21.80, abs=0.006)     # the clean zone is one block
    assert s.trn_packet_chips.value == s.packet_chips.value + f.chips.size and s.trn_packet_chips.value % 4 == 0   # the rotation carries on
    # a delayed copy, any delay up to one block either way: the correlation over blocks 2-5 is the delay's and nothing else
    for d in (0, 1, 57, 127, 255, -1, -100, -250):
        got = sum(np.vdot(ref, f.chips[w0 + n * 6 - d: w0 + n * 6 - d + len(ref)]) for w0, ref in f.windows[:-1])
        assert abs(got) < 1e-9 if d else abs(got - (len(f.windows) - 1) * 4 * n) < 1e-9
    # all six blocks leave the neighbours' cross-correlations: 76 of 1536 at 173 chips from the target (-26.1 dBc on the
    # chips, -26.3 through the pulse on 3 units, -26.4 on 2).  The 128-chip pair is no better (44 of 768 at 91 chips, -24.8 dBc); the -36.4 dBc
    # this line held until 2026-12-05 was what fell inside a 128-chip zone with the target at 59 chips
    assert t["golay_trn"][0][1] == t["rounding_dbc"]["trn"] < -200 and t["golay_trn_all_blocks"] == pytest.approx(-26.3, abs=0.06)
    ga, gb = F.tabulated("ga256"), F.tabulated("gb256")
    worst = max(abs(float(np.dot(gb[n - d:], ga[:d]) + np.dot(ga[n - d:], gb[:d]))) for d in range(1, n))
    assert worst == 76.0
    assert t["golay_trn"][1][0] == 2.0 and t["golay_trn"][1][1] == pytest.approx(-80.2, abs=0.06) and t["golay_trn"][1][2] > -0.01
    # the number of units: two were settled with TRN_BL as the fewest that reach row A under the communication limit
    # (no range window then).  Under the window both sides now share two units are 0.44 dB short, so the user moved the
    # table to three (2026-12-07): the fewest that reach row A, 1.32 dB over it.  Two still would without the window.
    a = t["rows"][0]["snr_db"].value
    sweep = {u: snr for u, _, snr, *_ in t["trn_sweep"]}
    units = int(s.trn_units.value)
    assert sweep[units] - a == pytest.approx(1.32, abs=0.006) and sweep[units] >= a > sweep[units - 1]
    assert sweep[units - 1] - a == pytest.approx(-0.44, abs=0.006)
    assert sweep[units - 1] + t["rows"][5]["link"].range_loss_db.value >= a        # without the range window two units reach it
    assert "the table uses 3 units: the fewest that reach row A's SNR" in table.render(t)
    assert sweep[units] == pytest.approx(t["rows"][5]["snr_db"].value, abs=1e-9)


def test_the_range_sidelobe_under_the_window_is_the_highest_past_the_first_null_on_both_roads(t):
    """Under the range window the lobes are no longer half-way between the chips: the figure to hold against row A's
    is the highest past the first null, and the table prints that one, from both roads."""
    sl = t["range_sidelobe"]
    assert sl["closed_db"] == pytest.approx(-27.3, abs=0.06) and sl["sim_db"] == pytest.approx(sl["closed_db"], abs=0.05)
    assert sl["first_null_chips"] == pytest.approx(1.56, abs=0.07)
    assert sl["closed_db"] > t["rows"][0]["range_sidelobe_db"].value + 4.0         # 5 dB short of row A's Hann on a flat sweep
    # the readings at 1.5 / 2.5 / 3.5 chips sit beside nulls under the window: lower than the highest lobe, and not printed
    assert all(lvl < sl["closed_db"] - 3.0 for _, lvl in t["pulse_sidelobes"])
    text = table.render(t)
    assert "the highest past the first null" in text and "dB at 1.5 chips" not in text


def test_the_two_correlators_agree():
    """A long field is correlated through one FFT against a template, the L-CEF by gathering its two windows: the
    same sums, checked on the L-CEF where both can run."""
    import numpy as np

    from jcas60 import wavesim as W
    s = config.setup()
    a, b = W.Simulator(s), W.Simulator(s)
    assert not a._by_fft and W.Simulator(s, s.trn_field)._by_fft
    tmpl = np.zeros(b.n, dtype=complex)
    for w0, ref in s.field.windows:
        tmpl[(b.start + w0) * b.osr: (b.start + w0 + len(ref)) * b.osr: b.osr] = ref
    b._by_fft, b._tmpl_f = True, np.conj(np.fft.fft(tmpl))
    paths = [W.Path(-85.0, 58.7 / s.chip_rate_hz.value, 4.0), W.Path(-28.0, s.leak_delay_s.value)]
    x, y = a.frame(paths, W.Options(n_packets=2)).cir, b.frame(paths, W.Options(n_packets=2)).cir
    assert np.abs(x - y).max() < 1e-12 * np.abs(x).max()


def test_the_reader_finds_a_slow_target_next_to_the_ridge(t):
    """On the exchange's burst the bistatic target sits 1.68 Doppler bins from the static direct path (3 TRN units; 1.29
    on 2) -- inside the two bins the reader keeps clear of the ridge.  The peak is then searched within one bin of the target's expected
    Doppler (a row whose target is farther out, like B's at 5.2 bins, is read as before: the fingerprint holds that)."""
    s = t["setup"]
    assert int(s.sim["ridge_doppler_bins"]) == 2
    for r in (t["rows"][3], t["rows"][4], t["rows"][7], t["rows"][8]):
        # +0.15 / +0.18 dB on the L-CEF rows, -0.06 / -0.07 on the TRN field's (4 frames; +0.18 / +0.21 and 0.00 on 2
        # units; +0.12 / +0.15 before the range window)
        assert abs(r["paths_delta_db"].value) < 0.25, (r["name"], r["limit"], r["paths_delta_db"].value)
        assert r["doppler_bins_from_zero"] == pytest.approx(1.678, abs=1e-3) and r["two_paths"]["cfar_target"]
        assert abs(r["two_paths"]["velocity_read_mps"] - s.velocity_mps.value) < 0.1 and abs(r["two_paths"]["range_read_m"] - 5.0) < 0.01
        # the direct path alone, on the zero-Doppler row at the target's delay: the pair's zero zone keeps it down
        assert -75 < r["static_ridge_at_target_dbc"] < -70          # -72.3 ... -72.5 dBc under the range window (-73.0 on 2 units; -59.0 without it)
    for r in (t["rows"][1], t["rows"][2], t["rows"][5], t["rows"][6]):
        assert r["doppler_bins_from_zero"] == pytest.approx(5.165, abs=1e-3)


def test_row_c_runs_on_the_exchanges_packets_and_row_b_on_its_own(t):
    """Row C since 2026-12-05: BRP frames (preamble and headers, the entry's least data field, the TRN field) a SIFS
    apart; both of C's fields are read from these packets, so its L-CEF rows pay the TRN rows' air time.  The SNR of
    a cell does not move with the layout (the same chips, the same number of packets); the lag grid's straddle does
    not either -- what moves the on-grid SNR is the Doppler straddle, 1.37 -> 0.71 dB.  (Both figures without the range
    window; under it the lobe is wider along the lags and the two straddles together are 0.60 dB on 2 TRN units, 0.71
    on 3: the longer frame puts the target 1.68 bins out, 0.32 off a bin instead of 0.29.)"""
    s = t["setup"]
    sb, rows = s.bistatic, t["rows"]
    assert sb.trn_packet_chips.value == 5376 + (18 * 512 + 64) + 46080 == 60736 and sb.packet_chips.value == 5376 + 9280
    assert sb.interval_s.value == pytest.approx(60736 / 1.76e9 + 3e-6) == pytest.approx(37.51e-6, rel=1e-4) and s.interval_s.value == 1e-4
    for lcef, trn in ((rows[3], rows[7]), (rows[4], rows[8])):
        assert lcef["air_fraction"].value == trn["air_fraction"].value == pytest.approx(0.0736, abs=5e-5)
        assert lcef["packet_s"].value == trn["packet_s"].value == pytest.approx(34.51e-6, rel=1e-3)
        assert lcef["velocity_res_mps"].value == trn["velocity_res_mps"].value == pytest.approx(1.192, abs=1e-3)
        assert lcef["velocity_max_mps"].value == pytest.approx(38.15, abs=0.01)
        assert lcef["two_paths"]["straddle_db"].value == trn["two_paths"]["straddle_db"].value == pytest.approx(0.71, abs=0.006)
    assert rows[1]["air_fraction"].value == pytest.approx(0.0116, abs=5e-5) and rows[5]["air_fraction"].value == pytest.approx(0.0619, abs=5e-5)
    assert rows[1]["velocity_res_mps"].value == pytest.approx(0.387, abs=1e-3)
    got = [round(rows[k]["two_paths"]["closed_grid_db"].value, 2) for k in (3, 4, 7, 8)]
    # the TRN rows +1.76 dB of 3 units against 2, less 0.11 dB of the wider Doppler straddle; the L-CEF rows that 0.11 only
    assert got == [28.88, 26.88, 43.66, 41.66]
    # under the radar reading the device that sounds is on for 2.40 ms a frame: more off-time than the spread-out burst left
    assert rows[4]["off_time_have_s"].value == rows[8]["off_time_have_s"].value == pytest.approx(30.60e-3, abs=1e-5)
    assert rows[4]["tier"] == rows[2]["tier"] and rows[4]["cap_dbm"].value == rows[2]["cap_dbm"].value == 20.0
