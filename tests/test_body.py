"""Milestone 2's second step, a person as several scatterers (example 04 section 8): what it concluded, held."""
from __future__ import annotations

import math

import numpy as np
import pytest

from jcas60 import body, config
from jcas60 import budget as B
from jcas60 import fmcw_row as A
from jcas60 import sources as S
from jcas60 import table as T
from jcas60.physconst import C0, undb
from jcas60.vendor.fmcw_radar.processing import cfarstats as _cfarstats


@pytest.fixture(scope="module")
def ctx():
    s = config.setup()
    pfa = T.row_a()["pfa"]
    need = B.cfar_snr_required(s, pfa)
    return {"s": s, "pfa": pfa, "need": need, "b": body.build(s, T._Bench(s), pfa, need)}


# ----------------------------------------------------------------------------- the person
def test_the_points_share_out_the_whole_rcs_and_nothing_more():
    for instant in body.INSTANTS:
        for model in S.raw(f"{body.SHARES}#model"):
            pts = body.points(instant, model)
            assert len(pts) == 8 and sum(p.share for p in pts) == pytest.approx(1.0)
            legs = [p.share for p in pts[2:]]
            assert max(legs) == pytest.approx(min(legs))                                      # the legs' share in six equal points


def test_the_layout_is_the_entries_numbers():
    """Shares and height are the measured subject's, limb speeds and stride the gait entry's at the walking speed."""
    pts = {p.name: p for p in body.points("mid-swing")}
    assert pts["torso"].share == pytest.approx(0.454) and pts["head"].share == pytest.approx(0.081)
    assert pts["head"].height_m == pytest.approx(7.5 / 8 * 1.70) and pts["torso"].height_m == pytest.approx(5.5 / 8 * 1.70)
    assert [pts[f"swing {k}"].speed_mps - 1.1 for k in body.LEG] == pytest.approx([1.26, 2.14, 2.63])
    assert pts["stance ankle"].speed_mps == pts["stance toe"].speed_mps == 0.0               # a stance foot does not move over the ground
    ds = {p.name: p for p in body.points("double support")}
    assert ds["front toe"].ahead_m == pytest.approx(1.142 / 4) == pytest.approx(-ds["rear toe"].ahead_m)


def test_the_torso_is_where_the_tables_target_is(ctx):
    s = ctx["s"]
    g = B.geometry(s, "monostatic")
    placed = body.place(g, body.points("mid-swing"), 1.0)
    torso, head, toe = placed[1], placed[0], placed[4]
    assert torso.delay_s == g.delay_s and torso.weight == pytest.approx(0.454)
    assert torso.path_rate_mps == pytest.approx(2.0 * 1.1 * math.sqrt(1.0 - (5.5 / 8 * 1.7 - 1.0) ** 2 / 25.0))       # along the line of sight
    assert (head.delay_s - torso.delay_s) * C0 / 2.0 == pytest.approx(0.0323, abs=1e-4)                              # 3.2 cm further: under half a cell of row B
    assert toe.weight < 0.465 / 6                                                                                    # further away than the torso: weaker than its share


# ----------------------------------------------------------------------------- one point on a map
def test_a_point_at_rest_on_a_cell_reads_one(ctx):
    grid = body.grid_ay(ctx["s"])
    p = body.Placed("x", 40.0 / grid.cells_per_s, 0.0, 1.0)
    r = body.response(grid, p, [32.0, 33.0], [40.0, 41.0])
    assert abs(r[0, 0]) == pytest.approx(1.0, abs=1e-12) and abs(r[1, 0]) == pytest.approx(0.5, abs=1e-9)             # Hann: half on the next row


def test_the_response_is_budget_on_grids_sum(ctx):
    """For the table's own target the strongest cell of :func:`body.response` on the map's grid is ``budget.on_grid``'s."""
    s = ctx["s"]
    g = B.geometry(s, "monostatic")
    amp, lag, k = B.on_grid(s, g, 2)
    p = body.Placed("target", g.delay_s, g.path_rate(s.velocity_mps.value), 1.0)
    m = int(s.n_packets.value)
    r = np.abs(body.response(body.grid_ay(s), p, np.arange(m), np.arange(lag - 2, lag + 3) / 2.0))
    i, j = np.unravel_index(int(np.argmax(r)), r.shape)
    assert r[i, j] == pytest.approx(amp, rel=1e-12) and j == 2 and (i - m // 2) % m == k


def test_row_as_cells_are_its_reports(ctx):
    g = body.grid_a()
    assert g.wavelength_m / (2.0 * g.window.size * g.interval_s) == pytest.approx(A.get("radar.velocity_res_mps"), rel=1e-12)
    assert C0 / (2.0 * g.cells_per_s) == A.get("radar.range_res_rect_m") and g.pad == A.get("cfar.range_pad")
    assert g.pulse(np.array([0.0, 1.0, 2.0])) == pytest.approx([1.0, 0.5, 0.0], abs=1e-3)                             # Hann: -6 dB one cell off, a null at two


# ----------------------------------------------------------------------------- the level of every cell: two roads (law 4)
def test_law4_every_points_cell_has_the_same_level_on_both_roads(ctx):
    for it in ctx["b"]["instants"]:
        for row in ("b", "c"):
            for q in it[row]["points"]:
                assert abs(q["cell_sim_db"] - q["cell_closed_db"]) < 0.05 and abs(q["alone_sim_db"] - q["alone_closed_db"]) < 0.05, (it["name"], row, q["name"])
            st = it[row]["strongest"]
            assert st["same_cell_on_the_waveform"] and abs(st["mean_sim_db"] - st["mean_closed_db"]) < 0.05
            assert all(abs(st["sim"][k] - st["closed"][k]) < 0.05 for k in st["closed"])                      # the same draws on either road
            assert abs(st["closed"]["mean_db"] - st["mean_closed_db"]) < 0.15                                    # the draws' mean is the sum of the powers
            assert abs(it[row]["one_point_sim_db"] - it[row]["one_point_closed_db"]) < 0.05


def test_the_single_frames_are_the_whole_of_it(ctx):
    """All eight points in one frame is the sum of eight frames of one point (a linear receiver), and putting the phases
    on the frames in place of moving the points by a fraction of a wavelength leaves out less than a thousandth."""
    for it in ctx["b"]["instants"]:
        for row in ("b", "c"):
            assert it[row]["together_db"] == it[row]["rounding_db"] < -200.0 and it[row]["together_turned_db"] < -30.0      # nothing above the rounding


def test_where_the_points_land(ctx):
    mid, both = ctx["b"]["instants"]
    b = {q["name"]: q for q in mid["b"]["points"]}
    assert b["torso"]["rows_from_zero"] == pytest.approx(2.84, abs=0.01) and not b["torso"]["in_ridge"]
    assert abs(b["head"]["rows_from_torso"]) < 0.05 and b["head"]["cells_from_torso"] == pytest.approx(0.38, abs=0.01)      # the head is in the torso's cell
    assert [b[f"swing {k}"]["rows_from_torso"] for k in body.LEG] == pytest.approx([3.22, 5.40, 6.61], abs=0.01)             # the swing leg: cells of its own
    assert b["stance ankle"]["rows_from_zero"] == b["stance toe"]["rows_from_zero"] == 0.0 and b["stance knee"]["in_ridge"]
    c = {q["name"]: q for q in mid["c"]["points"]}
    assert c["torso"]["rows_from_zero"] == pytest.approx(0.92, abs=0.01) and c["torso"]["in_ridge"]                            # row C: the torso inside the direct path's rows
    assert sorted(q["name"] for q in mid["c"]["points"] if not q["in_ridge"]) == ["swing ankle", "swing toe"]
    a = {q["name"]: q for q in mid["a_points"]}
    assert a["head"]["cells_from_torso"] == pytest.approx(0.86, abs=0.01)                                                      # row A: most of a range cell away
    feet = {q["name"]: q["cells_from_torso"] for q in both["b"]["points"]}
    assert feet["front toe"] > 4.0 and feet["rear toe"] < -2.0                                                                 # double support: the feet cells apart in range


def test_the_strongest_cell_against_one_point(ctx):
    mid = ctx["b"]["instants"][0]
    assert mid["b"]["strongest"]["mean_closed_db"] == pytest.approx(-2.68, abs=0.02)
    assert mid["detect_b"]["mean_db"] == pytest.approx(-2.87, abs=0.02) and mid["detect_b"]["strongest_from_torso"] == (0, 0)
    # row C at mid-swing: its velocity cell is three of row B's, all eight points meet in one cell and it fades deep
    assert mid["c"]["strongest"]["closed"]["low_db"] < -20.0 < mid["b"]["strongest"]["closed"]["low_db"]
    assert mid["c"]["strongest"]["closed"]["high_db"] > 2.0


# ----------------------------------------------------------------------------- detection: two roads (law 4)
def _tone(st: dict) -> np.ndarray:
    return np.array([st["form_tone_cell"], st["form_tone_k1"], st["form_tone_k2"], st["form_tone_k3"]])


def _point_on_a_cell(grid, s) -> body.Placed:
    """A point at rest on a cell of the row's map (range: a whole number of CFAR cells; Doppler: row zero)."""
    cell = round(B.geometry(s, "monostatic").delay_s * grid.cells_per_s * grid.pad)
    return body.Placed("point", cell / grid.pad / grid.cells_per_s, 0.0, 1.0)


def test_cfar_pd_fields_is_the_vendored_decision_with_the_field_given(ctx):
    """``budget.cfar_pd_fields`` is fmcw_radar's ``CfarForm.pd``: handed the four numbers the statistics carry for a
    tone on a cell it is ``cfar_pd`` to the bit, on either row's map; every echo raised together is ``scale``."""
    st_a, _, _ = body.cfar_a(ctx["pfa"].value)
    for st in (B.cfar_statistics(ctx["s"], ctx["pfa"].value), st_a):
        for snr_db in (8.0, 12.0, 17.0):
            assert B.cfar_pd_fields(undb(snr_db) * _tone(st), st)[0] == float(_cfarstats.cfar_pd(snr_db, st)[0])
            assert B.cfar_pd_fields(_tone(st), st, undb(snr_db))[0] == pytest.approx(float(_cfarstats.cfar_pd(snr_db, st)[0]), abs=1e-13)
        assert st["form"].alpha == st["threshold_factor"] and st["form"].n_looks == 1          # made of the statistics' own arguments


def test_a_point_on_a_cell_is_read_by_the_form_as_the_statistics_tone(ctx):
    """What :class:`body.Cells` hands the decision form is this library's own map: a point at rest on a cell gives the
    four numbers fmcw_radar's statistics carry for a tone there (row A, the same window and padding: to 1e-4; row B,
    whose statistics read the tone off the noise's weights and not the signal's: its cell to 1e-5, the rest of the
    same size), and on row A's padded cells its field lies in the space the map's noise spans.  Without the turn from
    cell to cell along range it does not -- 0.15 of its norm outside -- and the numbers are others."""
    s = ctx["s"]
    st_a, guard, train = body.cfar_a(ctx["pfa"].value)
    rows = (("B", body.grid_ay(s), B.cfar_statistics(s, ctx["pfa"].value), int(s.sim["cfar_guard"]), int(s.sim["cfar_train"])), ("A", body.grid_a(), st_a, guard, train))
    for name, grid, st, gd, tr in rows:
        cells, h = body.Cells(grid, st, gd, tr), gd + tr
        p = _point_on_a_cell(grid, s)
        r0, c0 = body.where(grid, p)
        amp = body.responses(grid, [p], r0 + np.arange(-h, h + 1), c0 + np.arange(-h, h + 1) / grid.pad)[0]
        field = cells.patch(amp, h, h)
        assert abs(field[0]) == pytest.approx(1.0, abs=1e-12) and field.shape == (1 + int(st["n_train"]),)
        got = cells.coords(field)
        if name == "A":
            assert got == pytest.approx(_tone(st), rel=1e-4)                                # 6.1e-5 at most: the map's pulse against the window's own transform
            assert st["form"].outside(field) < 1e-5 and st["form"].rank < field.size       # padded: fewer directions than cells
            plain = np.concatenate([[amp[h, h]], amp[cells.mask]])                          # the same values, not turned
            assert st["form"].outside(plain) > 0.1 and st["form"].coords(plain)[1] > 10.0 * got[1]
            assert grid.turn_per_cell == pytest.approx(math.pi * 999 / 4000)               # about the middle of the chirp's 1000 samples, 4 cells a range cell
        else:
            assert got[0] == pytest.approx(_tone(st)[0], rel=1e-5) and got[1:] == pytest.approx(_tone(st)[1:], rel=0.2)
            assert st["form"].rank == field.size and grid.turn_per_cell == pytest.approx(math.pi)       # the spectrum's middle is the weights' middle sample
        assert bool(cells.over(field)) and not bool(cells.over(np.ones(field.size)))        # no noise: a point is over its threshold, a flat field is not
    with pytest.raises(ValueError, match="training cells are not all among the cells"):
        cells.patch(amp, 0, h)
    assert cells.patch(np.roll(amp, 3, axis=0), (h + 3) % amp.shape[0], h, around=True)[0] == field[0]


def test_the_one_point_by_the_same_form_needs_what_the_table_says(ctx):
    """The person's detection is measured against one point put through the same form; that point's need is the
    table's on row B and the report's on row A (12.03 dB: the CFAR's decision itself; the first-order sums this
    section went through before asked 12.24 of it)."""
    d = ctx["b"]["instants"][0]
    assert d["detect_b"]["need_one_db"] == pytest.approx(ctx["need"].value, abs=1e-3)
    assert d["detect_a"]["need_one_db"] == pytest.approx(A.get("cfar.snr_pd90_db"), abs=2e-3)
    assert d["detect_a"]["need_one_db"] == pytest.approx(12.03, abs=5e-3)
    assert ctx["b"]["need_a_report_db"] == A.get("cfar.snr_pd90_db")
    st_a, guard, train = body.cfar_a(ctx["pfa"].value)
    assert (guard, train) == (2, 8) and undb(d["detect_a"]["ring_one_db"]) == pytest.approx(st_a["tone_leak"], rel=0.01)


def test_law4_the_cfar_run_on_noise_agrees_with_the_closed_form(ctx):
    for it in ctx["b"]["instants"]:
        r = it["counted"]
        assert r["trials"] > 10000 and len(r["rows"]) == 2
        for q in r["rows"]:
            assert abs(q["pd"] - q["pd_closed"]) < 0.02 and abs(q["pd_any"] - q["pd_any_closed"]) < 0.02, (it["name"], q)
            assert q["pd_any"] >= q["pd"]
        assert r["rows"][1]["pd_closed"] == pytest.approx(ctx["s"].pd.value, abs=1e-6)                              # the second SNR is the closed form's need


def test_the_person_needs_more_than_the_one_point(ctx):
    for it in ctx["b"]["instants"]:
        for d in (it["detect_b"], it["detect_a"]):
            assert 4.0 < d["more_db"] < 6.5 and 0.65 < d["range_fraction"] < 0.80 and d["pd_at_one_points_need"] < 0.45
    for r in ctx["b"]["sensitivity"]:
        assert 2.5 < r["b"]["more_db"] < 6.5 and 2.5 < r["a"]["more_db"] < 6.5, r["label"]
        assert abs(r["a"]["more_db"] - r["b"]["more_db"]) < 1.0                                                     # 1.76 GHz or 4 GHz: within 1 dB of one another


def test_row_as_training_cells_hold_the_persons_own_parts(ctx):
    """Row A's CFAR trains from half a range cell out: the person's own head and legs raise its threshold by decibels,
    where row B's wider cells keep them in the guard cells or weak."""
    mid = ctx["b"]["instants"][0]
    assert mid["detect_a"]["threshold_up_db"] > 2.0 > 0.5 > mid["detect_b"]["threshold_up_db"] > 0.2
    assert mid["detect_a"]["threshold_up_one_db"] == pytest.approx(0.43, abs=0.02) and mid["detect_b"]["threshold_up_one_db"] < 0.01
    assert mid["detect_a"]["swing"]["low_db"] > mid["detect_b"]["swing"]["low_db"]                                  # and its strongest cell beats less


def test_the_sensitivity_rows_of_the_tables_own_case_are_the_case(ctx):
    b = ctx["b"]
    for label in (f"subject {b['model']}", f"radar {b['radar_height_m']:g} m up"):
        r = next(x for x in b["sensitivity"] if x["label"] == label)
        assert r["b"] is b["instants"][0]["detect_b"] and r["a"] is b["instants"][0]["detect_a"]
    assert len(b["sensitivity"]) == 9


def test_every_draw_is_taken_with_its_own_field_on_both_rows(ctx):
    """One form for both rows: every draw of the phases is a field on the cell and its training cells, and the
    probability is the decision's at that field.  Row A's line does not move when the draws are handed over in
    another order, and the two rows' work holds one set of four numbers a draw."""
    s, b = ctx["s"], ctx["b"]
    g = B.geometry(s, "monostatic")
    pts = body.points(body.INSTANTS[0])
    placed, turn = body.place(g, pts, b["radar_height_m"]), body.phases(len(pts))
    st_a, guard, train = body.cfar_a(ctx["pfa"].value)
    d = body.detection(body.grid_a(), st_a, guard, train, placed, turn[::-1], s.pd.value)
    assert d["_work"]["coords"].shape == (turn.shape[0], 4) and d["_work"]["coords_one"].shape == (4,)
    assert d["need_db"] == pytest.approx(b["instants"][0]["detect_a"]["need_db"], abs=1e-9)
    assert "detect_a_grouped" not in b["instants"][0]


def test_a_fluctuating_point_asks_about_as_much(ctx):
    f = ctx["b"]["fluctuating"]
    assert f["sigma_db"].value == 3.94 and f["more_db"] == pytest.approx(4.91, abs=0.03)


# ----------------------------------------------------------------------------- the zero row, the whole RCS
def test_the_leakage_alone_does_not_hide_the_feet(ctx):
    z = ctx["b"]["zero_row"]
    for q in z["rows"]:
        assert abs(q["sim_dbm"] - q["closed_dbm"]) < 0.1                                                           # the pulse's skirt, both roads
        assert q["closed_dbm"] < z["noise_cell_dbm"] < z["foot_cell_dbm"] - 15.0


def test_the_whole_rcs_at_measured_values(ctx):
    rows = ctx["b"]["whole_rcs"]
    assert [r["rcs_dbsm"].value for r in rows] == [-6.86, -1.37] and all(r["rcs_dbsm"].tag == "spec" for r in rows)
    assert [r["range_factor"] for r in rows] == pytest.approx([1.19, 1.62], abs=0.01)
    assert all(r["range_factor"] < r["by_r4"] for r in rows)                                                       # the oxygen takes a little of it


def test_section_8_says_what_has_one_road(ctx):
    text = "\n".join(body.render(ctx["b"]))
    assert "A (4 GHz), closed only" in text and "closed form only; the report on a list of targets is step 5" in text
    assert "row B, closed form only" in text and "sensitivity (mid-swing; closed form, as the lines above have it)" in text
    assert "go through the CFAR's decision itself with what stands on the cell and its training cells as a field" in text
    assert "every point here is steady" in text
