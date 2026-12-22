"""Milestone 2's fifth step, row A on the same scenes (example 04 section 11): what it concluded, held."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

from jcas60 import body, config, scene
from jcas60 import budget as B
from jcas60 import fmcw_row as A
from jcas60 import row_a_scene as RS
from jcas60 import sources as S
from jcas60.physconst import C0

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "tools"))


@pytest.fixture(scope="module")
def ctx():
    s = config.setup()
    b = RS.build(s)
    return {"s": s, "b": b, "by": {c["name"]: c for c in b["scenes"]}}


def _named(c, key):
    return sorted(r["name"] for r in c["points"] if r[key])


# ----------------------------------------------------------------------------- the tables and the records
SCENES = (("body", 8), ("wall", 3), ("fan", 65), ("fast", 4))


def test_the_tables_kept_are_the_ones_this_library_writes(ctx):
    """The lists handed to fmcw_radar are an output of the scenes of sections 2 and 8-10, not a second description of
    them: the files are byte for byte what the module writes now, and have nothing but the two nodes the report takes."""
    s = ctx["s"]
    import upstream_report as U
    assert tuple(RS.cfg("scenes")) == U.SCENES == tuple(n for n, _ in SCENES)
    for name, n in SCENES:
        text = RS.table_file(name).read_text(encoding="utf-8")
        assert text == RS.table_text(s, name), name
        assert U.scene_table(name) == RS.table_file(name) and U.scene_record(name) == RS.record_file(name)
        t = yaml.safe_load(text)
        assert set(t) == {"target", "extra_targets"} and 1 + len(t["extra_targets"]) == n
        assert all(set(x) == {"kind", "range_m", "velocity_mps", "rcs_dbsm"} and x["kind"] == "custom" for x in [t["target"]] + t["extra_targets"])


def test_every_recorded_report_is_of_the_table_beside_it(ctx):
    """A report names the file it was given and its SHA-256; the record keeps both, and the pin."""
    import upstream_report as U
    assert set(ctx["by"]) == {n for n, _ in SCENES}
    for name, c in ctx["by"].items():
        digest = hashlib.sha256(RS.table_file(name).read_bytes()).hexdigest()
        rec = json.loads(RS.record_file(name).read_text(encoding="utf-8"))
        assert rec["_provenance"] == U.scene_provenance(name)
        assert rec["_provenance"]["sha"] == U.UPSTREAM["sha"] == A.provenance()["sha"]
        assert rec["_provenance"]["targets_sha256"] == rec["report"]["scene"]["sha256"] == digest == c["sha256"]
        assert rec["report"]["scene"] == {"source": "file", "file": RS.table_file(name).name, "sha256": digest, "n_targets": c["n"]}
        assert f"--targets {RS.table_file(name).name}" in rec["_provenance"]["command"]


def test_the_table_starts_each_point_at_the_first_chirp_with_its_mid_frame_velocity(ctx):
    """fmcw_radar 0.2.41 moves a target during the frame from ``range_m``.  The table's velocity is the map's own row
    for the point (:func:`body.where`, a changing rate included), and its range, moved at that velocity to the middle
    of the frame, is the map's own cell.  (Before 0.2.41 the table gave the mid-frame range: the report would now put
    every point half a frame's walk too far.)"""
    s, grid = ctx["s"], body.grid_a()
    m = grid.window.size
    mid = (m - 1) / 2.0 * grid.interval_s
    for name in ("fan", "fast"):
        what, placed, primary = RS.scenes(s)[name]
        assert primary == 0 and (name != "fan" or any(p.path_accel_mps2 != 0.0 for p in placed))
        for p, t in zip(placed, RS.targets(s, placed, primary)):
            row, cell = body.where(grid, p)
            assert m // 2 - 2.0 * t["velocity_mps"] / grid.wavelength_m * m * grid.interval_s == pytest.approx(row, abs=1e-4)
            assert 2.0 * (t["range_m"] + t["velocity_mps"] * mid) / C0 * grid.cells_per_s == pytest.approx(cell, abs=1e-4)
            assert RS.steady(grid, p) is p or p.path_accel_mps2 != 0.0
    fast = yaml.safe_load(RS.table_text(s, "fast"))
    assert [x["velocity_mps"] for x in fast["extra_targets"]] == [float(v) for v in S.raw("jcas60.scene#fast_velocities_mps")] == [30.0, 45.0, 50.0]
    assert {x["range_m"] for x in [fast["target"]] + fast["extra_targets"]} == {s.range_m.value}
    walk = max(abs(t["velocity_mps"]) for t in RS.targets(s, *RS.scenes(s)["body"][1:])) * mid          # what the old convention was off by, at most
    assert walk == pytest.approx(0.0115, abs=0.0005)


# ----------------------------------------------------------------------------- what the report says, beside the map
def test_x1_every_point_alone_has_the_snr_this_library_gives_it(ctx):
    """The report's budget for a target of the list, alone and at rest, is row A's own 43.05 dB plus this library's
    echo for the point: its R^-4 and its RCS are the ones the weights were made with."""
    one = A.rep("detection.snr_cell_db", unit="dB").value
    assert ctx["b"]["snr_one_db"] == one == pytest.approx(43.05, abs=0.005)
    for name, bound in (("body", 0.005), ("wall", 0.005), ("fan", 0.02), ("fast", 0.005)):
        c = ctx["by"][name]
        assert c["snr_diff_db"] < bound and c["snr_moving_diff_db"] < bound, name
        assert all(r["snr_db"] == one + r["weight_db"] for r in c["points"])
    got = {r["name"]: r["snr_report_db"] for r in ctx["by"]["body"]["points"]}
    assert got["torso"] == pytest.approx(39.62, abs=0.01) and got["head"] == pytest.approx(32.02, abs=0.01) and got["swing toe"] == pytest.approx(31.60, abs=0.01)
    wall = {r["name"]: r["snr_report_db"] - one for r in ctx["by"]["wall"]["points"]}
    assert wall["direct"] == pytest.approx(0.0, abs=0.005) and wall["over the wall on one leg"] == pytest.approx(3.10, abs=0.01) and wall["over the wall on both legs"] == pytest.approx(-5.83, abs=0.01)


def test_x2_the_report_reads_every_peak_beyond_this_librarys_by_the_coupling_and_nothing_else(ctx):
    """Rows: the report's are this library's.  Range: the report reads a moving target's peak ``v f_end / S`` beyond
    where this library's map has its peak (1.55 mm for every m/s) -- with that taken off, a thousandth of a cell is
    left.  This library's map of row A has no such term, and this test holds the gap open.  Both peaks are at the
    Doppler window's centre, chirp m/2: half a chirp interval's walk (0.05 mm for every m/s) past ``body.where``'s
    place, which is why the expectation's 1.60 mm, counted from that place, was right as a sum."""
    b = ctx["b"]
    assert b["coupling_m_per_mps"] == pytest.approx(62e9 / 4e13, rel=1e-12) and b["coupling_m_per_mps"] / b["range_cell_m"] == pytest.approx(0.0414, abs=0.0001)
    own = b["own"]
    grid = body.grid_a()
    centre = grid.window.size / 2.0 * grid.interval_s
    assert int(np.argmax(grid.window)) == grid.window.size // 2 and b["half_interval_s"] == grid.interval_s / 2.0
    assert own["target.range_map_m"] - (own["target.range_m"] + own["target.velocity_mps"] * (centre + b["coupling_m_per_mps"])) == pytest.approx(0.0, abs=2e-6)
    assert (own["target.range_map_m"] - own["target.range_m"]) / own["target.velocity_mps"] - (grid.window.size - 1) / 2.0 * grid.interval_s == pytest.approx(1.60e-3, abs=2e-6)
    for name, walk, folded, lo, hi in (("body", 0.62, 0, 0.000, 0.151), ("wall", 0.34, 0, 0.081, 0.083), ("fan", 1.80, 0, -0.435, 0.385), ("fast", 8.54, 3, 0.083, 2.067)):
        c = ctx["by"][name]
        assert c["rows_diff"] < 1e-4 and c["velocity_diff_mps"] < 1e-6 and c["folded_report"] == folded, name
        assert c["place_left_cells"] < 0.002 and c["cells_diff"] < 0.002 and c["peak_past_where_cells"] < 0.002, name
        assert c["place_off_cells"] == pytest.approx([lo, hi], abs=0.001), name
        assert c["walk_cells_max"] == pytest.approx(walk, abs=0.005)
        assert all(r["place_off_cells"] == pytest.approx(r["coupling_cells"], abs=0.002) for r in c["points"])
    toe = next(r for r in ctx["by"]["body"]["points"] if r["name"] == "swing toe")
    assert toe["rows_from_primary"] == pytest.approx(6.55, abs=0.01)
    assert toe["cells_from_primary"] == pytest.approx(2.79, abs=0.01) and toe["cells_from_primary_report"] == pytest.approx(2.89, abs=0.01)
    assert b["velocity_cell_mps"] == pytest.approx(0.390, abs=0.0005) and b["range_cell_m"] == pytest.approx(0.0375, abs=0.00005)


def test_the_walk_loss_has_two_roads(ctx):
    """What walking through range cells takes from a peak: the report's sum (the delay moves inside a chirp too) and
    this library's map (a chirp's range window at that chirp's delay) agree to a thousandth of a dB for a point of one
    velocity.  The fan's points change theirs within the frame, which the report's targets cannot: as this library has
    them the worst loses 0.83 dB, not 0.57."""
    for name, loss in (("body", 0.07), ("wall", 0.02), ("fan", 0.57), ("fast", 7.17)):
        c = ctx["by"][name]
        assert c["walk_loss_report_db"] == pytest.approx(loss, abs=0.005) and c["walk_loss_diff_db"] < 0.001, name
        assert all(r["snr_moving_report_db"] == pytest.approx(r["snr_report_db"] - r["walk_loss_report_db"], abs=1e-9) for r in c["points"])
    fan = ctx["by"]["fan"]
    assert fan["changing_rate"] == 64 and fan["own_loss_db"] == pytest.approx(0.83, abs=0.005)
    assert [ctx["by"][n]["changing_rate"] for n in ("body", "wall", "fast")] == [0, 0, 0]
    grid = body.grid_a()
    top, cell = RS.peak(grid, body.Placed("at rest", 2.0 * 5.0 / C0, 0.0, 1.0))
    assert top == pytest.approx(1.0, abs=1e-3) and cell == pytest.approx(2.0 * 5.0 / C0 * grid.cells_per_s, abs=1e-3)


def test_y5_the_fast_targets_on_row_a_beside_row_b(ctx):
    """Section 2's velocities on row A: they fold (the map reads +5.02, -4.97, +0.03 m/s), walk 5 to 9 of its cells
    and lose 3.7 to 7.2 dB of the peak -- more than row B's packets lose at the same velocity (0.90 to 3.07 dB),
    because row A's cell is finer.  Pd stays 1: the cell had 43 dB to begin with."""
    s, c = ctx["s"], ctx["by"]["fast"]
    rows = {r["velocity_mps"]: r for r in c["points"]}
    want = {2.0: (0, 2.00, 0.34, 0.02, 43.02), 30.0: (1, 5.02, 5.12, 3.73, 39.32), 45.0: (2, -4.97, 7.69, 6.39, 36.66), 50.0: (2, 0.03, 8.54, 7.17, 35.88)}
    assert set(rows) == set(want)
    for v, (folds, reads, walk, loss, snr) in want.items():
        r = rows[v]
        assert r["folds_report"] == folds and r["velocity_report_mps"] == pytest.approx(reads, abs=0.005) and r["velocity_map_mps"] == pytest.approx(r["velocity_report_mps"], abs=1e-6), v
        assert r["walk_cells_report"] == pytest.approx(walk, abs=0.005) and r["walk_loss_report_db"] == pytest.approx(loss, abs=0.005) and r["walk_loss_db"] == pytest.approx(loss, abs=0.005), v
        assert r["snr_moving_report_db"] == pytest.approx(snr, abs=0.005) and r["pd_moving_report"] == pytest.approx(1.0, abs=1e-9), v
    g = B.geometry(s, "monostatic")
    row_b = {v: {"walk_chips": scene.walk_chips(s, g, v), "walk_db": scene.summed_parts(s, g, v, int(s.adc_osr.value))["walk_db"]} for v in want}
    more = {v: rows[v]["walk_loss_report_db"] + row_b[v]["walk_db"] for v in want}
    assert more[30.0] == pytest.approx(2.82, abs=0.01) and more[45.0] == pytest.approx(3.96, abs=0.01) and more[50.0] == pytest.approx(4.10, abs=0.01)
    assert all(rows[v]["walk_cells_report"] > 2.0 * row_b[v]["walk_chips"] for v in want)
    text = "\n".join(RS.render(ctx["b"], row_b))
    for said in ("row A loses more", "+2.82 dB", "+3.96 dB", "+4.10 dB", "2.22 chips", "3.70 chips"):
        assert said in text, said
    assert "row A loses more" not in "\n".join(RS.render(ctx["b"]))


def test_x3_this_librarys_response_at_the_reports_places_read_its_way_is_the_reports_skirt(ctx):
    """The report's skirt: the interferer's own response as it moves, the largest value within half a bin either way
    of the victim's place.  This library's map, the response put at the report's places and read the same way, gives
    the report's figure within 0.011 dB for the 76 offsets of sections 8-10.  One of the fast list's is 1.13 dB off, 55
    dB down: a target at 50 m/s moves 5 mm inside a chirp, which the report's sum has and this library's map has not."""
    n = noise = 0
    for name, c in ctx["by"].items():
        assert c["by_window"] + c["by_noise"] == c["n"]
        for r in c["points"]:
            assert r["masked_report"] == (r["skirt_report_db"] > 0.0)
            assert r["strongest_other_db"] >= r["same_interferer_db"] and r["strongest_there_db"] >= r["same_interferer_there_db"]
            if r["kind_report"] != RS.WINDOW:
                noise += 1
                assert name == "fast" and r["skirt_report_db"] > r["envelope_db"] + 15.0       # phase noise over the response: the report's alone
                continue
            assert r["skirt_report_db"] > r["same_interferer_there_db"] + 1.0                  # the largest within half a bin is never under
            if name != "fast":
                assert r["envelope_db"] == pytest.approx(r["skirt_report_db"], abs=0.011)
                n += 1
    assert n == 76 and noise == 2
    assert [ctx["by"][k]["by_noise"] for k in ("body", "wall", "fan", "fast")] == [0, 0, 0, 2]
    assert [round(ctx["by"][k]["envelope_diff_db"], 2) for k in ("body", "wall", "fan")] == [0.01, 0.00, 0.01]
    q = ctx["by"]["fast"]["envelope_diff_at"]
    assert ctx["by"]["fast"]["envelope_diff_db"] == pytest.approx(1.13, abs=0.01)
    assert (q["name"], q["interferer"]) == ("target", "50 m/s") and q["report_db"] == pytest.approx(-55.90, abs=0.01) and q["inside_a_chirp_m"] == pytest.approx(0.005, rel=1e-9)
    lo, hi = ctx["by"]["body"]["envelope_over_exact_db"]
    assert lo == pytest.approx(1.58, abs=0.01) and hi == pytest.approx(18.65, abs=0.01)
    lo, hi = ctx["by"]["fan"]["envelope_over_exact_db"]
    assert lo == pytest.approx(5.25, abs=0.01) and hi == pytest.approx(25.78, abs=0.01)


def test_the_neighbourhood_is_the_reports_own():
    """Half a bin either way in sixteenths, both ways at once (the report's ``response_db``): 17 x 17 places."""
    assert RS.cfg("envelope_half_bin") == 0.5 and RS.cfg("envelope_steps_a_bin") == 16
    box = RS._box()
    assert box.size == 17 and box[0] == -0.5 and box[-1] == 0.5 and box[8] == 0.0 and np.allclose(np.diff(box), 1.0 / 16.0)
    assert RS._vertex([1.0, 2.0, 1.0]) == (2.0, 0.0) and RS._vertex([0.0, 3.0, 4.0])[1] == pytest.approx(1.0)
    assert RS._wrap(63.0, 64) == -1.0 and RS._wrap(-33.0, 64) == 31.0


def test_what_the_report_flags_and_what_the_map_has(ctx):
    """'masked' in the report: the largest value near the place is over the target.  By the values themselves -- at
    the report's places or as this library has the map -- one point of the person is under another (the head, under
    the torso), none of the wall's, one of the fan's (the one beside the target), none of the fast list's."""
    by = ctx["by"]
    assert _named(by["body"], "masked_report") == ["head", "stance knee", "stance toe"] and _named(by["body"], "under_another") == ["head"]
    assert _named(by["wall"], "masked_report") == ["over the wall on both legs"] and _named(by["wall"], "under_another") == []
    assert _named(by["fan"], "masked_report") == ["300 deg, 1", "300 deg, 2"] and _named(by["fan"], "under_another") == ["300 deg, 1"]
    names = ("body", "wall", "fan", "fast")
    assert [by[n]["masked_report"] for n in names] == [3, 1, 2, 0] and [by[n]["under_another"] for n in names] == [1, 0, 1, 0]
    assert [by[n]["under_another_there"] for n in names] == [1, 0, 1, 0]
    assert all(_named(by[n], "under_another") == _named(by[n], "under_another_there") for n in names)
    pts = {(n, r["name"]): r for n in by for r in by[n]["points"]}
    #        the report's skirt, its value at the report's places, by the map as this library has it
    want = {("body", "head"): (6.86, 3.23, 3.24), ("body", "stance knee"): (2.48, -8.64, -8.84), ("body", "stance toe"): (0.06, -1.52, -1.52), ("body", "torso"): (-8.34, -11.97, -11.99),
            ("wall", "direct"): (-0.82, -8.07, -8.14), ("wall", "over the wall on both legs"): (5.02, -2.23, -2.20),
            ("fan", "target"): (-25.44, -35.12, -35.23), ("fan", "300 deg, 1"): (12.82, 3.13, 3.17)}
    for k, (rep, there, exact) in want.items():
        r = pts[k]
        assert r["skirt_report_db"] == pytest.approx(rep, abs=0.01) and r["same_interferer_there_db"] == pytest.approx(there, abs=0.01) and r["same_interferer_db"] == pytest.approx(exact, abs=0.01), k
    # the coupling moves the values of sections 8-10's scenes by less than a dB: not in this library's map, and counted
    assert max(abs(x) for n in ("body", "wall", "fan") for x in by[n]["coupling_moves_db"]) == pytest.approx(0.66, abs=0.01)
    assert by["fan"]["masked_report"] / by["fan"]["n"] < 0.05


def test_the_term_the_map_leaves_out_moves_sections_8_to_10_by_hundredths_of_a_db(ctx):
    """This library's map of row A has no range-Doppler coupling.  Sections 8-10's own closed forms, run again with
    every point's delay further by ``v f_end / S``: the person's threshold 2.18 -> 2.15 dB, the wall's and the fan's
    unmoved to the hundredth, the strong fan's Pd 0.382 -> 0.379.  The first of each pair is the section's own figure
    (as example 04 prints it); the term is measured here and not put into the map."""
    k = ctx["b"]["coupling"]
    assert k["labels"] == ["as the map is", "with the coupling"]
    (person,) = k["person"]
    assert person["instant"] == RS.cfg("body_instant") == "mid-swing"
    assert [round(r["threshold_up_db"], 2) for r in person["rows"]] == [2.18, 2.15] and [round(r["more_db"], 2) for r in person["rows"]] == [5.64, 5.61]
    wall = k["wall"]
    assert [round(r["threshold_up_db"], 2) for r in wall["rows"]] == [5.10, 5.11] and [round(r["more_db"], 2) for r in wall["rows"]] == [4.46, 4.46]
    assert max(wall["velocities_mps"]) - min(wall["velocities_mps"]) < 0.04
    fan = {k["fan_rcs_dbsm"] + q["offset_db"]: q["rows"] for q in k["fan"]}
    assert sorted(fan) == [-20.0, -10.0, 0.0, 10.0]
    assert [round(r["more_db"], 2) for r in fan[-10.0]] == [0.10, 0.10] and [round(r["more_db"], 2) for r in fan[0.0]] == [1.18, 1.18]
    assert [r["more_db"] for r in fan[10.0]] == [None, None] and [round(r["pd_here"], 3) for r in fan[10.0]] == [0.382, 0.379]
    moved = [abs(a[key] - b[key]) for rows in ([person["rows"]], [wall["rows"]], [fan[-10.0]], [fan[0.0]]) for a, b in rows for key in ("more_db",)]
    assert max(moved) < 0.04
    # the first of each pair is what sections 8-10 print for row A
    text = (REPO / "examples" / "expected" / "04_scene.txt").read_text(encoding="utf-8")
    grid = body.grid_a()
    assert RS.coupled(grid, body.Placed("x", 1e-8, 0.0, 1.0)).delay_s == 1e-8
    p = body.Placed("x", 1e-8, 20.0, 1.0)
    assert (RS.coupled(grid, p).delay_s - p.delay_s) * C0 / 2.0 == pytest.approx(10.0 * RS.coupling_m_per_mps(), rel=1e-9)
    for said in ("the threshold up 2.18 -> 2.15 dB", "needs 5.64 -> 5.61 dB more", "the threshold up 5.10 -> 5.11 dB", "at 10 dBsm it never gets there, either way (Pd at the table's range 0.382 -> 0.379)", "the term is not put into the map"):
        assert said in text, said


def test_the_rest_of_a_list_moves_nothing_of_a_report_but_the_target_rows(ctx):
    """The wall's list (3 targets), the fan's (65) and the fast one (4) start with the same target.  Outside the
    list's own rows the reports are equal value for value -- the CFAR node and the detection node among them: the
    report has no threshold that knows what else is in the scene.  This is why sections 8-10's figures for row A keep
    one road."""
    qs = ctx["b"]["same_first"]
    assert [(q["scenes"], q["n"]) for q in qs] == [(["wall", "fan"], [3, 65]), (["wall", "fast"], [3, 4]), (["fan", "fast"], [65, 4])]
    for q in qs:
        assert q["values"] > 600 and q["moved"] == []
        assert q["moved_in_first_row"] == ["interference_dbc", "interferer", "margin_db"]
        assert q["pd_first"][0] == q["pd_first"][1]
    rep = RS.record("fan")["report"]
    assert "cfar" in rep and "detection" in rep and not [k for t in rep["targets"] for k in t if "threshold" in k or "cfar" in k]


# ----------------------------------------------------------------------------- the section and the choice
def test_the_section_says_what_still_has_one_road(ctx):
    text = "\n".join(RS.render(ctx["b"]))
    assert text.startswith("== 11. row A on the same scenes")
    for said in ("keep the closed form only", "one road only, still", "asked for upstream", "not a detection", "is never under", "v f_end / S", "does not have that term",
                 "masked by the report: 3 of 8", "masked by the report: 1 of 3", "masked by the report: 2 of 65", "masked by the report: 0 of 4", "0 differ",
                 "two roads for row A's walk", "that interferer moves 5.00 mm inside one"):
        assert said in text, said
    assert not [x for x in text.splitlines() if x != x.rstrip()]
    assert "802.11bf" not in text and "conform" not in text


def test_the_choice_is_visible_and_says_what_it_would_move():
    e = S.entry(RS.KEY)
    assert e.source == "assumed" and "换了会动什么" in e.note
    assert set(e.value) == {"scenes", "body_instant", "decimals", "envelope_half_bin", "envelope_steps_a_bin", "print_every"}
