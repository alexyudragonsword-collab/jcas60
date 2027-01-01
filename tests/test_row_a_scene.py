"""Milestone 2's fifth step, row A on the same scenes (example 04 section 11): what it concluded, held."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

from jcas60 import body, clutter, config, multipath, scene
from jcas60 import budget as B
from jcas60 import fmcw_row as A
from jcas60 import row_a_scene as RS
from jcas60 import sources as S
from jcas60 import table as T
from jcas60.physconst import C0, db

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "tools"))


@pytest.fixture(scope="module")
def ctx():
    s = config.setup()
    b = RS.build(s)
    return {"s": s, "b": b, "by": {c["name"]: c for c in b["scenes"]}, "cfar": {c["name"]: c for c in b["cfar"]["lists"]}}


def _named(c, key):
    return sorted(r["name"] for r in c["points"] if r[key])


# ----------------------------------------------------------------------------- the tables and the records
SCENES = (("body", 8), ("wall", 3), ("fan", 65), ("fast", 4))
LISTS = SCENES + (("fan10", 65), ("fan20", 65))                    # the fan's list again, the fan 10 and 20 dB stronger: read by the CA-CFAR's part only


def test_the_tables_kept_are_the_ones_this_library_writes(ctx):
    """The lists handed to fmcw_radar are an output of the scenes of sections 2 and 8-10, not a second description of
    them: the files are byte for byte what the module writes now, and have nothing but the two nodes the report takes."""
    s = ctx["s"]
    import upstream_report as U
    assert tuple(RS.cfg("scenes")) == tuple(n for n, _ in SCENES) and tuple(RS.names()) == U.SCENES == tuple(n for n, _ in LISTS)
    assert RS.stronger() == {"fan10": 10.0, "fan20": 20.0} and set(RS.stronger().values()) <= {float(x) for x in clutter.cfg("rcs_offsets_db")}
    base = yaml.safe_load(RS.table_file("fan").read_text(encoding="utf-8"))
    for name, o in RS.stronger().items():                           # the same list, nothing but the fan's points' RCS moved
        t = yaml.safe_load(RS.table_file(name).read_text(encoding="utf-8"))
        assert t["target"] == base["target"]
        for x, y in zip(t["extra_targets"], base["extra_targets"]):
            assert {k: x[k] for k in ("kind", "range_m", "velocity_mps")} == {k: y[k] for k in ("kind", "range_m", "velocity_mps")}
            assert x["rcs_dbsm"] - y["rcs_dbsm"] == pytest.approx(o, abs=2e-6)
    for name, n in LISTS:
        text = RS.table_file(name).read_text(encoding="utf-8")
        assert text == RS.table_text(s, name), name
        assert U.scene_table(name) == RS.table_file(name) and U.scene_record(name) == RS.record_file(name)
        t = yaml.safe_load(text)
        assert set(t) == {"target", "extra_targets"} and 1 + len(t["extra_targets"]) == n
        assert all(set(x) == {"kind", "range_m", "velocity_mps", "rcs_dbsm"} and x["kind"] == "custom" for x in [t["target"]] + t["extra_targets"])


def test_every_recorded_report_is_of_the_table_beside_it(ctx):
    """A report names the file it was given and its SHA-256; the record keeps both, and the pin."""
    import upstream_report as U
    assert set(ctx["by"]) == {n for n, _ in SCENES} and set(ctx["cfar"]) == {n for n, _ in LISTS}
    for name, n in LISTS:
        digest = hashlib.sha256(RS.table_file(name).read_bytes()).hexdigest()
        rec = json.loads(RS.record_file(name).read_text(encoding="utf-8"))
        assert rec["_provenance"] == U.scene_provenance(name)
        assert rec["_provenance"]["sha"] == U.UPSTREAM["sha"] == A.provenance()["sha"]
        assert rec["_provenance"]["targets_sha256"] == rec["report"]["scene"]["sha256"] == digest
        assert name not in ctx["by"] or ctx["by"][name]["sha256"] == digest
        assert rec["report"]["scene"] == {"source": "file", "file": RS.table_file(name).name, "sha256": digest, "n_targets": n} and ctx["cfar"][name]["n"] == n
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
    dB down: a target at 50 m/s moves 5 mm inside a chirp, which the report's sum has and this library's map has not.
    Where the report's strongest is phase noise it is the report's alone: two of the fast list's points until
    fmcw_radar 0.2.47 (-83.86 / -80.12 dB), one since -- a cell's phase-noise floor counts only what changes from chirp
    to chirp, the 45 m/s point's reads -86.85 dB and the 30 m/s point's is under the 50 m/s target's response (-85.59)."""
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
    assert n == 76 and noise == 1
    assert [ctx["by"][k]["by_noise"] for k in ("body", "wall", "fan", "fast")] == [0, 0, 0, 1]
    by = {r["name"]: r for r in ctx["by"]["fast"]["points"]}
    assert by["45 m/s"]["kind_report"] != RS.WINDOW and by["45 m/s"]["skirt_report_db"] == pytest.approx(-86.85, abs=0.01)
    assert by["30 m/s"]["kind_report"] == RS.WINDOW and by["30 m/s"]["skirt_report_db"] == pytest.approx(-85.59, abs=0.01)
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
    every point's delay further by ``v f_end / S``: the person's threshold 2.14 -> 2.11 dB, the wall's and the fan's
    unmoved to the hundredth, the strong fan's Pd 0.382 -> 0.379.  The first of each pair is the section's own figure
    (as example 04 prints it); the term is measured here and not put into the map."""
    k = ctx["b"]["coupling"]
    assert k["labels"] == ["as the map is", "with the coupling"]
    (person,) = k["person"]
    assert person["instant"] == RS.cfg("body_instant") == "mid-swing"
    assert [round(r["threshold_up_db"], 2) for r in person["rows"]] == [2.14, 2.11] and [round(r["more_db"], 2) for r in person["rows"]] == [5.74, 5.72]
    wall = k["wall"]
    assert [round(r["threshold_up_db"], 2) for r in wall["rows"]] == [5.11, 5.12] and [round(r["more_db"], 2) for r in wall["rows"]] == [4.68, 4.68]
    assert max(wall["velocities_mps"]) - min(wall["velocities_mps"]) < 0.04
    fan = {k["fan_rcs_dbsm"] + q["offset_db"]: q["rows"] for q in k["fan"]}
    assert sorted(fan) == [-20.0, -10.0, 0.0, 10.0]
    assert [round(r["more_db"], 2) for r in fan[-10.0]] == [0.11, 0.11] and [round(r["more_db"], 2) for r in fan[0.0]] == [1.23, 1.23]
    assert [r["more_db"] for r in fan[10.0]] == [None, None] and [round(r["pd_here"], 3) for r in fan[10.0]] == [0.382, 0.379]
    moved = [abs(a[key] - b[key]) for rows in ([person["rows"]], [wall["rows"]], [fan[-10.0]], [fan[0.0]]) for a, b in rows for key in ("more_db",)]
    assert max(moved) < 0.04
    # the first of each pair is what sections 8-10 print for row A
    text = (REPO / "examples" / "expected" / "04_scene.txt").read_text(encoding="utf-8")
    grid = body.grid_a()
    assert RS.coupled(grid, body.Placed("x", 1e-8, 0.0, 1.0)).delay_s == 1e-8
    p = body.Placed("x", 1e-8, 20.0, 1.0)
    assert (RS.coupled(grid, p).delay_s - p.delay_s) * C0 / 2.0 == pytest.approx(10.0 * RS.coupling_m_per_mps(), rel=1e-9)
    for said in ("the threshold up 2.14 -> 2.11 dB", "needs 5.74 -> 5.72 dB more", "the threshold up 5.11 -> 5.12 dB", "at 10 dBsm it never gets there, either way (Pd at the table's range 0.382 -> 0.379)", "the term is not put into the map"):
        assert said in text, said


def test_the_rest_of_a_list_moves_nothing_of_a_report_but_the_target_rows(ctx):
    """The wall's list (3 targets), the fan's (65) and the fast one (4) start with the same target.  Outside the
    list's own rows the reports are equal value for value -- the CFAR node and the detection node among them, which
    are the lone target's.  What the rest of the list does to a target is in that target's own row: the skirt at its
    place, and since 0.2.42 its ``cfar`` (the CA-CFAR with the whole list on the map)."""
    qs = ctx["b"]["same_first"]
    assert [(q["scenes"], q["n"]) for q in qs] == [(["wall", "fan"], [3, 65]), (["wall", "fast"], [3, 4]), (["fan", "fast"], [65, 4])]
    for q in qs:
        assert q["values"] > 600 and q["moved"] == []
        assert q["moved_in_first_row"] == ["cfar", "interference_dbc", "interferer", "margin_db"]
        assert q["pd_first"][0] == q["pd_first"][1]
    rep = RS.record("fan")["report"]
    assert "cfar" in rep and "detection" in rep and all(set(RS.CFAR) <= set(t["cfar"]) and "grid_loss_db" in t for t in rep["targets"])
    own = A.report()["targets"][0]["cfar"]                          # row A's own report: one target, nothing to sum
    assert own["scene_loss_db"] == 0.0 and own["cell_others_dbc"] is None and own["phase_draws"] == 1


# ----------------------------------------------------------------------------- the report's CA-CFAR with a list on the map
def test_the_reports_cfar_and_this_librarys_sums_agree(ctx):
    """fmcw_radar 0.2.42 (#58): every target's row has what the map's CA-CFAR makes of it with the whole list on the
    map.  The same sums on this library's map of row A, read the report's way (each point of one velocity and moved by
    the coupling, the grid as it is, its strongest cell, the report's phase sets), give the same figures: the two
    codes share the config's numbers and the rule, not a line.  Where a ceiling sits just over the Pd asked for (the
    wall: 0.910) the SNR needed is ill-conditioned -- 0.28 dB apart -- and the Pd at the report's own need is the
    figure to hold: 0.9002.

    From fmcw_radar 0.2.44 until this library's sums took the same form, that held for what is on the map (the parts,
    the loss to the grid, the ceilings) and not for the form the detection probability is worked out with: the
    report's is the CFAR's decision itself, this library's sums were the first-order form the report had before, and
    the lone target needed 0.205 dB more here than by the report (Pd 0.8786 here at the report's need).  Now both are
    the decision itself (``CfarForm``, each on its own map's field): the lone target's need agrees to 1e-5 dB, and
    what a scene costs over it to 0.02 dB for the person and 0.01 for the fan 10 dB stronger.  The wall's 0.17 dB is
    its ceiling's (0.911 here, 0.910 by the report, Pd 0.9 asked for).  A row's phase sets are not 256 for every row:
    the report carries a row on while a probability it quotes is uncertain."""
    pd = ctx["s"].pd.value
    reach = {"body": 1, "wall": 2, "fan": 1, "fast": 4, "fan10": 1, "fan20": 0}
    sets = {"body": 256, "wall": 1024, "fan": 256, "fast": 256, "fan10": 256, "fan20": 4096}       # the first targets' rows; 256 each until 0.2.44
    at_scene = {"body": 0.9009, "wall": 0.9004, "fan": 0.9000, "fast": 0.9000, "fan10": 0.9008}  # 0.8943 / 0.9002 / 0.8791 / 0.8794 / 0.8847 while the sums were the first-order form
    apart = {"wall": 0.2}
    assert RS.shortest_sets() == 256
    for name, c in ctx["cfar"].items():
        assert c["draws"] == sets[name] == RS.record(name)["report"]["targets"][0]["cfar"]["phase_draws"] and c["more_sets"] == 4096 and len(c["points"]) == c["n"]
        d = c["parts_diff_db"]
        assert d["own_ring_dbc"] < 0.002 and (d["others_cell_dbc"] is None or d["others_cell_dbc"] < 0.03) and d["others_ring_dbc"] < 0.05, (name, d)
        assert c["grid_loss_diff_db"] < 0.005 and c["parts_compared"] >= 2 * c["n"]
        # each point at as many sets as its own row of the report has: 0.019 at most (the person), 0.015 on the fans' lists.
        # Until fmcw_radar 0.2.44 every row had 256 and the fans' lists were held to 0.1 (0.082: 64 other points on 256 sets)
        assert c["limit_diff"] < 0.025, (name, c["limit_diff"])
        assert c["reach"] == c["reach_report"] == reach[name], name
        p = c["points"][0]
        r = p["report"]
        assert abs(p["alone_db"] - r["snr_pd90_alone_db"]) < 1e-4 and p["pd_at_reports_alone"] == pytest.approx(pd, abs=1e-5)   # 0.205 dB and 0.8786 while the sums were the first-order form
        if r["scene_loss_db"] is None:
            assert p["more_db"] is None and p["scene_db"] is None and r["pd_scene_limit"] < pd and p["limit"] < pd
        else:
            assert p["pd_at_reports_scene"] == pytest.approx(at_scene[name], abs=3e-4), name
            assert abs(p["more_db"] - r["scene_loss_db"]) < apart.get(name, 0.02), (name, p["more_db"], r["scene_loss_db"])
    got = {n: (round(c["points"][0]["report"]["scene_loss_db"], 2), round(c["points"][0]["more_db"], 2)) for n, c in ctx["cfar"].items() if c["points"][0]["more_db"] is not None}
    # until 0.2.44: body (1.91, 1.89), wall (16.01, 15.65), fan10 (0.78, 0.78); with the report's form the decision and
    # this library's the first-order sums: body (2.01, 1.89), wall (15.94, 15.66), fan10 (0.82, 0.78)
    assert got == {"body": (2.01, 1.99), "wall": (15.94, 15.76), "fan": (0.07, 0.07), "fast": (0.24, 0.24), "fan10": (0.82, 0.81)}
    wall = ctx["cfar"]["wall"]["points"][0]
    assert (round(wall["report"]["pd_scene_limit"], 3), round(wall["limit"], 3)) == (0.910, 0.911) and round(wall["pd_at_reports_scene"], 4) == 0.9004   # 0.906 both at 256 sets
    # the person by the report: of its eight points the torso alone can reach Pd 0.9 at any phase of the others
    assert [r["name"] for r in ctx["cfar"]["body"]["points"] if r["report"]["pd_scene_limit"] >= pd] == ["torso"]
    assert max(r["report"]["pd_scene_limit"] for r in ctx["cfar"]["body"]["points"][1:]) < 0.64
    # the strong fan: 256 sets among 64 points left the ceiling's second digit open (0.414 by the report, 0.371 here, 0.359
    # by the longer sequence); the report now carries that row on to 4096 sets itself
    fan = ctx["cfar"]["fan20"]["points"][0]
    assert (round(fan["report"]["pd_scene_limit"], 3), round(fan["limit"], 3), round(fan["limit_more_sets"], 3)) == (0.355, 0.359, 0.359)


def test_the_sums_are_the_reports_rule():
    """The pieces the comparison stands on: the phase sets are the report's sequence; a slid grid puts the first point
    on a cell; many points at once are the one-point response; no level is returned under a ceiling below the Pd."""
    turn = RS.any_phase(4, 1, 256)
    assert turn.shape == (256, 4) and np.all(turn[:, 1] == 1.0) and np.allclose(np.abs(turn), 1.0)
    frac = np.mod(np.angle(turn[:3, [0, 2, 3]]) / (2.0 * np.pi), 1.0)
    assert np.allclose(frac, np.mod((np.arange(3)[:, None] + 0.5) * np.sqrt([2.0, 5.0, 7.0])[None, :], 1.0))        # the j-th prime is the j-th point's, whoever is at zero
    s, grid = config.setup(), body.grid_a()
    pts = RS.as_reported(grid, RS.listed(s, "wall"))
    rows, cells = np.arange(3) + 0.25, np.arange(130, 140) / grid.pad
    many = body.responses(grid, pts, rows, cells)
    for p, got in zip(pts, many):
        assert np.allclose(got, np.sqrt(p.weight) * body.response(grid, p, rows, cells), rtol=0, atol=1e-12)
    stats, guard, train = body.cfar_a(T.row_a()["pfa"].value)
    on = RS.fields(grid, guard, train, pts, [0], (0.0, 0.0))[0]
    off = RS.fields(grid, guard, train, pts, [0])[0]
    assert -db(abs(on[0][0]) ** 2) < 0.03 < -db(abs(off[0][0]) ** 2)                # on a cell it loses its walk alone; as the grid is, 0.13 dB
    assert on[1].shape == (3, int(RS._cfarstats.training_mask(guard, train).sum()))
    q = RS.sums(*off, 0, RS.any_phase(3, 0, 256), stats)
    assert q["cell"].shape == q["ring"].shape == (256,) and q["own"] == abs(off[0][0]) ** 2
    assert q["coords"].shape == (256, 4) and q["own_coords"].shape == (1, 4)
    assert stats["form"].outside(np.concatenate([off[0][:1], off[1][0]])) < 1e-5     # the point's own field, turned as the form reads it, is one the map's noise could make
    assert 0.9 < RS.over(q, stats) < 0.95                                           # the wall's ceiling is 0.906
    assert RS._level(q["coords"], RS.over(q, stats), stats, 0.95) is None and RS._level(q["coords"], RS.over(q, stats), stats, 0.9) is not None
    assert RS.figures(q, stats, 0.9, needs=False)["more_db"] is None


def test_the_ledgers_lead_from_the_sections_figures_to_the_reports(ctx):
    """Law 4: more than 1 dB between this library's figures for row A and the report's is looked into, not tuned away.
    The person: 5.74 dB against the report's 2.01 (1.91 until fmcw_radar 0.2.44) is the reference (the torso holds 3.43 dB less than the whole RCS the
    section counts in), then the phase draws (0.10 dB: the section's 2000 random ones) and the torso's place in its
    cell (0.20 dB).  The wall: 4.68 dB against 15.94 (16.01 until 0.2.44) is the paths' phases (a list does not say the image's follows the
    target's: +3.2 dB) and the target's place in its cell (+8.0 dB).  The fan: the section takes a whole turn, the list
    one angle.  Each ledger's third or fourth line is this section's sums on the section's own basis -- they give the
    section's closed form back, which is what lets the lines after it be read as differences.  The last step of each
    ledger, from this library's sums to the report, is 0.02 dB for the person and 0.17 dB for the wall, both sides
    the CFAR's decision itself (0.11 and 0.28 while this library's sums were the first-order form and the report's
    was not; 0.02 and 0.36 until fmcw_radar 0.2.44, when both were the first-order form)."""
    k = ctx["b"]["cfar"]
    person, wall = [q["more_db"] for q in k["person"]], [q["more_db"] for q in k["wall"]]
    assert [round(x, 2) for x in person] == [5.74, 2.31, 2.29, 2.29, 2.19, 1.99, 2.01]
    assert [round(x, 2) for x in wall] == [4.68, 4.68, 4.68, 7.87, 15.76, 15.94]
    weight = db(RS.listed(ctx["s"], "body")[0].weight)
    assert round(weight, 2) == -3.43 and person[1] == pytest.approx(person[0] + weight, abs=1e-12)
    assert abs(person[3] - person[2]) < 0.01 and abs(wall[2] - wall[1]) < 0.01              # the section's closed form, by this section's sums
    c = ctx["b"]["coupling"]
    assert person[0] == c["person"][0]["rows"][0]["more_db"] and person[2] == pytest.approx(c["person"][0]["rows"][1]["more_db"] + weight, abs=1e-12)
    assert wall[:2] == [r["more_db"] for r in c["wall"]["rows"]]
    assert person[-2:] == [ctx["cfar"]["body"]["points"][0]["more_db"], ctx["cfar"]["body"]["points"][0]["report"]["scene_loss_db"]]
    assert wall[-2:] == [ctx["cfar"]["wall"]["points"][0]["more_db"], ctx["cfar"]["wall"]["points"][0]["report"]["scene_loss_db"]]
    fans = {q["name"]: q for q in k["fan"]}
    assert list(fans) == ["fan", "fan10", "fan20"] and all(q["angles"] == 15 for q in fans.values())
    assert [round(x["more_db"], 2) for x in fans["fan"]["steps"]] == [0.11, 0.11, 0.11, 0.07, 0.07, 0.07]
    assert [round(x["more_db"], 2) for x in fans["fan10"]["steps"]] == [1.23, 1.23, 1.23, 0.71, 0.81, 0.82]
    assert all(x["more_db"] is None for x in fans["fan20"]["steps"]) and [round(x["pd"], 3) for x in fans["fan20"]["steps"]] == [0.382, 0.379, 0.394, 0.405, 0.360, 0.355]
    for name in ("fan", "fan10"):
        st = fans[name]["steps"]
        assert abs(st[2]["more_db"] - st[1]["more_db"]) < 0.01, name                         # a whole turn of lists, pooled: the section's figure
    by = {q["offset_db"]: q["rows"] for q in c["fan"]}
    assert [x["more_db"] for x in fans["fan10"]["steps"][:2]] == [r["more_db"] for r in by[10.0]] and [x["pd"] for x in fans["fan20"]["steps"][:2]] == [r["pd_here"] for r in by[20.0]]


def test_where_in_its_cell_the_target_lies_moves_the_walls_figure_most(ctx):
    """Sections 8-10 put the target on a cell (the table's criterion does, for every row).  Read the report's way with
    the grid slid, the person's torso needs 1.97 .. 4.77 dB more over the cell and always gets there; the wall's
    direct path needs 6.06 dB at best and never gets there at 7 of 16 places with each path's phase its own -- and at
    1 of 16 even with the phases turning together as section 9 has them (3.88 .. 9.63 dB elsewhere).  The image is
    1.5 cells further and 3.3 dB stronger: it is in the target's training cells, and where its skirt takes most of
    the target's cell no SNR helps.  So section 9's 4.68 dB for row A is the figure of one place in the cell."""
    k = ctx["b"]["cfar"]
    person, wall = k["across"]
    assert person["name"] == "body" and wall["name"] == "wall" and person["slides"] == wall["slides"] == [-0.5, -0.25, 0.0, 0.25] and person["places"] == 16
    assert [round(x, 2) for x in person["any"]["span_db"]] == [1.97, 4.77] and person["any"]["never"] == 0 and round(person["any"]["limit_min"], 3) == 0.984
    assert [round(x, 2) for x in wall["any"]["span_db"]] == [6.06, 16.52] and wall["any"]["never"] == 7 and round(wall["any"]["limit_min"], 3) == 0.773
    assert [round(x, 2) for x in wall["together"]["span_db"]] == [3.88, 9.63] and wall["together"]["never"] == 1 and round(wall["together"]["limit_min"], 3) == 0.880
    assert wall["together"]["more_db"][0][0] is None and all(x is None for x in wall["any"]["more_db"][0][:3])   # half a row and half a padded cell off
    # on a cell (no slide either way) these are the ledgers' lines
    assert person["any"]["more_db"][2][2] == k["person"][4]["more_db"]
    assert wall["together"]["more_db"][2][2] == k["wall"][2]["more_db"]
    # the ledger's line is at as many phase sets as the wall's row of the report has (1024 since fmcw_radar 0.2.44), the
    # places at the 256 a row begins with: 0.003 dB apart, where they were one number
    assert wall["any"]["more_db"][2][2] == pytest.approx(k["wall"][3]["more_db"], abs=5e-3)
    assert set(wall) >= {"any", "together"} and "together" not in person
    assert np.allclose(multipath.turns()[:, [multipath.DIRECT]], 1.0)                         # the direct path is the one the others turn against


def test_fmcw_radars_own_count_is_recorded_and_agrees_where_the_phase_sets_suffice(ctx):
    """The report's closed form has a second road of fmcw_radar's own: frames of the list plus noise through its
    processing and its CA-CFAR, counted.  It is not in a report, so it is run at the same pin and kept like one.
    Of 1000 frames each: within 3 sigma of this library's sums (the longer phase sequence) at all twelve points, and
    since fmcw_radar 0.2.44 of the report's closed form at all twelve too.  Until then it missed two, the fan 20 dB
    stronger, where 256 phase sets among 64 points were too few (0.414 against 360 of 1000 counted); the report now
    carries that row on to 4096 sets (0.355).  And its closed form is the CFAR's decision itself: the lone target counts
    901 or 903 of 1000 at the SNR it gives for Pd 0.9 (927 or 920 at the first-order form's, 0.21 dB higher).  This
    library's sums are the decision itself too and read 0.9000 there, +0.1 or +0.3 sigma as the report's own (0.8786
    and 2.2 to 2.4 sigma under the count while they were the first-order form).  Among the others the two closed
    forms stand together against the count: the fan 10 dB stronger 881 of 1000 at the report's 0.9000 (-2.0 sigma) and
    this library's 0.9021 (-2.25)."""
    import upstream_report as U
    assert tuple(RS.cfg("counted")) == U.COUNTED and int(RS.cfg("counted_trials")) == U.TRIALS and int(RS.cfg("counted_seed")) == U.SEED
    assert set(U.COUNTED) <= set(U.SCENES)
    k = ctx["b"]["cfar"]
    assert [c["name"] for c in k["counted"]] == list(U.COUNTED)
    for c in k["counted"]:
        rec = json.loads(RS.counted_file(c["name"]).read_text(encoding="utf-8"))
        assert rec["_provenance"] == U.counted_provenance(c["name"]) and U.counted_record(c["name"]) == RS.counted_file(c["name"])
        assert rec["_provenance"]["sha"] == U.UPSTREAM["sha"] and rec["_provenance"]["count_sha256"] == hashlib.sha256(U.COUNT.encode("utf-8")).hexdigest()
        assert c["trials"] == U.TRIALS and c["seed"] == U.SEED and len(c["runs"]) == 3
        first = RS.record(c["name"])["report"]["targets"][0]["cfar"]
        assert [q["alone"] for q in c["runs"]] == [True, False, False] and all(q["trials"] == U.TRIALS and q["phases"] == "random" for q in c["runs"])
        assert c["runs"][0]["snr_db"] == first["snr_pd90_alone_db"] == c["runs"][1]["snr_db"]
        # the count's own closed form is fmcw_radar's scene_cfar called alone.  From 0.2.47 to 0.2.48 that built the LO's
        # whole profile where the report's took the part that changes from chirp to chirp, and the SNRs the counts were
        # run at stood 4.4e-9 / 9.8e-9 / 6.6e-7 dB off the report's needs on the fan10 / body / wall tables and 0.018 dB
        # under the fan20 table's own SNR (42.8125 against 42.8305).  Since 0.2.49 (fmcw_radar#76) the two read one
        # spectrum and the figures are the same to the last bit; the twelve counts below did not move
        third = first["snr_db"] if first["snr_pd90_scene_db"] is None else first["snr_pd90_scene_db"]
        assert c["runs"][2]["snr_db"] == third, (c["name"], c["runs"][2]["snr_db"] - third)
        if first["snr_pd90_scene_db"] is None:
            assert c["name"] == "fan20" and rec["counted"][2]["closed"] == first["pd_scene"] == pytest.approx(0.35539, abs=1e-5)
        assert c["runs"][2]["at"] == ("table" if first["snr_pd90_scene_db"] is None else "scene")
        assert c["worst_sigmas_here"] < 3.0, (c["name"], c["worst_sigmas_here"])
    got = {c["name"]: [q["detections"] for q in c["runs"]] for c in k["counted"]}
    assert got == {"body": [903, 710, 888], "wall": [901, 564, 905], "fan10": [901, 785, 881], "fan20": [901, 84, 360]}
    over = [(c["name"], n) for c in k["counted"] for n, q in enumerate(c["runs"]) if abs(q["sigmas"]) >= 3.0]
    assert over == [] and max(abs(q["sigmas"]) for c in k["counted"] for q in c["runs"]) < 2.5
    alone = [c["runs"][0] for c in k["counted"]]
    assert all(abs(q["sigmas"]) < 0.5 and q["sigmas_here"] == pytest.approx(q["sigmas"], abs=0.01) and q["here"] == pytest.approx(0.9, abs=1e-5) for q in alone)
    assert max(c["worst_sigmas_here"] for c in k["counted"]) == pytest.approx(2.41, abs=0.02)                # the fan 20 dB stronger at the lone target's need: 84 of 1000 against 0.1076
    assert all(abs(q["here"] - q["closed"]) < 0.005 for c in k["counted"] for q in c["runs"])                # the two closed forms: 0.0042 at most (the strong fan's ceiling)
    last = k["counted"][-1]["runs"][2]
    assert round(last["closed"], 3) == 0.355 and round(last["here"], 3) == 0.360 and abs(last["sigmas_here"]) < 0.1


# ----------------------------------------------------------------------------- the section and the choice
def test_the_section_says_what_has_two_roads_now_and_what_is_not_done(ctx):
    text = "\n".join(RS.render(ctx["b"]))
    assert text.startswith("== 11. row A on the same scenes")
    for said in ("two roads now for row A's CA-CFAR with a list on the map", "'closed only' there", "not done: fmcw_radar's time engine on a list", "for rows B and C",
                 "from section 8's figure for row A to the report's", "from section 9's figure for row A to the report's", "from section 10's figure for row A to the report's",
                 "never at 7 of 16 places", "never at 1 of 16 places", "fmcw_radar's own count of its closed form", "360 / 1000", "the report's alone", "not a detection", "is never under", "v f_end / S", "does not have that term",
                 "masked by the report: 3 of 8", "masked by the report: 1 of 3", "masked by the report: 2 of 65", "masked by the report: 0 of 4", "0 differ",
                 "two roads for row A's walk", "that interferer moves 5.00 mm inside one"):
        assert said in text, said
    assert not [x for x in text.splitlines() if x != x.rstrip()]
    assert "802.11bf" not in text and "conform" not in text


def test_the_choice_is_visible_and_says_what_it_would_move():
    e = S.entry(RS.KEY)
    assert e.source == "assumed" and "换了会动什么" in e.note
    assert set(e.value) == {"scenes", "body_instant", "decimals", "envelope_half_bin", "envelope_steps_a_bin", "print_every",
                            "stronger_fans_db", "cfar_floor_dbc", "cfar_more_sets", "cfar_slides", "counted", "counted_trials", "counted_seed"}
