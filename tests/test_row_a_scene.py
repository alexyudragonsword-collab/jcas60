"""Milestone 2's fifth step, row A on the same scenes (example 04 section 11): what it concluded, held."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

from jcas60 import body, config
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
def test_the_tables_kept_are_the_ones_this_library_writes(ctx):
    """The lists handed to fmcw_radar are an output of the scenes of sections 8-10, not a second description of them:
    the files are byte for byte what the module writes now, and have nothing but the two nodes the report takes."""
    s = ctx["s"]
    import upstream_report as U
    assert tuple(RS.cfg("scenes")) == U.SCENES == ("body", "wall", "fan")
    for name, n in (("body", 8), ("wall", 3), ("fan", 65)):
        text = RS.table_file(name).read_text(encoding="utf-8")
        assert text == RS.table_text(s, name), name
        assert U.scene_table(name) == RS.table_file(name) and U.scene_record(name) == RS.record_file(name)
        t = yaml.safe_load(text)
        assert set(t) == {"target", "extra_targets"} and 1 + len(t["extra_targets"]) == n
        assert all(set(x) == {"kind", "range_m", "velocity_mps", "rcs_dbsm"} and x["kind"] == "custom" for x in [t["target"]] + t["extra_targets"])


def test_every_recorded_report_is_of_the_table_beside_it(ctx):
    """A report names the file it was given and its SHA-256; the record keeps both, and the pin."""
    import upstream_report as U
    for name, c in ctx["by"].items():
        digest = hashlib.sha256(RS.table_file(name).read_bytes()).hexdigest()
        rec = json.loads(RS.record_file(name).read_text(encoding="utf-8"))
        assert rec["_provenance"] == U.scene_provenance(name)
        assert rec["_provenance"]["sha"] == U.UPSTREAM["sha"] == A.provenance()["sha"]
        assert rec["_provenance"]["targets_sha256"] == rec["report"]["scene"]["sha256"] == digest == c["sha256"]
        assert rec["report"]["scene"] == {"source": "file", "file": RS.table_file(name).name, "sha256": digest, "n_targets": c["n"]}
        assert f"--targets {RS.table_file(name).name}" in rec["_provenance"]["command"]


def test_the_table_takes_each_point_where_it_is_in_the_middle_of_the_frame(ctx):
    """A point's range and velocity in the table are the map's own place for it (:func:`body.where`), a changing rate
    included: the report's velocity, over the report's cell, is this library's row."""
    s, grid = ctx["s"], body.grid_a()
    m = grid.window.size
    what, placed, primary = RS.scenes(s)["fan"]
    assert primary == 0 and any(p.path_accel_mps2 != 0.0 for p in placed)
    for p, t in zip(placed, RS.targets(s, placed, primary)):
        row, cell = body.where(grid, p)
        assert m // 2 - 2.0 * t["velocity_mps"] / grid.wavelength_m * m * grid.interval_s == pytest.approx(row, abs=1e-4)
        assert 2.0 * t["range_m"] / C0 * grid.cells_per_s == pytest.approx(cell, abs=1e-4)


# ----------------------------------------------------------------------------- what the report says, beside the map
def test_x1_every_point_alone_has_the_snr_this_library_gives_it(ctx):
    """The report's budget for a target of the list, alone, is row A's own 43.05 dB plus this library's echo for the
    point: its R^-4 and its RCS are the ones the weights were made with."""
    one = A.rep("detection.snr_cell_db", unit="dB").value
    assert ctx["b"]["snr_one_db"] == one == pytest.approx(43.05, abs=0.005)
    for name, bound in (("body", 0.005), ("wall", 0.005), ("fan", 0.02)):
        c = ctx["by"][name]
        assert c["snr_diff_db"] < bound, name
        assert all(r["snr_db"] == one + r["weight_db"] for r in c["points"])
    got = {r["name"]: r["snr_report_db"] for r in ctx["by"]["body"]["points"]}
    assert got["torso"] == pytest.approx(39.62, abs=0.01) and got["head"] == pytest.approx(32.02, abs=0.01) and got["swing toe"] == pytest.approx(31.60, abs=0.01)
    wall = {r["name"]: r["snr_report_db"] - one for r in ctx["by"]["wall"]["points"]}
    assert wall["direct"] == pytest.approx(0.0, abs=0.005) and wall["over the wall on one leg"] == pytest.approx(3.10, abs=0.01) and wall["over the wall on both legs"] == pytest.approx(-5.83, abs=0.01)


def test_x2_the_points_read_where_the_report_says(ctx):
    """Rows and cells from the first target: the report's cells are this library's; nothing folds; the walk it states."""
    for name, walk in (("body", 0.62), ("wall", 0.34), ("fan", 1.80)):
        c = ctx["by"][name]
        assert c["rows_diff"] < 1e-4 and c["cells_diff"] < 1e-4 and c["velocity_diff_mps"] < 1e-6 and c["folded_report"] == 0, name
        assert c["walk_cells_max"] == pytest.approx(walk, abs=0.005)
    toe = next(r for r in ctx["by"]["body"]["points"] if r["name"] == "swing toe")
    assert toe["rows_from_primary"] == pytest.approx(6.55, abs=0.01) and toe["cells_from_primary"] == pytest.approx(2.78, abs=0.01)
    assert ctx["b"]["velocity_cell_mps"] == pytest.approx(0.390, abs=0.0005) and ctx["b"]["range_cell_m"] == pytest.approx(0.0375, abs=0.00005)


def test_x3_the_reports_skirt_is_the_windows_envelope_and_this_librarys_windows_give_it(ctx):
    """Read the report's way -- the largest value of either window within half a bin of the offset -- this library's
    map of row A gives the report's figure, for every one of the 76 offsets; read as the windows are it is lower."""
    n = 0
    for name, c in ctx["by"].items():
        assert c["by_window"] == c["n"] and c["by_noise"] == 0, name                    # X4 was wrong: no phase-noise entry anywhere
        assert c["envelope_diff_db"] < 0.005, name
        for r in c["points"]:
            assert r["envelope_db"] == pytest.approx(r["skirt_report_db"], abs=0.005)
            assert r["skirt_report_db"] > r["same_interferer_db"] + 1.0                 # an envelope is never under
            assert r["strongest_other_db"] >= r["same_interferer_db"]
            assert r["masked_report"] == (r["skirt_report_db"] > 0.0)
            n += 1
    assert n == 76
    lo, hi = ctx["by"]["body"]["envelope_over_exact_db"]
    assert lo == pytest.approx(1.57, abs=0.01) and hi == pytest.approx(16.79, abs=0.01)
    lo, hi = ctx["by"]["fan"]["envelope_over_exact_db"]
    assert lo == pytest.approx(5.24, abs=0.01) and hi == pytest.approx(24.91, abs=0.01)


def test_the_envelope_is_read_on_the_reports_own_grid():
    """Half a bin either side, on whole sixteenths from zero: with the grid's centre on the offset instead, or a
    narrower search, the report's figures are not reproduced (the first version of this section was 0.94 dB off)."""
    grid = body.grid_a()
    assert RS.cfg("envelope_half_bin") == 0.5 and RS.cfg("envelope_steps_a_bin") == 16
    assert RS._envelope_db(grid, 0.0, 0.0) == 0.0 and RS._envelope_db(grid, 0.3, 0.4) == 0.0          # within half a bin: the peak itself
    far = RS._envelope_db(grid, 0.0, 1.32)
    exact = 20.0 * np.log10(abs(grid.pulse(np.array([1.32]))[0]))
    assert far == pytest.approx(-4.5, abs=0.3) and far > exact + 6.0
    m = grid.window.size
    assert RS._envelope_db(grid, m - 1.0, 0.0) == RS._envelope_db(grid, 1.0, 0.0) == RS._envelope_db(grid, -1.0, 0.0)   # the nearer way round


def test_what_the_report_flags_and_what_the_map_has(ctx):
    """'masked' in the report: an envelope over the target.  By the map as the windows are, one point of the person
    is under another (the head, under the torso), none of the wall's, one of the fan's (the one beside the target)."""
    by = ctx["by"]
    assert _named(by["body"], "masked_report") == ["head", "stance knee", "stance toe"] and _named(by["body"], "under_another") == ["head"]
    assert _named(by["wall"], "masked_report") == ["over the wall on both legs"] and _named(by["wall"], "under_another") == []
    assert _named(by["fan"], "masked_report") == ["300 deg, 1", "300 deg, 2"] and _named(by["fan"], "under_another") == ["300 deg, 1"]
    assert [by[n]["masked_report"] for n in ("body", "wall", "fan")] == [3, 1, 2] and [by[n]["under_another"] for n in ("body", "wall", "fan")] == [1, 0, 1]
    pts = {(n, r["name"]): r for n in by for r in by[n]["points"]}
    want = {("body", "head"): (6.80, 3.24), ("body", "stance knee"): (1.99, -8.84), ("body", "stance toe"): (0.05, -1.52), ("body", "torso"): (-8.39, -11.99),
            ("wall", "direct"): (-1.42, -8.14), ("wall", "over the wall on both legs"): (4.41, -2.20),
            ("fan", "target"): (-26.00, -35.23), ("fan", "300 deg, 1"): (12.26, 3.17)}
    for k, (rep, exact) in want.items():
        assert pts[k]["skirt_report_db"] == pytest.approx(rep, abs=0.01) and pts[k]["same_interferer_db"] == pytest.approx(exact, abs=0.01), k
    # X6 was wrong: the fan's neighbouring points are about a cell apart on row A, so the report flags 2 of 65, not half
    assert by["fan"]["masked_report"] / by["fan"]["n"] < 0.05


def test_the_rest_of_a_list_moves_nothing_of_a_report_but_the_target_rows(ctx):
    """The wall's list (3 targets) and the fan's (65) start with the same target.  Outside the list's own rows the two
    reports are equal value for value -- the CFAR node and the detection node among them: the report has no threshold
    that knows what else is in the scene.  This is why sections 8-10's figures for row A keep one road."""
    (q,) = ctx["b"]["same_first"]
    assert q["scenes"] == ["wall", "fan"] and q["n"] == [3, 65] and q["values"] > 600
    assert q["moved"] == []
    assert q["moved_in_first_row"] == ["interference_dbc", "interferer", "margin_db"]
    assert q["pd_first"][0] == q["pd_first"][1]
    rep = RS.record("fan")["report"]
    assert "cfar" in rep and "detection" in rep and not [k for t in rep["targets"] for k in t if "threshold" in k or "cfar" in k]


# ----------------------------------------------------------------------------- the section and the choice
def test_the_section_says_what_still_has_one_road(ctx):
    text = "\n".join(RS.render(ctx["b"]))
    assert text.startswith("== 11. row A on the same scenes")
    for said in ("keep the closed form only", "one road only, still", "asked for upstream", "not a detection", "an envelope is never under",
                 "masked by the report: 3 of 8", "masked by the report: 1 of 3", "masked by the report: 2 of 65", "0 differ"):
        assert said in text, said
    assert not [x for x in text.splitlines() if x != x.rstrip()]
    assert "802.11bf" not in text and "conform" not in text


def test_the_choice_is_visible_and_says_what_it_would_move():
    e = S.entry(RS.KEY)
    assert e.source == "assumed" and "换了会动什么" in e.note
    assert set(e.value) == {"scenes", "body_instant", "decimals", "envelope_half_bin", "envelope_steps_a_bin", "print_every"}
