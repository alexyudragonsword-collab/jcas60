"""Where in its cell the target lies (example 04 section 12): what it found, held."""
from __future__ import annotations

import math

import numpy as np
import pytest

from jcas60 import body, config, in_cell as IC, multipath, scene
from jcas60 import budget as B
from jcas60 import row_a_scene as RS
from jcas60 import sources as S
from jcas60 import table as T


@pytest.fixture(scope="module")
def ctx():
    s = config.setup()
    b = IC.build(s, T.row_a()["pfa"])                              # the section alone: sections 1-11 are built only by the tests that set it beside them
    return {"s": s, "b": b, "row": {r["row"]: r for r in b["rows"]}, "aside": {e["aside_m"]: e for e in b["by_aside"]}}


def _flat(grid):
    return [x for line in grid for x in line]


# ----------------------------------------------------------------------------- one reading for both rows
def test_on_a_cell_the_sums_give_back_section_9s_figures_for_both_rows(ctx):
    """The grid not slid, the phases turning together: section 9's closed form (another function: the target's cell
    handed to it, not looked for), at every distance of the wall."""
    nine = {c["aside_m"]: c for c in scene.build()["multipath"]["by_aside"]}
    for d_m, e in ctx["aside"].items():
        for row in ("b", "a"):
            there = nine[d_m][row]["target"]["more_db"]
            assert e[row]["on_a_cell_db"] == pytest.approx(there, abs=0.02), (d_m, row)
    assert ctx["row"]["B"][IC.TOGETHER]["on_a_cell"]["more_db"] == pytest.approx(8.76, abs=0.01)
    assert ctx["row"]["A"][IC.TOGETHER]["on_a_cell"]["more_db"] == pytest.approx(4.47, abs=0.01)


def test_row_a_over_its_cell_is_section_11s_table(ctx):
    """Row A through this module is row A through section 11's: the same sixteen places, either kind of phases."""
    eleven = {a["name"]: a for a in scene.build()["row_a"]["cfar"]["across"]}["wall"]
    a = ctx["row"]["A"]
    for label, theirs in ((IC.TOGETHER, "together"), (IC.OWN, "any")):
        mine, ref = _flat(a[label]["more_db"]), _flat(eleven[theirs]["more_db"])
        assert [x is None for x in mine] == [x is None for x in ref]
        assert all(x == pytest.approx(y, abs=1e-9) for x, y in zip(mine, ref) if x is not None)
    assert (a[IC.TOGETHER]["never"], a[IC.OWN]["never"]) == (1, 7)


def test_both_rows_are_read_by_the_same_function_on_their_own_maps(ctx):
    s, pfa = ctx["s"], T.row_a()["pfa"].value
    (nb, gb, stb, guard_b, train_b, _), (na, ga, sta, guard_a, train_a, as_map) = IC.maps(s, pfa)
    assert (nb, na) == ("B", "A") and gb.name != ga.name
    assert stb == B.cfar_statistics(s, pfa) and (guard_b, train_b) == (int(s.sim["cfar_guard"]), int(s.sim["cfar_train"]))
    assert (sta, guard_a, train_a) == body.cfar_a(pfa)
    pts = IC.wall_paths(s, ctx["b"]["aside_m"])
    assert [p.name for p in pts] == [multipath.NAMES[i] for i in IC.ORDER] and pts[0].name == multipath.NAMES[multipath.DIRECT]
    moved = as_map(pts)
    assert all(q.delay_s > p.delay_s for p, q in zip(pts, moved))               # row A's map has the points moved by the range-Doppler coupling
    assert ctx["row"]["B"]["along"] == ctx["row"]["A"]["along"] == [float(x) for x in RS.cfg("cfar_slides")]


def test_the_phases_turning_together_are_section_9s(ctx):
    t = IC.turns()
    k = np.angle(t[IC.TOGETHER]) / (2.0 * math.pi)
    assert np.allclose(np.exp(2j * np.pi * (k[:, 2] - 2.0 * k[:, 1])), 1.0) and np.allclose(t[IC.TOGETHER][:, 0], 1.0)
    assert ctx["b"]["draws"] == {IC.TOGETHER: multipath.turns().shape[0], IC.OWN: int(RS.record("wall")["report"]["targets"][0]["cfar"]["phase_draws"])}


# ----------------------------------------------------------------------------- what was found
def test_row_b_is_reached_everywhere_and_its_figure_moves_with_the_place(ctx):
    b = ctx["row"]["B"][IC.TOGETHER]
    assert b["never"] == 0 and b["limit_min"] > 0.99
    lo, hi = b["span_db"]
    assert lo == pytest.approx(3.15, abs=0.05) and hi == pytest.approx(8.89, abs=0.05)
    assert b["on_a_cell"]["more_db"] > hi - 0.2                                 # section 9's place is all but the dearest one


def test_anywhere_in_its_cell_the_wider_band_buys_under_a_db_beside_the_wall(ctx):
    """The figure this section is for.  On a cell row A needs 4.3 dB less than row B; the places taken as one, the
    two rows are within half a dB, and which needs less turns with how finely the cell is stepped."""
    rb, ra = ctx["row"]["B"], ctx["row"]["A"]
    assert rb[IC.TOGETHER]["on_a_cell"]["more_db"] - ra[IC.TOGETHER]["on_a_cell"]["more_db"] == pytest.approx(4.29, abs=0.03)
    coarse = rb[IC.TOGETHER]["any"]["more_db"] - ra[IC.TOGETHER]["any"]["more_db"]
    fine = rb["finer"]["any"]["more_db"] - ra["finer"]["any"]["more_db"]
    assert coarse == pytest.approx(-0.14, abs=0.03) and fine == pytest.approx(0.46, abs=0.03)
    assert rb[IC.TOGETHER]["any"]["more_db"] == pytest.approx(5.80, abs=0.03) and ra[IC.TOGETHER]["any"]["more_db"] == pytest.approx(5.94, abs=0.03)
    assert (rb["finer"]["places"], rb["places"]) == (int(IC.cfg("finer_steps")) ** 2, len(rb["along"]) ** 2)
    # against the table's criterion (the lone target on a cell) row A keeps 0.7-1.2 dB: the lone target's own loss off its cell
    assert rb[IC.TOGETHER]["total_db"] - ra[IC.TOGETHER]["total_db"] == pytest.approx(0.73, abs=0.03)
    assert rb["finer"]["total_db"] - ra["finer"]["total_db"] == pytest.approx(1.23, abs=0.03)
    assert rb[IC.TOGETHER]["total_db"] == pytest.approx(rb[IC.TOGETHER]["straddle_db"] + rb[IC.TOGETHER]["any"]["more_db"], abs=1e-9)


def test_each_phase_its_own_row_a_is_far_worse_off_than_row_b(ctx):
    """Read as a list of targets (the report's way), the order of the rows turns over: row A's padded cells put the
    paths in the training cells at most places, row B's do not."""
    rb, ra = ctx["row"]["B"][IC.OWN], ctx["row"]["A"][IC.OWN]
    assert rb["never"] == 0 and ra["never"] == 7
    assert rb["any"]["more_db"] == pytest.approx(3.28, abs=0.05) and ra["any"]["more_db"] == pytest.approx(15.50, abs=0.1)
    assert ra["any"]["limit"] < 0.92 < 0.999 < rb["any"]["limit"]
    assert min(_flat(rb["more_db"])) < 0.0                                      # a straddling target the image helps over the threshold


def test_a_lone_target_off_its_cell_costs_row_b_more_than_row_a(ctx):
    """What the table's criterion (the target on a cell) leaves out for every row: 1.6 dB on row B, 0.7 dB on row A
    (its range cells padded four times)."""
    rb, ra = ctx["row"]["B"], ctx["row"]["A"]
    assert rb[IC.TOGETHER]["straddle_db"] == pytest.approx(1.60, abs=0.03) and ra[IC.TOGETHER]["straddle_db"] == pytest.approx(0.72, abs=0.03)
    assert max(_flat(rb["grid_loss_db"])) == pytest.approx(3.49, abs=0.02) and max(_flat(ra["grid_loss_db"])) == pytest.approx(1.52, abs=0.02)
    assert (rb["pad"], ra["pad"]) == (1, 4)
    assert rb[IC.TOGETHER]["straddle_db"] == rb[IC.OWN]["straddle_db"]          # the lone target has no phases to take


def test_the_walls_distance(ctx):
    """Where the band is worth something: the wall 0.3 m aside (1.8 dB); from 0.75 m on neither row pays 1.2 dB."""
    e = ctx["aside"]
    assert e[0.3]["b"]["any_db"] - e[0.3]["a"]["any_db"] == pytest.approx(1.79, abs=0.05) and min(e[0.3]["b"]["any_db"], e[0.3]["a"]["any_db"]) > 11.0
    assert e[0.75]["b"]["any_db"] == pytest.approx(1.17, abs=0.05) and e[0.75]["b"]["span_db"][1] > 7.0 > 1.1 > e[0.75]["a"]["span_db"][1]
    for d_m in (1.0, 1.5, 3.0):
        assert max(e[d_m]["b"]["any_db"], e[d_m]["a"]["any_db"]) < 0.2 and e[d_m]["b"]["never"] == e[d_m]["a"]["never"] == 0
    assert e[ctx["b"]["aside_m"]]["b"]["any_db"] == ctx["row"]["B"][IC.TOGETHER]["any"]["more_db"]


# ----------------------------------------------------------------------------- law 4
def test_law4_row_bs_sums_against_the_ca_cfar_counted_on_noise_maps(ctx):
    """The second road: fmcw_radar's ``ca_cfar_2d`` on noise maps with the paths put in at every place.  The places
    taken as one are within 3 sigma (0.01); place by place (112 comparisons of ~1090 trials) within 4."""
    runs = ctx["row"]["B"]["counted"]
    assert [c["label"] for c in runs] == ["alone", IC.TOGETHER, IC.OWN]
    n = 0
    for c in runs:
        assert c["maps"] == int(S.num("jcas60.cfar_monte_carlo#maps").value) and c["trials_a_place"][0] > 1000
        for q in c["rows"]:
            assert abs(q["any_counted"] - q["any_closed"]) < min(3.0 * q["any_sigma"], 0.01)
            assert q["worst_sigmas"] < 4.0 and q["worst_diff"] < 0.04
            n += len(q["sigmas"])
        assert c["rows"][-1]["any_closed"] == pytest.approx(ctx["s"].pd.value, abs=1e-6)       # the last level is the sums' own need
    assert n == 7 * 16
    assert "counted" not in ctx["row"]["A"]


def test_law4_the_count_tells_the_two_kinds_of_phases_apart(ctx):
    """Not a count that agrees with anything: at the lone target's need it has 0.90 alone, 0.75 with the phases
    turning together and 0.83 with each its own, as the sums do."""
    alone, together, own = ctx["row"]["B"]["counted"]
    a, t, o = alone["rows"][0], together["rows"][0], own["rows"][0]
    assert a["level_db"] == t["level_db"] == o["level_db"]
    assert a["any_counted"] > o["any_counted"] + 0.05 > t["any_counted"] + 0.10
    assert abs(t["any_counted"] - o["any_closed"]) > 15.0 * t["any_sigma"]


def test_law4_one_place_with_all_the_trials(ctx):
    """Place by place the count has ~1090 trials; one place alone with all of them (17400) is within 0.008."""
    s, pfa = ctx["s"], T.row_a()["pfa"].value
    _, grid, stats, guard, train, _ = IC.maps(s, pfa)[0]
    pts = IC.wall_paths(s, ctx["b"]["aside_m"])
    sw = IC.sweep(grid, stats, guard, train, pts, IC.turns(), [-0.5], s.pd.value)
    for c in IC.second_road(s, pfa, pts, stats, sw):
        for q in c["rows"]:
            assert q["trials"] > 17000 and abs(q["any_counted"] - q["any_closed"]) < 0.008


# ----------------------------------------------------------------------------- says what it is
def test_the_section_says_what_has_one_road_and_what_was_not_done(ctx):
    text = "\n".join(IC.render(ctx["b"]))
    assert "row A (these sums only" in text and "row B (two roads" in text
    assert "the rest are these sums only" in text and "not done: row A across its cell on a second road" in text
    assert "802.11bf" not in text


def test_the_section_is_example_04s_twelfth_and_the_scene_builds_the_same(ctx):
    whole = scene.build()
    assert "== 12. where in its cell the target lies" in scene.render(whole)
    assert whole["in_cell"]["rows"][0][IC.TOGETHER]["any"] == ctx["row"]["B"][IC.TOGETHER]["any"]
    assert whole["in_cell"]["rows"][0]["counted"] == ctx["row"]["B"]["counted"]


def test_nothing_of_sections_1_to_11_reads_this_module():
    import inspect
    import re

    from jcas60 import clutter, table
    for m in (body, multipath, clutter, RS, table):
        assert not re.search(r"\bin_cell\b", inspect.getsource(m)), m.__name__
