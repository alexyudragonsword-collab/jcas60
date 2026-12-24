"""Where in its cell the target lies (example 04 section 12): what it found, held."""
from __future__ import annotations

import math

import numpy as np
import pytest

from jcas60 import body, config, in_cell as IC, multipath, scene
from jcas60 import budget as B
from jcas60 import fmcw_row as A
from jcas60 import row_a_scene as RS
from jcas60 import sources as S
from jcas60 import table as T


@pytest.fixture(scope="module")
def ctx():
    s = config.setup()
    b = IC.build(s, T.row_a()["pfa"])                              # the section alone (built once: the scene's tests are handed this one)
    return {"s": s, "b": b, "row": {r["row"]: r for r in b["rows"]}, "aside": {e["aside_m"]: e for e in b["by_aside"]}}


def _flat(grid):
    return [x for line in grid for x in line]


def _numbers(stats: dict) -> dict:
    """A row's CFAR statistics without the decision form made beside them (an object, made anew each time)."""
    return {k: v for k, v in stats.items() if k != "form"}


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
    assert ctx["row"]["A"][IC.TOGETHER]["on_a_cell"]["more_db"] == pytest.approx(4.68, abs=0.01)       # 4.47 by the first-order sums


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
    assert _numbers(stb) == _numbers(B.cfar_statistics(s, pfa)) and (guard_b, train_b) == (int(s.sim["cfar_guard"]), int(s.sim["cfar_train"]))
    again, guard, train = body.cfar_a(pfa)
    assert _numbers(sta) == _numbers(again) and (guard_a, train_a) == (guard, train)
    for st in (stb, sta):                                                       # each row's decision form is made of its own statistics' arguments
        assert st["form"].alpha == st["threshold_factor"] and st["form"].rank == st["form_rank"]
    assert (gb.turn_per_cell, ga.turn_per_cell) == (pytest.approx(math.pi), pytest.approx(math.pi * 999 / 4000))
    pts = IC.wall_paths(s, ctx["b"]["aside_m"])
    assert [p.name for p in pts] == [multipath.NAMES[i] for i in IC.ORDER] and pts[0].name == multipath.NAMES[multipath.DIRECT]
    moved = as_map(pts)
    assert all(q.delay_s > p.delay_s for p, q in zip(pts, moved))               # row A's map has the points moved by the range-Doppler coupling
    assert ctx["row"]["B"]["along"] == ctx["row"]["A"]["along"] == [float(x) for x in RS.cfg("cfar_slides")]


def test_the_phases_turning_together_are_section_9s(ctx):
    t = IC.turns()
    k = np.angle(t[IC.TOGETHER]) / (2.0 * math.pi)
    assert np.allclose(np.exp(2j * np.pi * (k[:, 2] - 2.0 * k[:, 1])), 1.0) and np.allclose(t[IC.TOGETHER][:, 0], 1.0)
    assert ctx["b"]["draws"] == {IC.TOGETHER: multipath.turns().shape[0], IC.OWN: RS.shortest_sets()}
    assert RS.shortest_sets() == 256                                            # what every row of a report had until fmcw_radar 0.2.44; the wall's first row has 1024 since


# ----------------------------------------------------------------------------- what was found
def test_row_b_is_reached_everywhere_and_its_figure_moves_with_the_place(ctx):
    b = ctx["row"]["B"][IC.TOGETHER]
    assert b["never"] == 0 and b["limit_min"] > 0.99
    lo, hi = b["span_db"]
    assert lo == pytest.approx(3.15, abs=0.05) and hi == pytest.approx(8.89, abs=0.05)
    assert b["on_a_cell"]["more_db"] > hi - 0.2                                 # section 9's place is all but the dearest one


def test_anywhere_in_its_cell_the_wider_band_buys_under_a_db_beside_the_wall(ctx):
    """The figure this section is for.  On a cell row A needs 4.1 dB less than row B; the places taken as one, the
    two rows are within half a dB, and which needs less turns with how finely the cell is stepped.  (By the
    first-order sums this section went through before: 4.29 dB on a cell, -0.14 / +0.46 at 16 / 64 places.)"""
    rb, ra = ctx["row"]["B"], ctx["row"]["A"]
    assert rb[IC.TOGETHER]["on_a_cell"]["more_db"] - ra[IC.TOGETHER]["on_a_cell"]["more_db"] == pytest.approx(4.07, abs=0.03)
    coarse = rb[IC.TOGETHER]["any"]["more_db"] - ra[IC.TOGETHER]["any"]["more_db"]
    fine = rb["finer"]["any"]["more_db"] - ra["finer"]["any"]["more_db"]
    assert coarse == pytest.approx(-0.36, abs=0.03) and fine == pytest.approx(0.24, abs=0.03)
    assert rb[IC.TOGETHER]["any"]["more_db"] == pytest.approx(5.80, abs=0.03) and ra[IC.TOGETHER]["any"]["more_db"] == pytest.approx(6.15, abs=0.03)
    assert (rb["finer"]["places"], rb["places"]) == (int(IC.cfg("finer_steps")) ** 2, len(rb["along"]) ** 2)
    # against the table's criterion (the lone target on a cell) row A keeps 0.5-1.0 dB: the lone target's own loss off its cell
    assert rb[IC.TOGETHER]["total_db"] - ra[IC.TOGETHER]["total_db"] == pytest.approx(0.52, abs=0.03)
    assert rb["finer"]["total_db"] - ra["finer"]["total_db"] == pytest.approx(1.01, abs=0.03)
    assert rb[IC.TOGETHER]["total_db"] == pytest.approx(rb[IC.TOGETHER]["straddle_db"] + rb[IC.TOGETHER]["any"]["more_db"], abs=1e-9)


def test_each_phase_its_own_row_a_is_far_worse_off_than_row_b(ctx):
    """Read as a list of targets (the report's way), the order of the rows turns over: row A's padded cells put the
    paths in the training cells at most places, row B's do not."""
    rb, ra = ctx["row"]["B"][IC.OWN], ctx["row"]["A"][IC.OWN]
    assert rb["never"] == 0 and ra["never"] == 7
    assert rb["any"]["more_db"] == pytest.approx(3.28, abs=0.05) and ra["any"]["more_db"] == pytest.approx(15.75, abs=0.1)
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
    """Where the band is worth something: the wall 0.3 m aside (1.6 dB; 1.79 by the first-order sums); from 0.75 m on
    neither row pays 1.2 dB."""
    e = ctx["aside"]
    assert e[0.3]["b"]["any_db"] - e[0.3]["a"]["any_db"] == pytest.approx(1.62, abs=0.05) and min(e[0.3]["b"]["any_db"], e[0.3]["a"]["any_db"]) > 11.0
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


def test_law4_row_b_in_db_the_count_reaches_pd_where_the_sums_say(ctx):
    """The same in dB: the level the count reaches Pd at, read off half a dB below, at and above the sums' level."""
    rb = ctx["row"]["B"]
    alone, together, own = (c["need"] for c in rb["counted"])
    assert alone["step_db"] == float(IC.cfg("bracket_db")) and alone["inside"] and together["inside"] and own["inside"]
    assert alone["counted_db"] == pytest.approx(alone["closed_db"], abs=0.05) and alone["sigma_db"] < 0.04
    assert together["counted_db"] == pytest.approx(together["closed_db"], abs=0.25) and own["counted_db"] == pytest.approx(own["closed_db"], abs=0.3)
    m = rb["counted_more"]
    assert m[IC.TOGETHER]["more_db"] == pytest.approx(rb[IC.TOGETHER]["any"]["more_db"], abs=3.0 * m[IC.TOGETHER]["more_sigma_db"])
    assert m[IC.TOGETHER]["more_db"] == pytest.approx(5.80, abs=0.25) and m[IC.OWN]["more_db"] == pytest.approx(3.28, abs=0.4)
    f = rb["finer"]
    assert f["counted_alone"]["counted_db"] == pytest.approx(f["any"]["alone_db"], abs=0.08) and f["counted_more"]["more_db"] == pytest.approx(f["any"]["more_db"], abs=0.4)


def test_law4_row_a_has_its_second_road_and_the_two_are_within_half_a_db(ctx):
    """Row A's count is on its own noise maps (its range window, the padded transform, its Doppler window) under its
    own CA-CFAR.  What the wall costs: within 0.5 dB of the sums at 16 places and at 64 (law 4's bound is 1 dB)."""
    ra, s = ctx["row"]["A"], ctx["s"]
    w, n_fft, n_maps, about = IC.noise(s, "A")
    assert (w.size, n_fft, n_maps, about) == (body._samples_a(), body._samples_a() * body.grid_a().pad, int(IC.cfg("row_a_maps")), (body._samples_a() - 1) / 2.0)
    assert IC.noise(s, "B")[1:] == (int(S.num("jcas60.cfar_monte_carlo#range_cells").value), int(S.num("jcas60.cfar_monte_carlo#maps").value), None)
    runs = ra["counted"]
    assert [c["label"] for c in runs] == ["alone", IC.TOGETHER, IC.OWN] and all(c["trials_a_place"][0] > 1000 for c in runs)
    m, f = ra["counted_more"], ra["finer"]
    # what the wall costs by the count is the count's own two levels: among the paths over alone, not over the sums' alone
    assert m[IC.TOGETHER]["alone_db"] == runs[0]["need"]["counted_db"] and m[IC.TOGETHER]["need_db"] == runs[1]["need"]["counted_db"]
    assert m[IC.TOGETHER]["more_db"] == m[IC.TOGETHER]["need_db"] - m[IC.TOGETHER]["alone_db"] and m[IC.TOGETHER]["more_db"] == pytest.approx(6.40, abs=0.1)
    assert f["counted_more"]["alone_db"] == f["counted_alone"]["counted_db"] and f["counted_more"]["more_db"] == pytest.approx(5.67, abs=0.1)
    assert m[IC.TOGETHER]["more_db"] - ra[IC.TOGETHER]["any"]["more_db"] == pytest.approx(0.46, abs=0.3)          # measured: +0.46 +-0.09
    assert f["counted_more"]["more_db"] - f["any"]["more_db"] == pytest.approx(0.19, abs=0.3)                     # measured: +0.19 +-0.09
    assert abs(m[IC.TOGETHER]["more_db"] - ra[IC.TOGETHER]["any"]["more_db"]) < 1.0 and abs(f["counted_more"]["more_db"] - f["any"]["more_db"]) < 1.0
    # each phase its own: the ceiling is 0.911, the curve nearly flat at 0.9 -- the count agrees in Pd, a level cannot be read to a dB
    own = runs[2]
    assert abs(own["rows"][-1]["any_counted"] - own["rows"][-1]["any_closed"]) < 0.01 and own["need"]["sigma_db"] > 0.5
    # the one place the sums say is never reached stays under Pd in the count as well, at the anywhere need
    never = [k for k, x in enumerate(_flat(ra[IC.TOGETHER]["more_db"])) if x is None]
    assert len(never) == 1 and runs[1]["rows"][-1]["counted"][never[0]] < s.pd.value - 0.03


def test_law4_row_as_lone_target_counts_on_its_sums_now_that_they_are_the_decision(ctx):
    """What the second road found on row A while its sums were the first-order form (the report's too, until
    fmcw_radar 0.2.44): at the level they gave for Pd 0.9 the count had 0.919, at every place of the cell alike, and
    reached Pd 0.9 0.20 dB lower.  The sums are the CFAR's decision itself now, as the report's form is, and ask
    0.21 dB less on the same statistics: the count is on them (0.9026 at their level, 1.2 sigma; 0.02 dB), as row
    B's always was."""
    a, b = (next(c for c in ctx["row"][r]["counted"] if c["label"] == "alone") for r in ("A", "B"))
    qa, qb = a["rows"][0], b["rows"][0]
    assert qa["any_closed"] == pytest.approx(0.9, abs=1e-6) and qa["any_counted"] - qa["any_closed"] == pytest.approx(0.0026, abs=0.001)
    assert abs(qa["any_counted"] - qa["any_closed"]) < 2.0 * qa["any_sigma"] and abs(qb["any_counted"] - qb["any_closed"]) < 2.0 * qb["any_sigma"]
    assert 0.3 < np.mean(np.array(qa["counted"]) > np.array(qa["closed"])) < 0.7            # as many places over as under (it was every place over)
    assert a["need"]["counted_db"] - a["need"]["closed_db"] == pytest.approx(-0.02, abs=0.03)
    fa = ctx["row"]["A"]["finer"]
    assert fa["counted_alone"]["counted_db"] - fa["any"]["alone_db"] == pytest.approx(-0.01, abs=0.03)
    forms = ctx["b"]["forms"]                                                               # the two forms on a cell, kept in the section: what the sums asked before
    assert forms["report_db"] == A.get("cfar.snr_pd90_db") and forms["report_db"] - forms["first_order_db"] == pytest.approx(-0.21, abs=0.01)
    assert ctx["row"]["A"][IC.TOGETHER]["on_a_cell"]["alone_db"] - forms["report_db"] == pytest.approx(0.02, abs=0.01)      # the target's walk in the frame, as the map has it


def _plain_tone(guard: int, train: int, maps: int, first_order: bool = False) -> tuple:
    """Nothing of this library's maps: a tone on a cell in the chirps' samples, through row A's two transforms and the
    CA-CFAR, at the SNR a closed form says Pd 0.9 needs -- fmcw_radar's (the CFAR's decision itself since 0.2.44), or
    with ``first_order`` the form it replaced, which this library's sums were too.  -> (counted Pd, trials, the tone's
    share in the training cells' mean, the SNR)."""
    from scipy.optimize import brentq

    from jcas60.vendor.fmcw_radar.processing import cfar, cfarstats
    from jcas60.vendor.fmcw_radar.processing.windows import range_window, window
    pfa, n, pad, m = T.row_a()["pfa"].value, body._samples_a(), int(A.get("cfar.range_pad")), int(A.get("radar.n_chirps"))
    w, wd = range_window(A.get("radar.range_window"), n, 0), window(A.get("radar.doppler_window"), m)
    st = cfarstats.cfar_statistics_2d(wd, 1, w, pad, guard, train, pfa)
    need, h = float(cfarstats.cfar_snr_for_pd(0.9, st)), guard + train
    if first_order:
        need = float(brentq(lambda x: B.cfar_pd_on_a_steady_level(x, st) - 0.9, need - 3.0, need + 3.0))
    kd, kr = np.arange(h + 2, m - h - 2, h + 5), np.arange(h + pad + 1, n * pad - h - pad - 1, h + 5 * pad)
    t, k = np.arange(n), np.arange(m)
    sig = np.zeros((m, n), dtype=complex)
    for d in kd:
        for c in kr:
            sig += np.exp(2j * np.pi * d * k / m)[:, None] * np.exp(2j * np.pi * c * t / (n * pad))[None, :] * np.exp(2j * np.pi * ((d * 7 + c * 13) % 97) / 97)
    amp = math.sqrt(10.0 ** (need / 10.0) * float(np.sum(w ** 2)) * float(np.sum(wd ** 2))) / (float(np.sum(w)) * float(np.sum(wd)))
    rng, hit = np.random.default_rng(3), 0
    for _ in range(maps):
        x = (rng.standard_normal((m, n)) + 1j * rng.standard_normal((m, n))) / math.sqrt(2.0)
        p = np.abs(np.fft.fft(np.fft.fft((x + amp * sig) * w[None, :], n * pad, axis=1) * wd[:, None], axis=0)) ** 2
        hit += int(cfar.ca_cfar_2d(p, guard, train, pfa)[1][np.ix_(kd, kr)].sum())
    return hit / (maps * kd.size * kr.size), maps * kd.size * kr.size, st["tone_leak"], need


def test_law4_why_row_as_count_is_above_the_closed_form_the_main_lobe_in_the_training_cells():
    """The cause, on a road that has nothing of this library's maps in it.  With row A's guard (half a range cell) the
    tone's own main lobe lies in the training cells.  The first-order form -- fmcw_radar's closed form until 0.2.44,
    and this library's sums until they took the decision's form too -- takes that as a steady rise of the threshold: at the SNR it says Pd 0.9 needs the count
    is 0.018 over.  fmcw_radar's form since is the CFAR's decision itself, which has the beat of the training cells'
    noise against the tone's skirt there: it asks 0.21 dB less and the count is on 0.9 (0.898).  With the guard two
    range cells wide the main lobe is out of the training cells, and the count is on 0.9."""
    _, guard, train = body.cfar_a(T.row_a()["pfa"].value)
    near, n_near, leak_near, need_near = _plain_tone(guard, train, 20, first_order=True)
    now, n_now, _, need_now = _plain_tone(guard, train, 20)
    wide, n_wide, leak_wide, _ = _plain_tone(4 * guard, train, 30)
    assert leak_near > 0.005 > 1e-4 > leak_wide
    assert near - 0.9 == pytest.approx(0.018, abs=0.008) and near - 0.9 > 4.0 * math.sqrt(0.9 * 0.1 / n_near)
    assert need_near - need_now == pytest.approx(0.21, abs=0.01) and abs(now - 0.9) < 3.0 * math.sqrt(0.9 * 0.1 / n_now)
    assert abs(wide - 0.9) < 3.0 * math.sqrt(0.9 * 0.1 / n_wide)


def test_law4_the_noise_and_the_points_go_through_one_transform(ctx):
    """Row A's noise maps are taken about the chirp's middle, as its pulse is.  Taken about the first sample instead
    (the same powers, the neighbouring cells' noise hanging together in other phases than the target's skirt has) the
    lone target counts 0.038 under the sums (ten sigma) where it is on them (-0.003): the mistake this count was first
    made with.  The sums are the CFAR's decision itself, which reads the field's phases from cell to cell: a count on
    another transform than the points' is told apart at once.  (By the first-order sums it was 0.015 under against
    0.019 over.)"""
    s, pfa = ctx["s"], T.row_a()["pfa"].value
    _, grid, stats, guard, train, as_map = IC.maps(s, pfa)[1]
    pts = as_map(IC.wall_paths(s, ctx["b"]["aside_m"]))[:1]
    sw = IC.sweep(grid, stats, guard, train, pts, {IC.TOGETHER: np.ones((1, 1), dtype=complex)}, [0.0], s.pd.value)
    w, n_fft, _, about = IC.noise(s, "A")
    got = []
    for middle in (about, None):
        q = IC.second_road(grid, stats, guard, train, pfa, (w, n_fft, 20, middle), pts, sw, IC.at_the_need(sw, 1, alone=True)[:1], s.pd.value, (9,))[0]["rows"][0]
        got.append(q["any_counted"] - q["any_closed"])
    assert got[0] == pytest.approx(0.0, abs=0.01) and got[1] == pytest.approx(-0.038, abs=0.01)


def test_law4_every_wall_distance_is_counted_on_both_rows(ctx):
    """The table by wall distance had the count on row B at 0.5 m only.  Now each entry is counted at the level its
    sums give: what the wall costs by the count is within 0.6 dB of the sums on both rows (row B within 3 sigma), and
    the figure for 0.3 m -- row A 1.6 dB less by the sums, 1.8 by the count -- is there on both roads."""
    e = ctx["aside"]
    for d_m, entry in e.items():
        for row in ("b", "a"):
            c = entry[row]["counted"]
            assert c is not None and c["trials"] > 2000, (d_m, row)
            assert abs(c["more_db"] - entry[row]["any_db"]) < 0.6, (d_m, row)
            if row == "b":                                                     # row B's count sits on its sums; row A's is 0.28 dB over them at 0.5 m and 0.32 at 0.3 m (this seed: the tool's are on them)
                assert abs(c["more_db"] - entry[row]["any_db"]) < max(3.0 * c["more_sigma_db"], 0.15), d_m
    near = e[0.3]
    assert near["b"]["counted"]["more_db"] - near["a"]["counted"]["more_db"] == pytest.approx(1.84, abs=0.9)
    assert near["b"]["any_db"] - near["a"]["any_db"] == pytest.approx(1.62, abs=0.05)
    assert e[ctx["b"]["aside_m"]]["a"]["counted"] == ctx["row"]["A"]["counted_more"][IC.TOGETHER]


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
    for c in IC.second_road(grid, stats, guard, train, pfa, IC.noise(s, "B"), pts, sw, IC.every_run(sw, len(pts)), s.pd.value):
        for q in c["rows"]:
            assert q["trials"] > 17000 and abs(q["any_counted"] - q["any_closed"]) < 0.008


def test_a_count_that_leaves_a_place_out_is_refused(ctx):
    """The places are taken in turn over the maps; with more places than there are turns some would have no trial."""
    s, pfa = ctx["s"], T.row_a()["pfa"].value
    _, grid, _, guard, train, _ = IC.maps(s, pfa)[0]
    w, n_fft, _, about = IC.noise(s, "B")
    along = [k / 16 - 0.5 for k in range(16)]
    cells = {(a, b): (0, 0) for a in along for b in along}
    with pytest.raises(ValueError, match="never counted"):
        IC.counted(grid, guard, train, pfa, (w, n_fft, 2, about), IC.wall_paths(s, ctx["b"]["aside_m"])[:1], along, cells, [("alone", 1, True, [10.0])], (9,))


# ----------------------------------------------------------------------------- other step counts
def test_the_steps_tool_gives_the_sections_own_figures_at_the_sections_steps(ctx):
    """``tools/in_cell_steps.py`` is where the conclusion page's ranges come from (the wall's cost at 256 and 1024
    places, at other wall distances).  At the section's own 4 steps a side it is the section, bit for bit, on both
    rows; and its way of taking the count's places as one -- each weighing the same -- is the section's pooled count
    while every place has as many trials."""
    import in_cell_steps as tool
    assert tool.along(len(ctx["row"]["B"]["along"])) == ctx["row"]["B"]["along"] and tool.along(int(IC.cfg("finer_steps"))) == IC.finer()
    got = tool.figures(ctx["b"]["aside_m"], len(ctx["row"]["B"]["along"]), count=True)
    assert [r["row"] for r in got] == list(IC.ROWS)
    for r in got:
        q = ctx["row"][r["row"]][IC.TOGETHER]
        assert (r["more_db"], r["alone_db"], r["never"], r["span_db"], r["straddle_db"]) == (q["any"]["more_db"], q["any"]["alone_db"], q["never"], q["span_db"], q["straddle_db"])
        c, m = r["counted"], ctx["row"][r["row"]]["counted_more"][IC.TOGETHER]
        assert c["inside"] and c["trials_a_place"][0] > 1000
        assert abs(c["more_db"] - r["more_db"]) < 2.0 * c["more_sigma_db"]       # another seed's count is on the sums (5.75 on 5.79, 6.03 on 6.15) ...
        assert abs(c["pd_at_the_sums_level"] - ctx["b"]["pd"]) < 0.003
        assert c["more_db"] == c["with_db"] - c["alone_db"]                      # the count's cost is against the count's own lone target, not the sums'
        assert c["more_db"] < m["more_db"] + 0.5 * m["more_sigma_db"]            # ... and the section's own seed is the high one of the two on both rows
    high = ctx["row"]["A"]["counted_more"][IC.TOGETHER]                         # row A's +6.43 +-0.09 in the section: its seed, the tool's two give 6.03 and 6.15
    assert high["more_db"] - got[1]["counted"]["more_db"] > 3.0 * math.hypot(high["more_sigma_db"], got[1]["counted"]["more_sigma_db"])
    lone = [r["alone_db"] - r["counted"]["alone_db"] for r in got]              # both rows' lone target counts on its sums (row A's counted 0.1-0.3 dB below them while they were the first-order form)
    assert abs(lone[0]) < 0.05 and abs(lone[1]) < 0.05
    other = tool.figures(ctx["b"]["aside_m"], len(ctx["row"]["B"]["along"]), count=True, tag=101)
    assert other[1]["more_db"] == got[1]["more_db"] and other[1]["counted"]["more_db"] != got[1]["counted"]["more_db"]   # the tag moves the count and nothing else
    assert abs(other[1]["counted"]["more_db"] - got[1]["counted"]["more_db"]) < 0.3 and high["more_db"] > other[1]["counted"]["more_db"] + 0.2
    far = tool.figures(1.5, 2)                                                  # another distance goes through to the paths, and without the count nothing is counted
    assert all(r["counted"] is None and r["places"] == 4 and abs(r["more_db"]) < 0.3 for r in far)
    assert "never at 1" in tool.line(got[1]) and "counted: the wall" in tool.line(got[1]) and "counted" not in tool.line(far[0])


def test_the_steps_tool_weighs_every_place_the_same():
    import in_cell_steps as tool
    got, sig = tool._equal({"trials": [10, 1000], "hits": [[10, 0], [5, 500]]})
    assert got == [0.5, 0.5] and sig[0] == 0.0 and sig[1] == pytest.approx(math.sqrt(0.25 / 10 + 0.25 / 1000) / 2)


# ----------------------------------------------------------------------------- says what it is
def test_the_section_says_what_has_one_road_and_what_was_not_done(ctx):
    text = "\n".join(IC.render(ctx["b"]))
    assert "row A (two roads" in text and "row B (two roads" in text and "these sums only" not in text
    assert "not done: row A's count is on this library's map of row A, not its report's" in text
    assert "row A's second road, the lone target" in text and "the same by the count (16 places)" in text
    assert "802.11bf" not in text


def test_the_section_is_example_04s_twelfth_and_the_scene_builds_the_same(ctx):
    whole = scene.build()
    assert "== 12. where in its cell the target lies" in scene.render(whole)
    assert whole["in_cell"]["rows"][0][IC.TOGETHER]["any"] == ctx["row"]["B"][IC.TOGETHER]["any"]
    assert whole["in_cell"] is ctx["b"]                                          # built once for the one set-up
    nine = "\n".join(multipath.render(whole["multipath"]))
    assert "every figure of this section has the target on a cell" in nine and "section 12" in nine


def test_nothing_of_sections_1_to_11_reads_this_module():
    import inspect
    import re

    from jcas60 import clutter, table
    for m in (body, multipath, clutter, RS, table):
        assert not re.search(r"\bin_cell\b", inspect.getsource(m)), m.__name__
