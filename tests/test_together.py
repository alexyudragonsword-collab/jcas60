"""The person, the wall and the fan in one scene (example 04 section 13): what it found, held."""
from __future__ import annotations

import math

import numpy as np
import pytest

from jcas60 import body, config, multipath, scene
from jcas60 import budget as B
from jcas60 import clutter as K
from jcas60 import in_cell as I
from jcas60 import sources as S
from jcas60 import table as T
from jcas60 import together as G
from jcas60.physconst import C0, undb


@pytest.fixture(scope="module")
def ctx():
    s = config.setup()
    pfa = T.row_a()["pfa"]
    b = G.build(s, pfa)                                            # the section alone (built once: the scene is handed this one)
    g = B.geometry(s, "monostatic")
    row = G.Row(s, g, body.grid_ay(s), B.cfar_statistics(s, pfa.value), int(s.sim["cfar_guard"]), int(s.sim["cfar_train"]))
    return {"s": s, "pfa": pfa, "g": g, "b": b, "row": row, "B": {e["label"]: e for e in b["b"]["rows"]}, "A": {e["label"]: e for e in b["a"]["rows"]},
            "counted": {e["label"]: e for e in b["b"]["counted"]}}


def _more(e: dict, who: str = G.PERSON):
    return e[who]["more_db"]


# ----------------------------------------------------------------------------- the parts are the sections' own
def test_a_points_two_images_are_section_9s_paths():
    """``multipath.paths`` is the direct path and :func:`multipath.images` of it; an image of a point of some weight
    is that weight times the image of the whole one, later by the same delay."""
    s = config.setup()
    g = B.geometry(s, "monostatic")
    lay, surface, (m_tx, m_rx) = multipath.Layout(0.5, 0.5, g.r_tx_m), multipath.wall(), multipath.exponents()
    once, direct, twice = multipath.paths(g, 2.0, lay, surface, m_tx, m_rx)
    assert (once, twice) == multipath.images(direct, lay, surface, m_tx, m_rx)
    part = body.Placed("knee", direct.delay_s + 1e-9, 0.5 * direct.path_rate_mps, 0.25)
    a, b = multipath.images(part, lay, surface, m_tx, m_rx, ("one", "both"))
    assert (a.name, b.name) == ("one", "both")
    assert a.weight == pytest.approx(0.25 * once.weight, rel=1e-12) and b.weight == pytest.approx(0.25 * twice.weight, rel=1e-12)
    assert a.delay_s - part.delay_s == pytest.approx(once.delay_s - direct.delay_s, rel=1e-9)
    assert a.path_rate_mps / part.path_rate_mps == pytest.approx(once.path_rate_mps / direct.path_rate_mps, rel=1e-12)


def test_the_person_alone_is_section_8s_figure_on_both_rows(ctx):
    """Same points, same phases, same cell: the first line of either table is section 8's cost of a person."""
    eight = {i["name"]: i for i in scene.build()["body"]["instants"]}[ctx["b"]["instant"]]
    for name, theirs in (("B", "detect_b"), ("A", "detect_a")):
        alone = ctx[name]["alone"][G.PERSON]
        assert alone["need_db"] == pytest.approx(eight[theirs]["need_db"], abs=1e-6), name
        assert alone["more_db"] == pytest.approx(eight[theirs]["more_db"], abs=1e-6), name
    assert _more(ctx["B"]["alone"]) == pytest.approx(5.52, abs=0.01) and _more(ctx["A"]["alone"]) == pytest.approx(5.74, abs=0.01)
    assert ctx["b"]["b"]["cell"] == [0, 0] and ctx["b"]["a"]["cell"] == [0, 0]


def test_one_point_beside_the_wall_is_section_9s_closed_form_at_the_torsos_speed(ctx):
    """The part whose cost is added: section 9's function on the three paths of a point moving as the torso does
    (its 100 steps of phi against this section's 2000)."""
    s, g, row = ctx["s"], ctx["g"], ctx["row"]
    surface, (m_tx, m_rx) = multipath.wall(), multipath.exponents()
    speed = body.gait()["speed_mps"]
    for d_m in G.walls():
        placed = multipath.paths(g, speed, multipath.Layout(d_m, d_m, g.r_tx_m), surface, m_tx, m_rx)
        nine = multipath.on_grid(row.grid, row.stats, row.win.guard, row.win.train, placed, multipath.turns(), s.pd.value)["target"]["more_db"]
        assert _more(ctx["B"][f"wall {d_m:g} m"], G.POINT) == pytest.approx(nine, abs=0.03), d_m
    assert _more(ctx["B"]["wall 0.5 m"], G.POINT) == pytest.approx(8.76, abs=0.02)        # section 9's 8.75 at the table's 2 m/s


def test_one_point_under_the_fan_is_section_10s_closed_form_at_the_torsos_speed(ctx):
    s, g, row = ctx["s"], ctx["g"], ctx["row"]
    rm, f, tgt = K.room(g), K.fan(s), K.target(g, body.gait()["speed_mps"])
    win = K.window(row.grid, row.win.guard, row.win.train, tgt, rm, f)
    d = K.draws(win, row.stats, K.Blades(win, g, rm, f, multipath.exponents()), K.angles(f), G.fans(), int(K.cfg("seed")))
    one = K.alone(win, row.stats, s.pd.value)
    for offset in G.fans():
        ten = K.beside(d, offset, row.stats, s.pd.value, one, one["need_db"])["more_db"]
        assert _more(ctx["B"][G.label(None, offset)], G.POINT) == pytest.approx(ten, abs=0.05), offset       # other draws of the fan's phases
    # at the torso's 1.1 m/s the fan costs a point less than at the table's 2 m/s (section 10: 0.15 and 1.83 dB)
    assert [_more(ctx["B"][G.label(None, o)], G.POINT) for o in G.fans()] == pytest.approx([0.09, 1.06], abs=0.02)


def test_the_scene_is_the_sum_of_its_parts_fields(ctx):
    """Before the detector the scene is linear: the person, its images and the fan add as fields, the fan as the root
    of its RCS."""
    row = ctx["row"]
    at = row.cell(G.PERSON)
    alone, wall, fan = row.field(at, G.PERSON), row.field(at, G.PERSON, 1.5), row.field(at, G.PERSON, None, 0.0)
    both = row.field(at, G.PERSON, 1.5, 10.0)
    assert np.allclose(both, wall + math.sqrt(undb(10.0)) * (fan - alone), rtol=0, atol=1e-12)
    assert alone.shape == (2000, 1 + 416) and np.abs(wall - alone).max() > 1e-3


def test_the_points_phis_differ_as_the_geometry_has_them(ctx):
    """How much longer the way over the wall is than the direct one, point by point, in wavelengths -- worked from
    the image's place (the radar and the point both ``d`` from the wall: the image 2d aside)."""
    row, g = ctx["row"], ctx["g"]
    lam = row.grid.wavelength_m
    slant = np.array([g.r_tx_m + (p.delay_s - g.delay_s) * C0 / 2.0 for p in row.placed])
    for d_m in G.walls():
        extra = np.sqrt(slant ** 2 + (2.0 * d_m) ** 2) - slant
        mine = G.offsets(g, row.placed, d_m, lam)
        assert np.allclose(mine, -2.0 * np.pi * (extra - extra[body.TORSO]) / lam, rtol=0, atol=1e-6)
        assert mine[body.TORSO] == 0.0
    deg = {e["wall_m"]: e["offsets_deg"] for e in ctx["b"]["b"]["phases"]}
    assert deg[0.5][0] == pytest.approx(45.0, abs=1.0) and deg[0.5][4] == pytest.approx(133.0, abs=1.0)        # head, swing toe
    assert abs(deg[1.5][4]) > 2 * 360                                                                         # far from the wall: as good as each its own


def test_no_fan_beside_a_wall_nearer_than_its_radius(ctx):
    assert G.walls() == [0.5, 0.75, 1.5] and G.walls(with_fan=True) == [0.75, 1.5] and 0.5 < G.fan_radius_m() < 0.75
    assert len(G.scenes()) == 10 and (0.5, 0.0) not in G.scenes()
    assert G.fan_radius_m() == K.fan(ctx["s"]).radius_m


# ----------------------------------------------------------------------------- what the section found
def test_mild_parts_add_to_within_a_dB(ctx):
    """One mild part beside the person: 0.2 to 0.6 dB over the sum; the nominal room (wall 1.5 m, fan -10 dBsm):
    0.57 dB over on row B, 0.31 dB on row A -- whose wall at 1.5 m is another cell's business altogether."""
    got = {(row, k): ctx[row][k] for row in ("B", "A") for k in ctx[row]}
    for (row, k), want in {("B", "wall 1.5 m"): (5.87, 0.23), ("B", "fan -10 dBsm"): (5.92, 0.31), ("B", "wall 1.5 m + fan -10 dBsm"): (6.31, 0.57),
                           ("B", "wall 0.75 m"): (6.44, 0.59), ("B", "wall 0.75 m + fan -10 dBsm"): (6.95, 1.01),
                           ("A", "wall 1.5 m"): (5.74, 0.00), ("A", "fan -10 dBsm"): (6.15, 0.31), ("A", "wall 1.5 m + fan -10 dBsm"): (6.15, 0.31),
                           ("A", "wall 0.75 m"): (6.88, 0.58), ("A", "wall 0.75 m + fan -10 dBsm"): (7.41, 1.02)}.items():
        e = got[(row, k)]
        assert _more(e) == pytest.approx(want[0], abs=0.02), (row, k)
        assert e["over_parts_db"] == pytest.approx(want[1], abs=0.02), (row, k)
        assert e["over_parts_sigma_db"] < 0.1 and e[G.PERSON]["need_sigma_db"] < 0.15, (row, k)
        assert e["over_parts_db"] > -0.01                                                     # never cheaper than the sum


def test_a_part_near_its_edge_does_not_add(ctx):
    """A fan of 0 dBsm costs one point about 1 dB and the person 15: the person's cell is 3 dB under the point's in
    the mean and 7 dB under in one draw of ten, and the fan in the training cells is the same fan.  Pd then stops
    short of 1 (0.92), so the need itself is open by about 1 dB of draws."""
    for row, more, ceiling in (("B", 15.2, 0.924), ("A", 16.1, 0.927)):
        e = ctx[row]["fan 0 dBsm"]
        assert _more(e, G.POINT) == pytest.approx(1.1, abs=0.1) and e["parts_db"] < 7.0
        assert _more(e) == pytest.approx(more, abs=0.1) and e["over_parts_db"] > 8.0
        assert 0.5 < e[G.PERSON]["need_sigma_db"] < 1.5
        assert e[G.PERSON]["ceiling"] == pytest.approx(ceiling, abs=0.002)
        assert e[G.PERSON]["cell_low_db"] < e[G.PERSON]["cell_db"] - 2.5
    # with the wall as well the ceiling comes down to Pd and the need means nothing any more
    e = ctx["B"]["wall 1.5 m + fan 0 dBsm"]
    assert e[G.PERSON]["ceiling"] == pytest.approx(0.908, abs=0.002) and e[G.PERSON]["need_sigma_db"] > 2.0
    for row in ("B", "A"):
        e = ctx[row]["wall 0.75 m + fan 0 dBsm"]
        assert _more(e) is None and e["over_parts_db"] is None and e["parts_db"] == pytest.approx({"B": 6.91, "A": 7.40}[row], abs=0.02)
        assert e[G.PERSON]["ceiling"] < 0.89


def test_the_wall_half_a_metre_aside_stops_the_person_short_of_pd(ctx):
    """The point's cost there is 8.76 dB (row B) and 4.65 dB (row A) and the sum 14.3 / 10.4 dB; the person's Pd stops
    at 0.89 / 0.84 in section 8's cell.  In the cell the wall makes the strongest it gets to 0.92 / 0.91: a need, but
    one the draws leave open by more than 1 dB."""
    for row, parts, ceiling, there in (("B", 14.28, 0.889, 0.916), ("A", 10.40, 0.836, 0.911)):
        e = ctx[row]["wall 0.5 m"]
        assert _more(e) is None and e["parts_db"] == pytest.approx(parts, abs=0.02)
        assert e[G.PERSON]["ceiling"] == pytest.approx(ceiling, abs=0.002) and e[G.PERSON]["ceiling_sigma"] < 0.01
        q = e["strongest"]
        assert not q["same"] and q["ceiling"] == pytest.approx(there, abs=0.002) and q["need_sigma_db"] > 1.0
    assert ctx["B"]["wall 1.5 m"]["strongest"]["same"] and ctx["A"]["wall 1.5 m"]["strongest"]["same"]


def test_how_the_phis_are_tied_matters_only_near_the_wall(ctx):
    for row, far in (("b", 0.2), ("a", 0.01)):
        by = {e["wall_m"]: e for e in ctx["b"][row]["phases"]}
        mores = [by[1.5][k]["more_db"] for k in G.PHASES]
        assert max(mores) - min(mores) < far, row
        mores = [by[0.75][k]["more_db"] for k in G.PHASES]
        assert max(mores) - min(mores) < 0.35, row
        assert by[0.5][G.GEOMETRY]["more_db"] is None and by[0.5][G.SAME]["more_db"] is not None, row
        assert by[0.5][G.SAME]["ceiling"] > by[0.5][G.GEOMETRY]["ceiling"] + 0.05, row


# ----------------------------------------------------------------------------- two roads (law 4)
def test_law4_row_b_counted_agrees_with_the_sums(ctx):
    """The CA-CFAR on noise maps with the whole scene put in, against the sums: Pd at every level within three sigmas
    (of the count and of the sums' draws together); the need the count reads within 0.3 dB wherever a sigma is
    worth less than that; and where the sums say Pd is never reached the count stays under it too."""
    pd = ctx["b"]["pd"]
    assert len(ctx["counted"]) == 1 + len(G.scenes())
    for label, e in ctx["counted"].items():
        assert e["trials"] == 2200
        assert max(abs(x) for x in e["sigmas"]) < 3.0, (label, e["sigmas"])
        if e["need_closed_db"] is None:
            assert max(e["counted"]) < pd and len(e["levels_db"]) == 3, label
        elif e["need_sigma_db"] < 0.3:
            assert abs(e["need_counted_db"] - e["need_closed_db"]) < 0.3, label
        else:
            assert label in ("the person, fan 0 dBsm", "the person, wall 1.5 m + fan 0 dBsm"), label
    tight = [e for e in ctx["counted"].values() if e["need_sigma_db"] is not None and e["need_sigma_db"] < 0.3]
    assert len(tight) == 7
    # far over the need Pd has stopped rising where the sums say so: 1 without the strong fan, 0.92 / 0.91 with it
    assert ctx["counted"]["the person, wall 1.5 m"]["counted"][-1] == 1.0
    assert ctx["counted"]["the person, fan 0 dBsm"]["counted"][-1] == pytest.approx(0.924, abs=0.02)


def test_the_count_is_made_of_the_same_parts_and_other_draws(ctx):
    """A short count (20 maps): the one point with nothing beside it is detected as the table's point is, and a scene
    with a strong fan is detected less often than the same scene without."""
    s, row = ctx["s"], ctx["row"]
    need = ctx["b"]["b"]["one_point_db"]
    runs = [{"who": G.POINT, "wall_m": None, "fan_db": None, "levels_db": [need]}, {"who": G.PERSON, "wall_m": 1.5, "fan_db": None, "levels_db": [need + 6.0]},
            {"who": G.PERSON, "wall_m": 1.5, "fan_db": 20.0, "levels_db": [need + 6.0]}]
    one, person, under = G.counted(s, ctx["pfa"].value, row, runs, maps=20)
    assert one["trials"] == 220 and one["pd"][0] == pytest.approx(0.9, abs=0.07)
    assert person["pd"][0] == pytest.approx(0.9, abs=0.07) and under["pd"][0] < person["pd"][0] - 0.2


# ----------------------------------------------------------------------------- the section in its place
# ----------------------------------------------------------------------------- the person anywhere in its cell
def _any(ctx, row: str) -> dict:
    return {e["label"]: e for e in ctx["b"][row]["anywhere"]["rows"]}


def test_anywhere_the_one_point_is_section_12s_on_both_rows(ctx):
    """The places are section 12's, and what one point needs over them -- alone, and beside the wall -- is what section
    12's own sums say (those at the table's speed and on their own phases: the wall's figure within 0.2 dB)."""
    s, pd = ctx["s"], ctx["s"].pd.value
    for key, (name, grid, stats, guard, train, as_map) in zip("ba", I.maps(s, ctx["pfa"].value)):
        a = ctx["b"][key]["anywhere"]
        assert a["along"] == I.slides() and a["places"] == len(I.slides()) ** 2
        for wall_m in (0.5, 0.75):
            ref = I.sweep(grid, stats, guard, train, as_map(I.wall_paths(s, wall_m)), {I.TOGETHER: I.turns()[I.TOGETHER]}, I.slides(), pd)[I.TOGETHER]
            assert a["straddle_db"] == pytest.approx(ref["straddle_db"], abs=0.02)
            assert _any(ctx, key)[f"wall {wall_m:g} m"][G.POINT]["more_db"] == pytest.approx(ref["any"]["more_db"], abs=0.2)
    assert ctx["b"]["b"]["anywhere"]["straddle_db"] == pytest.approx(1.60, abs=0.03) and ctx["b"]["a"]["anywhere"]["straddle_db"] == pytest.approx(0.72, abs=0.03)


def test_anywhere_a_slide_of_a_whole_cell_changes_nothing(ctx):
    """The grid slid by one Doppler row and one CFAR cell is the grid: the cells read are the next ones, the figures the same."""
    s, base, pd = ctx["s"], ctx["row"], ctx["s"].pd.value
    slid = G.Row(s, ctx["g"], base.grid, base.stats, int(s.sim["cfar_guard"]), int(s.sim["cfar_train"]), (1.0, float(base.grid.pad)), base.win.unit)
    for who in (G.POINT, G.PERSON):
        assert tuple(np.subtract(slid.cell(who), base.cell(who))) == (1, 1)
        a, b = (r.read(r.field(r.cell(who), who, min(G.walls())), pd) for r in (base, slid))
        assert b["ceiling"] == pytest.approx(a["ceiling"], abs=1e-9) and b["cell_db"] == pytest.approx(a["cell_db"], abs=1e-9)


def test_anywhere_every_place_has_draws_of_its_own(ctx):
    """The places taken as one are 16 x 500 draws that share nothing: parts of the 2000 on-cell draws tie the places
    together (and put the sums 0.007 of Pd from the count)."""
    n = int(G.cfg("draws_a_place"))
    a, b = G.drawn_anew(n, 8, 0), G.drawn_anew(n, 8, 1)
    assert a["points"].shape == (n, 8) and a["phi"].shape == (n, 1)
    assert not np.allclose(a["points"], b["points"]) and not np.allclose(a["phi"], b["phi"])
    assert not np.allclose(a["points"], body.phases(8)[:n])
    assert np.sort(np.angle(a["phi"][:, 0]) % (2 * np.pi)) == pytest.approx((np.arange(n) + 0.5) / n * 2 * np.pi)       # phi: once round, evenly
    assert ctx["b"]["b"]["anywhere"]["draws_a_place"] == n


def test_anywhere_the_person_alone_costs_a_little_more_than_on_a_cell(ctx):
    """Against the one point taken the same way: +5.73 dB on row B (on a cell +5.52), +6.51 on row A (+5.74).  The point
    loses 1.60 / 0.72 dB off its cell; the person loses more (expected: less)."""
    for row, on, off in (("b", "B", 5.73), ("a", "A", 6.51)):
        e = _any(ctx, row)["alone"]
        assert e[G.PERSON]["more_db"] == pytest.approx(off, abs=0.15) and e[G.PERSON]["need_sigma_db"] < 0.1
        assert e[G.PERSON]["more_db"] > _more(ctx[on]["alone"]) and e[G.PERSON]["never"] == 0
        assert e[G.POINT]["more_db"] == pytest.approx(0.0, abs=1e-9) and e["over_parts_db"] == pytest.approx(0.0, abs=1e-9)


def test_anywhere_the_far_walls_add_and_the_near_one_does_not(ctx):
    """Wall 1.5 m: the person and the wall's cost for a point add to +0.40 / 0.00 dB.  0.75 m: -0.08 +-0.09 on row B,
    +1.51 on row A.  0.5 m: row B's Pd over the places stops at 0.909 +-0.003 -- over 0.9 by a hair, at more than 15 dB
    over the point -- and at 6 of the 16 places never gets there; row A never at any place (0.752)."""
    b, a = _any(ctx, "b"), _any(ctx, "a")
    assert b["wall 1.5 m"]["over_parts_db"] == pytest.approx(0.40, abs=0.08) and a["wall 1.5 m"]["over_parts_db"] == pytest.approx(0.0, abs=0.02)
    assert abs(b["wall 0.75 m"]["over_parts_db"]) < 0.4 and a["wall 0.75 m"]["over_parts_db"] == pytest.approx(1.51, abs=0.25)
    near = b["wall 0.5 m"][G.PERSON]
    assert near["ceiling"] == pytest.approx(0.909, abs=0.008) and near["ceiling_sigma"] < 0.005
    assert near["more_db"] is None or near["more_db"] > 15.0
    assert 3 <= near["never"] <= 10 and near["ceiling_span"][0] < 0.9 < near["ceiling_span"][1]
    assert b["wall 0.5 m"]["parts_db"] == pytest.approx(11.5, abs=0.4)
    far = a["wall 0.5 m"][G.PERSON]
    assert far["more_db"] is None and far["never"] == 16 and far["ceiling"] == pytest.approx(0.752, abs=0.02) and far["ceiling_span"][1] < 0.9
    assert a["wall 0.5 m"]["parts_db"] is not None and a["wall 0.5 m"]["over_parts_db"] is None


def test_law4_anywhere_row_b_counted_at_every_place_agrees_with_the_sums(ctx):
    """The second road of the person anywhere in its cell: the CA-CFAR on noise maps with the scene put in off the
    cells, place by place, the counts added -- every Pd within three sigmas of the sums, and where Pd is not against
    its ceiling the SNR read off the count within 0.5 dB and three sigmas."""
    a = ctx["b"]["b"]["anywhere"]
    c = {e["label"]: e for e in a["counted"]}
    assert len(c) == 1 + len(a["rows"]) and all(e["trials"] == a["places"] * int(G.cfg("count_maps_a_place")) * 11 for e in c.values())
    for e in c.values():
        assert max(abs(x) for x in e["sigmas"]) < 3.0, e["label"]
    for label in (G.POINT, f"{G.PERSON}, alone", f"{G.PERSON}, wall 1.5 m", f"{G.PERSON}, wall 0.75 m"):
        e = c[label]
        assert abs(e["need_counted_db"] - e["need_closed_db"]) < min(0.5, 3.0 * e["need_sigma_db"]), label
    assert c[G.POINT]["need_closed_db"] == pytest.approx(a["one_point_db"], abs=1e-9)
    assert ctx["b"]["a"]["anywhere"].get("counted") is None                              # row A: closed only


def test_the_section_says_what_has_one_road_and_what_was_not_done(ctx):
    text = "\n".join(G.render(ctx["b"]))
    assert "row A (4 GHz), closed only" in text and "row B, the second road" in text
    assert "not done: the fan's own images in the wall; row A on a second road" in text
    assert "-- the person anywhere in its cell: the grid slid over 16 places" in text and "the person off its cell under the fan" in text
    assert "row B, the second road: the CA-CFAR on noise maps at every place" in text
    assert "neither road's need decides anything (the person, fan 0 dBsm; the person, wall 1.5 m + fan 0 dBsm)" in text
    assert "802.11bf" not in text


def test_the_section_is_example_04s_thirteenth_and_the_scene_builds_the_same(ctx):
    whole = scene.build()
    assert "== 13. the person, the wall and the fan in one scene" in scene.render(whole)
    assert whole["together"] is ctx["b"]                                         # built once for the one set-up


def test_nothing_of_sections_1_to_12_reads_this_module_or_its_choice():
    import inspect
    import re

    from jcas60 import in_cell, row_a_scene
    for m in (body, multipath, K, row_a_scene, in_cell, T):
        src = inspect.getsource(m)
        assert G.KEY not in src and not re.search(r"import together|\btogether\.\w+\(", src), m.__name__
    assert "换了会动什么：只动示例 04 §13" in S.local()[G.KEY].note
