"""Milestone 2's third step, a plane near the target (example 04 section 9): what it concluded, held."""
from __future__ import annotations

import math

import numpy as np
import pytest

from jcas60 import body, config
from jcas60 import budget as B
from jcas60 import multipath as M
from jcas60 import sources as S
from jcas60 import table as T
from jcas60.physconst import C0, db, undb


@pytest.fixture(scope="module")
def ctx():
    s = config.setup()
    pfa = T.row_a()["pfa"]
    need = B.cfar_snr_required(s, pfa)
    return {"s": s, "pfa": pfa, "need": need, "b": M.build(s, T._Bench(s), pfa, need)}


def _near(s):
    """The layout of the second case (the wall too near for row B to tell the paths apart), as the build has it."""
    g = B.geometry(s, "monostatic")
    aside = float(M.cfg("near_aside_m"))
    lay = M.Layout(aside, aside, g.r_tx_m)
    return M.paths(g, s.velocity_mps.value, lay, M.wall(), *M.exponents()), M.turns()


# ----------------------------------------------------------------------------- how a plane reflects
def test_fresnel_on_the_permittivity_is_the_entrys_reflection_loss(ctx):
    """The entry gives the loss at six angles; the same formulas on its permittivity give it at any."""
    assert ctx["b"]["fresnel_against_entry_db"] < 0.006
    eps = M.permittivity("concrete")
    assert abs(M.fresnel(eps, "te", 0.0)) == pytest.approx(abs(M.fresnel(eps, "tm", 0.0)))                 # no polarisation at normal incidence
    assert abs(M.fresnel(eps, "te", 89.999)) == pytest.approx(1.0, abs=1e-3)                                # grazing: everything reflects
    tm = [abs(M.fresnel(eps, "tm", float(a))) for a in range(0, 90)]
    assert min(tm) < 0.02 and 60 < tm.index(min(tm)) < 70                                                   # the pseudo-Brewster angle
    assert M.mirror().once(30.0) == 1.0 and M.mirror().twice(30.0) == 1.0


def test_the_measured_surface_is_the_entrys_two_figures():
    m = M.measured()
    assert 2.0 * db(m.once(10.0)) == pytest.approx(S.num("tgad_cm.reflection_loss#first_order_mean_db", "dB").value)
    assert 2.0 * db(m.twice(70.0)) == pytest.approx(S.num("tgad_cm.reflection_loss#second_order_mean_db", "dB").value)   # not the square of one


# ----------------------------------------------------------------------------- the mirror
def test_the_image_is_the_targets_mirror_image():
    lay = M.Layout(1.5, 1.5, 5.0)
    assert lay.image_m == pytest.approx(math.hypot(5.0, 3.0)) and lay.further_m == pytest.approx((math.hypot(5.0, 3.0) - 5.0) / 2.0)
    assert lay.incidence_deg == pytest.approx(math.degrees(math.atan2(5.0, 3.0))) and lay.off_boresight_deg == pytest.approx(math.degrees(math.atan2(3.0, 5.0)))
    odd = M.Layout(1.0, 1.17, 5.0)                                                                          # radar and target at different distances from the plane
    radar, target, image = (0.0, 1.0), (odd.along_m, 1.17), (odd.along_m, -1.17)
    assert math.dist(radar, target) == pytest.approx(5.0) and odd.image_m == pytest.approx(math.dist(radar, image))
    to_target, to_image = (math.atan2(p[1] - radar[1], p[0]) for p in (target, image))
    assert odd.off_boresight_deg == pytest.approx(math.degrees(to_target - to_image))
    foot = radar[1] / (radar[1] + 1.17) * odd.along_m                                                       # where the reflected ray meets the plane
    assert odd.incidence_deg == pytest.approx(math.degrees(math.atan2(foot, radar[1])))


def test_the_three_paths(ctx):
    """Direct; one leg over the plane -- two paths of one length, in phase; both legs.  Each a point of the map."""
    s = ctx["s"]
    g, v = B.geometry(s, "monostatic"), s.velocity_mps.value
    lay, surf = M.Layout(1.5, 1.5, g.r_tx_m), M.wall()
    once, direct, twice = M.paths(g, v, lay, surf, *M.exponents())
    gamma, reach, a = surf.once(lay.incidence_deg), lay.slant_m / lay.image_m, math.cos(math.radians(lay.off_boresight_deg))
    assert direct.weight == 1.0 and direct.delay_s == g.delay_s and direct.path_rate_mps == pytest.approx(2.0 * v)
    assert once.weight == pytest.approx((2.0 * gamma * reach * a) ** 2) and twice.weight == pytest.approx((gamma * reach * a) ** 4)
    assert (once.delay_s - g.delay_s) * C0 / 2.0 == pytest.approx(lay.further_m) and twice.delay_s - g.delay_s == pytest.approx(2.0 * (once.delay_s - g.delay_s))
    assert once.path_rate_mps == pytest.approx(v * (1.0 + reach)) and twice.path_rate_mps == pytest.approx(2.0 * v * reach)     # the image recedes slower
    lv = ctx["b"]["cases"][0]["levels"]
    assert lv["once_db"] == pytest.approx(-3.27, abs=0.01) and lv["twice_db"] == pytest.approx(-18.59, abs=0.01) and lv["reflection_db"] == pytest.approx(-6.62, abs=0.01)
    turn = M.turns()
    assert turn.shape == (int(M.cfg("phase_steps")), 3) and (turn[:, M.DIRECT] == 1.0).all()
    assert abs(turn[:, [M.ONCE, M.TWICE]].mean(axis=0)).max() < 1e-12 and turn[:, M.TWICE] == pytest.approx(turn[:, M.ONCE] ** 2)   # phi evenly round the circle, and 2 phi


# ----------------------------------------------------------------------------- two roads
def test_law4_every_paths_cell_has_the_same_level_on_both_roads(ctx):
    for case in ctx["b"]["cases"]:
        mp = case["map"]
        for q in mp["points"]:
            assert abs(q["cell_sim_db"] - q["cell_closed_db"]) < 0.01
        st = mp["strongest"]
        assert abs(st["mean_sim_db"] - st["mean_closed_db"]) < 0.01
        for k in ("low_db", "high_db", "tenth_db"):
            assert abs(st["sim"][k] - st["closed"][k]) < 0.01
        assert mp["together_db"] <= mp["rounding_db"]                                                       # three paths in one frame: the single frames added


def test_law4_the_cfar_run_on_noise_agrees_with_the_closed_form(ctx):
    """The CA-CFAR run on noise maps with the three paths in, counted in the target's cell and in the image's."""
    for case in ctx["b"]["cases"]:
        assert [run["cell"] for run in case["counted"]] == ["target", "image"]
        for run in case["counted"]:
            assert run["trials"] > 10000
            for q in run["rows"]:
                sigma = math.sqrt(q["pd_closed"] * (1.0 - q["pd_closed"]) / run["trials"])
                assert abs(q["pd"] - q["pd_closed"]) < 3.0 * sigma + 0.002


def test_every_step_of_the_phase_is_a_field_of_its_own(ctx):
    """With the image in the cell or its training cells, cell and threshold move together as the phase turns: the
    probability is the decision's at every step's own field, averaged after.  Averaging the steps' numbers first and
    deciding once would ask 8.66 dB on row B where the steps ask 20.57, and 13.87 on row A where they ask 16.71 --
    what the wall costs is its fades, and they are in the steps."""
    s, pfa = ctx["s"], ctx["pfa"]
    placed, turn = _near(s)
    near = ctx["b"]["cases"][1]
    assert near["b"]["target"]["threshold_up_db"] < 0.01 < 4.0 < near["a"]["target"]["threshold_up_db"]
    for row, (grid, stats, guard, train), once in zip("ba", M._grids(s, pfa), (8.66, 13.87)):
        d = body.detection(grid, stats, guard, train, placed, turn, s.pd.value, at=M.DIRECT)
        assert d["need_db"] == pytest.approx(near[row]["target"]["need_db"], abs=1e-9)
        coords = d["_work"]["coords"]
        assert coords.shape == (turn.shape[0], 4)
        mean = coords.mean(axis=0, keepdims=True)
        assert B.cfar_pd_fields(mean, stats, undb(once - 0.05))[0] < s.pd.value < B.cfar_pd_fields(mean, stats, undb(once + 0.05))[0]
        assert d["need_db"] - once > 2.5


def test_the_one_phase_is_stepped_evenly_not_drawn(ctx):
    """One phase turns all three paths, so the closed form steps it evenly round the circle.  Drawn at random 2000
    times instead it is 0.007 off in Pd (0.7267 against 0.7195; the count says 0.7181)."""
    s, pfa = ctx["s"], ctx["pfa"]
    placed, _ = _near(s)
    gb, stb, guard_b, train_b = M._grids(s, pfa)[0]
    counted = ctx["b"]["cases"][1]["counted"][0]["rows"][0]
    drawn = np.exp(2j * np.pi * np.random.default_rng(int(M.cfg("seed"))).uniform(size=(2000, 1)) * np.array(M.ORDERS, dtype=float)[None, :])
    off = M._pd(body.detection(gb, stb, guard_b, train_b, placed, drawn, s.pd.value, at=M.DIRECT), stb, counted["snr_db"]) - counted["pd"]
    assert abs(counted["pd_closed"] - counted["pd"]) < 0.004 < off < 0.02


# ----------------------------------------------------------------------------- what the image does
def test_an_image_the_map_tells_apart_is_a_second_target(ctx):
    """The wall 1.5 m aside: the image is 4.9 cells further on row B and 11 on row A, 3.3 dB under the target, and
    detected like any target that strong; the target's own cell does not notice."""
    case = ctx["b"]["cases"][0]
    for row, cells in (("b", 4.87), ("a", 11.08)):
        d = case[row]
        assert d["apart"] and d["cells"][0] == pytest.approx(cells, abs=0.01)
        assert d["target"]["more_db"] < 0.15 and abs(d["target"]["swing"]["low_db"]) < 0.05
        assert d["image"]["more_db"] == pytest.approx(-d["image"]["mean_db"], abs=0.8) and 4.0 < d["image"]["more_db"] < 5.0
    snr = ctx["b"]["snr_db"]
    assert snr - case["b"]["image"]["need_db"] > 12.0                                                       # at 5 m the image is far over what it needs


def test_an_image_in_the_targets_cell_is_fading(ctx):
    """The wall 0.5 m aside: 0.58 cells on row B.  The cell is stronger in the mean and far weaker at some phases, and
    Pd 0.9 is set by those."""
    b = ctx["b"]["cases"][1]["b"]
    t = b["target"]
    assert b["cells"][0] == pytest.approx(0.58, abs=0.01)
    assert t["mean_db"] > 3.0 and t["swing"]["low_db"] < -20.0 and t["swing"]["tenth_db"] < -10.0
    assert t["more_db"] == pytest.approx(8.75, abs=0.05)
    assert ctx["b"]["cases"][1]["counted"][0]["rows"][0]["pd"] < 0.75                                       # at the one point's need: 0.72, not 0.9


def test_what_4_ghz_buys_near_a_wall(ctx):
    """Row A tells apart at 0.5 m what row B does not (1.32 cells): its target's cell swings a few dB only, but the
    image sits in its training cells and holds the threshold up; the image's own cell is detected sooner than a lone
    point would be."""
    a, b = (ctx["b"]["cases"][1][k] for k in ("a", "b"))
    assert a["cells"][0] == pytest.approx(1.32, abs=0.01) and a["target"]["swing"]["low_db"] > -5.0
    assert a["target"]["threshold_up_db"] > 4.0 and a["target"]["more_db"] == pytest.approx(4.68, abs=0.05)       # 4.46 by the first-order sums this went through before
    assert a["image"]["more_db"] == pytest.approx(-1.07, abs=0.05) and a["strongest"]["strongest_from_torso"] != (0, 0)   # -1.24 then
    assert b["target"]["more_db"] - a["target"]["more_db"] > 4.0
    closest = ctx["b"]["by_aside"][0]                                                                       # 0.3 m: row A is fading too
    assert closest["aside_m"] == 0.3 and closest["b"]["image"] is None and closest["b"]["target"]["more_db"] > 13.0 and closest["a"]["target"]["more_db"] > 11.0


def test_the_walls_distance(ctx):
    rows = ctx["b"]["by_aside"]
    assert [r["aside_m"] for r in rows] == [float(x) for x in M.cfg("asides_m")]
    assert [r["levels"]["once_db"] for r in rows] == sorted((r["levels"]["once_db"] for r in rows), reverse=True)        # nearer the wall: nearer grazing, stronger
    for r in rows:
        if r["b"]["cells"][0] > 2.0:
            assert r["b"]["target"]["more_db"] < 0.15
        if r["a"]["cells"][0] > 5.0:
            assert abs(r["a"]["target"]["more_db"]) < 0.01
    assert rows[-1]["b"]["image"]["more_db"] == pytest.approx(-rows[-1]["levels"]["once_db"], abs=2.1)


def test_the_image_is_seen_further_than_the_target(ctx):
    """The wall stays 1.5 m aside and the target walks away: the angle on the wall nears grazing, the reflection grows,
    and the two paths of one length add in phase -- past 8 m the image is the stronger of the two."""
    b = ctx["b"]
    rows = {round(r["range_m"], 1): r for r in b["by_range"]}
    assert rows[5.0]["levels"]["once_db"] < 0.0 < rows[8.0]["levels"]["once_db"] < rows[10.0]["levels"]["once_db"]
    at_reach = rows[round(b["reach_m"], 1)]
    assert at_reach["pd_target"] == pytest.approx(b["pd"], abs=0.02) and at_reach["pd_image"] > 0.99
    assert at_reach["levels"]["once_db"] == pytest.approx(2.81, abs=0.02) and at_reach["b"]["apart"]
    assert rows[16.0]["pd_image"] > rows[16.0]["pd_target"] + 0.3


def test_the_material_and_the_antenna(ctx):
    by = {r["label"]: r for r in ctx["b"]["by_surface"]}
    assert by["mirror"]["once_db"] > by["glass, TE"]["once_db"] > by["concrete, TE"]["once_db"] > by["plasterboard, TE"]["once_db"] > by["wood, TE"]["once_db"] > by["measured"]["once_db"]
    assert by["mirror"]["reflection_db"] == 0.0 and by["measured"]["twice_db"] - by["measured"]["once_db"] != pytest.approx(by["measured"]["once_db"], abs=1.0)
    cos, h, e = ctx["b"]["by_pattern"]
    assert cos["once_db"] == by["plasterboard, TE"]["once_db"] and cos["m"] == pytest.approx((2.0, 2.0))
    assert h["once_db"] < cos["once_db"] - 6.0 and e["once_db"] < cos["once_db"] - 1.0                       # the antenna counts for more than the material
    spread = by["glass, TE"]["once_db"] - by["wood, TE"]["once_db"]
    assert cos["once_db"] - h["once_db"] > spread


def test_the_floor(ctx):
    """Vertical polarisation is TM on the floor: at 5 m the ray meets concrete at its pseudo-Brewster angle and the
    image is gone; at the range the table detects to it is back, one cell from the target on row B."""
    fl = ctx["b"]["floor"]
    rows = {(round(r["range_m"], 1), r["polarisation"]): r for r in fl["rows"]}
    assert fl["radar_m"] == float(body.cfg("radar_height_m")) and fl["target_m"] == pytest.approx(1.17, abs=0.005)
    assert rows[(5.0, "tm")]["levels"]["reflection_db"] < -30.0 and rows[(5.0, "tm")]["b"]["target"]["more_db"] == pytest.approx(0.0, abs=0.01)
    assert rows[(5.0, "te")]["levels"]["once_db"] > 0.0
    reach = round(ctx["b"]["reach_m"], 1)
    tm, te = rows[(reach, "tm")], rows[(reach, "te")]
    assert tm["b"]["cells"][0] == pytest.approx(1.0, abs=0.02) and tm["levels"]["once_db"] == pytest.approx(-1.50, abs=0.02)
    assert tm["b"]["target"]["more_db"] == pytest.approx(1.13, abs=0.05) and tm["a"]["target"]["more_db"] == pytest.approx(0.69, abs=0.05)
    assert te["b"]["target"]["more_db"] > 4.0 and te["a"]["target"]["more_db"] > 3.0


def test_a_wall_facing_the_radar(ctx):
    """Its echo is the radar's own image's: one way over twice the distance.  Against the target that is an RCS of
    pi L^2 |reflection|^2 at the wall's range."""
    s, b = ctx["s"], ctx["b"]
    by = {r["label"]: r for r in b["facing"]}
    wall, mirror = by["plasterboard, TE"], by["mirror"]
    distance = float(M.cfg("facing_m"))
    assert mirror["as_rcs_dbsm"] == pytest.approx(db(math.pi * distance ** 2)) and wall["as_rcs_dbsm"] == pytest.approx(mirror["as_rcs_dbsm"] + wall["reflection_db"])
    radar_equation = wall["as_rcs_dbsm"] - s.rcs_dbsm.value + 4.0 * db(b["range_m"] / distance)             # the same thing by the radar equation, oxygen apart
    assert wall["over_target_db"] == pytest.approx(radar_equation, abs=0.05) and wall["over_target_db"] == pytest.approx(15.17, abs=0.01)
    assert mirror["over_target_db"] == pytest.approx(27.34, abs=0.01) and mirror["rise_closed_db"] < 0.02 and wall["rise_closed_db"] < 0.002
    assert wall["image_m"] == pytest.approx(2.0 * distance - b["range_m"]) and wall["image_snr_db"] < 0.0 < mirror["image_snr_db"]
    assert [f["label"] for f in M.facing_walls(s)] == ["plasterboard, TE", "mirror"] and M.facing_walls(s)[0]["level_dbm"] == wall["level_dbm"]


def test_section_9_says_what_has_one_road(ctx):
    text = "\n".join(M.render(ctx["b"]))
    assert text.startswith("== 9. ")
    for said in ("row A (4 GHz), closed only", "one road only: row A throughout", "row C is not done", "is not modelled", "the target on a cell", M.KEY):
        assert said.replace("row A (4 GHz)", "A (4 GHz)") in text
    assert "never" not in text                                                                              # no cell is out of reach once every step has its own training cells
