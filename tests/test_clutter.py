"""Milestone 2's fourth step, clutter that moves (example 04 section 10): what it concluded, held."""
from __future__ import annotations

import math

import numpy as np
import pytest

from jcas60 import body, config, multipath
from jcas60 import budget as B
from jcas60 import clutter as K
from jcas60 import fmcw_row as A
from jcas60 import sources as S
from jcas60 import table as T
from jcas60 import wavesim as W
from jcas60.physconst import C0, undb
from jcas60.vendor.fmcw_radar.processing import cfar as _cfar
from jcas60.vendor.fmcw_radar.processing import cfarstats as _cfarstats


@pytest.fixture(scope="module")
def ctx():
    s = config.setup()
    pfa = T.row_a()["pfa"]
    need = B.cfar_snr_required(s, pfa)
    bench = T._Bench(s)
    return {"s": s, "pfa": pfa, "need": need, "bench": bench, "b": K.build(s, bench, pfa, need)}


def _row_b(s, pfa):
    """Row B's window and blades for the fan of the choice, as the build has them."""
    g = B.geometry(s, "monostatic")
    rm, f, tgt, ex = K.room(g), K.fan(s), K.target(g, s.velocity_mps.value), multipath.exponents()
    grid, stats, guard, train = K._grids(s, pfa)[0]
    win = K.window(grid, guard, train, tgt, rm, f)
    return g, rm, f, tgt, ex, win, stats, K.Blades(win, g, rm, f, ex)


# ----------------------------------------------------------------------------- a path whose rate changes
def test_a_path_with_no_acceleration_is_the_path_it_was(ctx):
    """The acceleration is an added term: at zero the sums are the ones the earlier sections were made with."""
    s = ctx["s"]
    g, grid = B.geometry(s, "monostatic"), body.grid_ay(s)
    p = body.Placed("x", g.delay_s, g.path_rate(s.velocity_mps.value), 1.0)
    assert p.path_accel_mps2 == 0.0 and W.Path(0.0, 1e-8).path_accel_mps2 == 0.0
    m = grid.window.size
    t = np.arange(m) * grid.interval_s
    cells = body.where(grid, p)[1] + np.arange(-2, 3)
    d = (p.delay_s + p.path_rate_mps * t / C0) * grid.cells_per_s
    old = np.array([grid.pulse(d - c) for c in cells]) * np.exp(-2j * np.pi * p.path_rate_mps * t / grid.wavelength_m)[None, :]
    assert np.array_equal(body.slow_time(grid, p, cells), old)
    assert body.where(grid, p) == (m // 2 - p.path_rate_mps / grid.wavelength_m * m * grid.interval_s, (p.delay_s + p.path_rate_mps * (m - 1) / 2.0 * grid.interval_s / C0) * grid.cells_per_s)
    one = ctx["bench"].sim.frame([W.Path(0.0, p.delay_s, p.path_rate_mps)], W.Options(noise=False)).rd
    same = ctx["bench"].sim.frame([W.Path(0.0, p.delay_s, p.path_rate_mps, path_accel_mps2=0.0)], W.Options(noise=False)).rd
    assert np.array_equal(one, same)


def test_a_changing_rate_moves_the_point_to_its_mid_frame_row(ctx):
    """With an acceleration the point's place is the one it has in the middle of the frame, on either road."""
    s, sim = ctx["s"], ctx["bench"].sim
    g, grid = B.geometry(s, "monostatic"), body.grid_ay(s)
    m = grid.window.size
    t_mid = (m - 1) / 2.0 * grid.interval_s
    p = body.Placed("x", g.delay_s, 2.0 * 3.0, 1.0, 2.0 * 150.0)                       # 3 m/s at the first packet, 150 m/s^2
    row, cell = body.where(grid, p)
    v_mid = (p.path_rate_mps + p.path_accel_mps2 * t_mid) / 2.0
    assert m // 2 - row == pytest.approx(v_mid / (grid.wavelength_m / (2.0 * m * grid.interval_s)))
    rd = np.abs(sim.frame([W.Path(0.0, p.delay_s, p.path_rate_mps, path_accel_mps2=p.path_accel_mps2)], W.Options(noise=False)).rd) ** 2
    i, j = np.unravel_index(int(np.argmax(rd)), rd.shape)
    assert abs(i - row) <= 1.0 and abs((j + sim.lag_lo) / sim.osr - cell) <= 1.0
    steady = np.abs(sim.frame([W.Path(0.0, p.delay_s, 2.0 * v_mid)], W.Options(noise=False)).rd) ** 2
    assert 0.5 < rd.max() / steady.max() < 0.95                                         # 0.96 m/s over the frame is 2.5 rows: the cell is lower, and not by much


def test_every_packet_of_a_changing_path_is_the_steady_paths_packet_at_that_moment(ctx):
    """Packet k of a path with an acceleration is packet k of the constant-rate path that has, at that moment, its
    length and its rate: the delay, the carrier phase and the Doppler inside the packet all follow the change."""
    s, sim = ctx["s"], ctx["bench"].sim
    g = B.geometry(s, "monostatic")
    opt = W.Options(noise=False, keep_spectrum=True)
    rate, accel = 2.0 * 3.0, 2.0 * 2500.0                                               # fast enough for the Doppler inside a packet to tell
    whole = sim.frame([W.Path(0.0, g.delay_s, rate, path_accel_mps2=accel)], opt).spectrum
    scale = np.abs(whole).max()
    for k in (1, int(s.n_packets.value) // 2, int(s.n_packets.value) - 1):
        t_k = k * s.interval_s.value
        steady = sim.frame([W.Path(0.0, g.delay_s - accel * t_k ** 2 / (2.0 * C0), rate + accel * t_k)], opt).spectrum
        assert np.abs(whole[k] - steady[k]).max() < 1e-9 * scale, k
        frozen = sim.frame([W.Path(0.0, g.delay_s + accel * t_k ** 2 / (2.0 * C0), rate)], opt).spectrum       # the same length then, the first packet's rate
        assert np.abs(whole[k] - frozen[k]).max() > 1e-4 * scale, k                      # and that is not it: the rate inside the packet is the one it has then


def test_the_pulse_as_a_sum_is_the_pulse(ctx):
    """The quick sums use the pulse as the sum of cosines it is: the same numbers to rounding, on either row."""
    s = ctx["s"]
    tau = np.random.default_rng(0).uniform(-12.0, 12.0, 200)
    f, w = B.pulse_nodes(s.rolloff.value, s.range_window)
    assert np.abs((w[None, :] * np.cos(2.0 * np.pi * tau[:, None] * f[None, :])).sum(axis=1) - B.pulse(tau, s.rolloff.value, s.range_window)).max() < 1e-12
    assert B.pulse_nodes(s.rolloff.value, None) is None
    g = B.geometry(s, "monostatic")
    for grid, cells in ((body.grid_ay(s), np.arange(9) + 0.3), (body.grid_a(), np.arange(21) / 4.0 + 0.1)):
        pts = [body.Placed("x", g.delay_s + k * 2e-10, 8.0 - 3.0 * k, 1.0, 180.0 * (k - 1)) for k in range(3)]
        cells = cells + np.floor(body.where(grid, pts[0])[1]) - 4
        slow = np.array([body.slow_time(grid, p, cells) for p in pts])
        quick = body.slow_times(grid, [p.delay_s for p in pts], [body.moved(grid, p) for p in pts], cells)
        assert np.abs(slow).max() > 0.5 and np.abs(quick - slow).max() < 1e-11, grid.name


# ----------------------------------------------------------------------------- the fan
def test_the_fan_is_the_entries(ctx):
    f = ctx["b"]["fan"]
    assert f["radius_m"] == S.num("clutter.ceiling_fan_rpm_at_tip_limit#radius_m@span_in=52").value == pytest.approx(52 * 0.0254 / 2)
    assert f["tip_mps"] == S.num("clutter.ceiling_fan_tip_speed_doe#tip_speed_mps@tip_speed_fpm=2400").value == 12.2
    assert f["rpm"] == pytest.approx(f["rpm_entry"], rel=1e-3) and f["rpm_entry"] == 176.3     # the entry rounds 2400 ft/min to 12.2 m/s
    tips = [r["tip_mps"] for r in ctx["b"]["sensitivity"] if r["label"].startswith("tip")]
    assert tips == pytest.approx([16.3, 20.3], abs=0.05) and tips[1] == 20.3
    assert f["rcs_dbsm"] == ctx["s"].rcs_dbsm.value                                            # no source: the target's own, and said so
    assert f["far_field_m"] > 20 * f["slant_m"]                                                # a blade is in the near field: no flash


def test_a_blades_points_go_round(ctx):
    """The geometry: the slant range is the point's in three dimensions; rate and its change are its derivatives; the
    circle's path is the constant change's to second order."""
    s = ctx["s"]
    g, rm, f, tgt, ex, win, _, _ = _row_b(s, ctx["pfa"])
    grid = win.grid
    angle, rho = math.radians(40.0), f.radii
    xyz = np.stack([rm.along_m + rho * math.cos(angle), rho * math.sin(angle), np.full(rho.size, rm.fan_up_m)], axis=1)
    assert np.allclose(np.linalg.norm(xyz, axis=1), K.slant(rm, f, angle)[:, 0], rtol=1e-13)
    assert math.hypot(rm.along_m, rm.fan_up_m) == pytest.approx(rm.slant_m) and rho[-1] == f.radius_m and rho[0] == pytest.approx(f.root_fraction * f.radius_m)
    to_target = np.array([math.sqrt(rm.slant_m ** 2 - rm.target_up_m ** 2), 0.0, rm.target_up_m]) / rm.slant_m
    assert np.allclose(xyz @ to_target / np.linalg.norm(xyz, axis=1), rm.cos_off_boresight(rho * math.cos(angle), K.slant(rm, f, angle)[:, 0]), rtol=1e-13)
    placed = K.blade(grid, g, rm, f, angle, ex)
    m = grid.window.size
    t_mid, h = (m - 1) / 2.0 * grid.interval_s, 1e-5
    r = K.slant(rm, f, angle, [-h, 0.0, h])
    rate, accel = (r[:, 2] - r[:, 0]) / (2.0 * h), (r[:, 2] - 2.0 * r[:, 1] + r[:, 0]) / h ** 2
    assert np.allclose([p.path_rate_mps + p.path_accel_mps2 * t_mid for p in placed], 2.0 * rate, rtol=1e-6)
    assert np.allclose([p.path_accel_mps2 for p in placed], 2.0 * accel, rtol=1e-3)
    delays, moved = K.on_the_circle(grid, g, rm, f, angle)
    path = np.array([p.delay_s * C0 + body.moved(grid, p) for p in placed])
    assert np.abs(delays[:, None] * C0 + moved - path).max() < 2e-5                            # metres: a hundredth of a wavelength at the frame's ends
    r0 = K.slant(rm, f, angle)[:, 0]
    seen = (xyz @ to_target / r0) ** sum(ex)
    assert np.allclose([p.weight for p in placed], undb(f.over_target_db) / (f.blades * f.points) * (rm.slant_m / r0) ** 4 * seen, rtol=1e-12)      # its share, its range, the pattern
    assert sum(ex) == pytest.approx(4.0)                                                       # the element's cos, out and back
    assert all(p.weight < undb(f.over_target_db) / (f.blades * f.points) for p in K.blade(grid, g, rm, f, 0.0, ex)[1:])   # farther and further off boresight


def test_where_the_fan_lands(ctx):
    """It covers nearly the whole velocity axis at its range on either row, some fifteen range cells of row B and
    twice that of row A; a tip's velocity changes by four rows in a frame."""
    b, a = ctx["b"]["b"]["lands"], ctx["b"]["a"]["lands"]
    assert b["fastest_mps"] == pytest.approx(11.46, abs=0.01) and 0.9 < b["of_unambiguous"] < 0.95 and 0.9 < a["of_unambiguous"] < 0.95
    assert b["fastest_mps"] < ctx["b"]["fan"]["tip_mps"]                                       # the line of sight is not in the blades' plane
    assert (b["cells_near"], b["cells_far"]) == pytest.approx((-7.3, 7.27), abs=0.01) and (a["cells_near"], a["cells_far"]) == pytest.approx((-16.59, 16.52), abs=0.01)
    assert b["change_mps"] == pytest.approx(1.55, abs=0.01) and b["change_rows"] == pytest.approx(3.99, abs=0.01)
    fast = [r["b"]["lands"] for r in ctx["b"]["sensitivity"] if r["label"].startswith("tip")]
    assert all(q["of_unambiguous"] > 1.0 for q in fast)                                        # the other two limits fold


def test_blades_share_the_fans_echo_whatever_their_number(ctx):
    """Another number of blades on the hub is the same points at another share: nothing is made anew."""
    s = ctx["s"]
    g, rm, f, _, ex, win, _, blades = _row_b(s, ctx["pfa"])
    three = K.fan(s, blades=3)
    assert K.angles(three)[0] == [0, 20, 40] and len(K.angles(three)) == 20 and len(K.angles(f)) == 15 and len(K.angles(f, 3)) == 5
    fresh, shared = K.Blades(win, g, rm, three, ex).fan_at(K.angles(three)[1]), blades.with_blades(3).fan_at(K.angles(three)[1])     # the shared one asks first: nothing is made yet
    assert np.allclose(fresh[1], shared[1], rtol=1e-12, atol=0.0) and all(np.array_equal(x, y) for x, y in zip(fresh[2], shared[2]))
    with pytest.raises(ValueError):
        K.angles(K.fan(s, blades=7))


# ----------------------------------------------------------------------------- the cells' sums
def test_the_training_cells_are_the_cfars(ctx):
    """What :class:`body.Cells` gathers about a cell is what the CA-CFAR divides by: the mean of its powers is the
    CFAR's own threshold over its factor, the Doppler rows going round."""
    s = ctx["s"]
    _, _, _, _, _, win, stats, _ = _row_b(s, ctx["pfa"])
    guard, train = win.guard, win.train
    assert (guard, train) == (2, 8)
    cells = body.Cells(win.grid, stats, guard, train)
    rng = np.random.default_rng(1)
    field = rng.standard_normal((64, 90)) + 1j * rng.standard_normal((64, 90))
    power = np.abs(field) ** 2
    thr = _cfar.ca_cfar_2d(power, guard, train, 1e-4)[0] / _cfar.threshold_factor(416, 1e-4, 1)
    mask = _cfarstats.training_mask(guard, train)
    assert mask.sum() == 416 and cells.mask is not mask and np.array_equal(cells.mask, mask)
    for i, j in ((30, 40), (0, 40), (63, 25)):
        got = cells.patch(field, i, j, around=True)
        assert abs(got[0]) ** 2 == pytest.approx(power[i, j], rel=1e-12)
        assert np.mean(np.abs(got[1:]) ** 2) == pytest.approx(thr[i, j], rel=1e-11)
    assert np.mean(np.abs(cells.patch(field, 30, 40)[1:]) ** 2) == pytest.approx(body._ring(power, 30, 40, mask), rel=1e-11)
    with pytest.raises(ValueError):
        cells.patch(field, 0, 40)                                                           # not going round: its rows are not all there


def test_the_target_alone_is_the_tables(ctx):
    """With no fan the form gives what the table asks on row B and what the report asks on row A (12.03 dB; the
    first-order sums this section went through before asked 12.24)."""
    b = ctx["b"]
    assert b["b"]["alone"]["need_db"] == pytest.approx(b["need_table_db"], abs=0.005)
    assert b["a"]["alone"]["need_db"] == pytest.approx(A.get("cfar.snr_pd90_db"), abs=0.005)
    assert b["a"]["alone"]["need_db"] == pytest.approx(12.03, abs=0.01)
    s = ctx["s"]
    _, _, _, _, _, win, _, _ = _row_b(s, ctx["pfa"])
    assert np.unravel_index(int(np.argmax(np.abs(win.one))), win.one.shape) == (win.i0, win.j0) and 0.998 < win.unit < 1.0      # on its cell; it walks 0.15 cell in the frame


def test_every_draw_carries_its_cell_its_training_mean_and_the_forms_numbers(ctx):
    """``draws`` hands on, draw by draw, the target's cell, its training cells' mean and the decision's four numbers
    of the field they are powers of; with the fan weak enough they are the lone target's."""
    s = ctx["s"]
    _, _, f, _, _, win, stats, blades = _row_b(s, ctx["pfa"])
    d = K.draws(win, stats, blades, K.angles(f, 5), [-200.0, 0.0, 20.0], 0)
    n = len(K.angles(f, 5)) * int(K.cfg("phase_draws"))
    for o in (0.0, 20.0):
        cell, ring, coords = d["target"][o]
        assert cell.shape == ring.shape == (n,) and coords.shape == (n, 4)
        assert np.allclose(coords[:, 0], cell, rtol=0.05)                                   # row B: a cell's own direction is nearly the cell
    cell, ring, coords = d["target"][-200.0]
    lone = K.alone(win, stats, s.pd.value)
    assert K._pd(coords, stats, lone["need_db"]) == pytest.approx(s.pd.value, abs=1e-9) and np.ptp(cell) < 1e-9
    seen_cell, seen_ring, seen_coords = d["seen"]
    assert seen_cell.shape == seen_ring.shape == seen_coords.shape[:2] and seen_coords.shape[2] == 4 and seen_cell.shape[1] == f.blades * f.points
    assert "threshold_nodes" not in S.raw("jcas60.clutter")                                 # the old sums' count of threshold values went with them


# ----------------------------------------------------------------------------- two roads
def test_law4_every_points_cell_has_the_same_level_on_both_roads(ctx):
    """Closed form and waveform, the path with its acceleration in both: every point of the fan in its own cell, and
    the mean map."""
    mp = ctx["b"]["map"]
    assert len(mp["points"]) == 64 and mp["frames"] == 66
    assert max(abs(q["closed_db"] - q["sim_db"]) for q in mp["points"]) == mp["worst_db"] < 0.01
    assert mp["map_worst_db"] < 0.02 and mp["map_cells"] > 300 and mp["strongest"]["same_cell_on_the_waveform"]
    assert mp["strongest"]["mean_sim_db"] == pytest.approx(mp["strongest"]["mean_closed_db"], abs=0.01)
    assert mp["together_db"] == mp["rounding_db"]                                             # all points in one frame: single frames added


def test_what_going_round_does_to_a_point(ctx):
    """A point is spread over the rows its velocity crosses in the frame: half a decibel at most here; the circle is
    the constant change to a few hundredths of a decibel."""
    mp = ctx["b"]["map"]
    assert -0.6 < mp["turning_db"] < -0.4 and all(q["turning_db"] < 0.01 for q in mp["points"])
    worst = min(mp["points"], key=lambda q: q["turning_db"])
    assert worst["point"] == 15 and abs(worst["change_mps"]) > 1.0                             # a tip, its velocity changing by a metre a second and more
    slow = [q for q in mp["points"] if abs(q["change_mps"]) < 0.2]
    assert len(slow) >= 4 and all(q["turning_db"] > -0.03 for q in slow)                       # a point whose velocity hardly changes loses nothing
    assert 0.005 < mp["circle_db"] < 0.05
    assert -16.0 < mp["strongest"]["mean_closed_db"] < -15.0                                  # spread: the strongest cell is 15 dB under the target's


def test_law4_the_cfar_run_on_noise_agrees_with_the_closed_form(ctx):
    """The fan's own cells and the target's beside it: the CA-CFAR counted against the closed form, each within its
    sampling."""
    runs = ctx["b"]["b"]["counted"]
    alone, beside = [q for q in runs if not q["target"]], [q for q in runs if q["target"]]
    assert [q["offset_db"] for q in alone] == [0.0, 10.0] and [q["offset_db"] for q in beside] == [0.0, 0.0, 20.0] and all(q["trials"] == 2400 for q in runs)
    for q in alone:
        assert abs(q["share"] - q["share_closed"]) < 0.01, q
    for q in beside:
        assert abs(q["pd"] - q["pd_closed"]) < 3.0 * math.hypot(q["sigma"], q["sigma_closed"]), q
    assert abs(beside[0]["pd"] - beside[0]["pd_closed"]) < 0.01 and abs(beside[1]["pd"] - beside[1]["pd_closed"]) < 0.01
    assert beside[2]["sigma_closed"] > 5.0 * beside[0]["sigma_closed"]                        # a strong fan: the draws differ widely, the closed form's own sampling shows


# ----------------------------------------------------------------------------- what the fan does
def test_the_fan_is_taken_for_targets(ctx):
    """At the target's own RCS three in ten of its points' cells cross row B's threshold and every frame has some;
    row A, with 13 dB more SNR, sees it 10 dB weaker still."""
    b, a = ctx["b"]["b"], ctx["b"]["a"]
    sb, sa = {q["offset_db"]: q for q in b["seen"]}, {q["offset_db"]: q for q in a["seen"]}
    assert 0.27 < sb[0.0]["share"] < 0.33 and sb[-10.0]["share"] < 0.03
    assert all(q["any"] == 1.0 for q in b["counted"] if not q["target"])
    assert sb[0.0]["points_cell_db"] == pytest.approx(11.9, abs=0.2) and sb[0.0]["snr_db"] - sb[0.0]["points_cell_db"] > 17.0      # spread over the map
    assert a["snr_db"] - b["snr_db"] == pytest.approx(13.46, abs=0.01) and sa[-10.0]["share"] > 0.25 and sa[0.0]["share"] > sb[0.0]["share"]


def test_the_fan_hides_its_own_points(ctx):
    """Its points are in one another's training cells: past a point more RCS brings no more of them over."""
    for row, top in (("b", 0.62), ("a", 0.40)):
        s_ = {q["offset_db"]: q for q in ctx["b"][row]["seen"]}
        assert s_[20.0]["share"] - s_[10.0]["share"] < 0.04 and s_[20.0]["share"] < top
        assert s_[20.0]["points_cell_db"] - s_[20.0]["ring_db"] == pytest.approx(s_[0.0]["points_cell_db"] - s_[0.0]["ring_db"])


def test_the_target_beside_the_fan(ctx):
    """A fan of the target's RCS costs the target 0.15 dB on row B and less on row A; 10 dB more costs 1.8 / 1.2 dB;
    20 dB more and the target is not detected at Pd 0.9 at any SNR."""
    for row, cost, cost10 in (("b", 0.15, 1.82), ("a", 0.10, 1.18)):
        q = {x["offset_db"]: x for x in ctx["b"][row]["beside"]}
        assert q[0.0]["more_db"] == pytest.approx(cost, abs=0.02) and q[10.0]["more_db"] == pytest.approx(cost10, abs=0.1) and q[-10.0]["more_db"] < 0.03
        assert q[20.0]["need_db"] is None and q[20.0]["pd_here"] < 0.6 and all(q[o]["pd_here"] > 0.999 for o in (-10.0, 0.0, 10.0))
        assert q[-10.0]["ring_db"] < q[0.0]["ring_db"] < q[10.0]["ring_db"] < q[20.0]["ring_db"]
        assert q[0.0]["more_db"] > 0.95 * (q[0.0]["threshold_up_db"] - ctx["b"][row]["alone"]["threshold_up_db"])     # the threshold, and the cell's swing
        assert q[20.0]["cell"]["low_db"] < -10.0
    b = {x["offset_db"]: x for x in ctx["b"]["b"]["beside"]}
    assert b[10.0]["ring_db"] - b[0.0]["ring_db"] == pytest.approx(10.0, abs=0.01)             # row B: the training cells hold the fan and little else


def test_other_fans(ctx):
    """Blades, tip speed and the points on a blade change how the fan looks, not that it is seen; 16 points on a blade
    are as good as 32, 8 are not."""
    rows = {r["label"]: r for r in ctx["b"]["sensitivity"]}
    assert list(rows) == ["3 blades", "5 blades", "tip at 16.3 m/s", "tip at 20.3 m/s", "8 points on a blade", "16 points on a blade", "32 points on a blade"]
    for r in rows.values():
        assert r["b"]["beside"]["more_db"] < 0.3 and r["a"]["beside"]["more_db"] < 0.2 and r["b"]["seen"]["share"] > 0.2
    assert rows["3 blades"]["b"]["seen"]["share"] > rows["5 blades"]["b"]["seen"]["share"]      # fewer points share the same echo
    for row in "ba":
        s16, s32, s8 = (rows[f"{n} points on a blade"][row]["seen"]["share"] for n in (16, 32, 8))
        assert abs(s16 - s32) < 0.02 and s8 - s32 > 0.1


# ----------------------------------------------------------------------------- the curtain
def test_the_curtain_is_the_entrys_spectrum(ctx):
    cu = ctx["b"]["b"]["curtain"]
    cell = cu["velocity_cell_mps"]
    assert [q["wind_mps"] for q in cu["winds"]] == S.raw("clutter.windblown_velocity_rms#wind_mps")
    for q in cu["winds"]:
        assert q["beta_s_per_m"] == pytest.approx(q["beta_entry_s_per_m"], rel=1e-3)
        mph = q["wind_mps"] * S.num("clutter.windblown_icm#mph_per_mps").value
        assert undb(q["alpha_db"]) == pytest.approx(489.9 * mph ** -1.55 * cu["carrier_ghz"] ** -1.21, rel=1e-12)
        assert q["past_half_cell"] == pytest.approx(math.exp(-q["beta_s_per_m"] * cell / 2.0)) and q["past_target"] == pytest.approx(math.exp(-q["beta_s_per_m"] * cu["target_mps"]))
        assert q["rows"] == [0, 3, 5] and 0.0 > q["rows_db"][0] > -1.1 and q["rows_db"][0] > q["rows_db"][1] + 20.0 and q["rows_db"][1] > q["rows_db"][2] + 10.0
    shares = [q["swaying_share"] for q in cu["winds"]]
    assert shares == sorted(shares) and shares[0] == pytest.approx(0.258, abs=0.001) and shares[-1] == pytest.approx(0.925, abs=0.001)
    assert [round(q["past_half_cell"], 3) for q in cu["winds"]] == [0.019, 0.089, 0.177, 0.283]
    assert cu["winds"][-1]["rows_db"][2] < -45.0                                              # the target's row, at the entry's strongest wind


def test_the_curtains_rows_add_up(ctx):
    """Every row's share of the echo, over all rows, is the Doppler window's noise gain: nothing is lost on the way."""
    s = ctx["s"]
    grid = body.grid_ay(s)
    m = grid.window.size
    g = B.geometry(s, "monostatic")
    original = s.sim["ridge_doppler_bins"]
    total = 0.0
    try:
        for ridge in range(-1, m - 1, 1):                                                     # the middle entry of ``rows`` walks over every row
            s.sim["ridge_doppler_bins"] = ridge
            q = K.curtain(grid, s, K.target(g, 0.0))["winds"][2]
            total += undb(q["rows_db"][1])
    finally:
        s.sim["ridge_doppler_bins"] = original
    w = grid.window
    assert total == pytest.approx(m * float(np.sum(w ** 2)) / float(np.sum(w)) ** 2, rel=1e-3)


# ----------------------------------------------------------------------------- what is said
def test_section_10_says_what_has_no_source_and_what_has_one_road(ctx):
    text = "\n".join(K.render(ctx["b"]))
    assert text.startswith("== 10. clutter that moves")
    assert "its RCS has no source" in text and "no flash is modelled" in text
    assert "A (4 GHz), closed only" in text and "closed form only" in text
    assert "one road only: row A throughout" in text and "row C is not done" in text
    assert "measured outdoors on vegetation" in text
    assert "never" in text and "802.11bf" not in text


def test_the_choice_says_what_it_would_move():
    e = S.entry(K.KEY)
    assert e.source == "assumed" and "换了会动什么" in e.note and "没有任何出处" in e.note
