"""A wall beside the target, the floor under it, a wall behind it (milestone 2, step 3; example 04 section 9).

The table's target is alone in free space.  Here a smooth plane is put near
it, and the question is what the table's maps make of the mirror image: a
second target that is not there, and -- when the plane is too near for the
map to tell the two apart -- a cell that fades as the paths turn against
one another.

The plane is a mirror (:class:`Layout`): the target's image lies behind it,
and there are three paths, each a point as far as the map goes --

* direct;
* over the plane on one leg: two paths of the same length (out direct and
  back over the plane, and the other way round), so they add in phase;
* over the plane on both legs.

How strong the plane reflects is Fresnel's coefficient on the entry's
permittivity (``itu_p2040.permittivity_60ghz``, the entry's own formulas;
at the entry's six angles it is ``itu_p2040.reflection_loss_60ghz``), with a
measured figure beside it (``tgad_cm.reflection_loss``).  The mirror itself,
the polarisation, the target scattering toward the plane as it does toward
the radar, and the antenna's pattern off boresight are this library's
choices (``jcas60.multipath``).  Nothing here changes a number of the table.

The three paths' lengths differ by multiples of one difference, so their
carrier phases are 0, phi and 2 phi; phi turns once as the target moves a
few centimetres and is taken as any.

Two roads (law 4), as for the person of step 2 and with its sums
(:mod:`jcas60.body`): the level of every path's cell -- closed form against
the waveform; detection of the target's cell and of the image's -- closed
form against the CA-CFAR run on noise maps.  Row A has the closed form
only (its report on a list of targets is step 5); row C is not done here.
"""
from __future__ import annotations

import cmath
import math
from dataclasses import dataclass

import numpy as np

from . import arrays
from . import body
from . import budget as B
from . import regulatory as R
from . import sources as S
from .physconst import C0, db, undb
from .sources import Num

KEY = "jcas60.multipath"
EPS = "itu_p2040.permittivity_60ghz"
LOSS = "itu_p2040.reflection_loss_60ghz"
DIRECT = body.TORSO                     # the direct path sits where body's sums have the point the others are counted from
ONCE, TWICE = 0, 2
NAMES = ("over the wall on one leg", "direct", "over the wall on both legs")
ORDERS = (1, 0, 2)                      # each path's carrier phase, in units of the one that turns


def cfg(name: str):
    return S.raw(f"{KEY}#{name}")


# ----------------------------------------------------------------------------- how a plane reflects
def permittivity(material: str) -> complex:
    """The entry's complex relative permittivity at 60 GHz, eps' - j eps''."""
    return complex(S.num(f"{EPS}#eps_real@material={material}").value, -S.num(f"{EPS}#eps_imag@material={material}").value)


def fresnel(eps: complex, polarisation: str, incidence_deg: float) -> complex:
    """The field reflection coefficient of a smooth half space seen from air (``itu_p2040.material_properties``'s
    ``r_te`` and ``r_tm``); the angle is from the normal."""
    c, s2 = math.cos(math.radians(incidence_deg)), math.sin(math.radians(incidence_deg)) ** 2
    q = cmath.sqrt(eps - s2)
    if polarisation == "te":
        return (c - q) / (c + q)
    if polarisation == "tm":
        return (eps * c - q) / (eps * c + q)
    raise ValueError(polarisation)


@dataclass(frozen=True)
class Surface:
    """A plane's reflection: a material of the entry under one polarisation, the perfect mirror, or a measured loss
    used at every angle (then ``twice`` is the measured loss of two reflections, not the square of one)."""
    label: str
    material: str | None = None
    polarisation: str | None = None
    once_ref: str | None = None
    twice_ref: str | None = None

    def once(self, incidence_deg: float) -> float:
        """|field| after one reflection."""
        if self.once_ref is not None:
            return math.sqrt(undb(S.num(self.once_ref, "dB").value))
        if self.material == cfg("mirror"):
            return 1.0
        return abs(fresnel(permittivity(self.material), self.polarisation, incidence_deg))

    def twice(self, incidence_deg: float) -> float:
        """|field| after two reflections at that angle."""
        if self.twice_ref is not None:
            return math.sqrt(undb(S.num(self.twice_ref, "dB").value))
        return self.once(incidence_deg) ** 2


def wall(material: str | None = None, polarisation: str | None = None) -> Surface:
    w = cfg("wall")
    material, polarisation = material or str(w["material"]), polarisation or str(w["polarisation"])
    return Surface(f"{material}, {polarisation.upper()}", material, polarisation)


def measured() -> Surface:
    m = cfg("measured")
    return Surface("measured", once_ref=str(m["once"]), twice_ref=str(m["twice"]))


def mirror() -> Surface:
    """|reflection| = 1: the bound, not a material."""
    return Surface(str(cfg("mirror")), str(cfg("mirror")))


def against_the_entry() -> float:
    """The largest difference [dB] between :func:`fresnel` and ``itu_p2040.reflection_loss_60ghz`` over the entry's
    angles, both polarisations, the materials this module uses."""
    names = sorted({str(cfg("wall")["material"]), *map(str, cfg("materials")), *map(str, cfg("floor")["materials"])})
    worst = 0.0
    for name in names:
        for pol in ("te", "tm"):
            for deg, level in zip(S.raw(f"{LOSS}#incidence_deg"), S.raw(f"{LOSS}#{name}_{pol}_db")):
                worst = max(worst, abs(2.0 * db(abs(fresnel(permittivity(name), pol, float(deg)))) - float(level)))
    return worst


# ----------------------------------------------------------------------------- the mirror
@dataclass(frozen=True)
class Layout:
    """Radar and target before a plane: how far each is from it, and how far apart they are."""
    radar_m: float
    target_m: float
    slant_m: float

    @property
    def along_m(self) -> float:
        return math.sqrt(self.slant_m ** 2 - (self.target_m - self.radar_m) ** 2)

    @property
    def image_m(self) -> float:
        """Radar to the target's image."""
        return math.hypot(self.along_m, self.radar_m + self.target_m)

    @property
    def incidence_deg(self) -> float:
        """Of the reflected ray on the plane, from its normal."""
        return math.degrees(math.atan2(self.along_m, self.radar_m + self.target_m))

    @property
    def off_boresight_deg(self) -> float:
        """The image's direction from the target's, which is where the antenna looks."""
        return math.degrees(math.atan2(self.target_m - self.radar_m, self.along_m) + math.atan2(self.radar_m + self.target_m, self.along_m))

    @property
    def further_m(self) -> float:
        """How much further than the target the one-leg path reads on the range axis (the both-legs path: twice)."""
        return (self.image_m - self.slant_m) / 2.0


def exponents(plane: str | None = None) -> tuple:
    """(transmit, receive) m of the power pattern cos^m off boresight: the array's element as the table's rows have it
    (``pattern_hpbw_deg``: arraytx's cos), or a plane of ``jcas60.array_pattern`` (the datasheet's half-power widths)."""
    if plane is None:
        m = arrays.pattern_exponent(float(cfg("pattern_hpbw_deg")))
        return m, m
    cases = {str(c["name"]): str(c["hpbw"]) for c in S.raw(arrays.PATTERN + "#cases")}
    pair = next(p for p in S.raw(arrays.PATTERN + "#planes") if str(p[0]).startswith(plane))
    return tuple(arrays.pattern_exponent(arrays._hpbw(cases[str(name)])[1]) for name in pair)


def images(p: body.Placed, lay: Layout, surface: Surface, m_tx: float, m_rx: float, names: tuple = (NAMES[ONCE], NAMES[TWICE])) -> tuple:
    """A point's two images in the plane -- over it on one leg, over it on both -- as :class:`body.Placed` points.  The
    point moves along the plane (its direct path lengthens at ``p.path_rate_mps``); the antenna looks at the point, and
    the image is seen through the pattern that far off boresight (one leg of the one-leg paths, both of the other)."""
    reach = lay.slant_m / lay.image_m
    a_tx, a_rx = (math.cos(math.radians(lay.off_boresight_deg)) ** (m / 2.0) for m in (m_tx, m_rx))
    extra, rate = (lay.image_m - lay.slant_m) / C0, p.path_rate_mps
    return (body.Placed(names[0], p.delay_s + extra, rate * (1.0 + reach) / 2.0, p.weight * (surface.once(lay.incidence_deg) * reach * (a_tx + a_rx)) ** 2),
            body.Placed(names[1], p.delay_s + 2.0 * extra, rate * reach, p.weight * (surface.twice(lay.incidence_deg) * reach ** 2 * a_tx * a_rx) ** 2))


def paths(g: B.Geometry, speed_mps: float, lay: Layout, surface: Surface, m_tx: float, m_rx: float) -> list:
    """The three paths as :class:`body.Placed` points, the direct one at :data:`DIRECT` with weight 1.  The target
    moves along the plane, receding at ``speed_mps`` on the direct path (:func:`images`)."""
    direct = body.Placed(NAMES[DIRECT], g.delay_s, g.path_rate(speed_mps), 1.0)
    once, twice = images(direct, lay, surface, m_tx, m_rx)
    return [once, direct, twice]


def turns() -> np.ndarray:
    """(steps, paths): the paths' carrier phases over where the target may be -- one phase, in even steps round the
    circle (in an order that puts unlike ones first), taken 1, 0 and 2 times."""
    n = int(cfg("phase_steps"))
    phi = np.random.default_rng(int(cfg("seed"))).permutation((np.arange(n) + 0.5) / n)
    return np.exp(2j * np.pi * phi[:, None] * np.array(ORDERS, dtype=float)[None, :])


def levels(lay: Layout, placed: list, surface: Surface) -> dict:
    return {"further_m": lay.further_m, "incidence_deg": lay.incidence_deg, "off_boresight_deg": lay.off_boresight_deg, "reflection_db": 2.0 * db(surface.once(lay.incidence_deg)),
            "once_db": db(placed[ONCE].weight), "twice_db": db(placed[TWICE].weight)}


# ----------------------------------------------------------------------------- detection, closed form
def _public(d: dict | None) -> dict | None:
    return None if d is None else {k: v for k, v in d.items() if not k.startswith("_")}


def _pd(d: dict, stats: dict, snr_db: float) -> float:
    """The cell of ``d`` detected at that table SNR (closed form, as :func:`body.detection` has it)."""
    return float(B.cfar_pd_fields(d["_work"]["coords"], stats, undb(snr_db)).mean())


def on_grid(grid: body.Grid, stats: dict, guard: int, train: int, placed: list, turn: np.ndarray, pd: float, image: bool = True, strongest: bool = False) -> dict:
    """One row's closed form for one layout: where the image's paths read from the target, the target's own cell under
    the row's CA-CFAR (:func:`body.detection` at the direct path), the one-leg image's cell likewise when it is
    another cell, and (asked for) the cell that is strongest in the mean, as step 2 has it."""
    off = body._offsets(grid, placed)
    out = {"rows": [-off[n][0] for n in (ONCE, TWICE)], "cells": [off[n][1] / grid.pad for n in (ONCE, TWICE)], "image": None, "strongest": None,
           "target": body.detection(grid, stats, guard, train, placed, turn, pd, at=DIRECT)}
    out["apart"] = tuple(int(round(x)) for x in off[ONCE]) != (0, 0)
    if image and out["apart"]:
        out["image"] = body.detection(grid, stats, guard, train, placed, turn, pd, at=ONCE)
    if strongest:
        out["strongest"] = body.detection(grid, stats, guard, train, placed, turn, pd)
    return out


def _grids(s, pfa: Num) -> tuple:
    st_a, guard_a, train_a = body.cfar_a(pfa.value)
    return ((body.grid_ay(s), B.cfar_statistics(s, pfa.value), int(s.sim["cfar_guard"]), int(s.sim["cfar_train"])), (body.grid_a(), st_a, guard_a, train_a))


def _row(d: dict) -> dict:
    return {"rows": d["rows"], "cells": d["cells"], "apart": d["apart"], **{k: _public(d[k]) for k in ("target", "image", "strongest")}}


# ----------------------------------------------------------------------------- one layout on both roads (row B)
def both_roads(s, bench, pfa: Num, g: B.Geometry, placed: list, turn: np.ndarray, d: dict) -> dict:
    """Row B's second road for one layout: every path's cell on the simulator's map (:func:`body.on_map`), and the
    CA-CFAR run on noise maps with the three paths put in at phases 1, 0 and 2 times one drawn phase
    (:func:`body.counted`), counted in the target's cell and in the image's."""
    st = B.cfar_statistics(s, pfa.value)
    out = {"map": body.on_map(s, bench.sim, g, placed, turn), "counted": []}
    for what, det in (("target", d["target"]), ("image", d["image"])):
        if det is None:
            continue
        snrs = [x for x in (det["need_one_db"], det["need_db"]) if x is not None]
        run = body.counted(s, pfa.value, placed, det, snrs, orders=ORDERS)
        for q in run["rows"]:
            q["pd_closed"] = _pd(det, st, q["snr_db"])
        out["counted"].append({"cell": what, **run})
    return out


# ----------------------------------------------------------------------------- a wall facing the radar
def facing(s, link: B.Link, eirp: Num, surface: Surface, distance_m: float) -> dict:
    """A smooth wall square to the line of sight, ``distance_m`` out (behind the target).  Its echo is the radar's own
    image's: one way over twice the distance, times the reflection at normal incidence -- against the target, the
    wall is as a target of pi L^2 |Gamma|^2 at its own distance.  What the shared LO's phase noise leaves of it on the
    floor (closed form); and the target's image behind it -- over the wall on both legs, at 2 L - R, coming nearer."""
    reflection = 2.0 * db(surface.once(0.0))
    level = eirp.value + s.fe.rx_gain_dbi.value - B.one_way_loss_db(s.wavelength_m, 2.0 * distance_m) - s.oxygen_db_per_km.value * 2.0 * distance_m / 1e3 + reflection
    delay = B.geometry(s, "monostatic", distance_m).delay_s
    residue = B.pn_residual_shared(s, delay)
    r = B.geometry(s, "monostatic").r_tx_m
    behind = 2.0 * distance_m - r
    image = 2.0 * db(surface.twice(0.0)) + 4.0 * db(r / behind)
    return {"label": surface.label, "distance_m": distance_m, "delay_s": delay, "reflection_db": reflection, "level_dbm": level, "over_target_db": level - link.p_rx_dbm.value,
            "as_rcs_dbsm": db(math.pi * distance_m ** 2) + reflection, "residual_dbc": db(residue), "rise_closed_db": B.floor_rise_db(level + db(residue), link.noise_chip_dbm.value),
            "image_m": behind, "image_db": image, "image_snr_db": link.snr_cell_db.value + image}


def facing_walls(s, distance_m: float | None = None) -> list:
    """The facing wall of the choice, and the perfect mirror as the bound (example 01 section 10 reads these two)."""
    eirp = R.readings(s)[0].eirp_dbm
    link = B.link(s, "monostatic", eirp)
    return [facing(s, link, eirp, surf, float(cfg("facing_m")) if distance_m is None else distance_m) for surf in (wall(), mirror())]


# ----------------------------------------------------------------------------- all of it
def _floor_layout(g: B.Geometry) -> Layout:
    who = body.person()
    return Layout(float(body.cfg("radar_height_m")), float(body.cfg("heights_eighths")["torso"]) * who["height_m"] / 8.0, g.r_tx_m)


def build(s, bench, pfa: Num, need: Num) -> dict:
    eirp = R.readings(s)[0].eirp_dbm
    g, pd, v = B.geometry(s, "monostatic"), s.pd.value, s.velocity_mps.value
    link = B.link(s, "monostatic", eirp)
    grids, turn = _grids(s, pfa), turns()
    nominal, m_tx, m_rx = wall(), *exponents()
    aside, near = float(cfg("wall")["aside_m"]), float(cfg("near_aside_m"))

    def closed(lay, surf, geom=g, image=(True, True), strongest=False):
        placed = paths(geom, v, lay, surf, m_tx, m_rx)
        return placed, [on_grid(gr, st, guard, train, placed, turn, pd, im, strongest) for (gr, st, guard, train), im in zip(grids, image)]

    cases = []
    for d_m in (aside, near):
        lay = Layout(d_m, d_m, g.r_tx_m)
        placed, (d_b, d_a) = closed(lay, nominal, strongest=True)
        cases.append({"aside_m": d_m, "levels": levels(lay, placed, nominal), "paths": [{"name": p.name, "further_m": (p.delay_s - g.delay_s) * C0 / 2.0, "rate_mps": p.path_rate_mps / 2.0, "weight_db": db(p.weight)} for p in placed],
                      "b": _row(d_b), "a": _row(d_a), **both_roads(s, bench, pfa, g, placed, turn, d_b)})
    by_aside = []
    for d_m in (float(x) for x in cfg("asides_m")):
        lay = Layout(d_m, d_m, g.r_tx_m)
        placed, (d_b, d_a) = closed(lay, nominal)
        by_aside.append({"aside_m": d_m, "levels": levels(lay, placed, nominal), "b": _row(d_b), "a": _row(d_a)})
    reach = B.detection_range_m(s, "monostatic", eirp, need).value
    by_range = []
    for r_m in sorted({*(float(x) for x in cfg("ranges_m")), reach}):
        gr_ = B.geometry(s, "monostatic", r_m)
        lay = Layout(aside, aside, gr_.r_tx_m)
        placed, (d_b, d_a) = closed(lay, nominal, gr_, (True, False))
        snr = B.link(s, "monostatic", eirp, r_m).snr_cell_db.value
        by_range.append({"range_m": r_m, "levels": levels(lay, placed, nominal), "snr_db": snr, "b": _row(d_b), "a": _row(d_a),
                         "pd_target": _pd(d_b["target"], grids[0][1], snr), "pd_image": None if d_b["image"] is None else _pd(d_b["image"], grids[0][1], snr)})
    lay = Layout(aside, aside, g.r_tx_m)
    surfaces = [wall(str(m)) for m in cfg("materials")] + [measured(), mirror()]
    by_surface = [{"label": surf.label, **levels(lay, paths(g, v, lay, surf, m_tx, m_rx), surf)} for surf in surfaces]
    by_pattern = [{"label": "cos (the array's element)", "m": (m_tx, m_rx), **levels(lay, paths(g, v, lay, nominal, m_tx, m_rx), nominal)}]
    for plane in (str(x) for x in cfg("pattern_planes")):
        ex = exponents(plane)
        by_pattern.append({"label": f"{plane}, the datasheet's half-power widths", "m": ex, **levels(lay, paths(g, v, lay, nominal, *ex), nominal)})
    fl = cfg("floor")
    floor = []
    for r_m in sorted({*(float(x) for x in fl["ranges_m"]), g.r_tx_m, reach}):
        gr_ = B.geometry(s, "monostatic", r_m)
        lay_f = _floor_layout(gr_)
        for pol in (str(x) for x in fl["polarisations"]):
            surf = wall(str(fl["material"]), pol)
            placed, (d_b, d_a) = closed(lay_f, surf, gr_, (False, False))
            floor.append({"range_m": r_m, "polarisation": pol, "levels": levels(lay_f, placed, surf), "b": _row(d_b), "a": _row(d_a)})
    lay_f = _floor_layout(g)
    floor_materials = [{"label": wall(str(m), str(pol)).label, **levels(lay_f, paths(g, v, lay_f, wall(str(m), str(pol)), m_tx, m_rx), wall(str(m), str(pol)))}
                       for m in fl["materials"] for pol in fl["polarisations"]]
    back = [facing(s, link, eirp, surf, float(cfg("facing_m"))) for surf in surfaces]
    m = cfg("measured")
    return {"range_m": g.r_tx_m, "velocity_mps": v, "rcs_dbsm": s.rcs_dbsm, "wall": {"label": nominal.label, "aside_m": aside}, "pd": pd, "reach_m": reach, "snr_db": link.snr_cell_db.value,
            "fresnel_against_entry_db": against_the_entry(), "measured": {k: S.num(str(m[k]), "dB") for k in ("once", "twice", "rms")}, "exponents": (m_tx, m_rx),
            "cases": cases, "by_aside": by_aside, "by_range": by_range, "by_surface": by_surface, "by_pattern": by_pattern,
            "floor": {"radar_m": lay_f.radar_m, "target_m": lay_f.target_m, "material": str(fl["material"]), "rows": floor, "materials": floor_materials}, "facing": back,
            "need_table_db": need.value, "cells": {"b_range_m": C0 / (2.0 * grids[0][0].cells_per_s), "a_range_m": C0 / (2.0 * grids[1][0].cells_per_s),
                                                  "b_velocity_mps": grids[0][0].wavelength_m / (2.0 * grids[0][0].window.size * grids[0][0].interval_s), "a_pad": grids[1][0].pad}}


# ----------------------------------------------------------------------------- printing
def _num(x, fmt: str, none: str = "never") -> str:
    return none.rjust(len(format(0.0, fmt))) if x is None else format(x, fmt)


def _det(q: dict | None) -> str:
    """A cell's closed form in one cell of a table: what Pd 0.9 asks more than the one point, and how the cell swings."""
    if q is None:
        return "the same cell"
    if q["more_db"] is None:
        return f" never    ({q['swing']['low_db']:+6.1f} .. {q['swing']['high_db']:+5.1f})         "
    return f"{q['more_db']:+6.2f} dB ({q['swing']['low_db']:+6.1f} .. {q['swing']['high_db']:+5.1f}, up {q['threshold_up_db']:4.2f})"


def render(b: dict) -> list:
    L: list = []
    w = L.append
    c, ms = b["cells"], b["measured"]
    T_CELL, I_CELL = "the target's cell", "the image's cell"
    own = {"target": "the target's", "image": "the image's", "strongest": "the strongest"}
    w(f"== 9. a wall beside the target, the floor under it, a wall behind it (the table's point: {b['rcs_dbsm'].value:g} dBsm at {b['range_m']:g} m, {b['velocity_mps']:g} m/s; smooth planes as mirrors; {KEY}) ==")
    w(f"  how a plane reflects: Fresnel on {EPS} (a smooth half space; within {b['fresnel_against_entry_db']:.3f} dB of {LOSS} at its angles); measured beside it "
      f"({str(cfg('measured')['once']).partition('#')[0]}): one reflection {ms['once'].value:g} dB (rms {ms['rms'].value:g}), two {ms['twice'].value:g} dB, at any angle")
    w("  three paths: direct; over the plane on one leg (two paths of one length, in phase: amplitude 2 b); over it on both legs (b^2); b = |reflection| x R / R' x the pattern toward the image")
    w(f"  their carrier phases are 0, phi and 2 phi, phi any; the antenna looks at the target and has the array's element's cos off boresight (power cos^{b['exponents'][0]:.0f})")
    w(f"  cells: row B {c['b_range_m'] * 100:.2f} cm x {c['b_velocity_mps']:.3f} m/s; row A {c['a_range_m'] * 100:.2f} cm (closed form only); the target's cell SNR here is {b['snr_db']:.2f} dB (row B, communication limit)")
    for case in b["cases"]:
        lv, mp = case["levels"], case["map"]
        w(f"  -- a wall {case['aside_m']:g} m beside the line of sight ({b['wall']['label']}): incidence {lv['incidence_deg']:.1f} deg, reflection {lv['reflection_db']:.2f} dB, the image {lv['off_boresight_deg']:.1f} deg off boresight --")
        w(f"  {'path':>27s} {'further':>10s} {'slower':>10s} {'row B: cells further, rows slower':>34s} {'row A: cells':>13s} {'level':>9s} {'its cell on row B: closed':>26s} {'waveform':>9s} {'diff':>6s}")
        for n, (p, q) in enumerate(zip(case["paths"], mp["points"])):
            cells_a = 0.0 if n == DIRECT else case["a"]["cells"][0 if n == ONCE else 1]
            w(f"  {p['name']:>27s} {p['further_m'] * 100:7.2f} cm {b['velocity_mps'] - p['rate_mps']:6.3f} m/s {q['cells_from_torso']:+26.2f}, {-q['rows_from_torso'] + 0.0:+5.2f} {cells_a:+13.2f} {p['weight_db']:6.2f} dB "
              f"{q['cell_closed_db']:23.2f} dB {q['cell_sim_db']:6.2f} dB {q['cell_sim_db'] - q['cell_closed_db']:+6.2f}")
        s_ = mp["strongest"]
        w("  level: against the direct path; its cell: the map's cell nearest the path, the mean over phi, against the target alone read off the same map")
        w(f"  the strongest cell on row B ({s_['cells_from_torso']:+.2f} cells, {-s_['rows_from_torso']:+.2f} rows from the target): mean closed {s_['mean_closed_db']:.2f} dB, waveform {s_['mean_sim_db']:.2f} dB "
          f"({s_['mean_sim_db'] - s_['mean_closed_db']:+.2f}); as phi turns, closed {body._sw(s_['closed'])}; waveform {body._sw(s_['sim'])}")
        left = f"nothing above the arithmetic's rounding ({mp['rounding_db']:.0f} dB of its strongest cell)" if mp["together_db"] <= mp["rounding_db"] else f"{mp['together_db']:.1f} dB of its strongest cell"
        w(f"    all three in one frame against single frames added: {left} -- the receiver is linear; against the frames above with the phases put on them: {mp['together_turned_db']:.1f} dB")
        never = any(d[what] is not None and d[what]["need_db"] is None for d in (case["b"], case["a"]) for what in own)
        w("  detection (closed form, the target on a cell, every step of phi with its own training cells; SNR is the cell SNR the target alone has, the table's; 'more': than the one point's need"
          + ("; never: the other paths in the training cells keep the threshold over the cell at any SNR" if never else "") + "):")
        w(f"  {'row':>24s} {'cell':>14s} {'mean':>9s} {'as phi turns':>46s} {'threshold up':>13s} {'Pd ' + format(b['pd'], 'g') + ' needs':>13s} {'more':>9s}")
        for row, d in (("B (1.76 GHz)", case["b"]), ("A (4 GHz), closed only", case["a"])):
            for what in ("target", "image", "strongest"):
                q = d[what]
                if q is None:
                    w(f"  {row:>24s} {own[what]:>14s} {'the same cell as ' + own['target']:>56s}")
                    continue
                where = "" if what != "strongest" else f"   ({q['strongest_from_torso'][1] / (1 if row.startswith('B') else b['cells']['a_pad']):+.2f} cells, {-q['strongest_from_torso'][0]:+d} rows from the target's)"
                w(f"  {row:>24s} {own[what]:>14s} {q['mean_db']:6.2f} dB {body._sw(q['swing']):>46s} {_num(q['threshold_up_db'], '10.2f')} dB {_num(q['need_db'], '10.2f')} dB {_num(q['more_db'], '+6.2f')} dB{where}")
        for run in case["counted"]:
            w(f"  row B, the CA-CFAR run on {run['maps']} noise maps, the three paths put in {run['persons_a_map']} times in each, phi drawn anew ({run['trials']} times), counted in the {run['cell']}'s cell:")
            for q in run["rows"]:
                w(f"    at {q['snr_db']:6.2f} dB: counted {q['pd']:.4f}, closed {q['pd_closed']:.4f} ({q['pd'] - q['pd_closed']:+.4f})")
    w(f"  the wall's distance (target at {b['range_m']:g} m; closed form; per cell: what Pd {b['pd']:g} asks more than the one point (how the cell swings as phi turns, threshold up), dB):")
    w(f"  {'aside':>8s} {'further':>9s} {'cells B / A':>13s} {'reflection':>11s} {'one leg':>9s} {'both legs':>10s} {'row B: ' + T_CELL:>40s} {I_CELL:>40s} "
      f"{'row A: ' + T_CELL:>40s} {I_CELL:>40s}")
    for r in b["by_aside"]:
        lv = r["levels"]
        w(f"  {r['aside_m']:6.2f} m {lv['further_m'] * 100:6.2f} cm {r['b']['cells'][0]:5.2f} / {r['a']['cells'][0]:5.2f} {lv['reflection_db']:8.2f} dB {lv['once_db']:+6.2f} dB {lv['twice_db']:+7.2f} dB "
          f"{_det(r['b']['target']):>40s} {_det(r['b']['image']):>40s} {_det(r['a']['target']):>40s} {_det(r['a']['image']):>40s}")
    w(f"  the target's range (the wall {b['wall']['aside_m']:g} m aside; closed form; Pd at that range's own SNR, row B at the communication limit; the table's point alone is detected to {b['reach_m']:.1f} m):")
    w(f"  {'range':>8s} {'further':>9s} {'cells B / A':>13s} {'reflection':>11s} {'one leg':>9s} {'SNR':>9s} {'row B: Pd, ' + T_CELL:>28s} {I_CELL[:-5]:>11s} "
      f"{'row B: ' + T_CELL:>40s} {'row A: ' + T_CELL:>40s}")
    for r in b["by_range"]:
        lv = r["levels"]
        w(f"  {r['range_m']:6.1f} m {lv['further_m'] * 100:6.2f} cm {r['b']['cells'][0]:5.2f} / {r['a']['cells'][0]:5.2f} {lv['reflection_db']:8.2f} dB {lv['once_db']:+6.2f} dB {r['snr_db']:6.2f} dB "
          f"{r['pd_target']:28.3f} {_num(r['pd_image'], '11.3f', 'same cell')} {_det(r['b']['target']):>40s} {_det(r['a']['target']):>40s}")
    w(f"  what the wall is made of, and the antenna (the wall {b['wall']['aside_m']:g} m aside, the target at {b['range_m']:g} m; levels against the direct path; closed form):")
    for r in b["by_surface"]:
        w(f"  {r['label']:>44s}: reflection {r['reflection_db']:6.2f} dB, one leg {r['once_db']:+6.2f} dB, both legs {r['twice_db']:+7.2f} dB")
    for r in b["by_pattern"]:
        w(f"  {r['label']:>44s}: power cos^{r['m'][0]:.1f} / cos^{r['m'][1]:.1f} (transmit / receive), one leg {r['once_db']:+6.2f} dB, both legs {r['twice_db']:+7.2f} dB")
    fl = b["floor"]
    w(f"  the floor ({fl['material']}; radar {fl['radar_m']:g} m up, the point {fl['target_m']:.2f} m up; vertical polarisation is TM on it, horizontal TE; closed form; columns as above):")
    w(f"  {'range':>8s} {'pol':>4s} {'incidence':>10s} {'further':>9s} {'cells B / A':>13s} {'reflection':>11s} {'one leg':>9s} {'row B: ' + T_CELL:>40s} {'row A: ' + T_CELL:>40s}")
    for r in fl["rows"]:
        lv = r["levels"]
        w(f"  {r['range_m']:6.1f} m {r['polarisation'].upper():>4s} {lv['incidence_deg']:6.1f} deg {lv['further_m'] * 100:6.2f} cm {r['b']['cells'][0]:5.2f} / {r['a']['cells'][0]:5.2f} {lv['reflection_db']:8.2f} dB {lv['once_db']:+6.2f} dB "
          f"{_det(r['b']['target']):>40s} {_det(r['a']['target']):>40s}")
    w(f"  other floors at {b['range_m']:g} m: " + "; ".join(f"{r['label']}: reflection {r['reflection_db']:.2f} dB, one leg {r['once_db']:+.2f} dB" for r in fl["materials"]))
    f0 = b["facing"][0]
    w(f"  a wall facing the radar {f0['distance_m']:g} m out, behind the target (its echo is the radar's image's: one way over twice the distance; as a target, pi L^2 |reflection|^2):")
    w(f"  {'':>44s} {'reflection':>11s} {'as an RCS':>11s} {'over the target':>16s} {'LO phase noise: floor up':>25s} {T_CELL[:-5] + ' image behind it':>30s} {'its cell SNR':>13s}")
    for r in b["facing"]:
        w(f"  {r['label']:>44s} {r['reflection_db']:8.2f} dB {r['as_rcs_dbsm']:+6.2f} dBsm {r['over_target_db']:+13.2f} dB {r['rise_closed_db']:22.3f} dB {r['image_db']:27.2f} dB {r['image_snr_db']:10.2f} dB")
    w(f"  the image behind that wall reads at {f0['image_m']:g} m and comes nearer at the target's speed; the floor's rise is closed form here and on both roads in example 01 section 10")
    w("  the path over the facing wall on one leg needs the target to scatter forward; it stands still at the wall's own range and is not modelled")
    w("  one road only: row A throughout (step 5 is its report on a list of targets); the tables by distance, range, material, antenna and floor; row C is not done")
    w("  every figure of this section has the target on a cell, as the table's criterion has it; with the target anywhere in its cell the wall's cost is another figure on both rows, "
      "and the difference between the rows another: section 12 (two roads on both rows)")
    return L
