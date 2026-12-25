"""Law 6: the vendor tree is a verifiable copy -- full SHAs, every file classified, nothing but import lines changed."""
from __future__ import annotations

import re
from pathlib import Path

import pytest

import vendor_check as V

REPO = Path(__file__).resolve().parent.parent
PINS = {"spec_sources": "f25d122f574332bd410bf0d0b186353ac6929227", "mmw60_trx": "4a52a1b947bdb34980d6cb3ab736b9d6c3586548",
        "fmcw_radar": "cd5dac2994823176ad52f0651da0558043e2d7d1"}


def test_every_vendored_file_names_its_upstream_at_a_full_sha():
    files = V.vendored_files()
    assert len(files) == 22
    for f in files:
        m = V.HEADER.match(f.read_text(encoding="utf-8").splitlines()[0])
        assert m, f
        assert re.fullmatch(r"[0-9a-f]{40}", m["sha"]) and PINS[m["repo"]] == m["sha"], f


def test_the_pins_are_the_same_everywhere_they_are_written():
    init = (REPO / "src/jcas60/vendor/__init__.py").read_text(encoding="utf-8")
    ci = (REPO / ".github/workflows/ci.yml").read_text(encoding="utf-8")
    import upstream_report as U
    for repo, sha in PINS.items():
        assert sha in init and sha in ci, repo
    assert U.UPSTREAM["sha"] == PINS["fmcw_radar"]


def test_vendor_check_strict_passes_against_the_siblings():
    sib = V.Siblings()
    if any(sib.path(r) is None for r in PINS):
        pytest.skip("sibling checkouts not present (CI's vendor job checks them out at the pins)")
    results = V.check(sib, {})
    assert V.report(results, strict=True, fail_on_skip=True) == 0
    kinds = {r.rel: r.status for r in results}
    assert all(v == "verbatim" for v in kinds.values())                  # rd.py too, since fmcw_radar#44


def test_a_reports_sampling_error_is_held_to_the_precision_of_what_it_is_the_error_of():
    """Law 6: the recorded reports are compared with what the pin writes to a relative 1e-9 -- except a sampling
    error, which is a spread of block means of a quantity and rounds off like the quantity.  Measured (PR #51's
    first CI run): fmcw_radar 0.2.45's fast target at 45 m/s needs 16.25 dB with a sampling error of 3.5e-6 dB,
    which two machines write 1.06e-9 apart relatively (3.7e-15 dB).  Nothing else is let off."""
    import upstream_report as U
    here = {"snr_pd90_scene_db": 16.252783582572807, "snr_pd90_scene_se_db": 3.5030440127260967e-06, "pd_scene": 0.9, "pd_scene_se": 2.0e-3}
    there = dict(here, snr_pd90_scene_se_db=3.503044016449537e-06)
    assert abs(there["snr_pd90_scene_se_db"] / here["snr_pd90_scene_se_db"] - 1.0) > U.RTOL        # over the plain rule ...
    assert U.differences(here, there) == [] and U.differences({"targets": [{"cfar": here}]}, {"targets": [{"cfar": there}]}) == []
    lone = {k: v for k, v in here.items() if k != "snr_pd90_scene_db"}                             # ... which still holds where there is no quantity beside it,
    assert len(U.differences(lone, dict(lone, snr_pd90_scene_se_db=there["snr_pd90_scene_se_db"]))) == 1
    assert len(U.differences({"x_db": 3.5030440127260967e-06}, {"x_db": 3.503044016449537e-06})) == 1   # for any other key,
    assert len(U.differences(here, dict(here, snr_pd90_scene_se_db=here["snr_pd90_scene_se_db"] + 3.0 * U.RTOL * here["snr_pd90_scene_db"]))) == 1   # past the quantity's own 1e-9,
    assert len(U.differences(here, dict(here, snr_pd90_scene_db=here["snr_pd90_scene_db"] * (1.0 + 3.0 * U.RTOL)))) == 1    # and for the quantity itself
    assert U.differences(here, dict(here, pd_scene_se=2.0e-3 + 0.5e-9)) == [] and len(U.differences(here, dict(here, pd_scene_se=2.0e-3 + 3e-9))) == 1
    assert len(U.differences(dict(here, snr_pd90_scene_db=None), dict(there, snr_pd90_scene_db=None))) == 1          # a target that never gets there has no quantity


def test_only_what_is_read_is_vendored():
    """No mmw60 training.py / Frontend60, no fmcw_radar config layer, no second spec_sources."""
    names = {str(p.relative_to(V.VENDOR)) for p in V.VENDOR.rglob("*") if p.is_file() and "__pycache__" not in p.parts}
    assert not [n for n in names if "training" in n or "frontend" in n.lower().replace("frontend60.yaml", "") or "schema" in n]
    assert len([n for n in names if n.endswith("reader.py")]) == 1
    # the regulatory check is copied as it is and never reached through a config object (fmcw_radar#42)
    own = (REPO / "src/jcas60/regulatory.py").read_text(encoding="utf-8")
    assert "check_emission(" in own and "_compliance.check(" not in own and "SimpleNamespace" not in own
    # the vendored preamble builder imports numpy and the Golay module beside it, nothing else (mmw60_trx#89)
    pre = (V.VENDOR / "mmw60/ay/preamble.py").read_text(encoding="utf-8")
    imports = [ln for ln in pre.splitlines() if ln.startswith(("import ", "from "))]
    assert imports == ["from __future__ import annotations", "import numpy as np", "from .golay import golay_pair"]
    # arraytx's two files import numpy and each other, nothing of mmw60_trx's own array link (which stands on Frontend60)
    for name, want in (("geometry.py", ["from __future__ import annotations", "from dataclasses import dataclass, replace", "import numpy as np"]),
                       ("beam.py", ["from __future__ import annotations", "import numpy as np", "from .geometry import C0, ArrayGeometry"])):
        text = (V.VENDOR / "mmw60/arraytx" / name).read_text(encoding="utf-8")
        assert [ln for ln in text.splitlines() if ln.startswith(("import ", "from "))] == want, name
    assert not [n for n in names if "arraylink" in n or "array60" in n]
    used = (REPO / "src/jcas60").glob("*.py")
    text = "\n".join(p.read_text(encoding="utf-8") for p in used)
    for mod in ("processing.detection", "processing.windows", "processing import cfar", "processing import rd", "link import compliance", "link.compression import", "ay import preamble", "arraytx import beam", "arraytx import geometry", "processing import cfarstats"):
        assert mod in text, mod


def test_the_one_row_read_from_mmw60_trxs_table_is_that_row_and_no_other(tmp_path, monkeypatch):
    """mmw60_trx's comparison table is vendored whole, as printed, and one row of it is read.  Since 0.4.0 the table has
    three lines that start with the row's name (0.3.0: two): the row, its mark for the decoder cap's PER check, and the
    row of the energy table.  One line may match, and it is this one; a second, or another, is refused."""
    from jcas60 import regulatory as R
    from jcas60 import sources as S
    import jcas60.vendor.mmw60 as M
    row = "ay_sc EDMG channel 2 @60.48 GHz                  5.28    1.760    290.9  2.42/6.88       -8.14    -24.35       —   MCS14   4620     189    MCS16   5390"
    lines = M.COMPARISON_TABLE.read_text(encoding="utf-8").splitlines()
    assert R.comm_rate_rows() == [row]
    assert len([ln for ln in lines if ln.startswith("ay_sc EDMG channel 2 @60.48 GHz")]) == 3    # the other two start alike and are not read
    assert not re.match(R.COMM_RATE_ROW, next(ln for ln in lines if ln.startswith("ay_sc EDMG channel 2 @60.48 GHz") and "decoder cap" in ln))
    rate = R.comm_rate_mbps()
    assert rate.value == 4620.0 and rate.ref.endswith("calibrated cap MCS14")
    # a second line of the row's form, or none, is an error, not a reading
    two = tmp_path / "two.txt"
    two.write_text("\n".join(lines + [row.replace("MCS14   4620", "MCS15   5005")]) + "\n", encoding="utf-8")
    monkeypatch.setattr(M, "COMPARISON_TABLE", two)
    with pytest.raises(ValueError, match="2 lines"):
        R.comm_rate_mbps()
    none = tmp_path / "none.txt"
    none.write_text("\n".join(ln for ln in lines if ln != row) + "\n", encoding="utf-8")
    monkeypatch.setattr(M, "COMPARISON_TABLE", none)
    with pytest.raises(ValueError, match="no longer has"):
        R.comm_rate_mbps()
    # nothing else reads the table's text, and its own table of numbers is read by these keys only (never walked):
    # what a new pin changes elsewhere in the two files cannot reach a number of this library
    own = {p.name: p.read_text(encoding="utf-8") for p in (REPO / "src/jcas60").glob("*.py")}
    assert [n for n, text in own.items() if "COMPARISON_TABLE" in text] == ["regulatory.py"]
    assert [n for n, text in own.items() if re.search(r"\bSURVEY\b|\bmmw60\(\)", text)] == ["sources.py"]
    named = sorted(k for k in S.mmw60() if re.search(re.escape(k) + r"(?![\w.])", "\n".join(own.values())))
    assert named == ["assumed.ay_preamble", "assumed.ay_sc_pulse", "assumed.converter_backoff_db", "assumed.converter_bits_per_octave",
                     "assumed.converter_enob_ref", "derived.ay_sc_cfo_residual_hz"]


# ----------------------------------------------------------------------------- acceptance of spec_sources#80 and fmcw_radar#55
def _value(key):
    from jcas60 import sources as S
    return S.shared()[key].value


def test_the_scene_entries_are_there_with_their_tags():
    """spec_sources#80: 15 entries on a person and on moving clutter beside the 5 that were there, a sixth table of 5
    on building materials; none of them assumed, the one unverified entry is the one that was there before."""
    from collections import Counter

    from jcas60 import sources as S
    sh = S.shared()
    new = [k for k in sh if k.startswith(("target_rcs.human", "human_gait.", "clutter.", "itu_p2040.", "tgad_cm."))]
    assert len(new) == 20 and Counter(sh[k].source for k in new) == {"spec": 15, "derived": 5}
    assert len([k for k in sh if k.startswith(("itu_p2040.", "tgad_cm."))]) == 5
    assert Counter(e.source for e in sh.values()) == {"spec": 126, "derived": 15, "survey": 1}


def test_the_60ghz_reflection_loss_is_fresnel_on_the_tables_parameters():
    """``itu_p2040.reflection_loss_60ghz`` recomputed here from ``itu_p2040.material_properties``: a smooth half-space,
    both polarisations, every angle it lists."""
    import numpy as np
    prop, loss = _value("itu_p2040.material_properties"), _value("itu_p2040.reflection_loss_60ghz")
    f = loss["f_ghz"]
    cos, sin2 = (g(np.radians(np.array(loss["incidence_deg"]))) for g in (np.cos, lambda a: np.sin(a) ** 2))
    seen = 0
    for i, name in enumerate(prop["material"]):
        if f"{name}_te_db" not in loss:
            continue
        eps = prop["a"][i] * f ** prop["b"][i] - 1j * 17.98 * prop["c"][i] * f ** prop["d"][i] / f
        root = np.sqrt(eps - sin2)
        te, tm = (cos - root) / (cos + root), (eps * cos - root) / (eps * cos + root)
        for pol, r in (("te", te), ("tm", tm)):
            assert 20 * np.log10(abs(r)) == pytest.approx(np.array(loss[f"{name}_{pol}_db"]), abs=0.0051), (name, pol)
        seen += 1
    assert seen == 9
    normal = {m: loss[f"{m}_te_db"][0] for m in ("concrete", "brick", "glass", "plasterboard", "wood", "chipboard", "ceiling_board")}
    assert normal == {"concrete": -8.12, "brick": -9.68, "glass": -7.31, "plasterboard": -12.17, "wood": -15.32,
                      "chipboard": -12.63, "ceiling_board": -20.19}
    assert all(loss[f"{m}_te_db"][0] == loss[f"{m}_tm_db"][0] for m in normal)         # no polarisation at normal incidence


def test_the_body_parts_shares_follow_from_the_parts_in_dbsm():
    import numpy as np
    parts, share = _value("target_rcs.human_parts_abadpour2023_77g"), _value("target_rcs.human_parts_share_abadpour2023_77g")
    assert share["model"] == parts["model"]
    lin = {p: 10 ** (np.array(parts[f"{p}_dbsm"]) / 10) for p in ("head", "torso", "legs")}
    total = sum(lin.values())
    for p in lin:
        assert 100 * lin[p] / total == pytest.approx(np.array(share[f"{p}_percent"]), abs=0.051), p
    assert 10 * np.log10(total) == pytest.approx(np.array(share["sum_dbsm"]), abs=0.051)
    assert (min(share["head_percent"]), max(share["head_percent"])) == (4.1, 15.1)
    assert (min(share["torso_percent"]), max(share["torso_percent"])) == (45.4, 61.5)
    assert (min(share["legs_percent"]), max(share["legs_percent"])) == (23.4, 46.5)


def test_the_moving_clutter_figures_follow_from_their_entries():
    import numpy as np
    fan, rpm = _value("clutter.ceiling_fan_tip_speed_doe"), _value("clutter.ceiling_fan_rpm_at_tip_limit")
    span = np.array(rpm["span_in"])
    assert span * 0.0254 / 2 == pytest.approx(np.array(rpm["radius_m"]), abs=1e-4)
    for fpm in (2400.0, 3200.0):
        assert fpm in fan["tip_speed_fpm"]
        assert fpm * 12 / (np.pi * span) == pytest.approx(np.array(rpm[f"rpm_at_{fpm:.0f}_fpm"]), abs=0.051)
    assert np.array(fan["tip_speed_fpm"]) * 0.3048 / 60 == pytest.approx(np.array(fan["tip_speed_mps"]), abs=0.051)
    icm, wind = _value("clutter.windblown_icm"), _value("clutter.windblown_velocity_rms")
    beta = 1 / (icm["beta_coeff"] * (np.log10(np.array(wind["wind_mps"]) * icm["mph_per_mps"]) + icm["beta_offset"]))
    assert beta == pytest.approx(np.array(wind["beta_s_per_m"]), abs=0.0051)
    assert np.sqrt(2) / beta == pytest.approx(np.array(wind["velocity_rms_mps"]), abs=0.00051)


def test_row_as_report_says_where_a_target_reads_on_the_map():
    """fmcw_radar#55 (0.2.40): the report carries what the map reads for a target, how often it folded and how far it
    walks over the frame.  Row A's target is slow: it reads where it is, and walks a third of a range cell."""
    import json
    r = json.loads((REPO / "src/jcas60/data/upstream/fmcw_radar_budget.json").read_text(encoding="utf-8"))["report"]
    assert r["scene"] == {"source": "config", "n_targets": 1}
    radar, tgt = r["radar"], r["target"]
    assert abs(tgt["velocity_mps"]) < radar["max_velocity_mps"]
    assert tgt["velocity_map_mps"] == tgt["velocity_mps"] and tgt["doppler_folds"] == 0
    frame_s = radar["n_chirps"] * (radar["chirp_us"] + radar["idle_us"]) * 1e-6
    assert tgt["range_walk_m"] == pytest.approx(abs(tgt["velocity_mps"]) * frame_s, rel=1e-9)
    assert tgt["range_walk_cells"] == pytest.approx(tgt["range_walk_m"] / radar["range_res_rect_m"], rel=1e-9)
    assert {k: r["targets"][0][k] for k in ("velocity_map_mps", "doppler_folds", "range_walk_m", "range_walk_cells")} \
        == {k: tgt[k] for k in ("velocity_map_mps", "doppler_folds", "range_walk_m", "range_walk_cells")}
