"""Law 5: the fingerprint is recorded, kept, and exact."""
from __future__ import annotations

import json

import fingerprint as F


def test_the_kept_record_is_this_trees_fingerprint():
    kept = json.loads(F.KEPT.read_text(encoding="utf-8"))
    now = F.record()
    assert len(kept) > 400
    assert F.compare(kept, now) == [], "numbers moved: explain them in the commit message with (numbers-move: why) and re-record tools/fingerprint.json"


def test_compare_sees_one_moved_value_and_a_missing_one():
    a = {"x": "1.0", "y": "sha256:aa"}
    assert F.compare(a, dict(a)) == []
    assert F.compare(a, {"x": "1.0000000000000002", "y": "sha256:aa"}) == ["x: 1.0 -> 1.0000000000000002"]
    assert F.compare(a, {"x": "1.0"}) == ["y: only in the first"]
    # another environment: scalars to a relative 1e-6, hashes left out; a real move is still seen
    b = {"_environment": "elsewhere", "x": "1.0000000000000002 [derived]", "y": "sha256:bb"}
    assert F.compare({"_environment": "here", "x": "1.0 [derived]", "y": "sha256:aa"}, b) == []
    assert len(F.compare({"_environment": "here", "x": "1.01 [derived]", "y": "sha256:aa"}, b)) == 1
    assert len(F.compare({"_environment": "here", "x": "1.0 [spec]", "y": "sha256:aa"}, b)) == 1


def test_no_rounding_residue_is_kept_as_a_number():
    """What an exact cancellation leaves is the processor's: -276.4737 dBc here was -276.4730 on a CI runner, past the
    1e-6 another environment is compared to.  Such a level is recorded as the simulator's rounding bound (referred to
    whatever the reading is referred to), so every level this far down in the record is one of the bounds in it."""
    here, there = {"_environment": "here", "x": "-276.4736582782126"}, {"_environment": "elsewhere", "x": "-276.4729755346333"}
    assert len(F.compare(here, there)) == 1                       # the residue itself would not have held
    kept = json.loads(F.KEPT.read_text(encoding="utf-8"))
    bounds = {v for k, v in kept.items() if k.endswith("rounding_dbc") or ".rounding_dbc." in k}
    assert len(bounds) == 4

    def number(v):
        try:
            return float(v.split()[0])
        except ValueError:
            return 0.0
    low = {k: v for k, v in kept.items() if number(v) < -150.0}
    assert len(low) > 20 and all(v in bounds for v in low.values()), {k: v for k, v in low.items() if v not in bounds}
