#!/usr/bin/env python3
"""fmcw_radar's own budget report of its radar on the table's LO, kept as data (row A of the table).

The table's row A is not computed here: its numbers are what fmcw_radar's
``tools/budget_report.py configs/radar_60g_subarray_g36_x10lo.yaml --json`` writes at the
pinned commit.  That report is not a file of fmcw_radar's repository, so it
cannot be vendored like one; this tool regenerates it from the pinned commit
(exported with ``git archive`` into a temporary directory, so the sibling's
working tree is not touched) and either records it or compares it with the
recorded copy:

    python tools/upstream_report.py record      # write src/jcas60/data/upstream/fmcw_radar_budget.json
    python tools/upstream_report.py check       # regenerate and compare; exit 1 on a difference
    python tools/upstream_report.py check --strict   # a missing sibling checkout is a failure, not a skip
    python tools/upstream_report.py scenes      # write this library's scenes as target tables (src/jcas60/data/upstream/scene_*.yaml)

Row A's config is also run on target tables of this library's scenes (the
tool's ``--targets``, fmcw_radar#55): the tables are written by
``jcas60.row_a_scene`` and kept beside the reports on them
(``fmcw_radar_budget_scene_<name>.json``); ``record`` and ``check`` cover them.

Numbers are compared to a relative 1e-9 (the report is floating point from
numpy / scipy; another library version may move the last bits), everything
else exactly.  The sibling is found like ``tools/vendor_check.py`` finds it.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
from io import BytesIO
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
RECORD = REPO / "src" / "jcas60" / "data" / "upstream" / "fmcw_radar_budget.json"
UPSTREAM = {"repo": "fmcw_radar", "sha": "efa5da5292ca4a634dd3eb37eb3b4baf75b65b8f",
            "config": "configs/radar_60g_subarray_g36_x10lo.yaml",
            "command": "python tools/budget_report.py configs/radar_60g_subarray_g36_x10lo.yaml --json <out>"}
#: other configs of the same pin, recorded beside row A's (the studies read them; row A never does): the same sub-array
#: radar at 36 dB on its own ADPLL (the LO is the one field that differs) and row A's config with the leakage model and
#: its IF high-pass on, on the same x10 LO (fmcw_radar#50)
VARIANTS = {"adpll": "configs/radar_60g_subarray_g36.yaml", "leakage": "configs/radar_60g_subarray_g36_x10lo_leakage.yaml"}
#: this library's scenes as target tables (written by ``jcas60.row_a_scene``, the ``scenes`` mode): row A's config run
#: on each with ``--targets`` (example 04 section 11 reads the reports; row A itself never does)
SCENES = ("body", "wall", "fan", "fast")
ROOTS = ("/home/user", "/home/user/alexyudragonsword-collab")
RTOL = 1e-9


def sibling(explicit: str | None = None) -> Path | None:
    cands = [explicit or os.environ.get("JCAS60_SIBLING_fmcw_radar")] if (explicit or os.environ.get("JCAS60_SIBLING_fmcw_radar")) \
        else [os.path.join(r, UPSTREAM["repo"]) for r in ROOTS]
    return next((Path(c) for c in cands if c and (Path(c) / ".git").exists()), None)


def variant_record(name: str) -> Path:
    return RECORD.with_name(f"fmcw_radar_budget_{name}.json")


def scene_table(name: str) -> Path:
    return RECORD.with_name(f"scene_{name}.yaml")


def scene_record(name: str) -> Path:
    return RECORD.with_name(f"fmcw_radar_budget_scene_{name}.json")


def scene_provenance(name: str) -> dict:
    table = scene_table(name)
    return {**UPSTREAM, "command": UPSTREAM["command"].replace(" --json", f" --targets {table.name} --json"),
            "targets": table.name, "targets_sha256": hashlib.sha256(table.read_bytes()).hexdigest()}


def regenerate(root: Path, config: str | None = None, targets: Path | None = None) -> dict:
    sha = UPSTREAM["sha"]
    config = config or UPSTREAM["config"]
    if subprocess.run(["git", "-C", str(root), "cat-file", "-e", f"{sha}^{{commit}}"], capture_output=True).returncode:
        subprocess.run(["git", "-C", str(root), "fetch", "--quiet", "--depth=1", "origin", sha], capture_output=True)
    tar = subprocess.run(["git", "-C", str(root), "archive", sha], capture_output=True, check=True).stdout
    with tempfile.TemporaryDirectory() as tmp:
        with tarfile.open(fileobj=BytesIO(tar)) as t:
            t.extractall(tmp, filter="data")
        out = Path(tmp) / "report.json"
        extra = []
        if targets is not None:                                                         # the table beside the config, by its name: the report records the name
            shutil.copyfile(targets, Path(tmp) / targets.name)
            extra = ["--targets", targets.name]
        subprocess.run([sys.executable, "tools/budget_report.py", config, *extra, "-o", str(Path(tmp) / "report.md"),
                        "--json", str(out)], cwd=tmp, check=True, capture_output=True)
        return json.loads(out.read_text(encoding="utf-8"))


def differences(a, b, path: str = "") -> list[str]:
    if isinstance(a, dict) and isinstance(b, dict):
        out = [f"{path}/{k}: only in one" for k in sorted(set(a) ^ set(b))]
        for k in sorted(set(a) & set(b)):
            out += differences(a[k], b[k], f"{path}/{k}")
        return out
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return [f"{path}: lengths {len(a)} and {len(b)}"]
        return [d for i, (x, y) in enumerate(zip(a, b)) for d in differences(x, y, f"{path}[{i}]")]
    if isinstance(a, float) or isinstance(b, float):
        if isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool) and not isinstance(b, bool):
            return [] if math.isclose(a, b, rel_tol=RTOL, abs_tol=1e-300) or (math.isnan(a) and math.isnan(b)) \
                else [f"{path}: {a!r} != {b!r}"]
    return [] if a == b else [f"{path}: {a!r} != {b!r}"]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("mode", choices=("record", "check", "scenes"))
    ap.add_argument("--sibling", default=None, help="path of the fmcw_radar checkout")
    ap.add_argument("--strict", action="store_true", help="fail when the sibling checkout is absent")
    args = ap.parse_args(argv)
    if args.mode == "scenes":
        sys.path.insert(0, str(REPO / "src"))
        from jcas60 import config as _config
        from jcas60 import row_a_scene
        for f in row_a_scene.write(_config.setup()):
            print(f"wrote {f.relative_to(REPO)}")
        return 0
    root = sibling(args.sibling)
    if root is None:
        print("fmcw_radar checkout not found: the recorded report cannot be verified here")
        return 1 if (args.strict or args.mode == "record") else 0
    bad = 0
    runs = [(None, UPSTREAM["config"], None)] + [(n, c, None) for n, c in sorted(VARIANTS.items())] + [(n, UPSTREAM["config"], scene_table(n)) for n in SCENES]
    for name, config, targets in runs:
        if targets is not None:
            record, prov = scene_record(name), scene_provenance(name)
        else:
            record = RECORD if name is None else variant_record(name)
            prov = UPSTREAM if name is None else {**UPSTREAM, "config": config, "command": UPSTREAM["command"].replace(UPSTREAM["config"], config)}
        report = regenerate(root, config, targets)
        if args.mode == "record":
            record.parent.mkdir(parents=True, exist_ok=True)
            record.write_text(json.dumps({"_provenance": prov, "report": report}, indent=1, sort_keys=True) + "\n", encoding="utf-8")
            print(f"wrote {record.relative_to(REPO)}")
            continue
        have = json.loads(record.read_text(encoding="utf-8"))
        diffs = ([] if have["_provenance"] == prov else ["_provenance differs from this tool's pin"]) \
            + differences(have["report"], json.loads(json.dumps(report)))
        for d in diffs:
            print(d)
        print(f"fmcw_radar@{UPSTREAM['sha'][:7]} budget report ({config}" + ("" if targets is None else f" --targets {targets.name}") + "): "
              + ("identical to the recorded copy" if not diffs else f"{len(diffs)} difference(s)"))
        bad += bool(diffs)
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
