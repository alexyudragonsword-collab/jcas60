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

Since fmcw_radar 0.2.42 (#58) a report's rows carry the CA-CFAR with the whole
table on the map, in closed form, and the library has its own count of it
(``SceneCfar.monte_carlo``: frames of the table plus white noise through its own
range-Doppler processing and its ``ca_cfar_2d``).  The count is not in a report,
so it is run here at the same pin on some of the tables (``COUNTED``) and kept
the same way (``fmcw_radar_counted_scene_<name>.json``): how many of so many
frames detect the first target, beside the closed form at the same SNR.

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
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
from io import BytesIO
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
RECORD = REPO / "src" / "jcas60" / "data" / "upstream" / "fmcw_radar_budget.json"
UPSTREAM = {"repo": "fmcw_radar", "sha": "d6ac375d932f42b7ea3ef9d69bb1b3675a71b262",
            "config": "configs/radar_60g_subarray_g36_x10lo.yaml",
            "command": "python tools/budget_report.py configs/radar_60g_subarray_g36_x10lo.yaml --json <out>"}
#: other configs of the same pin, recorded beside row A's (the studies read them; row A never does): the same sub-array
#: radar at 36 dB on its own ADPLL (the LO is the one field that differs) and row A's config with the leakage model and
#: its IF high-pass on, on the same x10 LO (fmcw_radar#50)
VARIANTS = {"adpll": "configs/radar_60g_subarray_g36.yaml", "leakage": "configs/radar_60g_subarray_g36_x10lo_leakage.yaml"}
#: this library's scenes as target tables (written by ``jcas60.row_a_scene``, the ``scenes`` mode): row A's config run
#: on each with ``--targets`` (example 04 section 11 reads the reports; row A itself never does)
SCENES = ("body", "wall", "fan", "fast", "fan10", "fan20")
#: the tables fmcw_radar's own count of its CA-CFAR is run on, how many frames at each SNR, the seed (the choice
#: ``jcas60.row_a_scene`` says the same; a test holds the two together)
COUNTED, TRIALS, SEED = ("body", "wall", "fan10", "fan20"), 1000, 0
#: the count: the first target of the table alone at the SNR its closed form needs alone, and among the others at that
#: SNR and at the one the closed form needs among them (where no SNR gets there: at the table's own)
COUNT = """
import json, sys
sys.path.insert(0, "src")
from fmcw_radar.config import load_config
from fmcw_radar.engine.statistical import scene_cfar
from fmcw_radar.scene import load_scene
config, targets, trials, seed = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
scene, _ = scene_cfar(load_scene(targets).apply(load_config(config)))
row = scene.row(0)
among = row["snr_pd90_scene_db"] if row["snr_pd90_scene_db"] is not None else row["snr_db"]
runs = []
for at, alone, snr in (("alone", True, row["snr_pd90_alone_db"]), ("alone", False, row["snr_pd90_alone_db"]),
                       ("scene" if row["snr_pd90_scene_db"] is not None else "table", False, among)):
    mc = scene.monte_carlo(0, trials, seed=seed, snr_db=snr, phases="random", alone=alone)
    runs.append({"at": at, "alone": alone, **mc, "closed": scene.pd(0, snr_db=snr, phases="alone" if alone else "any")})
print(json.dumps(runs))
"""
ROOTS = ("/home/user", "/home/user/alexyudragonsword-collab")
RTOL = 1e-9
SE = re.compile(r"^(.+)_se((?:_db)?)$")     # a sampling error's key, and (groups 1 + 2) the key of the quantity it is the error of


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


def counted_record(name: str) -> Path:
    return RECORD.with_name(f"fmcw_radar_counted_scene_{name}.json")


def counted_provenance(name: str) -> dict:
    table = scene_table(name)
    return {**UPSTREAM, "command": f"python -c <tools/upstream_report.py: COUNT> {UPSTREAM['config']} {table.name} {TRIALS} {SEED}",
            "count_sha256": hashlib.sha256(COUNT.encode("utf-8")).hexdigest(), "trials": TRIALS, "seed": SEED,
            "targets": table.name, "targets_sha256": hashlib.sha256(table.read_bytes()).hexdigest()}


def regenerate(root: Path, config: str | None = None, targets: Path | None = None, count: bool = False):
    """The report of the pinned commit (``count``: its own count of the CA-CFAR on ``targets`` instead)."""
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
        if count:
            done = subprocess.run([sys.executable, "-c", COUNT, config, targets.name, str(TRIALS), str(SEED)], cwd=tmp, check=True, capture_output=True, text=True)
            return json.loads(done.stdout.strip().splitlines()[-1])
        subprocess.run([sys.executable, "tools/budget_report.py", config, *extra, "-o", str(Path(tmp) / "report.md"),
                        "--json", str(out)], cwd=tmp, check=True, capture_output=True)
        return json.loads(out.read_text(encoding="utf-8"))


def _number(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def differences(a, b, path: str = "", floor: float = 1e-300) -> list[str]:
    """Where two reports differ.  Numbers are equal to a relative ``RTOL`` (two machines sum a frame differently).

    A sampling error (``<quantity>_se`` / ``<quantity>_se_db`` beside ``<quantity>`` / ``<quantity>_db``) is the
    spread of block means of that quantity, a difference of nearly equal numbers: its round-off is the quantity's,
    not its own, so it is also equal when it is within ``RTOL`` of the *quantity* -- nothing can know the error of
    a figure better than the figure.  (fmcw_radar 0.2.45, the fast target at 45 m/s: 16 block means near 16.25 dB
    whose spread is 1.4e-5 dB give 3.5030440127e-6 on one machine and 3.5030440164e-6 on another, 1.06e-9 apart
    relatively and 3.7e-15 dB absolutely.)
    """
    if isinstance(a, dict) and isinstance(b, dict):
        out = [f"{path}/{k}: only in one" for k in sorted(set(a) ^ set(b))]
        for k in sorted(set(a) & set(b)):
            m = SE.match(k)
            of = m and m.group(1) + m.group(2)
            both = bool(of) and of in a and of in b and _number(a[of]) and _number(b[of])
            out += differences(a[k], b[k], f"{path}/{k}", RTOL * max(abs(a[of]), abs(b[of])) if both else 1e-300)
        return out
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return [f"{path}: lengths {len(a)} and {len(b)}"]
        return [d for i, (x, y) in enumerate(zip(a, b)) for d in differences(x, y, f"{path}[{i}]")]
    if isinstance(a, float) or isinstance(b, float):
        if _number(a) and _number(b):
            return [] if math.isclose(a, b, rel_tol=RTOL, abs_tol=max(floor, 1e-300)) or (math.isnan(a) and math.isnan(b)) \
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
    runs = [(None, UPSTREAM["config"], None, False)] + [(n, c, None, False) for n, c in sorted(VARIANTS.items())] + [(n, UPSTREAM["config"], scene_table(n), False) for n in SCENES] \
        + [(n, UPSTREAM["config"], scene_table(n), True) for n in COUNTED]
    for name, config, targets, count in runs:
        if count:
            record, prov = counted_record(name), counted_provenance(name)
        elif targets is not None:
            record, prov = scene_record(name), scene_provenance(name)
        else:
            record = RECORD if name is None else variant_record(name)
            prov = UPSTREAM if name is None else {**UPSTREAM, "config": config, "command": UPSTREAM["command"].replace(UPSTREAM["config"], config)}
        report = regenerate(root, config, targets, count)
        node = "counted" if count else "report"
        if args.mode == "record":
            record.parent.mkdir(parents=True, exist_ok=True)
            record.write_text(json.dumps({"_provenance": prov, node: report}, indent=1, sort_keys=True) + "\n", encoding="utf-8")
            print(f"wrote {record.relative_to(REPO)}")
            continue
        have = json.loads(record.read_text(encoding="utf-8"))
        diffs = ([] if have["_provenance"] == prov else ["_provenance differs from this tool's pin"]) \
            + differences(have[node], json.loads(json.dumps(report)))
        for d in diffs:
            print(d)
        print(f"fmcw_radar@{UPSTREAM['sha'][:7]} " + ("its own count of the CA-CFAR" if count else "budget report") + f" ({config}" + ("" if targets is None else f" --targets {targets.name}") + "): "
              + ("identical to the recorded copy" if not diffs else f"{len(diffs)} difference(s)"))
        bad += bool(diffs)
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
