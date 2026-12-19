#!/usr/bin/env python3
"""Example 04: the scene (milestone 2) -- what the comparison table keeps when the target is not one slow point.

Step 1, velocity ambiguity:

1. The unambiguous velocity of every row.
2. A target faster than that on row B's map: where it shows and how far
   under a target at rest (the turn inside a packet, the walk in range over
   the frame); closed form and waveform.
3. How many times it folded, decided inside the packet on the TRN field's
   correlation windows: the SNR that takes, closed form and counted.
4. The frame as two sub-bursts with packet intervals 4 : 5: what it costs,
   and the velocity both readings agree on.

    python examples/04_scene.py

About 20 s.  ``tools/example_drift.py`` compares the output with
``examples/expected/04_scene.txt``.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from jcas60 import scene  # noqa: E402

if __name__ == "__main__":
    sys.stdout.write(scene.render())
