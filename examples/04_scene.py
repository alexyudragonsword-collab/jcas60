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
5. The packets re-aligned by the fold, one map per hypothesis: what comes
   back on the map of the target's own fold, and how strong its copy is on
   the next ones; closed form and waveform.
6. Detecting on those maps, a cell reporting the largest of them: what the
   search costs every target in threshold, and how often the largest is the
   wrong fold; closed form and counted.
7. Every Doppler row re-aligned by its own velocity as well (a keystone
   transform, with the fold): sections 5 and 6 over again on those maps,
   the simulator's noise re-aligned row by row.

Step 2, a person as several scatterers:

8. The table's -10 dBsm shared out over head, torso and legs as a
   measurement shares it, the legs moving as a walk moves them: where each
   point lands on rows B, A and C, the strongest cell against one point of
   the whole RCS (closed form and waveform), how it beats, what the
   person's own parts do to the CA-CFAR's training cells, and what
   detection then needs (closed form, and the CA-CFAR run on noise maps).

Step 3, a plane near the target:

9. A smooth wall beside the target as a mirror: the image as a second
   target where the map tells the two apart, and the target's cell fading
   where it does not (closed form and waveform; closed form, and the
   CA-CFAR run on noise maps); the wall's distance, the target's range,
   the wall's material and the antenna's pattern; the floor; a wall facing
   the radar (its own echo, and the target's image behind it).

Step 4, clutter that moves:

10. A ceiling fan over the line of sight, its blades as points going round
    (a path whose rate changes over the frame): where it lands (closed form
    and waveform), whether it is taken for targets and what the target
    beside it then needs (closed form, and the CA-CFAR run on noise maps);
    its RCS -- which has no source -- swept, other fans; a curtain as the
    windblown spectrum on the velocity axis (closed form only).

Step 5, row A on the same scenes:

11. The scenes of sections 8-10 as lists of steady targets, and what
    fmcw_radar's own report says of each list (recorded at the pin, like row
    A's own): every point's SNR alone, where it reads on the map, the
    strongest other point's skirt in its cell -- beside this library's map
    of row A; and what the report does not say (a threshold with the scene
    in the training cells: those keep the closed form only).

After the steps:

12. Where in its cell the target lies: section 9's wall half a metre aside
    with the grid slid over a cell, rows B and A read one way (both on two
    roads).
13. The person, the wall and the fan in one scene: whether the costs of
    sections 8-10 may be added, and the person anywhere in its cell beside
    the wall (row B on two roads, row A closed form only).

    python examples/04_scene.py

About ten minutes.  ``tools/example_drift.py`` compares the output with
``examples/expected/04_scene.txt``.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from jcas60 import scene  # noqa: E402

if __name__ == "__main__":
    sys.stdout.write(scene.render())
