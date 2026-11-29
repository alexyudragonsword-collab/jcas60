#!/usr/bin/env python3
"""Example 03: a receive array (milestone 1, second step).

Example 02 put N power amplifiers on the transmit side.  Here N receive
chains sit behind N elements, each with its own ADC, all on one LO, and the
beams are formed afterwards:

1. Three ways to spend N elements -- receive only, transmit swept, both --
   under both regulatory readings and at the same air time.
2. The simulated chains combined: the SNR, and how well one frame tells the
   target's direction (against the Cramer-Rao bound).
3. The transmit leakage in every chain.
4. A null on the leakage: by projection and adaptively.
5. Two leakage paths: the direct one and a near reflector.
6. The direction after a null.
7. The target in the adaptive weights' own training cells.

    python examples/03_receive_array.py

About 210 s.  ``tools/example_drift.py`` compares the output with
``examples/expected/03_receive_array.txt``.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from jcas60 import rxarray  # noqa: E402

if __name__ == "__main__":
    sys.stdout.write(rxarray.render())
