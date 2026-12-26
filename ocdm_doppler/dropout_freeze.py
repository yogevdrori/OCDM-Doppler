"""
Blind dropout detector for the freeze rule (Step 15, follow-up to Part B).

Statistic: the received energy of the window, E = mean |y|^2 (|y|^2 is
already computed by every detector: no extra multiplications beyond one
addition per sample), relative to its running level L (an exponential
average of E over the windows not flagged). During a dropout only the
noise remains, so E/L falls to 1/(1 + SNR_rx) (0.55 at the WP, 0.83 at
-2 dB label, 0 noiseless); on a normal window E/L fluctuates by the
relative std of the window mean of |y|^2 (~1/sqrt(N_c) plus the slow
power variation of the signal). A window is flagged when E/L < THR.

Freeze rule: while a window is flagged the loop does not use its error:
a first-order loop keeps a_hat, a second-order loop keeps b_hat and goes
on extrapolating (a_hat += b_hat). Level: L starts at the first window's
E and is updated L += ALPHA (E - L) only on unflagged windows.
"""

from __future__ import annotations

import numpy as np

THR = 0.9
ALPHA = 0.1


class EnergyGate:
    def __init__(self, thr: float = THR, alpha: float = ALPHA):
        self.thr, self.alpha = thr, alpha
        self.L = None

    def flag(self, y) -> tuple[bool, float]:
        """(dropout flagged, ratio E/L) for the window y; updates L."""
        E = float(np.mean(np.abs(y) ** 2))
        if self.L is None:
            self.L = E
            return False, 1.0
        r = E / self.L if self.L > 0 else 0.0
        f = r < self.thr
        if not f:
            self.L += self.alpha * (E - self.L)
        return f, r
