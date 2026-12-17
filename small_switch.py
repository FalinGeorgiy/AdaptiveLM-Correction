"""Development rules fixed separately from the capacity comparison."""

import math

import small_plan as p

ARMS = ("late", "auto")
LATE = 5376
TUNE_SHA = "134dfa113cd6357f7d3494ffb402870f3b9be1ebef2a145a31777da5ada2512d"


def decide(arm, step, losses):
    if arm not in ARMS or not (0 < step <= p.STEPS and step % p.CHECK == 0):
        raise ValueError("Invalid arm or step")
    if arm == "late":
        return step == LATE
    if len(losses) * p.CHECK != step or not all(0 <= v < math.inf for v in losses):
        raise ValueError("Incomplete controller signal")
    if step < 2048 + p.CHECK or step == p.STEPS:
        return False
    lag = 1024 // p.CHECK
    return all(losses[-j - lag] - losses[-j] < 0.1 for j in (1, 2))
