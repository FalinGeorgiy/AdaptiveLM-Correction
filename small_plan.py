"""Small capacity screen. This file is independent of the longer benchmark."""

import math

WIDTH = 96
DEPTH = 12
SHORT = 4
BATCH = 64
STEPS = 6144
CHECK = 256
SEED = 196907
ARMS = ("four", "full")
MIDDLE = ("eight", "six")
BACKENDS = ("graph", "eager")
DEPTHS = {
    "four": SHORT,
    "six": 6,
    "eight": 8,
    "full": DEPTH,
    "graph": DEPTH,
    "eager": DEPTH,
}
TARGET = 1.65
ACCURACY = 0.69
MARGIN = 0.005
PEAK = 0.003
WARM = 128


def reached(row):
    return row["bpb"] <= TARGET and row["accuracy"] >= ACCURACY


def rate(step):
    if not 1 <= step <= STEPS:
        raise ValueError("Invalid training step")
    if step <= WARM:
        return PEAK * step / WARM
    fraction = (step - WARM) / (STEPS - WARM)
    return PEAK * (0.55 + 0.45 * math.cos(math.pi * fraction))


SCHEDULES = {
    "staged": ((0, 4), (2048, 6), (3072, 8), (4096, 12)),
    "late": ((0, 4), (5376, 12)),
}
GROWTH = tuple(SCHEDULES)
LOCAL = ("renew", "early")
SCHEDULES.update(renew=SCHEDULES["staged"], early=((0, 4), (512, 12)))


def local_rate(step, start):
    if start == 0:
        return rate(step)
    age = step - start
    if age <= 0:
        return 0.0
    if age <= WARM:
        return PEAK * age / WARM
    fraction = (age - WARM) / (STEPS - start - WARM)
    return PEAK * (0.55 + 0.45 * math.cos(math.pi * fraction))


def active(arm, step):
    if not 1 <= step <= STEPS:
        raise ValueError("Invalid update")
    if arm in DEPTHS:
        return DEPTHS[arm]
    return next(d for start, d in reversed(SCHEDULES[arm]) if start < step)


def count(arm, block):
    if arm in DEPTHS:
        return STEPS if block < DEPTHS[arm] else 0
    return next(STEPS - start for start, d in SCHEDULES[arm] if block < d)
