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
DEPTHS = {"four": SHORT, "six": 6, "eight": 8, "full": DEPTH}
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
