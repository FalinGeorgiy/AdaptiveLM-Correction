"""Fixed long-horizon design, shared by runner and offline verifier."""

STEPS = 2048
BATCH = 8
EVERY = 128
DEPTH = 16
WIDTH = 768
INITIAL = 4
SWITCH = 1536
SEEDS = (170931, 612499, 340219, 891317)
TARGET = 2.50
PEAK = 0.0003
ORDERS = {
    str(s): (["full", "grow"] if i in (0, 3) else ["grow", "full"])
    for i, s in enumerate(SEEDS)
}
