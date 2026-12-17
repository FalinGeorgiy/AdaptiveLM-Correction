"""Small-model capacity screen. No GPU-study parameters are selected here."""

WIDTH = 64
BATCH = 8
STEPS = 12288
CHECK = 512
TUNE = 2048
DEV_SEED = 69031
SEEDS = (86417, 19763, 78401, 35173)
DEPTHS = (4, 8)
# Peak, warmup and residual projection scale. This screen compares recipes.
GRID = ((0.0015, 128, 1.0), (0.0015, 256, 0.5), (0.003, 128, 0.5), (0.003, 256, 1.0))
TARGET = 2.0
LIMIT = 120.0


def order(i):
    return DEPTHS if i in (0, 3) else DEPTHS[::-1]
