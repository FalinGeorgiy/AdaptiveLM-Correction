"""Balanced comparisons on a fresh test set, keeping the D training inputs."""

SCALE = 0.8
COMPACT_PEAK = 1.5e-7
TARGET = 2.590
SEEDS = (960317, 405619, 421139, 821711)
ORDERS = {
    str(s): (["wide", "late"] if i in (0, 3) else ["late", "wide"]) + ["compact"]
    for i, s in enumerate(SEEDS)
}

# Compare complete recipes using a third set of test files.
RECIPE_TARGET = 2.640
RECIPE_ORDERS = {
    str(s): (["late", "wide"] if i in (0, 3) else ["wide", "late"])
    for i, s in enumerate((708331, 395459, 151433, 875339))
}
