"""Fixed training budget, arm order and learning-rate calibration constants."""

ARMS = ("wide", "wide-auto", "grow", "grow-auto")
SEEDS = (791, 801, 811, 792, 802, 812)
# A mirrored second run reverses each within-split ordering.
ORDERS = {
    str(s): [ARMS[(j + i % 3) % 4] for j in ((0, 1, 3, 2) if i < 3 else (2, 3, 1, 0))]
    for i, s in enumerate(SEEDS)
}
PROBE_RATE = 1e-5
TARGET_KL = 5e-5
MIN_RATE = 1e-8
MAX_RATE = 3e-4


def split(seed):
    if seed not in SEEDS:
        raise ValueError("Unexpected seed")
    return "abc"[(seed - 791) // 10]
