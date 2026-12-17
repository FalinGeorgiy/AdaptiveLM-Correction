"""Fixed protocol for depth selection using a dedicated validation split."""

import math

STEPS = 8192
CHECK = 256
BATCH = 8
SHORT = 4
HISTORY = 1024
MIN_STEP = 2048
THRESHOLD = 0.10
MARGIN = 0.005
TARGET = 1.80
SEED = 425863
SHAPES = {"114M": (768, 16), "303M": (1024, 24)}
ORDER = ("auto", "four", "full")


def switch_at(curve):
    """Stop at the first two consecutive small trailing gains, or keep waiting."""
    window = HISTORY // CHECK
    hits = 0
    for i, row in enumerate(curve):
        loss = row["signal"]["bpb"]
        if row["step"] != i * CHECK or not 0 <= loss < math.inf:
            raise ValueError("Invalid signal trajectory")
        if row["step"] >= MIN_STEP:
            gain = curve[i - window]["signal"]["bpb"] - loss
            hits = hits + 1 if gain < THRESHOLD else 0
            if hits == 2:
                return row["step"]
    return None


def factor(age, depth):
    """Identical local learning-rate rule for upper blocks in both long arms."""
    if age < 1 or depth <= SHORT:
        raise ValueError("Invalid active age or depth")
    return min(age / 128, 1.0) / math.sqrt(depth - SHORT)


def crossing(deep, four, after):
    """First qualifying grid point in a sequence of three matched checks."""
    streak = 0
    for a, b in zip(deep, four, strict=True):
        if a["step"] != b["step"]:
            raise ValueError("Different evaluation steps")
        ok = (
            a["step"] > after
            and b["watch"]["bpb"] - a["watch"]["bpb"] >= MARGIN
            and a["watch"]["accuracy"] >= b["watch"]["accuracy"]
        )
        streak = streak + 1 if ok else 0
        if streak == 3:
            return a["step"] - 2 * CHECK
    return None


def base_rate(step):
    if not 1 <= step <= STEPS:
        raise ValueError("Invalid training step")
    if step <= 128:
        return 0.0003 * step / 128
    cooldown = STEPS * 3 // 4
    progress = max(0, step - cooldown) / (STEPS - cooldown)
    return 0.0003 * (0.55 + 0.45 * math.cos(math.pi * progress))
