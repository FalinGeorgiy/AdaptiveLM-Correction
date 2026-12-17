"""Prespecified selective-training schedules. One-based update indices."""

SEEDS = (171137, 373397, 571399, 771427)
FIXED = ("4", "5", "6", "10", "12")
SELECTIVE = ("freeze", "every8", "every4")
ARMS = FIXED + SELECTIVE
DROP = 0.02
SIZES = {
    "small": (96, 4, 256, 64, 6144, 256, 0.003),
    "tokens": (1408, 11, 4096, 8, 1024, 128, 0.0003),
}


def order(seed):
    a = ("6", "every8", "12", "freeze", "4", "10", "every4", "5")
    b = ("every4", "4", "10", "5", "freeze", "12", "6", "every8")
    return (a, a[::-1], b, b[::-1])[SEEDS.index(seed)]


def phase(arm, step, n):
    if arm not in ARMS or not 1 <= step <= n or n % 8:
        raise ValueError("Invalid arm or update")
    if arm in FIXED:
        return int(arm), False
    if arm == "freeze":
        return 12, step > n // 8
    period = 8 if arm == "every8" else 4
    return (12 if step % period == 0 else 4), False


def counts(arm, n):
    # Embeddings, blocks 0 to 11, final norm and output head.
    if arm == "freeze":
        return [n // 8] * 11 + [n] * 3
    if arm in FIXED:
        return [n] + [n] * int(arm) + [0] * (12 - int(arm)) + [n]
    if arm not in SELECTIVE:
        raise ValueError(arm)
    return [n] * 5 + [n // (8 if arm == "every8" else 4)] * 8 + [n]


def evaluation_depth(arm):
    return int(arm) if arm in FIXED else 12
