"""Frozen confirmatory screen. Run IDs and criteria are fixed before GPU use."""

SEEDS = (118043, 296117, 637871, 859769)
FIXED = ("4", "6", "8", "10", "12")
GROW = "8to12"
ARMS = (*FIXED, GROW)
AFTER = 2048
STEPS = 6144
INTERVAL = 256
BPB = 1.65
ACCURACY = 0.69


def order(seed):
    # Reverse each order on the paired allocation to balance run position.
    i = SEEDS.index(seed)
    arms = (
        ("4", "10", GROW, "8", "12", "6")
        if i < 2
        else ("12", "8", "6", "4", "10", GROW)
    )
    return arms[::-1] if i % 2 else arms


def depth(arm, step):
    if arm not in ARMS or not 1 <= step <= STEPS:
        raise ValueError("Invalid arm or update")
    return (8 if step <= AFTER else 12) if arm == GROW else int(arm)


def meets(arm, step, loss, acc):
    return (arm != GROW or depth(arm, step) == 12) and loss <= BPB and acc >= ACCURACY
