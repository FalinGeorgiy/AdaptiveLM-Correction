"""Balanced order for four methods, shared by the runner and offline report."""

METHODS = ("full", "count", "context", "direct")
SEEDS = (711, 721, 712, 722, 713, 723, 714, 724)


def split(seed):
    if seed not in SEEDS:
        raise ValueError("Unexpected seed")
    return "a" if seed < 720 else "b"


def order(seed):
    # Each arm appears once at each position and follows every other arm once.
    offset = seed % 10 - 1 + (2 if split(seed) == "b" else 0)
    return [METHODS[(offset + j) % 4] for j in (0, 1, 3, 2)]


ORDERS = {str(seed): order(seed) for seed in SEEDS}
