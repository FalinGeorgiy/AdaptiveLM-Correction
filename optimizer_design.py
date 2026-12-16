"""One fixed budget and a balanced order for the initialization by optimizer study."""

ARMS = ("random-adamw", "adaptive-adamw", "random-muon", "adaptive-muon")
ORDERS = {
    str(seed): [ARMS[(i + j) % 4] for j in (0, 1, 3, 2)]
    for i, seed in enumerate((751, 761, 752, 762))
}
PEAK = 0.0003
MUON_MULTIPLIER = 20


def split(seed):
    if str(seed) not in ORDERS:
        raise ValueError("Unexpected seed")
    return "a" if seed < 760 else "b"
