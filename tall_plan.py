"""One fixed-budget pass over 100,663,296 real targets per arm."""

SEEDS = (137873, 539261, 947851)
DEPTH = 24
WIDTH = 320
BATCH = 64
N = 12288
FIXED = ("1", "2", "3", "4", "6", "8", "12", "24")
ARMS = FIXED + ("prefix", "grad")
PULSE = 16
PERIOD = 256
FINISH = 128
SAVE = 1536
LR = 0.0006
TARGET = (1.65, 0.55)
DROP = 0.02
VOCAB_SHA = "d664f6ec1c832af941075f431bd45586939cdd31968d9382118c7b1c85ea8f76"


def order(seed):
    a = ("4", "grad", "2", "8", "24", "prefix", "1", "6", "3", "12")
    b = ("prefix", "12", "3", "1", "grad", "6", "4", "24", "8", "2")
    return (a, a[::-1], b)[SEEDS.index(seed)]


def intervals(arm, a, mask):
    if arm not in ARMS or not (0 <= a < N and a % PERIOD == 0):
        raise ValueError("Invalid arm or interval")
    end = a + PERIOD
    if arm in FIXED:
        return [(a, end, tuple(range(int(arm))))]
    sparse = (0, 1) if arm == "prefix" else mask
    if len(sparse) != 2 or sparse[0] != 0 or not 1 <= sparse[1] < DEPTH:
        raise ValueError("Invalid mask")
    full = tuple(range(DEPTH))
    stop = min(end, N - FINISH)
    result = [(a, a + PULSE, full), (a + PULSE, stop, sparse)]
    if stop < end:
        result.append((stop, end, full))
    return result


def target(bpb, accuracy):
    return bpb <= TARGET[0] and accuracy >= TARGET[1]
