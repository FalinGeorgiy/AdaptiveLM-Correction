"""Small top-one mixture diagnostic. Separate from the token-model study."""

WIDTH = 64
N = 768
BATCH = 16
CHECK = 128
SEEDS = (135061, 336353, 531449, 735781)
ARMS = ("D5", "M12", "D4", "M6", "Devery8", "D10", "M5", "D6", "Mevery8", "D12")
FIXED = tuple(x for x in ARMS if not x.endswith("every8"))


def order(seed):
    i = SEEDS.index(seed)
    arms = ARMS if i < 2 else ARMS[4:] + ARMS[:4]
    return arms[::-1] if i % 2 else arms


def size(arm):
    w = WIDTH
    d = 12 if arm.endswith("every8") else int(arm[1:])
    mixture = arm.startswith("M")
    active = 12 * w * w + (12 if mixture else 9) * w
    resident = active + (6 * w * w if mixture else 0)
    return 642 * w + 12 * resident, 642 * w + d * active
