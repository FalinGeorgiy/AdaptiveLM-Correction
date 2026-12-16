"""Fixed validation screen and held-out comparisons."""

TARGET = 2.740
STEPS = 96
EVERY = 8
SCREEN = ("wide", "late", "middle", "compact", "previous")
SWITCH = {"previous": 0, "wide": 0, "middle": 48, "late": 80, "compact": 96}
SEEDS = (452761, 774193, 336937, 931571)


def choose(screen):
    """Lower mean of the last three validation losses, shorter timer as tiebreaker."""
    if set(screen) != set(SCREEN) or any("test" in r for r in screen.values()):
        raise ValueError("Selection requires the complete validation-only screen")

    def score(mode):
        r = screen[mode]
        return sum(e["bpb"] for e in r["curve"][-3:]) / 3, r["elapsed_s"]

    return min(("middle", "late"), key=score)


def orders(choice):
    if choice not in ("middle", "late"):
        raise ValueError("Unknown screen winner")
    return {
        str(s): (["wide", choice] if i in (0, 3) else [choice, "wide"])
        for i, s in enumerate(SEEDS)
    }
