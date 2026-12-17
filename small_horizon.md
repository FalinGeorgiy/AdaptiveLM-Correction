# Does a longer full-depth tail change the outcome?

Exploratory follow-up after the fixed depths and three offline forks. The short and longer branch labels all favored staying. Extend the prescribed staged trajectory to the end of a new, uninterrupted run without diagnostic forks. Also test the previously proposed fixed late switch. Neither run makes an online choice.

- Staged first. Enable six after update 2,048, eight after 3,072 and twelve after 4,096. Train all twelve for the last 2,048 steps.
- Late second. Four through 5,376, then twelve for 768 steps.

Start again at the original seed and order with the same hashes, learning rate, optimizer and joint development target. Verify logits before every transfer. Check all optimizer counters. Count all transfers and verification. Only a target checkpoint with all twelve blocks active and updated can qualify. If either measurement is missing, never calculate a time ratio for that pair. Keep the end-of-pass comparison against four, the best fixed target achiever and full depth. Require no higher BPB and no lower accuracy for endpoint parity. Compute estimates are separate from timers.

Use `python -Bu small_train.py --growth --data data/small --download --out reproduction/small-04`. Different allocations can have different loads. Compare timing of the shared prefix. This screen uses one development seed, no independent test or per-depth tuning. It cannot certify noninferiority, identify the best switch or prove a speedup.
