# Does a short branch predict the value of more depth?

Development diagnostic only. This experiment follows the four versus twelve capacity screen and uses its exact seed, train and signal arrays, width, initialization and optimizer. Evaluate three prescribed origins. Train four through step 2,048, six through 3,072 and eight through 4,096. At each origin compare staying with the next depth (4 → 6, 6 → 8, 8 → 12). The prescribed path is independent of branch outcomes. These origins share one trajectory.

Save parameters, AdamW including all moments and counters, stream offset, active depth, Python, NumPy, CPU and CUDA RNG state in memory. Restore that state before each branch. Verify equality of logits on a two-row probe before expanding. Use only train batches for updates and signal for scoring. Reverse branch order at the middle origin. The controller does not use watch or test.

Give the stay branch 64 updates for the short decision and 512 cumulative updates for the longer check. For the growing branch take the largest whole number of updates under the same estimated training FLOP budget, starting at the same row. This gives fewer data to the deeper branch. Include losses immediately after activation in the trajectory, without a free settling period. The cost proxy is three times the forward matrix products including attention and the vocabulary head. Report actual work and seconds, with no interpolation. The measured total includes both paths, snapshots, rollback, controller evaluations and switching. Common setup and external diagnostic hashes are outside the fork timer.

Select growth only when its BPB improves over origin, beats staying by at least 0.005, accuracy is no lower than staying and gain per estimated training FLOP is greater. Validate this decision on the longer horizon without changing the short decision. No online speedup can be inferred from this replay. A short decision can miss delayed benefits. Three related decision points cannot estimate a general success probability.

```sh
python -Bu small_forks.py --data data/small --download
```

Offline replay restores the origin after each comparison. The separate online primitive runs only the short probes and retains the winning checkpoint, including its cursor. Both branches count as executed work. A production policy needs held-out projects, fresh paired seeds, probe overhead and a comparison with fixed schedules. The lookahead is a way to collect decision labels for a cheaper policy.
