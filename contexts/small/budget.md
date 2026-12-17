# Conditional two-rate calculation

Median time per update including routine evaluation was 15.806 ms at four blocks and 39.447 ms at full depth. Short/full ratio r = 0.4007.

For k = candidate steps / full steps, f = fraction of candidate steps at shallow depth, and h = extra cost divided by full time, the approximation is

    T_candidate / T_full ≈ k [1 − f (1 − r)] + h

The table gives the smallest shallow fraction that satisfies the twofold timing condition. The full model must still be updated. A fraction at or above 100% rules out a valid switch in this model.

| Candidate steps / full | No extra cost | Extra cost of 5% |
|---:|---:|---:|
| 0.8 | 62.6% | 73.0% |
| 1.0 | 83.4% | 91.8% |
| 1.2 | 97.3% | infeasible |

The medians omit initial setup and the one-time verified target save. Costs need to be measured end to end for every real candidate. Faster convergence can change k, and method-specific probes can change h. The calculation does not predict quality or establish an observed speedup.
