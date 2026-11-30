params_gap.json sha256 `fb9ba3aa6c85c4f6cb6ee2c362f18c2718e5c2642674c07da2b1be31a9795424`

| footprint | success | falls | contact rate | clean passes | yaw in gap (deg, mean) | time (s, successes) |
|---|---|---|---|---|---|---|
| oriented | 20/20 | 0 | 0.00 | 20/20 | 87 | 24.3 |
| circular | 0/20 | 0 | 0.30 | 0/20 | nan | nan |

Caveat: the circular arm cannot pass by construction (its lethal radius 0.215 m leaves no free centers in a
0.33-0.36 m opening) and has no gap mode, so this compares the hierarchical controller against plain MPPI.
Oriented-footprint MPPI *without* the gap passer also fails (progress.txt, US-005).
