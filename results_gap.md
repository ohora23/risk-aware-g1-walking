params_gap.json sha256 `75693ca984a8f3974e0d9afe9913d1c712353a64a3864e54c4b1add4e7b37afa`

| footprint | success | falls | contact rate | clean passes | yaw in gap (deg, mean) | time (s, successes) |
|---|---|---|---|---|---|---|
| oriented | 20/20 | 0 | 0.00 | 20/20 | 88 | 22.3 |
| circular | 0/20 | 0 | 0.80 | 0/20 | nan | nan |

Caveat: the circular arm cannot pass by construction (its lethal radius 0.215 m leaves no free centers in a
0.33-0.36 m opening) and has no gap mode, so this compares the hierarchical controller against plain MPPI.
Oriented-footprint MPPI *without* the gap passer also fails (progress.txt, US-005).
