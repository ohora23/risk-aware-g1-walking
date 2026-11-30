params_gap.json sha256 `6f38772755a5af504967d92886d3e1fb98cac38bf10f69c9c35f7df460217c73`

| footprint | success | falls | contact rate | clean passes | yaw in gap (deg, mean) | time (s, successes) |
|---|---|---|---|---|---|---|
| oriented | 20/20 | 0 | 0.00 | 20/20 | 87 | 24.9 |
| circular | 0/20 | 0 | 0.00 | 0/20 | nan | nan |

Caveat: the circular arm cannot pass by construction (its lethal radius 0.215 m leaves no free centers in a
0.33-0.36 m opening) and has no gap mode, so this compares the hierarchical controller against plain MPPI.
Oriented-footprint MPPI *without* the gap passer also fails (progress.txt, US-005).
