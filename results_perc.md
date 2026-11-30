params_perc.json sha256 `eccb634403cc06fde374f7116a4d8ee1fc3fd7347a07c2106fce54a15d51f3d2`  
params_gap_perc.json sha256 `39d6359265b84a026a379eb41356dedfcf93a3ae92be22f189858c25968edcd2`

| scenario | method | success | falls | contact rate | min clearance to top-severity (m, mean / worst) | risk exposure | time (s, successes) | max pose error (m) | goal error (m) |
|---|---|---|---|---|---|---|---|---|---|
| corridor | GT map (ours3d, reference) | 20/20 | 0 | 0.00 | 1.75 / 0.99 | 2.01 | 13.6 | 0 | - |
| corridor | perc3d | 20/20 | 0 | 0.00 | 2.04 / 1.22 | 1.75 | 15.4 | 0.00 | 0.29 |
| corridor | perc2d | 20/20 | 0 | 0.00 | 2.01 / 1.22 | 1.91 | 15.1 | 0.00 | 0.28 |
| corridor | perc3d_drift | 20/20 | 0 | 0.00 | 2.09 / 1.27 | 1.58 | 15.3 | 0.27 | 0.45 |
| shelf | GT map (ours3d, reference) | 20/20 | 0 | 0.00 | 0.49 / 0.44 | 8.08 | 15.3 | 0 | - |
| shelf | perc3d | 20/20 | 0 | 0.00 | 0.49 / 0.42 | 8.91 | 18.1 | 0.00 | 0.29 |
| shelf | perc2d | 20/20 | 0 | 0.00 | 0.33 / 0.22 | 9.78 | 14.9 | 0.00 | 0.29 |
| shelf | perc3d_drift | 20/20 | 0 | 0.00 | 0.49 / 0.43 | 9.95 | 18.8 | 0.27 | 0.36 |
| gap | GT map (ours3d, reference) | 20/20 | 0 | 0.00 | - | 8.90 | 24.9 | 0 | - |
| gap | perc3d | 20/20 | 0 | 0.00 | - | 10.29 | 33.9 | 0.00 | 0.29 |
| gap | perc3d_drift | 17/20 | 0 | 0.05 | - | 13.49 | 33.7 | 0.27 | 0.82 |
