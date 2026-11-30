params_perc.json sha256 `a1e51994a44127892321679e93daec9ff11b4414caa2e8385e3e1a65c9202cdd`  
params_gap_perc.json sha256 `a5b5dea64f7ed70fc58c9ae0f3f3ec5c27f3e1f7e7f09d5b4752845595eeb927`

| scenario | method | success | falls | contact rate | min clearance to top-severity (m, mean / worst) | risk exposure | time (s, successes) | max pose error (m) | goal error (m) |
|---|---|---|---|---|---|---|---|---|---|
| corridor | GT map (ours3d, reference) | 20/20 | 0 | 0.00 | 1.73 / 0.96 | 2.14 | 13.0 | 0 | - |
| corridor | perc3d | 20/20 | 0 | 0.00 | 2.00 / 1.18 | 1.75 | 14.7 | 0.00 | 0.27 |
| corridor | perc2d | 20/20 | 0 | 0.00 | 1.95 / 1.18 | 1.81 | 14.4 | 0.00 | 0.28 |
| corridor | perc3d_drift | 20/20 | 0 | 0.00 | 2.05 / 1.22 | 1.60 | 14.6 | 0.27 | 0.44 |
| shelf | GT map (ours3d, reference) | 20/20 | 0 | 0.00 | 0.49 / 0.40 | 8.15 | 14.7 | 0 | - |
| shelf | perc3d | 20/20 | 0 | 0.00 | 0.49 / 0.44 | 8.46 | 16.9 | 0.00 | 0.29 |
| shelf | perc2d | 20/20 | 0 | 0.05 | 0.32 / 0.18 | 9.83 | 14.2 | 0.00 | 0.28 |
| shelf | perc3d_drift | 20/20 | 0 | 0.00 | 0.49 / 0.44 | 9.18 | 17.5 | 0.27 | 0.32 |
| gap | GT map (ours3d, reference) | 20/20 | 0 | 0.00 | - | 8.33 | 22.3 | 0 | - |
| gap | perc3d | 20/20 | 0 | 0.00 | - | 7.93 | 27.4 | 0.00 | 0.27 |
| gap | perc3d_drift | 19/20 | 0 | 0.00 | - | 8.25 | 27.4 | 0.28 | 0.45 |
