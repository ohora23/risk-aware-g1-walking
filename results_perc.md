params_perc.json sha256 `a1e51994a44127892321679e93daec9ff11b4414caa2e8385e3e1a65c9202cdd`  
params_gap_perc.json sha256 `b2db09ddc757dec62fb0f1fb6908e75aeb82bd8398bb081d799c07ee40d2306e`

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
| gap | GT map (ours3d, reference) | 20/20 | 0 | 0.00 | - | 8.93 | 24.3 | 0 | - |
| gap | perc3d | 19/20 | 0 | 0.05 | - | 12.06 | 31.7 | 0.00 | 0.49 |
| gap | perc3d_drift | 18/20 | 0 | 0.10 | - | 12.51 | 29.5 | 0.28 | 0.64 |
