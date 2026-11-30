params.json `3ba09cb806a77330…`, params_perc.json `eccb634403cc06fd…` (v2, unchanged)

| method | success | falls | person contact | min distance to person (m): mean / p10 / worst | < 0.5 m | risk exposure | time (s, successes) |
|---|---|---|---|---|---|---|---|
| ours3d | 25/30 | 5 | 23/30 | 0.27 / 0.16 / 0.06 | 1.00 | 12.48 | 17.4 |
| ours3d_nopred | 28/30 | 2 | 16/30 | 0.30 / 0.10 / 0.07 | 0.97 | 10.64 | 15.9 |
| binary2d | 28/30 | 2 | 13/30 | 0.32 / 0.17 / 0.05 | 0.90 | 10.04 | 15.4 |
| ours4d | 30/30 | 0 | 11/30 | 0.40 / 0.15 / 0.06 | 0.77 | 6.12 | 14.1 |
| perc3d | 30/30 | 0 | 14/30 | 0.48 / 0.27 / 0.13 | 0.53 | 4.52 | 16.6 |
| perc4d | 30/30 | 0 | 7/30 | 0.66 / 0.34 / 0.12 | 0.30 | 2.87 | 15.8 |

Corridor regression (20 seeds):

- ours4d: success 20/20, contacts 0, falls 0, min person distance 0.92 m, time 13.6 s
- perc4d: success 20/20, contacts 0, falls 0, min person distance 1.22 m, time 15.3 s
