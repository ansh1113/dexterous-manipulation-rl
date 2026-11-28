Mean ± std across seeds; each seed evaluated on 200 episodes per protocol (cube, randomized physics).

| Variant | Seeds | Success, full SO(3) (%) | Success, < 90° (%) | Drop rate (%) | Final error (°) | Goals in a row (20 s) | Action jitter ‖Δa‖² | Steps to 50% goal success on full SO(3) (M) |
|---|---|---|---|---|---|---|---|---|
| Full system | 3 | 97.5 ± 2.2 | 97.7 ± 0.8 | 2.5 ± 2.2 | 4.7 ± 2.5 | 10.70 ± 0.91 | 5.414 ± 0.227 | 66 ± 6 |
| No domain randomization | 3 | 84.8 ± 2.3 | 85.7 ± 1.9 | 14.3 ± 2.4 | 15.6 ± 2.3 | 6.86 ± 0.56 | 6.429 ± 0.323 | 35 ± 10 |
| No curriculum | 3 | 98.0 ± 0.5 | 97.7 ± 1.5 | 2.0 ± 0.5 | 4.7 ± 0.9 | 11.51 ± 0.49 | 5.682 ± 0.057 | 52 ± 0 |
| Symmetric critic | 3 | 95.7 ± 1.0 | 96.7 ± 1.3 | 4.0 ± 0.9 | 7.1 ± 0.5 | 9.55 ± 0.29 | 5.266 ± 0.397 | 70 ± 12 |
| No smoothness penalty | 3 | 97.2 ± 1.2 | 97.7 ± 0.3 | 2.8 ± 1.2 | 5.7 ± 1.5 | 10.31 ± 0.86 | 6.166 ± 0.360 | 69 ± 6 |
| Full + latency randomization | 3 | 87.2 ± 1.5 | 90.2 ± 1.3 | 11.7 ± 1.0 | 16.8 ± 0.8 | 5.11 ± 0.27 | 4.870 ± 0.248 | 178 ± 6 |

| Variant | Evaluated on | Success, full SO(3) (%) | Drop rate (%) | Goals in a row (20 s) |
|---|---|---|---|---|
| Full system | nominal physics | 95.0 ± 0.5 | 4.3 ± 0.8 | 12.89 ± 0.46 |
| Full system | randomized physics | 97.5 ± 2.2 | 2.5 ± 2.2 | 10.70 ± 0.91 |
| No domain randomization | nominal physics | 98.3 ± 1.2 | 1.7 ± 1.2 | 14.90 ± 0.46 |
| No domain randomization | randomized physics | 84.8 ± 2.3 | 14.3 ± 2.4 | 6.86 ± 0.56 |
