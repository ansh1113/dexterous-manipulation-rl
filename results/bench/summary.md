# Standard benchmark: single-goal success (%), full SO(3), 100 episodes per object per seed

Same conditions for every policy: configs/gpu.yaml randomization ranges + fixed actuation delay. Seed means; ± = std across seeds.


## Delay 0 ms

| policy | cube | sphere | cylinder | l_block | capsule | ellipsoid | dumbbell | jack | mean |
|---|---|---|---|---|---|---|---|---|---|
| v1 (1 seed) | 100 | 98 | 93 | 53 | 69 | 85 | 20 | 82 | 75.0 |
| latency ablation (s0) | 96 | 97 | 80 | 24 | 47 | 73 | 18 | 70 | 63.1 |
| v2 (3 seeds) | 86 | 92 | 87 | 51 | 65 | 70 | 31 | 81 | 70.4 ± 1.4 |
| v3 (3 seeds) | 98 | 99 | 92 | 52 | 71 | 86 | 28 | 89 | 76.8 ± 0.8 |
| v4 @ 2.0B (3 seeds) | 99 | 100 | 95 | 59 | 78 | 88 | 31 | 90 | 80.0 ± 2.1 |
| **v4 @ 2.8B (3 seeds, final)** | 98 | 98 | 92 | 69 | 81 | 88 | 39 | 87 | 81.5 ± 1.3 |

## Delay 50 ms

| policy | cube | sphere | cylinder | l_block | capsule | ellipsoid | dumbbell | jack | mean |
|---|---|---|---|---|---|---|---|---|---|
| v1 (1 seed) | 21 | 23 | 13 | 6 | 2 | 2 | 2 | 2 | 8.9 |
| latency ablation (s0) | 87 | 89 | 66 | 19 | 45 | 61 | 10 | 52 | 53.6 |
| v2 (3 seeds) | 80 | 85 | 76 | 39 | 56 | 56 | 27 | 63 | 60.2 ± 0.1 |
| v3 (3 seeds) | 91 | 94 | 76 | 36 | 50 | 65 | 12 | 70 | 61.9 ± 0.7 |
| v4 @ 2.0B (3 seeds) | 92 | 94 | 86 | 39 | 56 | 69 | 20 | 79 | 66.9 ± 2.0 |
| **v4 @ 2.8B (3 seeds, final)** | 94 | 94 | 87 | 44 | 64 | 75 | 26 | 75 | 69.8 ± 1.3 |

## Delay 100 ms

| policy | cube | sphere | cylinder | l_block | capsule | ellipsoid | dumbbell | jack | mean |
|---|---|---|---|---|---|---|---|---|---|
| v1 (1 seed) | 0 | 1 | 0 | 0 | 1 | 0 | 0 | 0 | 0.2 |
| latency ablation (s0) | 80 | 76 | 54 | 13 | 30 | 39 | 5 | 46 | 42.9 |
| v2 (3 seeds) | 72 | 72 | 63 | 34 | 38 | 45 | 21 | 57 | 50.1 ± 3.4 |
| v3 (3 seeds) | 75 | 66 | 49 | 12 | 19 | 41 | 7 | 50 | 39.8 ± 1.9 |
| v4 @ 2.0B (3 seeds) | 78 | 74 | 57 | 20 | 29 | 39 | 13 | 54 | 45.4 ± 2.8 |
| **v4 @ 2.8B (3 seeds, final)** | 78 | 79 | 65 | 28 | 36 | 50 | 15 | 57 | 51.0 ± 3.3 |
