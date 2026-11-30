# Standard benchmark: single-goal success (%), full SO(3), 100 episodes per object per seed

Same conditions for every policy: configs/gpu.yaml randomization ranges + fixed actuation delay. Seed means; ± = sample std across seeds. The final policy is v5 (v1 → v3 → v4 → v5 fine-tuning chain; v2 was a separate from-scratch run).


## Delay 0 ms

| policy | cube | sphere | cylinder | l_block | capsule | ellipsoid | dumbbell | jack | mean |
|---|---|---|---|---|---|---|---|---|---|
| v1 (1 seed) | 100 | 98 | 93 | 53 | 69 | 85 | 20 | 82 | 75.0 |
| latency ablation (1 seed) | 96 | 97 | 80 | 24 | 47 | 73 | 18 | 70 | 63.1 |
| v2 (3 seeds) | 86 | 92 | 87 | 51 | 65 | 70 | 31 | 81 | 70.4 ± 1.4 |
| v3 (3 seeds) | 98 | 99 | 92 | 52 | 71 | 86 | 28 | 89 | 76.8 ± 0.8 |
| v4 @ 2.0B (3 seeds) | 99 | 100 | 95 | 59 | 78 | 88 | 31 | 90 | 80.0 ± 2.1 |
| v4 @ 2.8B (3 seeds) | 98 | 98 | 92 | 69 | 81 | 88 | 39 | 87 | 81.5 ± 1.3 |
| **v5 (final, 3 seeds)** | 99 | 98 | 93 | 69 | 84 | 90 | 43 | 88 | **83.0 ± 0.9** |

## Delay 50 ms

| policy | cube | sphere | cylinder | l_block | capsule | ellipsoid | dumbbell | jack | mean |
|---|---|---|---|---|---|---|---|---|---|
| v1 (1 seed) | 21 | 23 | 13 | 6 | 2 | 2 | 2 | 2 | 8.9 |
| latency ablation (1 seed) | 87 | 89 | 66 | 19 | 45 | 61 | 10 | 52 | 53.6 |
| v2 (3 seeds) | 80 | 85 | 76 | 39 | 56 | 56 | 27 | 63 | 60.2 ± 0.1 |
| v3 (3 seeds) | 91 | 94 | 76 | 36 | 50 | 65 | 12 | 70 | 61.9 ± 0.7 |
| v4 @ 2.0B (3 seeds) | 92 | 94 | 86 | 39 | 56 | 69 | 20 | 79 | 66.9 ± 2.0 |
| v4 @ 2.8B (3 seeds) | 94 | 94 | 87 | 44 | 64 | 75 | 26 | 75 | 69.8 ± 1.3 |
| **v5 (final, 3 seeds)** | 93 | 94 | 84 | 48 | 63 | 74 | 26 | 78 | **70.0 ± 2.0** |

## Delay 100 ms

| policy | cube | sphere | cylinder | l_block | capsule | ellipsoid | dumbbell | jack | mean |
|---|---|---|---|---|---|---|---|---|---|
| v1 (1 seed) | 0 | 1 | 0 | 0 | 1 | 0 | 0 | 0 | 0.2 |
| latency ablation (1 seed) | 80 | 76 | 54 | 13 | 30 | 39 | 5 | 46 | 42.9 |
| v2 (3 seeds) | 72 | 72 | 63 | 34 | 38 | 45 | 21 | 57 | 50.1 ± 3.4 |
| v3 (3 seeds) | 75 | 66 | 49 | 12 | 19 | 41 | 7 | 50 | 39.8 ± 1.9 |
| v4 @ 2.0B (3 seeds) | 78 | 74 | 57 | 20 | 29 | 39 | 13 | 54 | 45.4 ± 2.8 |
| v4 @ 2.8B (3 seeds) | 78 | 79 | 65 | 28 | 36 | 50 | 15 | 57 | 51.0 ± 3.3 |
| **v5 (final, 3 seeds)** | 74 | 79 | 65 | 22 | 42 | 49 | 11 | 54 | **49.5 ± 3.1** |


# Held-out shapes (never trained on; the procedural generators cannot make them)

Only policies trained with procedural shapes are scored here.


## Delay 0 ms

| policy | ring | cone | octahedron | teardrop | mean |
|---|---|---|---|---|---|
| v4 @ 2.8B (3 seeds) | 9 | 79 | 95 | 87 | 67.5 ± 1.2 |
| **v5 (final, 3 seeds)** | 10 | 82 | 95 | 88 | **68.8 ± 1.4** |

## Delay 50 ms

| policy | ring | cone | octahedron | teardrop | mean |
|---|---|---|---|---|---|
| v4 @ 2.8B (3 seeds) | 4 | 61 | 89 | 76 | 57.4 ± 2.4 |
| **v5 (final, 3 seeds)** | 7 | 61 | 86 | 77 | **57.8 ± 2.2** |

## Delay 100 ms

| policy | ring | cone | octahedron | teardrop | mean |
|---|---|---|---|---|---|
| v4 @ 2.8B (3 seeds) | 3 | 38 | 70 | 56 | 41.8 ± 2.5 |
| **v5 (final, 3 seeds)** | 4 | 39 | 72 | 56 | **42.7 ± 3.9** |
