# In-hand reorientation with a simulated Shadow Hand, robust to actuation delay

A 24-joint Shadow Hand learns to turn an object to any target orientation, using deep reinforcement learning I implemented from scratch: PPO in PyTorch, no RL libraries. The physics runs on the GPU (MuJoCo Warp, 8,192 hands at once, about 90k environment steps per second on one RTX 4090).

The final policy keeps working when every motor command arrives **50–100 ms late**, as it would on a real robot, and it handles **objects it never trained on**.

<p align="center">
  <img src="docs/media/v5_cube_delay100ms.gif" width="32%" alt="Final policy turning the cube with 100 ms actuation delay">
  <img src="docs/media/v5_cube_multi_goal.gif" width="32%" alt="Final policy turning the cube to a sequence of random targets">
  <img src="docs/media/v5_capsule_delay50ms.gif" width="32%" alt="Final policy turning a capsule it never trained on, with 50 ms delay">
  <br>
  <em>Left: cube, every action executed 100 ms late. Middle: cube, no delay: 13 random targets in 20 s. Right: a capsule, never seen in training, 50 ms delay. The translucent object is the target; a target counts when it is held within 5.7° for 0.5 s. Each clip is the first episode recorded (seed 10000), not a selected one.</em>
</p>

## Headline results

Every policy is tested under **identical conditions**: the cube plus 7 objects never used in training, randomized physics, and a fixed actuation delay. Each number is the mean over the 8 objects, with 3 training seeds × 100 episodes per object.

<p align="center"><img src="results/benchmark.png" width="85%" alt="Mean success over 8 objects at 0, 50 and 100 ms delay for v1, v2 and the final v5 policy"></p>

| Policy | No delay | 50 ms delay | 100 ms delay |
|---|---|---|---|
| v1: cube only, no delay (1B steps) | 75.0 | 8.9 | 0.2 |
| v2: everything from scratch (3 seeds, 1.6B) | 70.4 ± 1.4 | 60.2 ± 0.1 | 50.1 ± 3.4 |
| v4: staged, before widening ranges (3 seeds, 2.8B) | 81.5 ± 1.3 | 69.8 ± 1.3 | 51.0 ± 3.3 |
| **v5: final** (3 seeds, 3.1B) | **83.0 ± 0.9** | **70.0 ± 2.0** | **49.5 ± 3.1** |

**Final policy, per object** (success on single-goal episodes with any target orientation; 300 episodes per cell, 95% Wilson intervals):

| Object | No delay | 50 ms | 100 ms |
|---|---|---|---|
| Cube (trained) | 99% [97, 99] | 93% [90, 95] | 74% [68, 78] |
| Sphere | 98% [96, 99] | 94% [91, 96] | 79% [74, 83] |
| Cylinder | 93% [90, 96] | 84% [79, 87] | 65% [59, 70] |
| Ellipsoid | 90% [86, 93] | 74% [69, 79] | 49% [43, 55] |
| Jack (6-armed) | 88% [84, 91] | 78% [73, 83] | 54% [48, 60] |
| Capsule | 84% [79, 87] | 63% [57, 68] | 42% [37, 48] |
| L-block | 69% [64, 74] | 48% [42, 54] | 22% [18, 27] |
| Dumbbell | 43% [38, 49] | 26% [21, 31] | 11% [8, 15] |

The policy that only trained on a cube with no delay (v1) drops to 0–1% on every object at 100 ms. The final policy keeps 74% on the cube and 11–79% on the seven unseen shapes.

**What's in this project**

- **PPO from scratch:** clipped objective, GAE, value clipping, observation and reward normalization, bootstrapping through time-limit truncations, and a KL-adaptive learning rate. See [`training/ppo.py`](training/ppo.py).
- **Asymmetric actor-critic:** the critic additionally sees simulator-only state (exact pose, contact forces, every randomized physics parameter, and the generated shape); the deployable actor sees only what a robot could sense.
- **Domain randomization** over 54 physics parameters, sensor noise, **actuation delay**, and **procedurally generated training shapes**, plus an automatic curriculum.
- **Staged training** (cube → +delay → +shapes), with the critic widened mid-training without losing what it had learned.
- **A standard benchmark** that scores every policy under identical conditions, **ablations** (6 variants × 3 seeds), and **stress tests** beyond the training ranges.
- **A simulator bug found and fixed:** MuJoCo 4 silently ignored runtime mass changes on the CPU path. The fix comes with a regression test, and every evaluation was rerun on the corrected physics.

---

## Contents

1. [Task](#task)
2. [Method](#method)
3. [How the final policy was trained](#how-the-final-policy-was-trained)
4. [Ablations](#ablations)
5. [Robustness stress tests](#robustness-stress-tests)
6. [What the policy learned](#what-the-policy-learned)
7. [Engineering notes](#engineering-notes)
8. [Scope](#scope)
9. [Reproducing](#reproducing)

## Task

The hand is a Shadow Dexterous Hand from MuJoCo Menagerie, mounted palm-up. It has 24 joints driven by 20 position-controlled actuators; four finger joints are coupled through tendons. An object is dropped onto the palm at a random orientation.

**Goal:** rotate the object until it matches a target orientation (the translucent copy), then hold it there. Targets are drawn uniformly from all 3D rotations (SO(3)), so a target can be up to 180° away.

**Success:** the rotation error stays below 0.1 rad (5.7°) for 10 consecutive control steps (0.5 s).

**Episodes:**
- **Training:** 10-second episodes, with a new target the moment one is reached (the "consecutive goals" protocol from OpenAI's Dactyl work).
- **Evaluation:** *single-goal*: one target per episode, success means reaching it within 10 s without a drop. *Multi-goal*: how many targets in a row are reached in 20 s before a drop.

**Drop:** the object's center ends up more than 4.5 cm below the palm center, or more than 12 cm sideways from it.

**Test objects:** the cube used in training, plus a sphere, cylinder, L-block, capsule, ellipsoid, dumbbell and a 6-armed jack. None of the seven were used in training.

<p align="center"><img src="docs/media/test_objects.png" width="70%" alt="The eight test objects"></p>

## Method

<p align="center"><img src="docs/architecture.svg" width="100%" alt="System diagram: GPU simulation with domain randomization and curriculum feeds observations to the actor and privileged state to the critic; PPO updates both."></p>

### Observations and actions

The **actor** sees 104 numbers, all measurable on a real robot with joint encoders and an object tracker:
- joint angles and velocities (with noise)
- fingertip positions
- object position, orientation and velocity (with noise)
- the target orientation, and the rotation still needed to reach it
- its own previous action

**Actions** are 20 joint-position targets in [−1, 1], low-pass filtered (each new target is averaged with the previous one) before reaching the position controllers. The policy acts at 20 Hz; each action is held for 10 physics steps of 5 ms.

**Actuation delay:** with a delay of *d* control steps, the action executed at step *t* is the one the policy chose at step *t − d*. During training, *d* is redrawn every episode from {0, 1, 2} (0, 50 or 100 ms). The policy is never told the delay.

### Asymmetric actor-critic

The **critic** is only used during training, so it may "cheat". Besides the actor's 104 inputs it gets 95 privileged numbers:
- the exact object pose, rotation error and progress toward the 0.5 s hold
- which fingertips touch the object, and with what force
- all 54 randomized physics parameters for the current episode
- the 18 parameters of the generated training shape (box sizes and offsets)

Both networks are ELU MLPs (actor 512-256-256, critic 512-512-256) with their own running input normalization.

### Reward

```
r = 1 / (θ + 0.1)            orientation: grows sharply as the error θ (rad) shrinks
  − 10 · |object − palm|     keep the object over the palm
  + 0.1 · (fingertips touching / 5)
  − 0.01 · |a_t − a_{t−1}|²  smoothness: penalize jerky actions
  + 250 when a target is reached,  − 50 when the object is dropped
```

### Domain randomization

Every episode draws new values for:
- **Object:** mass (20–200 g), size, friction (0.5–1.5), rolling and torsional friction.
- **Hand:** damping on each joint (0.8–1.2×), motor gain on each actuator (0.85–1.15×), armature, force limits.
- **Gravity:** magnitude (±5%) and a tilt of up to ~2°.
- **Actuation delay:** 0, 50 or 100 ms.
- **Shape** (final stage): a new object every episode from [`envs/procedural.py`](envs/procedural.py): 40% cuboids, 35% two-box L/T shapes, 25% three-box U/Z/step shapes, up to 9 cm across. Mass, center of mass and the full inertia tensor (with its principal axes) are computed exactly from the boxes, and checked against MuJoCo to a relative error of 3·10⁻⁵.

<p align="center"><img src="docs/media/training_shapes.png" width="70%" alt="A sample of procedurally generated training shapes"></p>

Gaussian noise is added to every observed joint angle, joint velocity and object pose. On the GPU, each of the 8,192 simulated worlds has its own copy of every randomized model field.

### Curriculum

Targets start within 45° of the current orientation. Once 70% of the last 5,000 targets are reached, the limit widens by 15°, up to 180°.

### PPO details

- **Batch:** 8,192 environments × 16 steps = 131k transitions per update; 5 epochs of 4 minibatches.
- **Losses:** clipped surrogate (ε = 0.2), clipped value loss, gradient-norm clip of 1.0.
- **Advantages:** GAE with γ = 0.99, λ = 0.95, bootstrapped from the critic when an episode ends on the time limit.
- **Learning rate:** adapted to keep the KL divergence between consecutive policies near 0.016.
- **Rewards:** divided by a running estimate of the return's standard deviation. No entropy bonus.

## How the final policy was trained

The final policy is trained in four stages. Each stage resumes the previous checkpoint with its optimizer state, and every stage was run for 3 seeds.

| Stage | Adds | Steps | Time (RTX 4090) |
|---|---|---|---|
| 1 (v1) | cube, randomized physics, curriculum | 1.0B | 3.7 h |
| 2 (v3) | random actuation delay, 0–100 ms | +0.6B | 2.2 h |
| 3 (v4) | procedurally generated shapes | +1.2B | 4.8 h |
| 4 (v5, final) | wider object mass (20–500 g) and motor strength (0.5–1.3×) | +0.3B | 1.0 h |

<p align="center"><img src="results/training_curves.png" width="100%" alt="Stage 1 training curves"></p>

**Stage 1** reaches full 180° targets after about 65M steps and 87% goal success within each episode.

**Stage 2** starts by dropping the cube most of the time: a policy that never saw delay overshoots when its commands land late. It recovers to the benchmark numbers above (cube: 98% / 91% / 75% at 0 / 50 / 100 ms).

**Stage 3** widens the critic for the 18 shape parameters. The new input weights start at zero (and so do their Adam moments), so the critic initially computes exactly what it did before; see `expand_privileged` in [`training/train_gpu.py`](training/train_gpu.py). Training on shapes lifted every unseen object. At 100 ms the mean over the 8 objects goes from 39.8 (stage 2) to 51.0, and with no delay from 76.8 to 81.5.

**Stage 4** widens the mass range to 20–500 g (log-uniform, so light and heavy objects stay equally common) and motor strength to 0.5–1.3×. Stress tests on stage 3 had shown it losing ground beyond its training ranges: 76.5% at 500 g and 51.5% at half motor strength. After stage 4 these are 90.5% and 70%, while the benchmark stays level (83.0 / 70.0 / 49.5 against 81.5 / 69.8 / 51.0; per-seed differences at 100 ms are −3.6, 0.0 and −0.8).

**Why staged instead of from scratch.** v2 trained a single run from scratch with every change at once:
- procedural shapes
- 10–500 g objects, friction down to 0.3
- a 4-frame observation history and larger networks

It plateaued at 57% goal success on its own training mix after 1.6B steps. Measuring that mix by condition showed why. It spent its capacity on cases harder than any test object: friction below 0.5 reached only 34%, compound shapes 57–60% and single boxes 83%. On the benchmark, the staged policy beats v2 with no delay (83.0 vs 70.4) and at 50 ms (70.0 vs 60.2), and matches it at 100 ms (49.5 vs 50.1, within seed variation). The latency ablation below also shows that delay robustness needs no observation history. Per-object tables for every policy are in [`results/bench/summary.md`](results/bench/summary.md).

## Ablations

Each variant changes one thing in stage 1 and is trained for 250M steps with 3 seeds. Evaluation is 200 single-goal episodes per seed on the cube with randomized physics; mean ± std across seeds.

| Variant | Success (%) | Drops (%) | Goals in a row (20 s) | Action jitter ‖Δa‖² | Steps to 50% goal success (M) |
|---|---|---|---|---|---|
| Full system | 97.5 ± 2.2 | 2.5 ± 2.2 | 10.7 ± 0.9 | 5.41 ± 0.23 | 66 ± 6 |
| No domain randomization | 84.8 ± 2.3 | 14.3 ± 2.4 | 6.9 ± 0.6 | 6.43 ± 0.32 | 35 ± 10 |
| Symmetric critic (no privileged inputs) | 95.7 ± 1.0 | 4.0 ± 0.9 | 9.6 ± 0.3 | 5.27 ± 0.40 | 70 ± 12 |
| No smoothness penalty | 97.2 ± 1.2 | 2.8 ± 1.2 | 10.3 ± 0.9 | 6.17 ± 0.36 | 69 ± 6 |
| No curriculum | 98.0 ± 0.5 | 2.0 ± 0.5 | 11.5 ± 0.5 | 5.68 ± 0.06 | 52 ± 0 |

- **Domain randomization** is the largest effect. Without it, the policy is best on the exact nominal physics (98.3% vs 95.0%) but loses 13 points once the physics varies, and drops the cube 6× as often.
- **The asymmetric critic** adds about 2 points of success and one goal in a row.
- **The smoothness penalty** reduces action jitter by 12% at no cost in success.
- **The curriculum** does not help on the cube at this training length: targets drawn from all of SO(3) from the start learn as fast. The final policy keeps it because it costs nothing and it is what the reported runs used.

**Latency randomization** is the change that made the final policy possible. Same cube, same randomized physics, fixed delay at evaluation; 3 seeds × 200 episodes:

| Variant | 0 ms | 50 ms | 100 ms |
|---|---|---|---|
| Full system | 94.8 ± 0.2 | 24.8 ± 6.3 | 2.2 ± 0.8 |
| Full + latency randomization | 91.2 ± 1.3 | **86.0 ± 2.9** | **78.7 ± 3.4** |

Three points at zero delay buy 36× the success at 100 ms.

<p align="center"><img src="results/ablation_curves.png" width="100%" alt="Ablation training curves"></p>

## Robustness stress tests

Each physics factor is pushed beyond its training range **one at a time**, with everything else randomized as in training and no delay unless the factor is delay. Each point is 200 single-goal episodes on the cube.

<p align="center"><img src="results/stress_compare.png" width="100%" alt="Success rate as each physics factor is pushed outside its training range, v1 vs the final v5 policy"></p>

| Factor (training range) | Pushed to | v1 | Final |
|---|---|---|---|
| Actuation delay (v1: none; final: 0–100 ms) | 50 / 100 / **150 ms** | 19% / 0.5% / 0% | **90% / 76.5% / 65%** |
| Sensor noise (1×) | 8× | 13.5% | **52%** |
| Object size (v1: 0.67–1.33×; final: 0.85–1.15×) | 0.55× / 1.5× | 86% / 90.5% | 91% / 79.5% |
| Friction (0.5–1.5) | 0.2 / 2.5 | 80.5% / 99% | **84.5%** / 98% |
| Object mass (final: 20–500 g) | 20 g / 400 g / 500 g | 94.5% / 94% / 91.5% | 92% / 94.5% / 90.5% |
| Motor strength (final: 0.5–1.3×) | 0.6× / 0.5× | 94.5% / 84% | 91% / 70% |

- **Latency:** the final policy holds 65% even at 150 ms, 50% beyond anything it trained on.
- **Sensor noise:** it tolerates 8× the training noise far better than v1 (52% vs 13.5%).
- **Heavy objects and weak motors:** fixed in stage 4 (500 g: 76.5% → 90.5%; half motor strength: 51.5% → 70%).

## What the policy learned

**Which fingers it uses.** This is the fraction of time each fingertip touches the object (final policy, no delay):

<p align="center"><img src="results/contact_heatmap.png" width="70%" alt="Fingertip contact rates per object"></p>

The policy relies on the **thumb and little finger** (about 45% and 52% of the time on the cube), with the index finger helping (26%). It barely uses the middle and ring fingers. The same strategy carries over to every object, with fewer contacts on the shapes it finds hardest. Nothing in the reward asks for a human-like grasp.

**How its internal state is organized.** This is a t-SNE of the actor's last hidden layer over 3,800 states from multi-goal rollouts. It is the same embedding three times, colored three ways:

<p align="center"><img src="results/tsne.png" width="100%" alt="t-SNE of the actor's hidden state"></p>

The hidden state splits into **two regimes**:
- **Large remaining rotation (left):** fingertips mostly off the object, which is turned by rolling it across the palm.
- **Within ~20° of the target (right):** a 2–4-fingertip grip to fine-align and hold.

Nobody designed this "roll, then grip" structure; it came out of the reward, and it survived both fine-tuning stages.

## Engineering notes

**A simulator bug that invalidated mass randomization on the CPU.**
- MuJoCo 4 compiles a lone free body as "simple" and caches its mass-matrix diagonal (`dof_M0`). Changing `body_mass` at runtime then updated gravity but not inertia.
- So a 20 g cube fell at g/5 and floated off the hand, and a 500 g cube fell at 5g. Every policy appeared to fail on light and heavy objects.
- The GPU simulator (MuJoCo Warp) doesn't use that cache, so training was correct; only CPU evaluation was wrong. I confirmed this by running Warp on the CPU.
- The fix marks the object body non-simple ([`envs/scene.py`](envs/scene.py)). [`tests/test_mass_dr.py`](tests/test_mass_dr.py) checks free fall for all 8 objects at 10 g, 100 g and 500 g, plus rotational inertia.
- With the fix, v1's measured success at 20 g went from 48.5% to 94.5%, and on the cube from 95.5% to 100%. All results in this README use the corrected physics; the earlier numbers are kept in `results/buggy_mass_physics/`.

**GPU simulation.**
- The CPU version (MuJoCo + 10 worker processes) ran at about 11k steps/s. Rebuilt on **MuJoCo Warp**, all 8,192 hands, the reward, resets, randomization and PPO stay on the GPU with no CPU round trips: about 205k raw simulation steps/s on a 4090, and about 90k steps/s while training.
- Per-world randomization means expanding each randomized model field from a shared value to one copy per world. Procedural shapes rewrite each world's box sizes, positions, bounding volumes, mass, center of mass, inertia and principal axes at every reset.
- [`scripts/parity_check.py`](scripts/parity_check.py) replays the same actions through the GPU and CPU envs. Object position agrees within 0.7 mm per step, orientation within about 0.5°, and fingertip contacts on 145 of 150 steps. That is why evaluation can run on the CPU env on any laptop.

**Constraint-buffer sizing.** MuJoCo Warp preallocates a fixed number of contact and constraint rows per world. The first sizing overflowed once the policy learned to grip, which silently corrupts physics. Training now logs buffer occupancy every update, and compound shapes use larger buffers (48 contacts, 640 rows).

**Running on rented GPUs.** Training ran on Runpod with a shared network volume.
- Each job writes a STATUS file (`SETUP → TRAINING → DONE | FAILED`), and a local watcher ([`scripts/watch_pod.sh`](scripts/watch_pod.sh)) polls it over SSH, copies the results back when the job ends, and reports so the pod can be stopped right away.
- Trainers are stopped right after a checkpoint save, so a kill never corrupts a checkpoint.

## Scope

- **Simulation only.** Nothing here has run on a physical hand. Delay, sensor noise and physics randomization target the best-known parts of the sim-to-real gap; contact dynamics and actuator models on real hardware will still differ.
- **State-based.** The policy gets the object's pose from the simulator, as it would from a motion-capture system; learning from camera images is the natural next step.
- **Next stage (in progress):** training shapes with curved and bar-like parts (rods, dumbbells, hammers, crosses, peanuts; `envs/procedural.py`), aimed at the long and round objects that score lowest (dumbbell, L-block), with a fresh held-out set the new generator cannot make (ring, cone, octahedron, teardrop).

## Reproducing

```bash
# local (macOS / Linux, CPU): evaluation, benchmark, figures, tests
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m pytest tests/
python -m evaluation.evaluate --ckpt runs/v5_s0/checkpoints/latest.pt --bench --delay 2 \
    --objects cube sphere cylinder l_block capsule ellipsoid dumbbell jack --episodes 100
python -m evaluation.bench_summary                       # results/bench/summary.md from the benchmark JSONs
python -m evaluation.stress   --ckpt runs/v5_s0/checkpoints/latest.pt
python -m evaluation.visualize gifs --ckpt runs/v5_s0/checkpoints/latest.pt --object cube --delay 2 --multi-only

# GPU (Linux + NVIDIA): the three training stages and the ablations
bash scripts/setup_pod.sh                                # installs mujoco-warp etc. into /root/venv
python -m training.train_gpu --name gpu_full             # stage 1: 1B steps
bash scripts/run_v3.sh 0                                 # stage 2: + delay
TOTAL=2800000000 bash scripts/run_v4.sh 0                # stage 3: + procedural shapes, to 2.8B steps
bash scripts/run_v5.sh 0                                 # stage 4: wider mass and motor-strength ranges
bash scripts/run_ablations.sh                            # 6 variants x 3 seeds x 250M steps
python -m evaluation.ablations eval && python -m evaluation.ablations report
python -m evaluation.latency_ablation
```

Included checkpoints:
- the final policies: `runs/v5_s{0,1,2}/checkpoints/latest.pt`
- stage 3: `runs/v4_s*`
- stage 2: `runs/v3_s*`
- stage 1: `runs/gpu_full`

Each comes with its training log (`metrics.csv`).

**Layout:**
- `envs/`: the CPU env (Gymnasium) and the GPU env (MuJoCo Warp), domain randomization, procedural shapes, the curriculum
- `models/`: the actor-critic and quaternion utilities
- `training/`: PPO, the rollout buffer, observation history, the CPU and GPU trainers
- `evaluation/`: evaluation and the standard benchmark, ablations, stress tests, figures
- `configs/`, `scripts/`, `tests/`
- `assets/`: the Shadow Hand from MuJoCo Menagerie (Apache-2.0) and the object models

**Credits:** the task follows OpenAI et al., *Learning Dexterous In-Hand Manipulation* (2018). The Shadow Hand model is from MuJoCo Menagerie, and the simulator is MuJoCo and MuJoCo Warp from Google DeepMind.
