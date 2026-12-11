# Long-horizon planning in LeWAM: on Puzzle the pool often contains a goal-reaching plan, but the latent MSE picks one about as often as chance

LeWAM ([arXiv 2610.12818](https://arxiv.org/abs/2610.12818)) plans by sampling 32 action chunks from its flow policy, refining them with five Adam steps on the latent MSE to the goal (plus a small penalty for moving away from the proposal), and executing the chunk with the lowest predicted MSE. Its success falls sharply as the goal moves further away (paper Table 5: Puzzle 74.0% at goal offset 25, 3.3% at offset 100). I reran the released code and checkpoints and, at every planning step, executed all 32 candidates in a copy of the simulator, so for each decision I know which candidates actually reach the goal.

On 50 new Puzzle episodes at offset 100, the first pool contains a goal-reaching plan in 20 episodes. The latent MSE picks one in 2 of them, close to the 1.5 a random pick from the same pool would get. A diagnostic selector that uses the simulator's outcome raises episode success from 1/50 to 18/50. Four times as many candidates do not help the latent MSE (0/25 episodes), and within a pool the latent MSE moves with the arm's position much more than with the buttons.

![First decision and episode success](results/figures/selection_gap.png)

## Reproduce

Run all commands from the repository root. The first two rows need no GPU and no downloads; a CPU build of torch is enough for them.

| what | command | hardware, time |
|---|---|---|
| all tables and figures from the shipped logs | `python scripts/analyze.py && python scripts/make_figures.py` | CPU, a few seconds |
| simulator-restore and selector tests | `python -m pytest tests` | CPU |
| one evaluation run | `python scripts/eval_oracle_selection.py --task puzzle --goal_offset 100 --select learned --out results/puzzle_h100.npz` | GPU, about 3-7 min per episode on an A100, 1.5-4 GB |

Setup for the GPU runs:

```bash
pip install -r requirements.txt                       # Python 3.11; CUDA torch for GPU runs
export MUJOCO_GL=egl STABLEWM_HOME=/path/to/storage
python scripts/download.py --task puzzle              # LeWAM checkpoint + dataset into $STABLEWM_HOME (also: scene, pusht)
```

The datasets are `.h5.zst` archives; `download.py` unpacks them with the `zstd` command-line tool, which must be installed.

lewam depends on `egl_probe`, which builds with CMake. Without a system CMake, run `pip install "cmake<4" && pip install --no-build-isolation egl_probe` before `pip install -r requirements.txt`.

Each shipped log in `results/logs/` comes from one run of `scripts/eval_oracle_selection.py --out results/logs/<name>.npz` with these arguments:

| log | arguments |
|---|---|
| `puzzle_heldout_h100_s42_{learned,privileged}` | `--task puzzle --dataset puzzle_heldout --episodes 0:50 --goal_offset 100 --seed 42 --select {learned,privileged}` (episodes from `python scripts/collect_puzzle_heldout.py --out $STABLEWM_HOME/datasets/puzzle_heldout.h5`) |
| `puzzle_h100_s{42,0,1}_{learned,privileged}`, `{scene,pusht}_h100_s42_{learned,privileged}` | `--task ... --goal_offset 100 --seed ... --select ...` (default `--episodes 0:25` of the 50-episode draw) |
| `puzzle_h{25,50}_s{42,0,1}_learned` | `--task puzzle --goal_offset {25,50} --seed ... --select learned` (the offset-50 seed-42 run stopped after 24 episodes; `--episodes 0:24` reproduces it) |
| `puzzle_h100_s42_n128_{learned,privileged}` | `--task puzzle --goal_offset 100 --seed 42 --num_proposals 128 --select ...` |

## 1. Setup

- Model and planner: released checkpoints (`LeWAM/lewam-puzzle`, `-scene`, `-pusht`), lewam commit 85f014f, and the goal-offset sweep settings of the released evaluation: gradient planner, 32 proposals, 5 Adam steps with `grad_tr=0.01`, 25 actions executed per replan, a step budget of twice the offset. `lewam_oracle/planner.py` copies the released `_gradient_plan` for one environment at a time and adds a labelling hook and the choice of selector; with `--select learned` it executes the released planner's choice.
- Tasks: Puzzle 3x3 at goal offsets 25, 50 and 100; Scene and Push-T at offset 100. Puzzle counts as solved when all buttons match the goal and the end effector is within 0.04 m of its goal position.
- Episodes: the released evaluation draws start and goal states from the released training files, and I use the same draws (seeds 42, 0 and 1; 25 episodes per seed). As a control, I generated 60 new Puzzle episodes with OGBench's play-data settings (`scripts/collect_puzzle_heldout.py`) and evaluate a draw of 50 from them; they are not in the training file.
- The checkpoints condition the policy on at most 50 steps to the goal (`H_max` = 10 chunks of 5 steps), so offset 100 lies outside their training range. The same holds for the paper's own Table 5.

## 2. Method

At every planning step I save the simulator state and execute each candidate after refinement (32, or 128 in one run; a candidate keeps its original proposal if no Adam step lowered its predicted cost) open loop from it in a copy of the simulator, up to the goal time and for at least the 25 actions that would be executed. A candidate reaches the goal if the task's success check fires at any step of this rollout. For each candidate I also record the true task distance at the end of the rollout (for Puzzle: the number of mismatched buttons plus 0.5 tanh of the end-effector error) and the latent MSE of the real rendered frame.

The simulator copy is restored from the OGBench state: positions, velocities, buttons and goal. MuJoCo's solver warm start and the simulation clock are not restored; the tests check that restored rollouts match live ones. Push-T is restored by replaying the episode instead, because its `_set_state` steps the physics (stable-worldmodel issue #368).

Three ways of making the final choice from the same pool:

- latent MSE: the lowest predicted latent MSE, i.e. LeWAM's planner;
- privileged selection, a diagnostic and not a method: a candidate that reaches the goal, preferring the smallest true task distance among several; if none reaches, the candidate with the smallest true task distance;
- random choice: not executed, only counted. Its expected number of goal-reaching picks is the share of reaching candidates in each pool, summed over episodes.

Latent MSE and privileged selection run as separate closed-loop arms. They share the first pool of every episode; later pools can differ because the executed actions differ. Episodes are the unit of analysis. Paired arms are compared with an exact McNemar test on discordant episodes, and intervals are 95% percentile bootstrap over episodes (4000 resamples).

## 3. Results

### Held-out Puzzle, goal offset 100

| | |
|---|---|
| first decision: the pool of 32 contains a plan that reaches the goal | 20/50 |
| first decision: latent MSE selects such a plan | 2/50 (random choice: 1.5) |
| episode success, latent MSE (LeWAM) | 1/50 |
| episode success, privileged selection | **18/50** |

17 episodes succeed only with privileged selection and none only with the latent MSE (McNemar p = 1.5e-5; paired difference +34 points, 95% CI 22 to 48). Counting success at the end of the plan instead of at the first hit gives the same 20 pools, and the latent MSE then selects 1 reaching plan instead of 2. In 5 of the 18 privileged successes the first pool had no reaching candidate, so privileged selection also wins episodes it cannot win by recognising a reaching plan at the first step, presumably by steering on true task distance; these runs do not separate the two.

### Training-file episodes, three tasks, goal offset 100

Puzzle 3 seeds x 25 episodes; Push-T and Scene seed 42 x 25.

| task | first decision: reaching plan in pool | latent MSE selects it | random choice | success: latent MSE | success: privileged | discordant (privileged only : latent only) | McNemar p |
|---|---|---|---|---|---|---|---|
| Puzzle | 28/75 | 1/75 | 2.1 | 2/75 | 26/75 | 24 : 0 | 1.2e-7 |
| Push-T | 16/25 | 3/25 | 3.3 | 17/25 | 22/25 | 5 : 0 | 0.062 |
| Scene | 20/25 | 15/25 | 9.8 | 15/25 | 22/25 | 7 : 0 | 0.016 |

Puzzle looks the same as on the held-out episodes. On Scene the latent MSE does pick reaching plans more often than chance, and privileged selection still adds 7 successes. On Push-T the difference is 5 episodes and not significant at 0.05.

### Puzzle by goal offset

Latent MSE, 3 seeds x 25 episodes (offset 50: 74 episodes, because the seed-42 run stopped after 24).

| goal offset | first decision: reaching plan in pool | latent MSE selects it | random choice | reaching plans per pool, of 32 (pools with at least one) | episode success |
|---|---|---|---|---|---|
| 25 | 74/75 | 63/75 | 62.8 | 27.2 | 63/75 |
| 50 | 63/74 | 16/74 | 13.7 | 6.9 | 16/74 |
| 100 | 28/75 | 1/75 | 2.1 | 2.4 | 2/75 |

At every offset the latent MSE picks a reaching plan about as often as a random pick would. What changes with the offset is how many reaching plans the pool holds, and success follows that number. This fits the paper's Fig. 12, where more than 8 candidates do not help.

### More candidates

With 128 candidates instead of 32 (Puzzle, offset 100, seed 42, 25 training-file episodes), the latent MSE solves 0 episodes and privileged selection 15.

### Predicted vs real frame

The planner scores the predicted latent at the goal time, clamped to the end of the plan. Scoring the real rendered frame with the same latent MSE changes little, though the samples are small. The table counts decisions where both scores refer to the same time step.

| goal offset | decisions | with a reaching plan | best real-frame score reaches | best predicted score reaches |
|---|---|---|---|---|
| 50 | 143 | 74 | 23 | 27 |
| 100 | 298 | 43 | 6 | 5 |

At offset 100 a random pick would reach in 5.7 of these decisions.

## 4. What the latent MSE tracks on Puzzle

Within each decision I rank the 32 candidates by their real-frame latent MSE and correlate that ranking with the end-effector error and with the number of mismatched buttons at the end of the rollout (Spearman, mean over decisions where the button count varies; 95% CI over episodes).

| goal offset | decisions | with end-effector error | with mismatched buttons |
|---|---|---|---|
| 25 | 32 | 0.67 [0.59, 0.75] | 0.18 [0.09, 0.26] |
| 50 | 142 | 0.50 [0.44, 0.55] | -0.00 [-0.05, 0.04] |
| 100 | 295 | 0.74 [0.71, 0.76] | -0.01 [-0.03, 0.02] |

The paper's Table 9 probe points the same way (Puzzle: object R² 0.37, proprioception 0.70). The arm does count for success, since the end effector has to finish within 0.04 m of its goal position, so following it is partly right. At offsets 50 and 100 the latent MSE does not track the button state at all; at offset 25 only weakly. These are rank correlations, not the weight of each factor inside the MSE.

![Rank of the best reaching candidate](results/figures/rank_of_reaching_candidate.png)

## 5. Limitations

- Privileged selection mixes two things: recognising a reaching plan, and steering by true distance when there is none. A selector that takes the reaching candidate with the lowest latent MSE when one exists, and the released choice otherwise, would separate them. I have not run it.
- Every pool here comes after the 5 refinement steps. I did not compare raw and refined proposals, so these results say nothing about whether refinement helps or hurts.
- "About as often as chance" compares counts (held-out 2 vs 1.5; training files 1 vs 2.1). It is not an equivalence test, and it does not hold on Scene.
- Push-T and Scene use one seed and 25 episodes; the 128-candidate run uses one seed and 25 training-file episodes.
- The held-out episodes come from my reconstruction of OGBench's play-data settings; the settings of the released file are not documented. One draw.
- My run of the unmodified evaluation script ([`results/reproduction.md`](results/reproduction.md)) matches Table 5 on Puzzle and Scene at offset 100. It is somewhat higher on Puzzle at offsets 25 and 50, and clearly higher on Cube at offset 100 (143/150 vs 82.0%), Scene at offset 25 and Push-T at offset 100. Absolute numbers may therefore differ from the paper's setup.

## 6. Related work

Near-random final choices among executed candidates were reported for CEM latent planners on shorter goals ([2609.05461](https://arxiv.org/abs/2609.05461)); the goal objective, not the predictor, was found to limit LeWM at offset 100 ([2608.12959](https://arxiv.org/abs/2608.12959)); gradient refinement can remove ranking skill present in raw proposals ([2611.32357](https://arxiv.org/abs/2611.32357)); latent goal costs weight the hand over objects ([2611.34509](https://arxiv.org/abs/2611.34509)). This repository runs the same check on LeWAM (flow-policy proposals plus gradient refinement) at offset 100, with closed-loop selection on held-out episodes.

## Files

- `lewam_oracle/`: simulator restore (OGBench, Push-T replay), candidate labelling, selectors, planner copy with the labelling hook.
- `scripts/`: evaluation (`eval_oracle_selection.py`), held-out episode generation, downloads, analysis and figures.
- `results/`: per-decision logs, `tables.md` (all numbers above that come from the logs), figures, reproduction of the paper's Table 5.
- `tests/`: restore and selector tests.

Leonid Nekrylov. MIT license.
