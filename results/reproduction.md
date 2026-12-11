# Reproduction of the paper's goal-offset sweep (Table 5) with the unmodified evaluation script

Released `scripts/eval_lewam.py` (lewam 85f014f), released checkpoints, the task's eval config with the sweep settings
`eval.mode=lewam_plan eval.plan_mode=grad eval.grad_all_k=true eval.grad_steps=5 eval.grad_tr=0.01 eval.random_start=false
eval.min_episode_len=101 eval.exec_actions=25 eval.goal_offset_steps=H eval.eval_budget=2H`, seeds 42 / 0 / 1, 50 episodes per seed.
Each 50-episode draw was run as five 10-episode slices (GPU memory); the slices use the same episodes as the full draw.
MuJoCo 3.8.1, stable-worldmodel 0.1.1, ogbench 1.2.1.

Successful episodes (ours) vs the paper's LeWAM row (mean +- SD over 3 seeds x 50 episodes):

| task | goal offset | ours, seed 42 | ours, seeds 0 / 1 | ours, total | paper |
|---|---|---|---|---|---|
| Puzzle | 25 | 42/50 | 43/50, 40/50 | 125/150 (83.3%) | 74.0 +- 12.5 |
| Puzzle | 50 | 10/50 | 9/50, 10/50 | 29/150 (19.3%) | 14.0 +- 3.5 |
| Puzzle | 100 | 2/50 | 0/50, 2/50 | 4/150 (2.7%) | 3.3 +- 1.2 |
| Scene | 25 | 50/50 | - | 50/50 (100%) | 82.7 +- 3.1 |
| Scene | 100 | 27/50 | - | 27/50 (54%) | 56.0 +- 4.0 |
| Push-T | 25 | 49/50 | - | 49/50 (98%) | 94.7 +- 3.1 |
| Push-T | 100 | 35/50 | - | 35/50 (70%) | 43.3 +- 4.6 |
| Cube | 25 | 50/50 | - | 50/50 (100%) | 100.0 +- 0.0 |
| Cube | 100 | 49/50 | 47/50, 47/50 | 143/150 (95.3%) | 82.0 +- 2.0 |

Puzzle and Scene at offset 100 match the paper; Puzzle at offset 50 is somewhat higher. Cube at offset 100, Scene at offset 25 and Push-T at offset 100 are higher than the paper.
For Cube at offset 100 (seed 42) we also tried MuJoCo 3.2.3 (50/50), executing 5 actions per replan (50/50) and a budget of 100 steps (49/50).
