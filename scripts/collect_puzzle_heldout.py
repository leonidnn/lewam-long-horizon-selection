"""Held-out Puzzle 3x3 episodes: fresh scripted-expert episodes that are not in the released training file.

LeWAM's evaluation samples start/goal pairs from the released training file (lewam.eval.episodes.sample_eval_episodes on
puzzle_expert.h5). This script generates new episodes with OGBench's play-data settings (data_gen_scripts/
generate_manipspace.py, ogbench 1.2.1): env puzzle-3x3-v0, ButtonPlanOracle(noise=0.1, noise_smoothing=0.5,
gripper_always_closed=True), actions clipped to [-1, 1], a new target when the oracle is done, 200 steps per episode,
rows store the state before the action. The settings of the released file are not documented; these are OGBench's
defaults for play data. Pixels are rendered from each state with the env built as in LeWAM's configs/eval/puzzle.yaml
(224x224, front camera), and the file uses LeWAM's flat h5 layout.

  MUJOCO_GL=egl python scripts/collect_puzzle_heldout.py --out $STABLEWM_HOME/datasets/puzzle_heldout.h5
(defaults: 60 episodes, seed 20261210, as used for results/logs/puzzle_heldout_*). Then evaluate with
  scripts/eval_oracle_selection.py --task puzzle --dataset puzzle_heldout --episodes 0:50 ...
"""
import argparse, json, os, sys, time
from pathlib import Path

import gymnasium as gym
import h5py
import numpy as np



def collect(n_eps, seed, max_steps=200, noise=0.1, noise_smoothing=0.5):
    import ogbench.manipspace  # noqa: F401
    from ogbench.manipspace.oracles.plan.button_plan import ButtonPlanOracle
    np.random.seed(seed)
    env = gym.make("puzzle-3x3-v0", terminate_at_goal=False, mode="data_collection", max_episode_steps=max_steps)
    agents = {"button": ButtonPlanOracle(env=env, noise=noise, noise_smoothing=noise_smoothing, gripper_always_closed=True)}
    cols = {k: [] for k in ("action", "qpos", "qvel", "button_states")}; lens = []
    for ep in range(n_eps):
        ob, info = env.reset(seed=seed + ep)
        p_stack = 0.5                                          # unused by puzzle (generate_manipspace default branch)
        agent = agents[info["privileged/target_task"]]; agent.reset(ob, info)
        done, step = False, 0
        while not done:
            action = np.clip(np.array(agent.select_action(ob, info)), -1, 1)
            next_ob, _, term, trunc, info = env.step(action)
            done = term or trunc
            if agent.done:
                agent_ob, agent_info = env.unwrapped.set_new_target(p_stack=p_stack)
                agent = agents[agent_info["privileged/target_task"]]; agent.reset(agent_ob, agent_info)
            cols["action"].append(action.astype(np.float32)); cols["qpos"].append(info["prev_qpos"])
            cols["qvel"].append(info["prev_qvel"]); cols["button_states"].append(info["prev_button_states"])
            ob = next_ob; step += 1
        lens.append(step)
    return {k: np.asarray(v) for k, v in cols.items()}, np.asarray(lens, np.int64)


def make_render_env(pixels=True):
    import lewam.envs.puzzle_env  # noqa: F401  registers swm/OGBPuzzle-v0 (OGBench PuzzleEnv + goal/EEF patches)
    from lewam.envs.puzzle_env import make_puzzle_env
    env = make_puzzle_env("3x3", ob_type="pixels" if pixels else "states", pixel_transparent_arm=False, width=224, height=224,
                          visualize_info=False, terminate_at_goal=True, eef_threshold=0.04)
    env.reset(seed=0)
    return env


def render_rows(env, qpos, qvel, btn, pixels=True):
    n = len(qpos); eef = np.zeros((n, 3)); px = np.zeros((n, 224, 224, 3), np.uint8) if pixels else None
    for i in range(n):
        env.set_state(qpos[i].copy(), qvel[i].copy(), np.asarray(btn[i]).copy())
        eef[i] = np.asarray(env.compute_ob_info()["proprio/effector_pos"]).reshape(-1)[:3]
        if pixels:
            px[i] = env.render()
    return eef, px


def write_h5(path, cols, lens, eef, px):
    n = int(lens.sum()); off = np.concatenate([[0], np.cumsum(lens)[:-1]]).astype(np.int64)
    with h5py.File(path, "w") as o:
        o["ep_len"] = lens; o["ep_offset"] = off
        o["ep_idx"] = np.repeat(np.arange(len(lens)), lens).astype(np.int32)
        o["step_idx"] = np.concatenate([np.arange(k) for k in lens]).astype(np.int64)
        o["action"] = cols["action"]; o["qpos"] = cols["qpos"]; o["qvel"] = cols["qvel"]
        o["button_states"] = cols["button_states"].astype(np.int64); o["proprio_effector_pos"] = eef
        o.create_dataset("pixels", data=px if px is not None else np.zeros((n, 224, 224, 3), np.uint8),
                         chunks=(100, 224, 224, 3), compression="gzip", compression_opts=4)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True); ap.add_argument("--episodes", type=int, default=60)
    ap.add_argument("--seed", type=int, default=20261210); ap.add_argument("--max_steps", type=int, default=200)
    ap.add_argument("--no_pixels", action="store_true", help="local smoke without a GL context")
    a = ap.parse_args(); t0 = time.time()
    cols, lens = collect(a.episodes, a.seed, a.max_steps)
    print(f"[collect] {len(lens)} eps, lengths {sorted(set(lens.tolist()))}, {time.time() - t0:.0f}s", flush=True)
    env = make_render_env(pixels=not a.no_pixels)
    eef, px = render_rows(env, cols["qpos"], cols["qvel"], cols["button_states"], pixels=not a.no_pixels)
    write_h5(a.out, cols, lens, eef, px)
    print(f"[write] {a.out} rows {int(lens.sum())} {time.time() - t0:.0f}s", flush=True)
    meta = dict(episodes=a.episodes, seed=a.seed, max_steps=a.max_steps, noise=0.1, noise_smoothing=0.5,
                oracle="ButtonPlanOracle(gripper_always_closed=True)", pixels=not a.no_pixels,
                ogbench=__import__("importlib.metadata").metadata.version("ogbench"),
                mujoco=__import__("importlib.metadata").metadata.version("mujoco"))
    json.dump(meta, open(a.out + ".meta.json", "w"))


if __name__ == "__main__":
    main()
