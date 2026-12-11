"""Closed-loop LeWAM planning with simulator labels for every candidate at every decision.

Runs the released LeWAM planner (lewam 85f014f, gradient planner, long-horizon protocol of the paper's sweep) one episode
at a time. At each replanning decision the 32 refined candidates are executed in a second, restored copy of the
simulator, which labels each one (reaches the goal?, true task distance, latent cost of the real frame). The executed
candidate is chosen by --select:
  learned     lowest predicted latent cost (unchanged LeWAM planner);
  privileged  a candidate that reaches the goal in simulation first, then the lowest true distance (diagnostic);
  real_frame  lowest latent cost of the real rendered frame at the end of the plan.

Example (Puzzle, goal offset 100, draws 0..24 of the paper's 50-episode seed-42 draw):
  python scripts/eval_oracle_selection.py --task puzzle --goal_offset 100 --select learned --out results/my_run.npz
Needs STABLEWM_HOME with checkpoints/lewam-<task>/ and datasets/<dataset>.h5 (scripts/download.py), MUJOCO_GL=egl.
Extra hydra overrides for the LeWAM eval config can follow `--`.
"""
import argparse, json, sys, time
from pathlib import Path

import numpy as np
import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

import lewam
import stable_worldmodel as swm
import stable_worldmodel.data.formats.hdf5  # noqa: F401

LEWAM_ROOT = Path(lewam.__file__).resolve().parents[1]
sys.path.insert(0, str(LEWAM_ROOT / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import eval_lewam as el                       # register_env from the released eval script
from lewam.eval.episodes import get_dataset, img_transform, sample_eval_episodes
from lewam.eval.loaders import load_lewam

from lewam_oracle import labeler, restore_ogbench as og, restore_pusht as ps
from lewam_oracle.log import RunLog
from lewam_oracle.planner import OraclePlanner


def build_cfg(a, extra):
    over = [f"policy=lewam-{a.task}", f"seed={a.seed}", "eval.mode=lewam_plan", "eval.plan_mode=grad",
            "eval.grad_all_k=true", "eval.grad_tr=0.01", "eval.grad_steps=5", "eval.random_start=false",
            "eval.min_episode_len=101", "eval.exec_actions=25", f"eval.num_eval={a.num_eval}",
            f"eval.goal_offset_steps={a.goal_offset}", f"eval.eval_budget={2 * a.goal_offset}",
            f"eval.num_proposals={a.num_proposals}"]
    if a.dataset:
        over.append(f"eval.dataset_name={a.dataset}")
    with initialize_config_dir(config_dir=str(LEWAM_ROOT / "configs/eval"), version_base="1.3"):
        return compose(config_name=a.task, overrides=over + list(extra))


def find_pixel_wrapper(env):
    while env is not None and not hasattr(env, "_get_pixels"):
        env = getattr(env, "env", None)
    assert env is not None, "no pixel wrapper in the env stack"
    return env


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", choices=["puzzle", "scene", "pusht"], required=True)
    ap.add_argument("--goal_offset", type=int, default=100)
    ap.add_argument("--select", choices=labeler.MODES, default="learned")
    ap.add_argument("--seed", type=int, default=42, help="episode draw and planner noise seed (paper: 42, 0, 1)")
    ap.add_argument("--num_eval", type=int, default=50, help="size of the episode draw (paper: 50)")
    ap.add_argument("--episodes", default="0:25", help="slice of the draw to run, e.g. 0:25 or 25:50")
    ap.add_argument("--num_proposals", type=int, default=32)
    ap.add_argument("--dataset", default=None, help="dataset name under $STABLEWM_HOME/datasets (default: the task config's)")
    ap.add_argument("--no_real_frame_cost", action="store_true", help="skip rendering+encoding the real frames (faster)")
    ap.add_argument("--out", required=True)
    a, extra = ap.parse_known_args()
    extra = [x for x in extra if x != "--"]
    cfg = build_cfg(a, extra)
    ev, task = cfg.eval, a.task
    lo, hi = (int(x) for x in a.episodes.split(":"))

    el.register_env(cfg.world.env_name)
    cfg.world.num_envs = 1
    cfg.world.max_episode_steps = 2 * ev.eval_budget
    dataset = get_dataset(ev.dataset_name, list(cfg.dataset.keys_to_cache), cfg.cache_dir)
    episodes, starts, _ = sample_eval_episodes(dataset, ev.num_eval, cfg.seed, ev.goal_offset_steps, full_traj=False,
                                               random_start=ev.random_start, min_episode_len=ev.min_episode_len)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, mcfg = load_lewam(cfg.policy, which=cfg.seq_which)
    model = model.to(device).eval().requires_grad_(False)
    tf = {"pixels": img_transform(ev.img_size), "goal": img_transform(ev.img_size)}
    fs = int(mcfg["fs"]); h0 = float(ev.goal_offset_steps) / fs
    planner = OraclePlanner(
        model, mcfg, frameskip=fs, action_dim=int(mcfg["action_raw_dim"]), h0=h0, transform=tf, flow_seed=cfg.seed,
        plan_mode="grad", num_proposals=ev.num_proposals, rollout_steps=ev.rollout_steps,
        exec_actions_per_plan=ev.exec_actions, plan_goal_time=ev.plan_goal_time, grad_steps=ev.grad_steps,
        grad_lr=ev.grad_lr, grad_clip=ev.grad_clip, grad_tr=ev.grad_tr, grad_action_clip=ev.grad_action_clip,
        grad_all_k=True, select_mode=a.select)

    wkw = dict(cfg.world)
    world = swm.World(**wkw, image_shape=(224, 224))           # live env, driven by the planner
    oworld = swm.World(**dict(wkw), image_shape=(224, 224))     # oracle env, restored for every candidate
    oenv_w = oworld.envs.envs[0]; oenv_w.reset(seed=0)
    oenv, pixw = oenv_w.unwrapped, find_pixel_wrapper(oenv_w)
    callables = OmegaConf.to_container(ev.callables, resolve=True)
    rec = ps.CallRecorder(world.envs.envs[0].unwrapped, seed=int(cfg.seed)) if task == "pusht" else None

    def cost_fn(env):          # the planner's latent MSE to the goal embedding, on the REAL rendered frame
        x = tf["pixels"](pixw._get_pixels()[0]["pixels"])[None].to(device).float()
        with torch.no_grad():
            z = planner._enc(x)[0]
        return float(((z - planner._last_z_goal) ** 2).mean())

    def hook(plans_raw, meta):
        live = world.envs.envs[0].unwrapped
        if task == "pusht":
            snap = rec.snapshot()
            goal = dict(state=np.asarray(live.goal_state, np.float64), sym=ps.block_symmetry(live))
        else:
            og.sync_derived(live)
            goal, calls = og.goal_from_env(live, task)
            snap = og.capture(live, calls)
        return labeler.label_pool(oenv, snap, plans_raw, task, goal, None if a.no_real_frame_cost else cost_fn)
    planner.hook = hook

    log = RunLog(meta=dict(task=a.dataset or task, goal_offset=a.goal_offset, seed=a.seed, num_proposals=a.num_proposals,
                           select=a.select, episodes=a.episodes, lewam_draw=json.dumps(list(map(int, episodes))),
                           grad_tr=ev.grad_tr, exec_actions=ev.exec_actions, eval_budget=ev.eval_budget))
    t0, succ = time.time(), []
    for k, (ep, st) in enumerate(zip(episodes, starts)):
        world.set_policy(planner); planner.decisions.clear()
        if not lo <= k < hi:
            continue
        planner._flow_rng = None                  # fresh flow generator per episode: result independent of the slice
        if rec is not None:                       # Push-T reset seed fixed by (seed, draw index)
            rec._rng = np.random.default_rng([int(cfg.seed), k])
        m = world.evaluate(dataset=dataset, start_steps=[st], goal_offset=ev.goal_offset_steps,
                           eval_budget=ev.eval_budget, episodes_idx=[ep], callables=callables)
        ok = bool(np.asarray(m["episode_successes"]).reshape(-1)[0]); succ.append(ok)
        for j, dec in enumerate(planner.decisions):
            lab = dec["labels"]
            log.add(episode=k, decision=j, steps_to_goal=int(round(dec["steps_to_goal"])), chosen=dec["chosen"],
                    cost_pred=dec["cost_pred"], cost_real=lab["cost_real"], reach=lab["reach"], dist_true=lab["dist_true"])
        log.set_episode_outcome(k, ok)
        log.save(a.out)
        print(f"episode {k}: success={ok} decisions={len(planner.decisions)} "
              f"success rate so far {np.mean(succ):.2f} ({time.time() - t0:.0f} s)", flush=True)
    print("closed-loop success rate", float(np.mean(succ)), f"({sum(succ)}/{len(succ)})")


if __name__ == "__main__":
    main()
