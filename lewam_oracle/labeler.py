"""Label a pool of candidate plans by executing each one in the simulator, and choose a candidate (torch-free).

Tasks: puzzle, scene, cube (restore_ogbench: exact set_state restore) and pusht (restore_pusht: replay restore)."""

from __future__ import annotations

import numpy as np

from . import restore_ogbench as og
from . import restore_pusht as ps

MODES = ("learned", "privileged", "real_frame")


def label_pool(env, snap, plans_raw: np.ndarray, task: str, goal: dict, cost_fn=None) -> dict:
    """Execute each candidate (M, T, action_dim; raw env actions) open loop from `snap` in the oracle env.
    Returns per candidate:
      reach     1 if the task's success predicate fires at any step of the plan (first hit), else 0;
      dist_true task distance to the goal after the last step (restore_*.d_true);
      cost_real cost_fn(env) after the last step, i.e. the planner's latent MSE computed on the REAL rendered frame
                (NaN without cost_fn)."""
    M = len(plans_raw)
    y, d, c = np.zeros(M), np.zeros(M), np.full(M, np.nan)
    for m in range(M):
        if task == "pusht":          # goal = {"state": goal_state, "sym": angle period of the block shape}
            res = ps.execute_open_loop(env, snap, plans_raw[m])
            d[m] = ps.d_true(res.final_state, goal["state"], goal.get("sym", 2 * np.pi))
        else:
            res = og.execute_open_loop(env, snap, plans_raw[m], task)
            d[m] = og.d_true(res.final_state, goal, task)
        y[m] = float(res.hit)
        if cost_fn is not None:
            c[m] = float(cost_fn(env))
    return dict(reach=y, dist_true=d, cost_real=c)


def select(mode: str, cost_pred, labels: dict | None = None) -> int:
    """Index of the executed candidate.
    learned:    lowest predicted latent cost (the released planner);
    privileged: a candidate that reaches the goal in simulation first, then the lowest true task distance;
    real_frame: lowest latent cost of the real rendered frame at the end of the plan."""
    if mode == "learned":
        return int(np.argmin(cost_pred))
    if labels is None:
        raise ValueError(f"mode {mode} needs simulator labels")
    if mode == "privileged":
        return int(np.lexsort((labels["dist_true"], -labels["reach"]))[0])
    if mode == "real_frame":
        return int(np.argmin(labels["cost_real"]))
    raise ValueError(mode)
