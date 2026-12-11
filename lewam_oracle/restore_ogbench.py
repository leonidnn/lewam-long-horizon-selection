"""Exact state capture/restore and open-loop execution for OGBench Cube / Puzzle / Scene (stable-worldmodel SceneEnv).

Works on any env exposing the OGBench interface: env._data.qpos / .qvel, env.set_state(qpos, qvel[, button_states]),
env.step(action), env._cur_button_states (Puzzle/Scene), env._success (set in post_step), env.compute_ob_info().
Restored: qpos, qvel, button states and the goal (target cube pose or target buttons, goal effector). ctrl is rewritten
from the action at every step and `_prev_*` by pre_step, so they need no restore. Not restored: MuJoCo warm start and
data.time; tests/test_restore.py checks that a restored rollout equals the live continuation.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class Snapshot:
    qpos: np.ndarray
    qvel: np.ndarray
    button_states: np.ndarray | None = None
    goal_calls: list = field(default_factory=list)   # [(method_name, {kwarg: value})]
    button_kw: bool = False     # swm SceneEnv.set_state takes button_state_<i>=... kwargs (OGBench: positional array)

    def copy(self) -> "Snapshot":
        return Snapshot(self.qpos.copy(), self.qvel.copy(),
                        None if self.button_states is None else self.button_states.copy(),
                        [(m, {k: np.copy(v) for k, v in a.items()}) for m, a in self.goal_calls], self.button_kw)


def sync_derived(env) -> None:
    """mj_forward on the live env so derived quantities (site_xpos used by set_control, etc.) match qpos/qvel.
    After mj_step they lag one step while restore() ends in mj_forward; without this a restored Cube rollout differs
    from the live continuation by ~1e-3. Call on the live env before every capture."""
    import mujoco
    mujoco.mj_forward(env.model, env._data)


def capture(env, goal_calls=None) -> Snapshot:
    """Snapshot the simulator state of `env` (unwrapped). goal_calls are the goal callables the
    eval config applies (e.g. [("set_target_pos", {...}), ("set_goal_effector", {...})])."""
    btn = getattr(env, "_cur_button_states", None)
    return Snapshot(np.array(env._data.qpos, copy=True), np.array(env._data.qvel, copy=True),
                    None if btn is None else np.array(btn, copy=True), list(goal_calls or []),
                    button_kw=_scene_kw(env))


def _scene_kw(env) -> bool:
    """True for stable-worldmodel's vendored SceneEnv (set_state(qpos, qvel, **button_state_<i>))."""
    import inspect
    try:
        return any(p.kind == p.VAR_KEYWORD for p in inspect.signature(env.set_state).parameters.values())
    except (TypeError, ValueError):
        return False


def restore(env, snap: Snapshot) -> None:
    """Restore `snap` into `env` and re-apply the goal callables."""
    if snap.button_states is not None and snap.button_kw:
        env.set_state(snap.qpos.copy(), snap.qvel.copy(),
                      **{f"button_state_{i}": int(b) for i, b in enumerate(snap.button_states)})
    elif snap.button_states is not None:
        env.set_state(snap.qpos.copy(), snap.qvel.copy(), snap.button_states.copy())
    else:
        env.set_state(snap.qpos.copy(), snap.qvel.copy())
    env._success = False
    for method, kwargs in snap.goal_calls:
        getattr(env, method)(**{k: np.copy(v) for k, v in kwargs.items()})


# ---- goal descriptions matching configs/eval/{cube,puzzle,scene}.yaml ----
def cube_goal_calls(goal_pos, goal_quat, goal_eef):
    return [("set_target_pos", dict(cube_id=0, target_pos=np.asarray(goal_pos), target_quat=np.asarray(goal_quat))),
            ("set_goal_effector", dict(goal_effector=np.asarray(goal_eef)))]


def puzzle_goal_calls(goal_buttons, goal_eef):
    return [("set_target_button_states", dict(target_button_states=np.asarray(goal_buttons))),
            ("set_goal_effector", dict(goal_effector=np.asarray(goal_eef)))]


def scene_goal_calls(goal_pos, goal_quat, goal_buttons, goal_drawer, goal_window, goal_eef):
    """Same calls and order as configs/eval/scene.yaml."""
    calls = [("set_cube_target_pos", dict(cube_id=0, target_pos=np.asarray(goal_pos), target_quat=np.asarray(goal_quat)))]
    calls += [("set_target_button_state", dict(button_id=i, target_state=int(b))) for i, b in enumerate(np.asarray(goal_buttons).reshape(-1))]
    calls += [("set_target_drawer_pos", dict(target_pos=float(np.asarray(goal_drawer).reshape(-1)[0]))),
              ("set_target_window_pos", dict(target_pos=float(np.asarray(goal_window).reshape(-1)[0]))),
              ("set_goal_effector", dict(goal_effector=np.asarray(goal_eef)))]
    return calls


# ---- task state and oracle cost ----
def task_state(env, task: str) -> dict:
    """Task-relevant state at the current time (from ob_info)."""
    info = env.compute_ob_info()
    eef = np.asarray(info["proprio/effector_pos"], dtype=float).reshape(-1)[:3]
    if task == "cube":
        return dict(block=np.asarray(info["privileged/block_0_pos"], dtype=float).reshape(-1)[:3], eef=eef)
    if task == "puzzle":
        return dict(buttons=np.asarray(env._cur_button_states).astype(int).copy(), eef=eef)
    if task == "scene":
        return dict(block=np.asarray(info["privileged/block_0_pos"], dtype=float).reshape(-1)[:3],
                    buttons=np.asarray(env._cur_button_states).astype(int).copy(),
                    drawer=float(np.asarray(info["privileged/drawer_pos"]).reshape(-1)[0]),
                    window=float(np.asarray(info["privileged/window_pos"]).reshape(-1)[0]), eef=eef)
    raise ValueError(task)


def d_true(state: dict, goal: dict, task: str) -> float:
    """Oracle task-state distance to the goal (lower = better).
    cube: ||block - goal_block|| + ||eef - goal_eef||.
    puzzle: #mismatched buttons + 0.5*tanh(||eef - goal_eef||) (eef only breaks ties; < 1).
    scene: #unmet object subgoals of the success check (cube within 0.04, each button state, drawer and window
    within 0.04) + 0.5*tanh(||block-goal|| + |drawer-goal| + |window-goal| + ||eef-goal_eef||) (continuous tie-break)."""
    e = float(np.linalg.norm(state["eef"] - goal["eef"]))
    if task == "cube":
        return float(np.linalg.norm(state["block"] - goal["block"])) + e
    if task == "puzzle":
        return float(np.sum(state["buttons"] != goal["buttons"])) + 0.5 * float(np.tanh(e))
    if task == "scene":
        eb = float(np.linalg.norm(state["block"] - goal["block"]))
        ed, ew = abs(state["drawer"] - goal["drawer"]), abs(state["window"] - goal["window"])
        unmet = int(eb > 0.04) + int(np.sum(state["buttons"] != goal["buttons"])) + int(ed > 0.04) + int(ew > 0.04)
        return float(unmet) + 0.5 * float(np.tanh(eb + ed + ew + e))
    raise ValueError(task)


@dataclass
class OpenLoopResult:
    hit: bool                  # success predicate fired at any step (first-hit label y)
    first_hit_step: int        # -1 if never
    final_state: dict          # task state at the end (goal time)
    n_steps: int


def execute_open_loop(env, snap: Snapshot, actions: np.ndarray, task: str,
                      stop_at_hit: bool = False) -> OpenLoopResult:
    """Restore snap, run `actions` (T, action_dim) open loop, label y by env._success
    (post_step predicate incl. the EEF term). Default keeps stepping to the goal time so
    final_state is the state at the goal time."""
    restore(env, snap)
    hit, first = False, -1
    for t, a in enumerate(actions):
        env.step(np.asarray(a))
        if getattr(env, "_success", False) and not hit:
            hit, first = True, t
            if stop_at_hit:
                break
    return OpenLoopResult(hit, first, task_state(env, task), len(actions))


def goal_from_env(env, task: str) -> tuple[dict, list]:
    """Read the goal currently set in a (live) env: (goal dict for d_true, goal callables for Snapshot).
    Cube: target block pos from the target mocap, quat identity (as set by OGBench), `_goal_eef`.
    Puzzle: `_target_button_states`, `_goal_eef`."""
    eef = np.asarray(env._goal_eef, dtype=float).reshape(-1)[:3]
    if task == "cube":
        pos = np.array(env._data.mocap_pos[env._cube_target_mocap_ids[0]], dtype=float)
        quat = np.array(env._data.mocap_quat[env._cube_target_mocap_ids[0]], dtype=float)
        return dict(block=pos, eef=eef), cube_goal_calls(pos, quat, eef)
    if task == "puzzle":
        b = np.asarray(env._target_button_states).astype(int).copy()
        return dict(buttons=b, eef=eef), puzzle_goal_calls(b, eef)
    if task == "scene":
        mid = env._cube_target_mocap_ids[0]
        pos = np.array(env._data.mocap_pos[mid], dtype=float); quat = np.array(env._data.mocap_quat[mid], dtype=float)
        b = np.asarray(env._target_button_states).astype(int).copy()
        dr = float(np.asarray(env._target_drawer_pos, dtype=float).reshape(-1)[0])  # goal callable may store a (1,) array
        wi = float(np.asarray(env._target_window_pos, dtype=float).reshape(-1)[0])
        return (dict(block=pos, buttons=b, drawer=dr, window=wi, eef=eef),
                scene_goal_calls(pos, quat, b, dr, wi, eef))
    raise ValueError(task)
