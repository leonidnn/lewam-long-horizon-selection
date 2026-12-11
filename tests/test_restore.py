"""The simulator copy must reproduce the live environment exactly: a candidate executed from a restored state has to
end where the live env ends with the same actions. CPU only; needs the packages in requirements.txt."""
import os

import numpy as np
import pytest

os.environ.setdefault("MUJOCO_GL", "disable")      # states only, no rendering
from lewam_oracle import restore_ogbench as og, restore_pusht as ps


def _puzzle_env():
    pytest.importorskip("ogbench")
    from lewam.envs.puzzle_env import make_puzzle_env
    return make_puzzle_env("3x3", ob_type="states", visualize_info=False, terminate_at_goal=True, eef_threshold=0.04)


def test_puzzle_restore_equals_live_continuation():
    live, orc = _puzzle_env(), _puzzle_env()
    live.reset(seed=1); orc.reset(seed=2)
    rng = np.random.default_rng(0)
    for _ in range(40):
        live.step(rng.uniform(-1, 1, live.action_space.shape))
    live.set_goal_effector(np.array([0.4, 0.0, 0.2]))
    live.set_target_button_states(np.ones_like(np.asarray(live._cur_button_states)))
    og.sync_derived(live)
    goal, calls = og.goal_from_env(live, "puzzle")
    snap = og.capture(live, calls)
    fut = rng.uniform(-1, 1, (25,) + live.action_space.shape)
    r1 = og.execute_open_loop(orc, snap, fut, "puzzle")
    r2 = og.execute_open_loop(orc, snap, fut, "puzzle")      # restoring twice gives the same result
    for a in fut:
        live.step(a)
    assert np.array_equal(live._data.qpos, orc._data.qpos)
    for k, v in og.task_state(live, "puzzle").items():
        assert np.array_equal(v, r1.final_state[k]) and np.array_equal(v, r2.final_state[k]), k


def test_scene_restore_equals_live_continuation():
    pytest.importorskip("ogbench")
    from stable_worldmodel.envs.ogbench.scene_env import SceneEnv
    import lewam.envs.scene_env  # noqa: F401  (EEF success term and set_goal_effector, as in the eval config)
    make = lambda: SceneEnv(env_type="scene", ob_type="states", multiview=False, eef_threshold=0.04)
    live, orc = make(), make()
    live.reset(seed=1); orc.reset(seed=2)
    rng = np.random.default_rng(0)
    live.set_state(live._data.qpos.copy(), live._data.qvel.copy(), button_state_0=0, button_state_1=1)
    for _ in range(30):
        live.step(rng.uniform(-1, 1, 5))
    live.set_goal_effector(np.array([0.4, 0.0, 0.2]))
    og.sync_derived(live)
    goal, calls = og.goal_from_env(live, "scene")
    snap = og.capture(live, calls)
    fut = rng.uniform(-1, 1, (25, 5))
    r = og.execute_open_loop(orc, snap, fut, "scene")
    for a in fut:
        live.step(a)
    assert np.array_equal(live._data.qpos, orc._data.qpos)
    for k, v in og.task_state(live, "scene").items():
        assert np.array_equal(np.asarray(v), np.asarray(r.final_state[k])), k


def test_pusht_replay_equals_live_continuation():
    gym = pytest.importorskip("gymnasium")
    import stable_worldmodel  # noqa: F401  (registers swm/PushT-v1)
    make = lambda: gym.make("swm/PushT-v1").unwrapped
    live, orc = make(), make()
    rec = ps.CallRecorder(live, seed=7)
    rng = np.random.default_rng(0)
    for _ in range(4):
        live.reset(seed=None)                                  # the dataset eval resets with seed=None
        live._set_state(np.array([220., 210., 240., 235., 0.4, 0, 0]) + rng.normal(0, 5, 7) * [1, 1, 1, 1, 0, 0, 0])
        live._set_goal_state(np.array([256., 256., 256., 256., 0.7, 0, 0]))
        for _ in range(40):                                    # push the block, so the restored state has contact
            blk, ag = np.array(live.block.position), np.array(live.agent.position)
            live.step(np.clip((blk - ag) / 100 + rng.normal(0, .2, 2), -1, 1))
        snap = rec.snapshot()
        fut = rng.uniform(-1, 1, (25, 2))
        r = ps.execute_open_loop(orc, snap, fut)
        for a in fut:
            live.step(a)
        assert np.array_equal(r.final_state, live._get_obs())
