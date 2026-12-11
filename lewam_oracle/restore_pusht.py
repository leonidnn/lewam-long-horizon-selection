"""Push-T (stable-worldmodel swm/PushT-v1) restore by replay, oracle distance and success (torch-free).

`PushT._set_state` cannot restore a mid-episode state exactly (stable-worldmodel issue #368: in 0.1.1 it takes one extra
physics step and the 7-d state has no block velocity; even with these fixed, rollouts after contact differ from the live
env). We restore by REPLAY:
every state-changing call the live (unwrapped) env received since its last reset is recorded in order --
reset(seed, options), the eval callables (`_set_state`, `_set_goal_state`) and every `step(action)` -- and the
oracle env re-executes the same calls from a fresh reset. pymunk is deterministic for an identical call sequence
in one process, so the replayed env equals the live env bit for bit (tests/test_restore.py).

The live World resets dataset episodes with seed=None (random reset variation, later overwritten by the start
`_set_state`). To make the reset itself reproducible the recorder replaces a None seed by a seed drawn from its
own generator (deterministic per run; same distribution as the stock random seed) and records it.

Clone (deepcopy of the env / pymunk space after one replay) is NOT exact: tested in-process, the second and later
copies diverge from the live continuation by up to ~130 px within 25 steps of contact.
So every candidate is restored by a full replay (~0.55 ms per step).
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field

import numpy as np

RECORDED = ("reset", "_set_state", "_set_goal_state", "step")


class CallRecorder:
    """Records top-level state-changing calls on an unwrapped Push-T env (instance-level method wrappers, so
    gym wrappers and World._apply_callables are recorded wherever they call from; nested calls such as the
    `_set_state` inside `reset` are not recorded twice)."""

    def __init__(self, env, seed: int = 0):
        self.env, self.log, self._depth = env, [], 0
        self._rng = np.random.default_rng(seed)
        for name in RECORDED:
            orig = getattr(env, name)
            setattr(env, name, self._wrap(name, orig))

    def _wrap(self, name, orig):
        def call(*args, **kwargs):
            if self._depth == 0:
                if name == "reset":
                    if kwargs.get("seed", args[0] if args else None) is None:
                        kwargs["seed"] = int(self._rng.integers(2**31 - 1)); args = args[1:]
                    self.log = []
                self.log.append((name, copy.deepcopy(args), copy.deepcopy(kwargs)))
            self._depth += 1
            try:
                return orig(*args, **kwargs)
            finally:
                self._depth -= 1
        return call

    def snapshot(self) -> "ReplaySnapshot":
        return ReplaySnapshot(list(self.log))

    def n_steps(self) -> int:
        return sum(1 for c in self.log if c[0] == "step")


@dataclass
class ReplaySnapshot:
    calls: list = field(default_factory=list)       # [(method, args, kwargs)], first call is reset

    def replay(self, env) -> None:
        assert self.calls and self.calls[0][0] == "reset", "snapshot must start with reset"
        for name, a, k in self.calls:
            getattr(env, name)(*copy.deepcopy(a), **copy.deepcopy(k))


def restore(env, snap: ReplaySnapshot) -> None:
    """Bring `env` (unwrapped oracle Push-T) to the snapshot state by replaying the call log from reset."""
    snap.replay(env)


# ---- task state, oracle distance, success (match PushT.eval_state of the installed version) ----
def block_symmetry(env) -> float:
    """Angle period used by the installed eval_state: swm main compares modulo the shape symmetry, swm 0.1.1
    (paper version) uses the full turn."""
    sym = getattr(env, "shape_symmetry_angles", None)
    if not sym:
        return 2 * np.pi
    shape = env.shapes[int(env.variation_space["block"]["shape"].value)]
    return float(sym.get(shape, 2 * np.pi))


def errors(cur_state, goal_state, symmetry=2 * np.pi) -> tuple[float, float]:
    """(pos_err, angle_err) exactly as PushT.eval_state: pos over state[:4] (agent xy AND block xy, pixels),
    angle of the block wrapped to the symmetry period. Success: pos_err < 20 and angle_err < pi/9."""
    g, c = np.asarray(goal_state, np.float64), np.asarray(cur_state, np.float64)
    pos = float(np.linalg.norm(g[:4] - c[:4]))
    ang = float(np.abs(g[4] - c[4]) % symmetry); ang = min(ang, symmetry - ang)
    return pos, ang


def d_true(cur_state, goal_state, symmetry=2 * np.pi) -> float:
    """Oracle distance: both success terms normalised by their thresholds, pos/20 + angle/(pi/9);
    success implies d_true < 2 and both terms < 1."""
    pos, ang = errors(cur_state, goal_state, symmetry)
    return pos / 20.0 + ang / (np.pi / 9)


def success(cur_state, goal_state, symmetry=2 * np.pi) -> bool:
    pos, ang = errors(cur_state, goal_state, symmetry)
    return pos < 20 and ang < np.pi / 9


@dataclass
class OpenLoopResult:
    hit: bool
    first_hit_step: int
    final_state: np.ndarray
    n_steps: int


def execute_open_loop(env, snap: ReplaySnapshot, actions) -> OpenLoopResult:
    """Restore, run `actions` open loop; y = terminated (env's own eval_state) at any step (first hit)."""
    restore(env, snap)
    hit, first = False, -1
    for t, a in enumerate(actions):
        _, _, term, _, _ = env.step(np.asarray(a, dtype=np.float64))
        if term and not hit:
            hit, first = True, t
    return OpenLoopResult(hit, first, np.asarray(env._get_obs(), np.float64), len(actions))
