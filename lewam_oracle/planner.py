"""OraclePlanner: LeWAM's gradient planner (grad_all_k) that also exposes every decision's candidate pool.

Derived from lewam/eval/planners.py::LeWAMPlanner._gradient_plan at lewam 85f014f (grad_all_k=True path, one env).
Arithmetic and stopping rules are unchanged; the released eval batches all episodes, so random draws (not the algorithm) differ. After refinement, a hook (set by the driver) labels the 32 refined candidates in the simulator, and the
executed candidate is chosen by `labeler.select(select_mode, ...)`.

hook(plans_raw, meta) -> labels dict (reach, dist_true, cost_real) or None, where plans_raw are raw env actions
(M, T, action_dim) up to the goal time.
"""

from __future__ import annotations

import numpy as np
import torch

from lewam.eval.planners import LeWAMPlanner

from . import labeler


class OraclePlanner(LeWAMPlanner):
    def __init__(self, *args, select_mode: str = "learned", hook=None, **kwargs):
        super().__init__(*args, **kwargs)
        assert self.plan_mode == "grad" and self.grad_all_k, "OraclePlanner mirrors the grad_all_k planner"
        assert select_mode in labeler.MODES, select_mode
        self.select_mode, self.hook = select_mode, hook
        self.decisions: list[dict] = []        # one entry per replan; the driver drains it after each episode

    def _raw(self, plans: torch.Tensor, n_actions: int) -> np.ndarray:
        """z-scored plans (M, S, fs, A) -> raw env actions (M, n_actions, A)."""
        M = plans.shape[0]
        flat = plans.reshape(M, -1, plans.shape[-1])[:, :n_actions]
        return (flat * self._action_std + self._action_mean).detach().cpu().numpy()

    def _gradient_plan(self, history, history_pad, z_goal, steps_to_goal):
        n_envs, N, fs = history.shape[0], self.num_proposals, self.frameskip
        assert n_envs == 1, "OraclePlanner runs one env at a time (the oracle env is single)"
        self._last_z_goal = z_goal[0].detach()      # used by the driver's real-frame cost
        with torch.no_grad():
            history_rep = history.repeat_interleave(N, 0)
            pad_rep = history_pad.repeat_interleave(N, 0)
            goal_rep = z_goal.repeat_interleave(N, 0)
            steps_rep = steps_to_goal.repeat_interleave(N, 0) if steps_to_goal is not None else None
            actions, state_at_goal = self._imagine_rollout(history_rep, pad_rep, goal_rep, steps_rep)
            cost_pre = self._goal_cost(state_at_goal, goal_rep).view(n_envs, N)
            S = actions.shape[1]
            plans_pre = actions.view(n_envs * N, S, fs, -1).detach()
        generator = self._flow_generator(self.device)
        state_noise = [self.model.sample_state_noise(plans_pre.shape[0], self.device, generator)
                       for _ in range(self.rollout_steps)]      # same draw order as the released planner
        best_plan, best_cost = plans_pre.clone(), cost_pre.view(-1).clone()
        plan = plans_pre.clone().requires_grad_(True)
        opt = torch.optim.Adam([plan], lr=self.grad_lr)
        with torch.enable_grad():
            for it in range(self.grad_steps + 1):
                cost = self._rollout_cost_differentiable(history_rep, pad_rep, goal_rep, steps_rep, plan, state_noise)
                with torch.no_grad():
                    better = cost < best_cost
                    best_cost = torch.where(better, cost.detach(), best_cost)
                    best_plan[better] = plan.detach()[better]
                if it == self.grad_steps:
                    break
                loss = cost.sum()
                if self.grad_tr > 0:       # proximity penalty (paper lambda_prox = 0.01)
                    loss = loss + self.grad_tr * ((plan - plans_pre) ** 2).sum()
                opt.zero_grad()
                loss.backward()
                if self.grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_([plan], self.grad_clip)
                opt.step()
                if self.grad_action_clip > 0:
                    with torch.no_grad():
                        plan.clamp_(-self.grad_action_clip, self.grad_action_clip)
        c_post = best_cost.view(-1).cpu().numpy()
        n_act = int(min(S * fs, round(float(steps_to_goal[0])) * fs)) if steps_to_goal is not None else S * fs
        n_act = max(n_act, self.exec_actions_per_plan)
        stg = float(steps_to_goal[0]) if steps_to_goal is not None else -1.0
        labels = None if self.hook is None else self.hook(self._raw(best_plan, n_act), dict(steps_to_goal=stg))
        idx = labeler.select(self.select_mode, c_post, labels)
        self.decisions.append(dict(cost_pred=c_post, labels=labels, chosen=idx, steps_to_goal=stg))
        return best_plan[idx].detach().reshape(1, S * fs, -1)
