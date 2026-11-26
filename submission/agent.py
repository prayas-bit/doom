"""Evaluation entry point for DoomAgent (Contract: docs/CONTRACT.md §6)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from model import DoomPolicy, PolicyState, obs_to_tensors

SUBMISSION_DIR = Path(__file__).resolve().parent
WEIGHTS_PATH = SUBMISSION_DIR / "weights" / "model.pt"


_PISTOL_ID = 2


class DoomAgent:
    def __init__(self, observation_space, action_space, device: str):
        self.observation_space = observation_space
        self.action_space = action_space
        self.device = torch.device(device if (device == "cpu" or torch.cuda.is_available()) else "cpu")

        ckpt = torch.load(WEIGHTS_PATH, map_location=self.device, weights_only=True)
        cfg = ckpt.get("config", {})
        self.policy = DoomPolicy(
            hidden_dim=int(cfg.get("hidden_dim", 128)),
            scene_dim=int(cfg.get("scene_dim", 128)),
            num_slots=int(cfg.get("num_slots", 16)),
            mem_dim=int(cfg.get("mem_dim", 64)),
            use_memory=bool(cfg.get("use_memory", True)),
            angular_rays=bool(cfg.get("angular_rays", False)),
        ).to(self.device)
        self.policy.load_state_dict(ckpt["model_state"])
        self.policy.eval()
        self.action_mode = str(cfg.get("action_mode", "bernoulli"))
        self.mask_weapon_switch = bool(cfg.get("mask_weapon_switch", False))
        self.state: PolicyState | None = None
        self._prev_use = False
        self._prev_pistol_attack = False

    def reset(self) -> None:
        self.state = self.policy.init_state(1, self.device)
        self._prev_use = False
        self._prev_pistol_attack = False

    def act(self, observation: dict) -> np.ndarray:
        if self.state is None:
            self.reset()
        with torch.no_grad():
            t_obs = obs_to_tensors(observation, self.device)
            logits, _, self.state = self.policy.forward_step(t_obs, self.state)
            w_mask = None
            if self.mask_weapon_switch:
                w_mask = (t_obs["vitals"][0, 3] <= 0.5)
            act, _, _ = self.policy.sample_action(
                logits[0], action_mode=self.action_mode, weapon_switch_allowed=w_mask
            )
            action = act.to(torch.int8).cpu().numpy()

        # DOOM quirk 1: USE only triggers on a fresh 0 -> 1 transition.
        if self._prev_use:
            action[7] = 0
        self._prev_use = bool(action[7])

        # DOOM quirk 2: Holding ATTACK with the pistol spreads shots; release between shots.
        is_pistol = round(float(observation["vitals"][2])) == _PISTOL_ID
        if is_pistol and self._prev_pistol_attack:
            action[6] = 0
        self._prev_pistol_attack = bool(action[6]) and is_pistol

        return action
