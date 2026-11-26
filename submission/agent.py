"""Evaluation entry point for DoomAgent (Contract: docs/CONTRACT.md §6)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from model import DoomPolicy, PolicyState, obs_to_tensors

SUBMISSION_DIR = Path(__file__).resolve().parent
WEIGHTS_PATH = SUBMISSION_DIR / "weights" / "model.pt"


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
        ).to(self.device)
        self.policy.load_state_dict(ckpt["model_state"])
        self.policy.eval()
        self.state: PolicyState | None = None

    def reset(self) -> None:
        self.state = self.policy.init_state(1, self.device)

    def act(self, observation: dict) -> np.ndarray:
        if self.state is None:
            self.reset()
        with torch.no_grad():
            t_obs = obs_to_tensors(observation, self.device)
            logits, _, self.state = self.policy.forward_step(t_obs, self.state)
            probs = torch.sigmoid(logits[0])
            action = torch.bernoulli(probs).to(torch.int8).cpu().numpy()
        return action
