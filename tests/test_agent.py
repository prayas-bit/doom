"""Tests for DoomPolicy and DoomAgent contract compliance."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "submission"))

from doom_env import make_env, spaces as S
from model import DoomPolicy, obs_to_tensors


def test_empty_entities_no_nan():
    policy = DoomPolicy(use_memory=True)
    policy.eval()
    obs_space = S.observation_space()
    obs = obs_space.sample()
    obs["visible_entities"]["mask"][:] = 0
    obs["visible_entities"]["features"][:] = 0.0
    obs["visible_entities"]["entity_type"][:] = 0

    state = policy.init_state(1, "cpu")
    with torch.no_grad():
        logits, val, next_state = policy.forward_step(obs_to_tensors(obs, "cpu"), state)
    assert torch.isfinite(logits).all()
    assert torch.isfinite(val).all()
    assert torch.isfinite(next_state.h).all()
    assert torch.isfinite(next_state.mem_keys).all()
    assert torch.isfinite(next_state.mem_vals).all()


def test_agent_reset_and_action_space():
    from agent import DoomAgent

    obs_space = S.observation_space()
    act_space = S.action_space()
    agent = DoomAgent(obs_space, act_space, "cpu")

    env = make_env(str(ROOT / "maps" / "two_rooms.wad"), "MAP01", episode_ticks=200, render_buffers=False)
    try:
        for map_idx in range(2):
            obs, _ = env.reset(seed=map_idx)
            agent.reset()
            for _ in range(10):
                action = agent.act(obs)
                assert act_space.contains(action), f"Invalid action: {action}"
                obs, _, term, trunc, _ = env.step(action)
                if term or trunc:
                    break
    finally:
        env.close()
