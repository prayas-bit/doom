"""Live viewer to watch the trained DoomAgent (or a checkpoint progression) play in a window."""

from __future__ import annotations

import argparse
import math
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pygame
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "submission"))

from agent import DoomAgent
from doom_env import make_env
from model import DoomPolicy, obs_to_tensors
from viewer_rules import RuleTracker, apply_viewer_rules

def run_episode(env, policy: DoomPolicy, action_mode: str, label: str, args, screen, font, clock) -> bool:
    w, h = 160 * args.scale, 120 * args.scale
    obs, _ = env.reset(seed=args.seed)
    state = policy.init_state(1, "cpu")
    tracker = RuleTracker()
    step = 0
    while True:
        for event in pygame.event.get():
            if event.type == pygame.QUIT or (event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE):
                return False

        rgb = obs["rgb"]
        surf = pygame.surfarray.make_surface(np.transpose(rgb, (1, 0, 2)))
        surf = pygame.transform.scale(surf, (w, h))
        screen.fill((18, 18, 22))
        screen.blit(surf, (0, 0))

        hp = int(obs["vitals"][0])
        armor = int(obs["vitals"][1])
        keys = int(obs["vitals"][8:14].sum())

        with torch.no_grad():
            logits, _, state = policy.forward_step(obs_to_tensors(obs, "cpu"), state)
            act_t, _, _ = policy.sample_action(logits[0], action_mode=action_mode, deterministic=args.deterministic)
            act = act_t.to(torch.int8).cpu().numpy()

        mode_tag = "POLICY"
        if args.rules:
            act, mode_tag = apply_viewer_rules(obs, act, step, env.privileged_state(), tracker, env=env)

        hud = font.render(f"{label} [{mode_tag}] | Step: {step:4d} | HP: {hp:3d} | Armor: {armor:3d} | Keys: {keys}", True, (230, 240, 255))
        screen.blit(hud, (10, h + 8))
        pygame.display.flip()

        obs, _, term, trunc, info = env.step(act)
        step += 1
        clock.tick(args.fps)

        if term or trunc:
            status = "EXIT REACHED!" if info["exit_reached"] else ("DIED" if term else "TIMEOUT")
            print(f"[{label}] Episode finished at step {step}: {status}")
            time.sleep(1.0)
            return True


def load_policy(ckpt_path: Path) -> tuple[DoomPolicy, str]:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ckpt.get("config", {})
    pol = DoomPolicy(
        hidden_dim=int(cfg.get("hidden_dim", 128)),
        scene_dim=int(cfg.get("scene_dim", 128)),
        num_slots=int(cfg.get("num_slots", 16)),
        mem_dim=int(cfg.get("mem_dim", 64)),
        use_memory=bool(cfg.get("use_memory", True)),
        angular_rays=bool(cfg.get("angular_rays", False)),
    )
    pol.load_state_dict(ckpt["model_state"])
    pol.eval()
    return pol, str(cfg.get("action_mode", "bernoulli"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--map", default=str(ROOT / "training" / "wads" / "heldout_backtrack_00.wad"))
    ap.add_argument("--map-name", default="MAP01")
    ap.add_argument("--ckpt", default=str(ROOT / "submission" / "weights" / "model.pt"))
    ap.add_argument("--ckpt-dir", default="", help="Replay all *.pt checkpoints in a directory in sorted order")
    ap.add_argument("--deterministic", action="store_true")
    ap.add_argument("--rules", action="store_true", help="Local-only viewer heuristic: engage enemies / approach doors in sight")
    ap.add_argument("--loop", action="store_true", help="Replay episodes in a loop until Esc or window close")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ticks", type=int, default=2400)
    ap.add_argument("--fps", type=int, default=8)
    ap.add_argument("--scale", type=int, default=4)
    args = ap.parse_args()

    env = make_env(args.map, args.map_name, episode_ticks=args.ticks, render_buffers=True)
    w, h = 160 * args.scale, 120 * args.scale
    pygame.init()
    screen = pygame.display.set_mode((w, h + 36))
    pygame.display.set_caption(f"DoomAgent Live Viewer - {Path(args.map).name}")
    font = pygame.font.SysFont("monospace", 15, bold=True)
    clock = pygame.time.Clock()

    try:
        if args.ckpt_dir:
            ckpts = sorted(Path(args.ckpt_dir).glob("*.pt"))
            for p in ckpts:
                pol, mode = load_policy(p)
                if not run_episode(env, pol, mode, p.stem, args, screen, font, clock):
                    break
        else:
            pol, mode = load_policy(Path(args.ckpt))
            while True:
                if not run_episode(env, pol, mode, Path(args.ckpt).stem, args, screen, font, clock):
                    break
                if not args.loop:
                    break
    finally:
        env.close()
        pygame.quit()


if __name__ == "__main__":
    main()
