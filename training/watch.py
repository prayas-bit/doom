"""Live viewer to watch the trained DoomAgent play in a window."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pygame

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "submission"))

from agent import DoomAgent
from doom_env import make_env


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--map", default=str(ROOT / "training" / "wads" / "heldout_backtrack_00.wad"))
    ap.add_argument("--map-name", default="MAP01")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ticks", type=int, default=2400)
    ap.add_argument("--fps", type=int, default=18)
    ap.add_argument("--scale", type=int, default=4)
    args = ap.parse_args()

    env = make_env(args.map, args.map_name, episode_ticks=args.ticks, render_buffers=True)
    agent = DoomAgent(env.observation_space, env.action_space, "cpu")

    w, h = 160 * args.scale, 120 * args.scale
    pygame.init()
    screen = pygame.display.set_mode((w, h + 36))
    pygame.display.set_caption(f"DoomAgent Live Viewer - {Path(args.map).name}")
    font = pygame.font.SysFont("monospace", 16, bold=True)
    clock = pygame.time.Clock()

    try:
        obs, _ = env.reset(seed=args.seed)
        agent.reset()
        step = 0
        running = True
        while running:
            for event in pygame.event.get():
                if event.type == pygame.QUIT or (event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE):
                    running = False

            rgb = obs["rgb"]  # (120, 160, 3)
            surf = pygame.surfarray.make_surface(np.transpose(rgb, (1, 0, 2)))
            surf = pygame.transform.scale(surf, (w, h))
            screen.fill((18, 18, 22))
            screen.blit(surf, (0, 0))

            hp = int(obs["vitals"][0])
            armor = int(obs["vitals"][1])
            keys = int(obs["vitals"][8:14].sum())
            hud = font.render(f"Step: {step:4d} | HP: {hp:3d} | Armor: {armor:3d} | Keys: {keys}", True, (230, 240, 255))
            screen.blit(hud, (10, h + 8))
            pygame.display.flip()

            act = agent.act(obs)
            obs, _, term, trunc, info = env.step(act)
            step += 1
            clock.tick(args.fps)

            if term or trunc:
                status = "EXIT REACHED!" if info["exit_reached"] else ("DIED" if term else "TIMEOUT")
                print(f"Episode finished at step {step}: {status}")
                time.sleep(1.5)
                break
    finally:
        env.close()
        pygame.quit()


if __name__ == "__main__":
    main()
