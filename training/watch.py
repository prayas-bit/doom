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
from doom_env import spaces as S
from doom_env.sensors import RAY_DOOR, RAY_LOCKED
from model import DoomPolicy, obs_to_tensors

_FOV_RAYS = tuple(range(0, 9)) + tuple(range(56, 64))
_ENEMY_TYPES = {
    S.ENTITY_TYPES.index("enemy_melee"),
    S.ENTITY_TYPES.index("enemy_hitscan"),
    S.ENTITY_TYPES.index("enemy_projectile"),
}
_KEY_TYPE = S.ENTITY_TYPES.index("key")
_BTN = {name: i for i, name in enumerate(S.BUTTONS)}


@dataclass
class RuleTracker:
    """Tracks passed doors and visited cells so local --rules explores forward to exit/next door."""

    passed_doors: list[tuple[float, float, float, float]] = field(default_factory=list)
    pending_door: tuple[float, float, float, float] | None = None
    visited: dict[tuple[int, int], int] = field(default_factory=dict)
    prev_pos: tuple[float, float] | None = None
    stuck_steps: int = 0
    cell_size: float = 64.0

    def update_position(self, priv: dict | None) -> None:
        if priv is None:
            return
        px, py = float(priv["x"]), float(priv["y"])
        cell = (int(px // self.cell_size), int(py // self.cell_size))
        self.visited[cell] = self.visited.get(cell, 0) + 1

        if self.prev_pos is not None:
            if math.hypot(px - self.prev_pos[0], py - self.prev_pos[1]) < 2.0:
                self.stuck_steps += 1
            else:
                self.stuck_steps = 0
        self.prev_pos = (px, py)

        if self.pending_door is None:
            return
        dx, dy, ux, uy = self.pending_door
        signed_d = (px - dx) * ux + (py - dy) * uy
        dist_p = math.hypot(px - dx, py - dy)
        if signed_d > 24.0 and dist_p < 160.0:
            self.passed_doors.append(self.pending_door)
            self.pending_door = None
        elif dist_p > 300.0:
            self.pending_door = None

    def is_passed(self, hx: float, hy: float, px: float, py: float) -> bool:
        for dx, dy, ux, uy in self.passed_doors:
            if math.hypot(hx - dx, hy - dy) < 120.0 and ((px - dx) * ux + (py - dy) * uy) > 0.0:
                return True
        return False

    def ray_goes_to_passed_door(self, px: float, py: float, ang: float, ray_dist: float) -> bool:
        """True if moving along `ang` passes back through any already-crossed doorway."""
        rx, ry = math.cos(ang), math.sin(ang)
        for dx, dy, ux, uy in self.passed_doors:
            if ((px - dx) * ux + (py - dy) * uy) <= 0.0:
                continue
            vx, vy = dx - px, dy - py
            proj = vx * rx + vy * ry
            if 0.0 < proj < min(ray_dist + 32.0, 320.0):
                perp = abs(vx * ry - vy * rx)
                if perp < 72.0:
                    return True
        return False


def _steer_ray(ray_idx: int, move_threshold: int = 8) -> np.ndarray:
    offset = ray_idx if ray_idx <= 32 else ray_idx - S.NUM_RAYS  # +left, -right
    act = np.zeros(len(S.BUTTONS), dtype=np.int8)
    if offset > 1:
        act[_BTN["TURN_LEFT"]] = 1
    elif offset < -1:
        act[_BTN["TURN_RIGHT"]] = 1
    if abs(offset) <= move_threshold:
        act[_BTN["MOVE_FORWARD"]] = 1
    return act


def apply_viewer_rules(
    obs: dict,
    policy_act: np.ndarray,
    step: int,
    priv: dict | None = None,
    tracker: RuleTracker | None = None,
) -> tuple[np.ndarray, str]:
    """Local-only viewer heuristic:
    1. Enemy in sight -> turn & kill enemy.
    2. Key in sight -> pick up key (to unlock locked doors).
    3. Unpassed door in sight (360 deg) -> turn, go to door, open it.
    4. Otherwise -> explore unvisited open space toward exit/next door, avoiding passed doors.
    """
    if tracker is not None:
        tracker.update_position(priv)

    ents = obs["visible_entities"]
    enemy_indices = [
        i for i in range(len(ents["mask"]))
        if int(ents["mask"][i]) == 1 and int(ents["entity_type"][i]) in _ENEMY_TYPES
    ]
    if enemy_indices:
        idx = enemy_indices[0]  # visible_entities is already sorted nearest-first
        dist = float(ents["features"][idx, 0]) * S.RAY_RANGE
        sin_a = float(ents["features"][idx, 1])
        cos_a = float(ents["features"][idx, 2])
        act = np.zeros(len(S.BUTTONS), dtype=np.int8)
        if sin_a > 0.08:
            act[_BTN["TURN_LEFT"]] = 1
        elif sin_a < -0.08:
            act[_BTN["TURN_RIGHT"]] = 1
        if cos_a > 0.0 and abs(sin_a) <= 0.16:
            act[_BTN["ATTACK"]] = 1
        if dist > 160.0 and cos_a > 0.3:
            act[_BTN["MOVE_FORWARD"]] = 1
        return act, "ENEMY"

    key_indices = [
        i for i in range(len(ents["mask"]))
        if int(ents["mask"][i]) == 1 and int(ents["entity_type"][i]) == _KEY_TYPE
    ]
    if key_indices:
        idx = key_indices[0]
        sin_a = float(ents["features"][idx, 1])
        cos_a = float(ents["features"][idx, 2])
        act = np.zeros(len(S.BUTTONS), dtype=np.int8)
        if sin_a > 0.08:
            act[_BTN["TURN_LEFT"]] = 1
        elif sin_a < -0.08:
            act[_BTN["TURN_RIGHT"]] = 1
        if cos_a > 0.2:
            act[_BTN["MOVE_FORWARD"]] = 1
        return act, "KEY"

    r_types = obs["rays"]["hit_type"]
    r_dists = obs["rays"]["distance"]
    has_key = float(obs["vitals"][8:14].sum()) > 0.0
    door_types = (RAY_DOOR, RAY_LOCKED) if has_key else (RAY_DOOR,)

    px = float(priv["x"]) if priv is not None else 0.0
    py = float(priv["y"]) if priv is not None else 0.0
    heading = math.radians(float(priv["angle"])) if priv is not None else 0.0

    door_candidates: list[tuple[int, float, float, float, float]] = []
    for i in range(S.NUM_RAYS):
        if int(r_types[i]) not in door_types:
            continue
        dist = float(r_dists[i]) * S.RAY_RANGE
        ang = heading + i * (2.0 * math.pi / S.NUM_RAYS)
        hx = px + dist * math.cos(ang)
        hy = py + dist * math.sin(ang)
        if tracker is not None and priv is not None and tracker.is_passed(hx, hy, px, py):
            continue
        door_candidates.append((i, dist, hx, hy, ang))

    if door_candidates:
        best_r, dist, hx, hy, ang = min(door_candidates, key=lambda c: c[1])
        if tracker is not None and priv is not None and dist <= 140.0 and tracker.pending_door is None:
            tracker.pending_door = (hx, hy, math.cos(ang), math.sin(ang))
        act = _steer_ray(best_r, move_threshold=6)
        offset = best_r if best_r <= 32 else best_r - S.NUM_RAYS
        if dist <= 96.0 and abs(offset) <= 4 and step % 2 == 0:
            act[_BTN["USE"]] = 1
        if tracker is not None and tracker.stuck_steps >= 8:
            act[_BTN["MOVE_RIGHT"] if (step // 8) % 2 == 0 else _BTN["MOVE_LEFT"]] = 1
        return act, "DOOR"

    if priv is not None and tracker is not None:
        # Explore open directions leading to least-visited cells, avoiding passed doors.
        best_score = -1e9
        best_ray = 0
        for i in range(S.NUM_RAYS):
            dist = float(r_dists[i]) * S.RAY_RANGE
            if dist < 44.0:
                continue
            ang = heading + i * (2.0 * math.pi / S.NUM_RAYS)
            if tracker.ray_goes_to_passed_door(px, py, ang, dist):
                continue
            probe_d = min(dist * 0.65, 128.0)
            tx = px + probe_d * math.cos(ang)
            ty = py + probe_d * math.sin(ang)
            cell = (int(tx // tracker.cell_size), int(ty // tracker.cell_size))
            visits = tracker.visited.get(cell, 0)
            offset = abs(i if i <= 32 else i - S.NUM_RAYS)
            # Prefer unvisited space, open clearance, and forward momentum (avoid spinning)
            score = min(dist, 384.0) - 90.0 * visits - 3.0 * offset
            if score > best_score:
                best_score = score
                best_ray = i

        if best_score > -1e8:
            act = _steer_ray(best_ray, move_threshold=8)
            if tracker.stuck_steps >= 8:
                act[_BTN["TURN_LEFT"]] = 1
                act[_BTN["MOVE_RIGHT"]] = 1
            return act, "EXPLORE"

    return policy_act, "POLICY"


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
            act, mode_tag = apply_viewer_rules(obs, act, step, env.privileged_state(), tracker)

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
