"""Training-only reward shaping using DoomEnv.privileged_state() and official observations.

Follows the hackathon rules:
- Exit and progression (keys, doors, locked doors) are the primary signals.
- Spatial novelty is capped per episode so spinning/farming cannot pay.
- Necessary backtracking is never penalized.
- Optional action-alignment shaping (training only) penalizes pointless USE spam and
  rewards firing/aiming when an enemy is in the front cone.
"""

from __future__ import annotations

import numpy as np


class EpisodeRewardShaper:
    def __init__(self, cell_size: float = 64.0, max_novel_cells: int = 40):
        self.cell_size = cell_size
        self.max_novel_cells = max_novel_cells
        self.reset(None)

    def reset(self, priv: dict | None) -> None:
        self.visited: set[tuple[int, int]] = set()
        self.opened_doors: set[int] = set()
        if priv is None:
            self.prev_keys = np.zeros(6, dtype=np.int8)
            self.prev_kills = 0
            self.prev_dmg = 0.0
            self.init_ceil = None
            return
        self.visited.add((int(priv["x"] // self.cell_size), int(priv["y"] // self.cell_size)))
        self.prev_keys = np.asarray(priv["keys"], dtype=np.int8).copy()
        self.prev_kills = int(priv["kills"])
        self.prev_dmg = float(priv["damage_taken"])
        self.init_ceil = None if priv["sector_ceiling"] is None else priv["sector_ceiling"].copy()

    def shape(
        self,
        priv: dict,
        terminated: bool,
        truncated: bool,
        obs_before: dict | None = None,
        action: np.ndarray | None = None,
    ) -> tuple[float, dict]:
        r = -0.002  # small time step cost

        # 1. Exit / Death
        if priv["exit_reached"]:
            eff = 1.0 - min(1.0, priv["tic"] / max(1, priv["episode_ticks"]))
            r += 5.0 + 0.5 * eff
        elif priv["dead"]:
            r -= 1.5

        # 2. Key pickups
        cur_keys = np.asarray(priv["keys"], dtype=np.int8)
        new_keys = int(np.maximum(0, cur_keys - self.prev_keys).sum())
        if new_keys > 0:
            r += 1.5 * new_keys
        self.prev_keys = cur_keys.copy()

        # 3. Door & locked-door opening (first time each door sector opens)
        unlocked_now = 0
        doors_now = 0
        if priv["sector_ceiling"] is not None and priv["door_lock"] is not None and self.init_ceil is not None:
            ceil = priv["sector_ceiling"]
            locks = priv["door_lock"]
            for sid in range(len(locks)):
                if locks[sid] >= 0 and sid not in self.opened_doors:
                    if ceil[sid] > self.init_ceil[sid] + 8.0:
                        self.opened_doors.add(sid)
                        if locks[sid] > 0:
                            r += 2.5
                            unlocked_now += 1
                        else:
                            r += 1.0
                            doors_now += 1

        # 4. Capped spatial novelty (no penalty for backtracking!)
        cell = (int(priv["x"] // self.cell_size), int(priv["y"] // self.cell_size))
        if cell not in self.visited:
            self.visited.add(cell)
            if len(self.visited) <= self.max_novel_cells:
                r += 0.05

        # 5. Combat & damage
        dkills = int(priv["kills"]) - self.prev_kills
        if dkills > 0:
            r += 0.50 * dkills
        self.prev_kills = int(priv["kills"])

        ddmg = max(0.0, float(priv["damage_taken"]) - self.prev_dmg)
        if ddmg > 0:
            r -= 0.005 * ddmg
        self.prev_dmg = float(priv["damage_taken"])

        # 6. Training-only anti-USE-spam shaping (non-farmable: no positive per-step bonus!)
        if obs_before is not None and action is not None:
            r_types = obs_before["rays_type"] if "rays_type" in obs_before else obs_before["rays"]["hit_type"]
            r_dists = obs_before["rays_dist"] if "rays_dist" in obs_before else obs_before["rays"]["distance"]
            front_idx = (62, 63, 0, 1, 2)
            door_ahead = any(
                int(r_types[i]) in (2, 3) and float(r_dists[i]) * 1024.0 <= 112.0 for i in front_idx
            )
            if int(action[7]) == 1 and not door_ahead:
                r -= 0.015  # penalize spamming USE away from doors; opening door pays +1.0/+2.5 once

        metrics = {
            "new_keys": new_keys,
            "doors_opened": doors_now,
            "locked_unlocked": unlocked_now,
            "novel_cells": len(self.visited),
        }
        return float(r), metrics
