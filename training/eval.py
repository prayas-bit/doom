"""Held-out evaluation under unmodified Freedoom 2 rules at skill 3.

Measures:
- Exit rate & progression (keys, doors, locked doors unlocked, unique cells)
- Combat kills & survival rate
- Locked-door diagnostic (saw locked door before key -> unlocked door -> exited)
- Batch-1 mean / p95 decision latency
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "submission"))

from doom_env import make_env
from doom_env.sensors import RAY_LOCKED
from model import DoomPolicy, obs_to_tensors
from training.rewards import EpisodeRewardShaper


def evaluate_policy(
    policy: DoomPolicy,
    map_entries: list[dict],
    device: str = "cpu",
    seeds_per_map: int = 2,
    deterministic: bool = False,
    action_mode: str = "bernoulli",
    mask_weapon_switch: bool = False,
) -> dict:
    policy.eval()
    results = []
    latencies_ms = []

    with torch.no_grad():
        for entry in map_entries:
            env = make_env(
                entry["wad"],
                entry["map_name"],
                episode_ticks=entry["episode_ticks"],
                render_buffers=False,
            )
            try:
                for s in range(seeds_per_map):
                    obs, _ = env.reset(seed=1000 + s)
                    state = policy.init_state(1, device)
                    shaper = EpisodeRewardShaper()
                    shaper.reset(env.privileged_state())

                    saw_locked_before_key = False
                    unlocked_door = False
                    steps = 0

                    while True:
                        had_key = bool(np.sum(obs["vitals"][8:14]) > 0)
                        if not had_key and bool((obs["rays"]["hit_type"] == RAY_LOCKED).any()):
                            saw_locked_before_key = True

                        t0 = time.perf_counter()
                        t_obs = obs_to_tensors(obs, device)
                        logits, _, state = policy.forward_step(t_obs, state)
                        w_mask = (t_obs["vitals"][0, 3] <= 0.5) if mask_weapon_switch else None
                        act_t, _, _ = policy.sample_action(
                            logits[0],
                            action_mode=action_mode,
                            deterministic=deterministic,
                            weapon_switch_allowed=w_mask,
                        )
                        act = act_t.to(torch.int8).cpu().numpy()
                        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

                        obs, _, term, trunc, _ = env.step(act)
                        priv = env.privileged_state()
                        _, m = shaper.shape(priv, term, trunc)
                        if m["locked_unlocked"] > 0:
                            unlocked_door = True
                        steps += 1
                        if term or trunc:
                            results.append({
                                "name": entry["name"],
                                "family": entry["family"],
                                "exit_reached": bool(priv["exit_reached"]),
                                "survived": not bool(priv["dead"]),
                                "kills": int(priv["kills"]),
                                "keys": int(np.sum(priv["keys"])),
                                "doors": len(shaper.opened_doors),
                                "cells": len(shaper.visited),
                                "steps": steps,
                                "saw_locked_before_key": saw_locked_before_key,
                                "unlocked_door": unlocked_door,
                            })
                            break
            finally:
                env.close()

    n = len(results)
    diag = [r for r in results if r["saw_locked_before_key"]]
    lat_sorted = sorted(latencies_ms)
    mean_lat = float(np.mean(lat_sorted)) if lat_sorted else 0.0
    p95_lat = float(lat_sorted[min(len(lat_sorted) - 1, int(0.95 * (len(lat_sorted) - 1)))]) if lat_sorted else 0.0

    # Composite progression score for checkpoint selection (unshaped, evaluation-aligned)
    exit_rate = float(np.mean([r["exit_reached"] for r in results]))
    mean_keys = float(np.mean([r["keys"] for r in results]))
    mean_doors = float(np.mean([r["doors"] for r in results]))
    mean_cells = float(np.mean([r["cells"] for r in results]))
    survival_rate = float(np.mean([r["survived"] for r in results]))
    mean_kills = float(np.mean([r["kills"] for r in results]))
    selection_score = exit_rate * 10.0 + mean_keys * 2.0 + mean_doors * 1.0 + mean_cells * 0.05

    return {
        "num_maps": len(map_entries),
        "num_episodes": n,
        "exit_rate": exit_rate,
        "survival_rate": survival_rate,
        "mean_kills": mean_kills,
        "mean_keys": mean_keys,
        "mean_doors": mean_doors,
        "mean_cells": mean_cells,
        "selection_score": selection_score,
        "diag_episodes": len(diag),
        "diag_unlock_rate": float(np.mean([r["unlocked_door"] for r in diag])) if diag else 0.0,
        "diag_exit_rate": float(np.mean([r["exit_reached"] for r in diag])) if diag else 0.0,
        "latency_mean_ms": mean_lat,
        "latency_p95_ms": p95_lat,
        "per_map": results,
    }


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--manifest", default=str(ROOT / "training" / "wads" / "manifest.json"))
    ap.add_argument("--split", default="heldout")
    ap.add_argument("--seeds", type=int, default=2)
    args = ap.parse_args()

    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cfg = ckpt.get("config", {})
    policy = DoomPolicy(
        hidden_dim=int(cfg.get("hidden_dim", 128)),
        scene_dim=int(cfg.get("scene_dim", 128)),
        num_slots=int(cfg.get("num_slots", 16)),
        mem_dim=int(cfg.get("mem_dim", 64)),
        use_memory=cfg.get("use_memory", True),
        angular_rays=bool(cfg.get("angular_rays", False)),
    )
    policy.load_state_dict(ckpt["model_state"])
    manifest = [m for m in json.load(open(args.manifest)) if m["split"] == args.split]
    metrics = evaluate_policy(
        policy,
        manifest,
        device="cpu",
        seeds_per_map=args.seeds,
        action_mode=cfg.get("action_mode", "bernoulli"),
        mask_weapon_switch=cfg.get("mask_weapon_switch", False),
    )
    print(json.dumps(metrics, indent=2))
