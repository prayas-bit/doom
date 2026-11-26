"""Diagnostic suite for DoomPolicy / DoomAgent (keeps diagnostics out of submission/agent.py)."""

from __future__ import annotations

import csv
import hashlib
import json
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "submission"))
sys.path.insert(0, str(ROOT))

from doom_env import make_env, spaces as S
from model import DoomPolicy, obs_to_tensors
from training.vec_env import _pack_obs
from training.ppo import to_torch_obs

DIAG_DIR = ROOT / "diagnostics"
WEIGHTS_PATH = ROOT / "submission" / "weights" / "model.pt"
BEST_CKPT_PATH = ROOT / "training" / "runs" / "gru_baseline" / "best.pt"
HISTORY_PATH = ROOT / "training" / "runs" / "gru_baseline" / "history.json"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_wiring(policy: DoomPolicy) -> dict:
    """Step 1: Verify observation parity, action indices, frame skip, and recurrent state lifecycle."""
    env = make_env(str(ROOT / "maps" / "two_rooms.wad"), "MAP01", episode_ticks=200, render_buffers=False)
    try:
        obs, _ = env.reset(seed=0)
        # 1. Tensor parity between training pipeline (_pack_obs -> to_torch_obs) and inference (obs_to_tensors)
        packed = _pack_obs(obs)
        batch_packed = {k: np.expand_dims(v, 0) for k, v in packed.items()}
        t_train = to_torch_obs(batch_packed, "cpu")
        t_infer = obs_to_tensors(obs, "cpu")
        parity = all(torch.equal(t_train[k], t_infer[k]) for k in t_train)

        # 2. Recurrent state persistence & reset
        s0 = policy.init_state(1, "cpu")
        with torch.no_grad():
            _, _, s1 = policy.forward_step(t_infer, s0)
        state_persists = not torch.equal(s0.h, s1.h)
        s_reset = policy.init_state(1, "cpu")
        state_resets = torch.equal(s0.h, s_reset.h) and float(s_reset.h.abs().max()) == 0.0

        return {
            "weights_path": str(WEIGHTS_PATH),
            "weights_sha256": sha256_file(WEIGHTS_PATH),
            "source_ckpt_path": str(BEST_CKPT_PATH),
            "source_ckpt_sha256": sha256_file(BEST_CKPT_PATH),
            "train_infer_tensor_parity": parity,
            "recurrent_state_persists": state_persists,
            "recurrent_state_resets_to_zero": state_resets,
            "frame_skip": S.FRAME_SKIP,
            "buttons": list(S.BUTTONS),
            "entity_types": list(S.ENTITY_TYPES),
            "ray_hit_types": list(S.RAY_HIT_TYPES),
        }
    finally:
        env.close()


class ComponentShaper:
    """Tracks exact reward totals by component for diagnostics."""

    def __init__(self, cell_size: float = 64.0, max_novel_cells: int = 40):
        self.cell_size = cell_size
        self.max_novel_cells = max_novel_cells

    def reset(self, priv: dict) -> None:
        self.visited = {(int(priv["x"] // self.cell_size), int(priv["y"] // self.cell_size))}
        self.opened_doors: set[int] = set()
        self.prev_keys = np.asarray(priv["keys"], dtype=np.int8).copy()
        self.prev_kills = int(priv["kills"])
        self.prev_dmg = float(priv["damage_taken"])
        self.init_ceil = None if priv["sector_ceiling"] is None else priv["sector_ceiling"].copy()
        self.totals = {
            "r_exit": 0.0,
            "r_death": 0.0,
            "r_keys": 0.0,
            "r_doors": 0.0,
            "r_locked_doors": 0.0,
            "r_novelty": 0.0,
            "r_kills": 0.0,
            "r_damage": 0.0,
            "r_step": 0.0,
        }

    def step(self, priv: dict) -> dict[str, float]:
        d = {k: 0.0 for k in self.totals}
        d["r_step"] = -0.002
        if priv["exit_reached"]:
            eff = 1.0 - min(1.0, priv["tic"] / max(1, priv["episode_ticks"]))
            d["r_exit"] = 5.0 + 0.5 * eff
        elif priv["dead"]:
            d["r_death"] = -1.5

        cur_keys = np.asarray(priv["keys"], dtype=np.int8)
        new_keys = int(np.maximum(0, cur_keys - self.prev_keys).sum())
        d["r_keys"] = 1.5 * new_keys
        self.prev_keys = cur_keys.copy()

        if priv["sector_ceiling"] is not None and priv["door_lock"] is not None and self.init_ceil is not None:
            ceil = priv["sector_ceiling"]
            locks = priv["door_lock"]
            for sid in range(len(locks)):
                if locks[sid] >= 0 and sid not in self.opened_doors and ceil[sid] > self.init_ceil[sid] + 8.0:
                    self.opened_doors.add(sid)
                    if locks[sid] > 0:
                        d["r_locked_doors"] += 2.0
                    else:
                        d["r_doors"] += 0.4

        cell = (int(priv["x"] // self.cell_size), int(priv["y"] // self.cell_size))
        if cell not in self.visited:
            self.visited.add(cell)
            if len(self.visited) <= self.max_novel_cells:
                d["r_novelty"] = 0.05

        dkills = int(priv["kills"]) - self.prev_kills
        d["r_kills"] = 0.25 * max(0, dkills)
        self.prev_kills = int(priv["kills"])

        ddmg = max(0.0, float(priv["damage_taken"]) - self.prev_dmg)
        d["r_damage"] = -0.005 * ddmg
        self.prev_dmg = float(priv["damage_taken"])

        for k, v in d.items():
            self.totals[k] += v
        return d


def run_comparison(policy: DoomPolicy) -> tuple[list[dict], list[dict], dict]:
    maps = [
        {"name": "train_arena_00", "wad": str(ROOT / "training" / "wads" / "train_arena_00.wad"), "ticks": 2100},
        {"name": "heldout_backtrack_00", "wad": str(ROOT / "training" / "wads" / "heldout_backtrack_00.wad"), "ticks": 2400},
    ]
    env_seeds = [0, 1, 2]
    modes = ["greedy", "sampled", "random"]

    episode_rows = []
    all_traces: dict[tuple[str, str, int], list[dict]] = {}
    head_entropies = {mode: [[] for _ in range(len(S.BUTTONS))] for mode in ("greedy", "sampled")}
    head_probs_sum = {mode: np.zeros(len(S.BUTTONS), dtype=np.float64) for mode in ("greedy", "sampled")}
    head_counts = {mode: 0 for mode in ("greedy", "sampled")}

    policy.eval()
    for m in maps:
        env = make_env(m["wad"], "MAP01", episode_ticks=m["ticks"], render_buffers=True)
        try:
            for env_seed in env_seeds:
                for mode in modes:
                    policy_seed = 1000 + env_seed * 10 + modes.index(mode)
                    torch_gen = torch.Generator(device="cpu").manual_seed(policy_seed)
                    np_rng = np.random.default_rng(policy_seed)

                    obs, _ = env.reset(seed=env_seed)
                    state = policy.init_state(1, "cpu")
                    shaper = ComponentShaper()
                    shaper.reset(env.privileged_state())

                    prev_priv = env.privileged_state()
                    invalid_actions = 0
                    lats_ms = []
                    trace = []
                    unlocked_doors = 0
                    step = 0

                    while True:
                        t0 = time.perf_counter()
                        if mode == "random":
                            probs = np.full(len(S.BUTTONS), 0.5, dtype=np.float32)
                            action = np_rng.integers(0, 2, size=len(S.BUTTONS), dtype=np.int8)
                        else:
                            with torch.no_grad():
                                t_obs = obs_to_tensors(obs, "cpu")
                                logits, _, state = policy.forward_step(t_obs, state)
                                probs_t = torch.sigmoid(logits[0])
                                probs = probs_t.cpu().numpy()
                                if mode == "greedy":
                                    action = (probs_t > 0.5).to(torch.int8).cpu().numpy()
                                else:
                                    action = torch.bernoulli(probs_t, generator=torch_gen).to(torch.int8).cpu().numpy()
                        lats_ms.append((time.perf_counter() - t0) * 1000.0)

                        if mode in ("greedy", "sampled"):
                            p_clip = np.clip(probs, 1e-6, 1.0 - 1e-6)
                            ent = -(p_clip * np.log(p_clip) + (1.0 - p_clip) * np.log(1.0 - p_clip))
                            for bi in range(len(S.BUTTONS)):
                                head_entropies[mode][bi].append(float(ent[bi]))
                            head_probs_sum[mode] += probs
                            head_counts[mode] += 1

                        if not env.action_space.contains(action):
                            invalid_actions += 1

                        front_type_id = int(obs["rays"]["hit_type"][0])
                        front_dist_u = float(obs["rays"]["distance"][0]) * S.RAY_RANGE
                        min_dist_u = float(obs["rays"]["distance"].min()) * S.RAY_RANGE
                        ents = obs["visible_entities"]
                        enemy_vis = int(
                            sum(
                                1
                                for i in range(S.MAX_ENTITIES)
                                if ents["mask"][i] and S.ENTITY_TYPES[ents["entity_type"][i]].startswith("enemy")
                            )
                        )
                        ammo = float(obs["vitals"][S.VITALS_INDEX["selected_weapon_ammo"]])
                        hp_before = float(obs["vitals"][S.VITALS_INDEX["health"]])
                        # Check if RGB contains any hazard floor cue (e.g. non-standard floor color)
                        rgb_mean = float(obs["rgb"].mean())

                        obs, _, term, trunc, info = env.step(action)
                        priv = env.privileged_state()
                        d_rew = shaper.step(priv)
                        if d_rew["r_locked_doors"] > 0:
                            unlocked_doors += 1

                        dx = priv["x"] - prev_priv["x"]
                        dy = priv["y"] - prev_priv["y"]
                        speed_upt = float(np.hypot(dx, dy) / S.FRAME_SKIP)
                        hp_after = float(priv["health"])
                        dmg_delta = float(priv["damage_taken"] - prev_priv["damage_taken"])

                        act_names = "+".join(S.BUTTONS[i] for i in range(len(S.BUTTONS)) if action[i]) or "NOOP"
                        trace.append({
                            "mode": mode,
                            "map": m["name"],
                            "env_seed": env_seed,
                            "policy_seed": policy_seed,
                            "step": step,
                            "front_ray_type": S.RAY_HIT_TYPES[front_type_id],
                            "front_ray_dist_u": round(front_dist_u, 1),
                            "min_ray_dist_u": round(min_dist_u, 1),
                            "enemy_visible_cnt": enemy_vis,
                            "ammo": int(ammo),
                            "hp_before": int(hp_before),
                            "hp_after": int(hp_after),
                            "dmg_delta": round(dmg_delta, 1),
                            "pos_x": round(priv["x"], 1),
                            "pos_y": round(priv["y"], 1),
                            "speed_upt": round(speed_upt, 2),
                            "rgb_mean": round(rgb_mean, 1),
                            **{f"p_{b}": round(float(probs[i]), 3) for i, b in enumerate(S.BUTTONS)},
                            "action": act_names,
                            "step_reward": round(sum(d_rew.values()), 4),
                        })

                        prev_priv = priv
                        step += 1
                        if term or trunc:
                            hp_loss = max(0.0, 100.0 - float(priv["health"])) if priv["dead"] else float(priv["damage_taken"])
                            episode_rows.append({
                                "mode": mode,
                                "map": m["name"],
                                "env_seed": env_seed,
                                "policy_seed": policy_seed,
                                "steps": step,
                                "exit_reached": int(priv["exit_reached"]),
                                "died": int(priv["dead"]),
                                "timeout": int(priv["timeout"]),
                                "keys": int(np.sum(priv["keys"])),
                                "doors_opened": len(shaper.opened_doors),
                                "locked_unlocked": unlocked_doors,
                                "kills": int(priv["kills"]),
                                "damage_taken": round(float(priv["damage_taken"]), 2),
                                "hp_final": round(float(priv["health"]), 1),
                                "cells": len(shaper.visited),
                                "invalid_actions": invalid_actions,
                                "lat_mean_ms": round(float(np.mean(lats_ms)), 3),
                                "lat_p95_ms": round(float(np.percentile(lats_ms, 95)), 3),
                                **{k: round(v, 4) for k, v in shaper.totals.items()},
                                "r_total": round(sum(shaper.totals.values()), 4),
                            })
                            all_traces[(mode, m["name"], env_seed)] = trace
                            break
        finally:
            env.close()

    head_stats = {}
    for mode in ("greedy", "sampled"):
        head_stats[mode] = {
            S.BUTTONS[i]: {
                "mean_prob": round(float(head_probs_sum[mode][i] / max(1, head_counts[mode])), 4),
                "mean_entropy_nats": round(float(np.mean(head_entropies[mode][i])), 4),
            }
            for i in range(len(S.BUTTONS))
        }
    return episode_rows, all_traces, head_stats


def main() -> None:
    DIAG_DIR.mkdir(parents=True, exist_ok=True)
    ckpt = torch.load(WEIGHTS_PATH, map_location="cpu", weights_only=True)
    cfg = ckpt["config"]
    policy = DoomPolicy(
        hidden_dim=cfg["hidden_dim"],
        scene_dim=cfg["scene_dim"],
        num_slots=cfg["num_slots"],
        mem_dim=cfg["mem_dim"],
        use_memory=cfg["use_memory"],
    )
    policy.load_state_dict(ckpt["model_state"])

    wiring = verify_wiring(policy)
    episode_rows, all_traces, head_stats = run_comparison(policy)

    # Save resolved_config.json
    full_ckpt = torch.load(BEST_CKPT_PATH, map_location="cpu", weights_only=False)
    resolved = {
        "wiring": wiring,
        "training_config": cfg,
        "checkpoint_step": int(full_ckpt["step"]),
        "checkpoint_eval_metrics": {k: v for k, v in full_ckpt["eval_metrics"].items() if k != "per_map"},
        "inference_head_stats": head_stats,
    }
    (DIAG_DIR / "resolved_config.json").write_text(json.dumps(resolved, indent=2))

    # Save episodes.csv
    with open(DIAG_DIR / "episodes.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(episode_rows[0].keys()))
        w.writeheader()
        w.writerows(episode_rows)

    # Pick representative failure trace (first sampled failure on heldout_backtrack_00, else train_arena_00)
    rep_trace = None
    for row in episode_rows:
        if row["mode"] == "sampled" and row["exit_reached"] == 0:
            rep_trace = all_traces[(row["mode"], row["map"], row["env_seed"])]
            break
    if rep_trace is None:
        rep_trace = next(iter(all_traces.values()))
    # Slice an informative 80-decision window (around damage or end of episode, or first 80 steps)
    dmg_steps = [i for i, r in enumerate(rep_trace) if r["dmg_delta"] > 0]
    if dmg_steps:
        end_idx = min(len(rep_trace), dmg_steps[-1] + 15)
        start_idx = max(0, end_idx - 80)
    else:
        end_idx = min(len(rep_trace), 80)
        start_idx = max(0, end_idx - 80)
    sliced_trace = rep_trace[start_idx:end_idx]
    with open(DIAG_DIR / "failure_trace.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(sliced_trace[0].keys()))
        w.writeheader()
        w.writerows(sliced_trace)

    # Save updates.csv from history.json, explicitly marking unlogged PPO signals as unavailable
    hist = json.loads(HISTORY_PATH.read_text())
    update_rows = []
    for h in hist:
        update_rows.append({
            "step": h["step"],
            "exit_rate": h["exit_rate"],
            "survival_rate": h["survival_rate"],
            "mean_keys": h["mean_keys"],
            "mean_doors": h["mean_doors"],
            "mean_cells": h["mean_cells"],
            "selection_score": h["selection_score"],
            "diag_unlock_rate": h["diag_unlock_rate"],
            "diag_exit_rate": h["diag_exit_rate"],
            "entropy_per_head": "unavailable",
            "approx_kl": "unavailable",
            "clip_fraction": "unavailable",
            "value_loss": "unavailable",
        })
    with open(DIAG_DIR / "updates.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(update_rows[0].keys()))
        w.writeheader()
        w.writerows(update_rows)

    print("Wrote diagnostics files to", DIAG_DIR)
    for mode in ("greedy", "sampled", "random"):
        sub = [r for r in episode_rows if r["mode"] == mode]
        print(
            f"MODE={mode:7s} | eps={len(sub)} | exits={sum(r['exit_reached'] for r in sub)}/{len(sub)} "
            f"| died={sum(r['died'] for r in sub)} | keys={np.mean([r['keys'] for r in sub]):.2f} "
            f"| kills={np.mean([r['kills'] for r in sub]):.2f} | cells={np.mean([r['cells'] for r in sub]):.1f} "
            f"| dmg={np.mean([r['damage_taken'] for r in sub]):.1f}"
        )


if __name__ == "__main__":
    main()
