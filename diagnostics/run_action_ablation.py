"""Zero-retraining A/B test on the 122,880-step checkpoint:
Baseline A: 9 independent Bernoulli heads at T=1.
Candidate B: Categorical [0, l_a, l_b] for opposing pairs (fwd/back, left/right, turnL/turnR),
             unchanged Bernoulli(T=1) for ATTACK, USE, SELECT_NEXT_WEAPON.
"""

from __future__ import annotations

import csv
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "submission"))
sys.path.insert(0, str(ROOT))

from doom_env import make_env, spaces as S
from model import DoomPolicy, obs_to_tensors
from diagnostics.run_diagnostics import ComponentShaper

DIAG_DIR = ROOT / "diagnostics"
WEIGHTS_PATH = ROOT / "submission" / "weights" / "model.pt"
MANIFEST_PATH = ROOT / "training" / "wads" / "manifest.json"


def reconcile_previous_episodes() -> dict:
    """Recompute grouped summary and exact reward reconciliation directly from diagnostics/episodes.csv."""
    rows = list(csv.DictReader(open(DIAG_DIR / "episodes.csv")))
    grouped = defaultdict(list)
    for r in rows:
        grouped[(r["mode"], r["map"])].append(r)

    summary_rows = []
    for (mode, mname), grp in grouped.items():
        n = len(grp)
        comp_keys = ["r_exit", "r_death", "r_keys", "r_doors", "r_locked_doors", "r_novelty", "r_kills", "r_damage", "r_step"]
        comp_means = {k: float(np.mean([float(x[k]) for x in grp])) for k in comp_keys}
        r_total_mean = float(np.mean([float(x["r_total"]) for x in grp]))
        comp_sum = sum(comp_means.values())
        summary_rows.append({
            "mode": mode,
            "map": mname,
            "n": n,
            "exits": sum(int(x["exit_reached"]) for x in grp),
            "died": sum(int(x["died"]) for x in grp),
            "timeout": sum(int(x["timeout"]) for x in grp),
            "mean_keys": float(np.mean([float(x["keys"]) for x in grp])),
            "mean_kills": float(np.mean([float(x["kills"]) for x in grp])),
            "mean_cells": float(np.mean([float(x["cells"]) for x in grp])),
            "mean_dmg": float(np.mean([float(x["damage_taken"]) for x in grp])),
            **comp_means,
            "r_total_mean": r_total_mean,
            "r_comp_sum": comp_sum,
            "reconcile_diff": abs(r_total_mean - comp_sum),
        })

    # Overall mode totals
    by_mode = defaultdict(list)
    for r in rows:
        by_mode[r["mode"]].append(r)
    mode_totals = {}
    for mode, grp in by_mode.items():
        comp_keys = ["r_exit", "r_death", "r_keys", "r_doors", "r_locked_doors", "r_novelty", "r_kills", "r_damage", "r_step"]
        comp_means = {k: float(np.mean([float(x[k]) for x in grp])) for k in comp_keys}
        r_total_mean = float(np.mean([float(x["r_total"]) for x in grp]))
        mode_totals[mode] = {
            "n": len(grp),
            "exits": sum(int(x["exit_reached"]) for x in grp),
            **comp_means,
            "r_total_mean": r_total_mean,
            "r_comp_sum": sum(comp_means.values()),
            "reconcile_diff": abs(r_total_mean - sum(comp_means.values())),
        }
    return {"by_mode_map": summary_rows, "by_mode": mode_totals}


def sample_action(logits: torch.Tensor, mode: str, gen: torch.Generator) -> np.ndarray:
    """Single-pass action selection from raw logits (9,)."""
    if mode == "A_bernoulli":
        probs = torch.sigmoid(logits)
        return torch.bernoulli(probs, generator=gen).to(torch.int8).cpu().numpy()

    if mode == "B_pair_cond":
        act = torch.zeros(9, dtype=torch.int8)
        zero = logits.new_zeros(1)
        for i1, i2 in ((0, 1), (2, 3), (4, 5)):
            cat_logits = torch.cat([zero, logits[i1 : i1 + 1], logits[i2 : i2 + 1]])
            cat_probs = torch.softmax(cat_logits, dim=0)
            choice = int(torch.multinomial(cat_probs, num_samples=1, generator=gen).item())
            if choice == 1:
                act[i1] = 1
            elif choice == 2:
                act[i2] = 1
        # Unchanged Bernoulli(T=1) for ATTACK (6), USE (7), SELECT_NEXT_WEAPON (8)
        other_probs = torch.sigmoid(logits[6:9])
        act[6:9] = torch.bernoulli(other_probs, generator=gen).to(torch.int8)
        return act.cpu().numpy()

    raise ValueError(f"Unknown mode: {mode}")


def run_ablation() -> tuple[list[dict], dict]:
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
    policy.eval()

    heldout_maps = [m for m in json.loads(MANIFEST_PATH.read_text()) if m["split"] == "heldout"]
    env_seeds = [0, 1, 2]
    modes = ["A_bernoulli", "B_pair_cond"]

    rows = []
    for map_idx, m in enumerate(heldout_maps):
        env = make_env(m["wad"], m["map_name"], episode_ticks=m["episode_ticks"], render_buffers=False)
        try:
            for env_seed in env_seeds:
                policy_seed = 5000 + map_idx * 10 + env_seed
                for mode in modes:
                    gen = torch.Generator(device="cpu").manual_seed(policy_seed)
                    obs, _ = env.reset(seed=env_seed)
                    state = policy.init_state(1, "cpu")
                    shaper = ComponentShaper()
                    shaper.reset(env.privileged_state())
                    prev_priv = env.privileged_state()

                    steps = 0
                    conflicts = 0
                    near_wall_steps = 0
                    near_wall_stalls = 0
                    p_fwd_wall = []
                    p_fwd_clear = []
                    act_fwd_wall = []
                    act_fwd_clear = []
                    weapon_presses = 0
                    confirmed_weapon_changes = 0
                    unlocked_doors = 0
                    lats_ms = []
                    invalid_actions = 0

                    prev_weapon = int(round(float(obs["vitals"][S.VITALS_INDEX["selected_weapon"]])))

                    while True:
                        t0 = time.perf_counter()
                        with torch.no_grad():
                            logits, _, state = policy.forward_step(obs_to_tensors(obs, "cpu"), state)
                            logits_1d = logits[0]
                            raw_p_fwd = float(torch.sigmoid(logits_1d[0]).item())
                            action = sample_action(logits_1d, mode, gen)
                        lats_ms.append((time.perf_counter() - t0) * 1000.0)

                        if not env.action_space.contains(action):
                            invalid_actions += 1

                        conflict = int((action[0] and action[1]) or (action[2] and action[3]) or (action[4] and action[5]))
                        conflicts += conflict

                        front_type = S.RAY_HIT_TYPES[int(obs["rays"]["hit_type"][0])]
                        front_dist_u = float(obs["rays"]["distance"][0]) * S.RAY_RANGE
                        is_near_wall = (front_type == "wall" and front_dist_u < 40.0)
                        if front_dist_u < 40.0:
                            p_fwd_wall.append(raw_p_fwd)
                            act_fwd_wall.append(int(action[0]))
                        elif front_dist_u >= 128.0:
                            p_fwd_clear.append(raw_p_fwd)
                            act_fwd_clear.append(int(action[0]))

                        if action[8] == 1:
                            weapon_presses += 1

                        obs_next, _, term, trunc, _ = env.step(action)
                        priv = env.privileged_state()
                        d_rew = shaper.step(priv)
                        if d_rew["r_locked_doors"] > 0:
                            unlocked_doors += 1

                        speed_upt = float(np.hypot(priv["x"] - prev_priv["x"], priv["y"] - prev_priv["y"]) / S.FRAME_SKIP)
                        if is_near_wall:
                            near_wall_steps += 1
                            if speed_upt < 0.5:
                                near_wall_stalls += 1

                        if not (term or trunc):
                            cur_weapon = int(round(float(obs_next["vitals"][S.VITALS_INDEX["selected_weapon"]])))
                            if cur_weapon != prev_weapon:
                                confirmed_weapon_changes += 1
                            prev_weapon = cur_weapon

                        obs = obs_next
                        prev_priv = priv
                        steps += 1
                        if term or trunc:
                            rows.append({
                                "mode": mode,
                                "map": m["name"],
                                "family": m["family"],
                                "env_seed": env_seed,
                                "policy_seed": policy_seed,
                                "episode_ticks": m["episode_ticks"],
                                "steps": steps,
                                "exit_reached": int(priv["exit_reached"]),
                                "died": int(priv["dead"]),
                                "timeout": int(priv["timeout"]),
                                "keys": int(np.sum(priv["keys"])),
                                "doors_opened": len(shaper.opened_doors),
                                "locked_unlocked": unlocked_doors,
                                "kills": int(priv["kills"]),
                                "damage_taken": round(float(priv["damage_taken"]), 2),
                                "cells": len(shaper.visited),
                                "conflicts": conflicts,
                                "near_wall_steps": near_wall_steps,
                                "near_wall_stalls": near_wall_stalls,
                                "p_fwd_wall_sum": round(sum(p_fwd_wall), 4),
                                "p_fwd_wall_n": len(p_fwd_wall),
                                "act_fwd_wall_sum": sum(act_fwd_wall),
                                "p_fwd_clear_sum": round(sum(p_fwd_clear), 4),
                                "p_fwd_clear_n": len(p_fwd_clear),
                                "act_fwd_clear_sum": sum(act_fwd_clear),
                                "weapon_presses": weapon_presses,
                                "confirmed_weapon_changes": confirmed_weapon_changes,
                                "invalid_actions": invalid_actions,
                                "lat_mean_ms": round(float(np.mean(lats_ms)), 3),
                                "lat_p95_ms": round(float(np.percentile(lats_ms, 95)), 3),
                                **{k: round(v, 4) for k, v in shaper.totals.items()},
                                "r_total": round(sum(shaper.totals.values()), 4),
                            })
                            break
        finally:
            env.close()

    csv_path = DIAG_DIR / "ablation_episodes.csv"
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    summary = summarize_ablation(rows)
    return rows, summary


def summarize_ablation(rows: list[dict]) -> dict:
    # Pair by (map, env_seed)
    pairs: dict[tuple[str, int], dict[str, dict]] = defaultdict(dict)
    for r in rows:
        pairs[(r["map"], int(r["env_seed"]))][r["mode"]] = r

    only_a, only_b, both, neither = 0, 0, 0, 0
    for (_, _), d in pairs.items():
        ea, eb = int(d["A_bernoulli"]["exit_reached"]), int(d["B_pair_cond"]["exit_reached"])
        if ea and eb:
            both += 1
        elif ea and not eb:
            only_a += 1
        elif eb and not ea:
            only_b += 1
        else:
            neither += 1

    by_mode = {}
    by_mode_family = defaultdict(dict)
    for mode in ("A_bernoulli", "B_pair_cond"):
        sub = [r for r in rows if r["mode"] == mode]
        tot_steps = sum(r["steps"] for r in sub)
        tot_nw = sum(r["near_wall_steps"] for r in sub)
        tot_nws = sum(r["near_wall_stalls"] for r in sub)
        tot_pfw_n = sum(r["p_fwd_wall_n"] for r in sub)
        tot_pfc_n = sum(r["p_fwd_clear_n"] for r in sub)
        key_eps = [r for r in sub if r["keys"] > 0]
        locked_families = [r for r in sub if r["family"] in ("heldout_key_backtrack", "heldout_l_gauntlet")]
        locked_key_eps = [r for r in locked_families if r["keys"] > 0]

        by_mode[mode] = {
            "episodes": len(sub),
            "exits": sum(r["exit_reached"] for r in sub),
            "exit_rate": sum(r["exit_reached"] for r in sub) / len(sub),
            "died": sum(r["died"] for r in sub),
            "survival_rate": 1.0 - sum(r["died"] for r in sub) / len(sub),
            "timeout": sum(r["timeout"] for r in sub),
            "mean_keys": float(np.mean([r["keys"] for r in sub])),
            "mean_doors": float(np.mean([r["doors_opened"] for r in sub])),
            "mean_locked_unlocked": float(np.mean([r["locked_unlocked"] for r in sub])),
            "key_pickup_episodes": len(key_eps),
            "unlock_after_key_in_locked_maps": f"{sum(1 for r in locked_key_eps if r['locked_unlocked'] > 0)}/{len(locked_key_eps)}",
            "mean_kills": float(np.mean([r["kills"] for r in sub])),
            "mean_damage": float(np.mean([r["damage_taken"] for r in sub])),
            "mean_cells": float(np.mean([r["cells"] for r in sub])),
            "total_steps": tot_steps,
            "conflict_steps": sum(r["conflicts"] for r in sub),
            "conflict_rate": sum(r["conflicts"] for r in sub) / tot_steps,
            "near_wall_stalls": tot_nws,
            "near_wall_steps": tot_nw,
            "near_wall_stall_rate": tot_nws / max(1, tot_nw),
            "raw_p_fwd_near_wall": sum(r["p_fwd_wall_sum"] for r in sub) / max(1, tot_pfw_n),
            "raw_p_fwd_clear": sum(r["p_fwd_clear_sum"] for r in sub) / max(1, tot_pfc_n),
            "eff_act_fwd_near_wall": sum(r["act_fwd_wall_sum"] for r in sub) / max(1, tot_pfw_n),
            "eff_act_fwd_clear": sum(r["act_fwd_clear_sum"] for r in sub) / max(1, tot_pfc_n),
            "weapon_presses": sum(r["weapon_presses"] for r in sub),
            "weapon_press_rate": sum(r["weapon_presses"] for r in sub) / tot_steps,
            "confirmed_weapon_changes": sum(r["confirmed_weapon_changes"] for r in sub),
            "confirmed_weapon_change_rate": sum(r["confirmed_weapon_changes"] for r in sub) / tot_steps,
            "lat_mean_ms": float(np.mean([r["lat_mean_ms"] for r in sub])),
            "lat_p95_ms": float(np.mean([r["lat_p95_ms"] for r in sub])),
            "r_total_mean": float(np.mean([r["r_total"] for r in sub])),
        }

        for fam in sorted({r["family"] for r in sub}):
            fsub = [r for r in sub if r["family"] == fam]
            by_mode_family[fam][mode] = {
                "episodes": len(fsub),
                "exits": sum(r["exit_reached"] for r in fsub),
                "died": sum(r["died"] for r in fsub),
                "keys": sum(r["keys"] for r in fsub),
                "locked_unlocked": sum(r["locked_unlocked"] for r in fsub),
                "kills": sum(r["kills"] for r in fsub),
                "mean_dmg": float(np.mean([r["damage_taken"] for r in fsub])),
                "mean_cells": float(np.mean([r["cells"] for r in fsub])),
            }

    return {
        "paired_outcomes": {"only_A_exited": only_a, "only_B_exited": only_b, "both_exited": both, "neither_exited": neither},
        "by_mode": by_mode,
        "by_family": dict(by_mode_family),
    }


if __name__ == "__main__":
    prev_summary = reconcile_previous_episodes()
    (DIAG_DIR / "prev_reconciled.json").write_text(json.dumps(prev_summary, indent=2))
    print("=== RECONCILED PREVIOUS diagnostics/episodes.csv ===")
    print(json.dumps(prev_summary, indent=2))

    _, ablation_summary = run_ablation()
    (DIAG_DIR / "ablation_summary.json").write_text(json.dumps(ablation_summary, indent=2))
    print("\n=== ZERO-RETRAIN A/B SUMMARY (12 HELD-OUT MAPS x 3 SEEDS = 36 PAIRS) ===")
    print(json.dumps(ablation_summary, indent=2))
