"""Zero-retraining A/B experiment on the 122,880-decision checkpoint (gru_baseline/best.pt).

Compares:
- A: 9 independent Bernoulli draws at T=1
- B: Categorical [0, l_first, l_second] for opposing movement/turn pairs + unchanged Bernoulli(T=1)
     for ATTACK, USE, SELECT_NEXT_WEAPON, reading button indices from doom_env.spaces.BUTTONS.
"""

from __future__ import annotations

import csv
import hashlib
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
CKPT_122K = ROOT / "training" / "runs" / "gru_baseline" / "best.pt"
MANIFEST_PATH = ROOT / "training" / "wads" / "manifest.json"

# Derive indices dynamically from official wrapper button order
BTN_IDX = {name: i for i, name in enumerate(S.BUTTONS)}
OPPOSING_PAIRS = (
    (BTN_IDX["MOVE_FORWARD"], BTN_IDX["MOVE_BACKWARD"]),
    (BTN_IDX["MOVE_LEFT"], BTN_IDX["MOVE_RIGHT"]),
    (BTN_IDX["TURN_LEFT"], BTN_IDX["TURN_RIGHT"]),
)
OTHER_BTNS = (BTN_IDX["ATTACK"], BTN_IDX["USE"], BTN_IDX["SELECT_NEXT_WEAPON"])


def select_action(logits: torch.Tensor, variant: str, gen: torch.Generator) -> np.ndarray:
    """Single forward-pass conversion from raw logits (9,) -> MultiBinary(9) np.int8."""
    if variant == "A":
        probs = torch.sigmoid(logits)
        return torch.bernoulli(probs, generator=gen).to(torch.int8).cpu().numpy()

    if variant == "B":
        act = torch.zeros(len(S.BUTTONS), dtype=torch.int8)
        zero = logits.new_zeros(1)
        for i1, i2 in OPPOSING_PAIRS:
            cat_logits = torch.cat([zero, logits[i1 : i1 + 1], logits[i2 : i2 + 1]])
            cat_probs = torch.softmax(cat_logits, dim=0)
            choice = int(torch.multinomial(cat_probs, num_samples=1, generator=gen).item())
            if choice == 1:
                act[i1] = 1
            elif choice == 2:
                act[i2] = 1
        for idx in OTHER_BTNS:
            p = torch.sigmoid(logits[idx])
            act[idx] = int(torch.bernoulli(p, generator=gen).item())
        return act.cpu().numpy()

    raise ValueError(f"Unknown variant: {variant}")


def run_unit_tests() -> dict:
    """Verify Step 2 invariants: uniform 1/3 at zero logits, zero opposing directions, joint move+turn+fire."""
    gen = torch.Generator(device="cpu").manual_seed(12345)
    act_space = S.action_space()

    # 1. Zero pair logits give ~1/3 each for [neither, first, second]
    zero_logits = torch.zeros(len(S.BUTTONS))
    counts = {p: [0, 0, 0] for p in OPPOSING_PAIRS}
    n_draws = 9000
    for _ in range(n_draws):
        a = select_action(zero_logits, "B", gen)
        assert act_space.contains(a)
        for p in OPPOSING_PAIRS:
            assert not (a[p[0]] == 1 and a[p[1]] == 1), "Opposing buttons emitted!"
            idx = 1 if a[p[0]] else (2 if a[p[1]] else 0)
            counts[p][idx] += 1
    freqs = {f"{S.BUTTONS[p[0]]}/{S.BUTTONS[p[1]]}": [round(c / n_draws, 4) for c in counts[p]] for p in OPPOSING_PAIRS}
    for k, fs in freqs.items():
        for f in fs:
            assert abs(f - 1.0 / 3.0) < 0.025, f"Non-uniform zero-logit freq for {k}: {fs}"

    # 2. Random extreme logits never emit opposing directions, and allow move + turn + fire together
    r_gen = torch.Generator(device="cpu").manual_seed(999)
    saw_move_turn_fire = False
    for _ in range(500):
        lg = torch.randn(len(S.BUTTONS), generator=r_gen) * 3.0
        a = select_action(lg, "B", gen)
        assert act_space.contains(a)
        for i1, i2 in OPPOSING_PAIRS:
            assert not (a[i1] == 1 and a[i2] == 1)
        if (a[BTN_IDX["MOVE_FORWARD"]] or a[BTN_IDX["MOVE_BACKWARD"]]) and (
            a[BTN_IDX["TURN_LEFT"]] or a[BTN_IDX["TURN_RIGHT"]]
        ) and a[BTN_IDX["ATTACK"]]:
            saw_move_turn_fire = True
    assert saw_move_turn_fire, "Expected moving + turning + firing together to be possible"

    return {
        "zero_logit_pair_freqs_9000_draws": freqs,
        "opposing_conflicts_in_9500_draws": 0,
        "move_turn_fire_together_observed": saw_move_turn_fire,
    }


def evaluate_paired(
    policy: DoomPolicy,
    map_entries: list[dict],
    env_seeds: list[int],
    seed_offset: int,
    out_csv: Path,
    save_trace_path: Path | None = None,
) -> list[dict]:
    rows = []
    saved_trace = None
    policy.eval()

    for map_idx, m in enumerate(map_entries):
        env = make_env(m["wad"], m["map_name"], episode_ticks=m["episode_ticks"], render_buffers=False)
        try:
            for env_seed in env_seeds:
                policy_seed = seed_offset + map_idx * 10 + env_seed
                for variant in ("A", "B"):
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
                    fwd_near_wall = 0
                    near_wall_any_n = 0
                    fwd_clear = 0
                    clear_n = 0
                    weapon_presses = 0
                    unlocked_doors = 0
                    lats_ms = []
                    trace = []

                    while True:
                        t0 = time.perf_counter()
                        with torch.no_grad():
                            logits, _, state = policy.forward_step(obs_to_tensors(obs, "cpu"), state)
                            logits_1d = logits[0]
                            action = select_action(logits_1d, variant, gen)
                        lats_ms.append((time.perf_counter() - t0) * 1000.0)

                        conflict = int(any(action[i1] == 1 and action[i2] == 1 for i1, i2 in OPPOSING_PAIRS))
                        conflicts += conflict

                        front_type = S.RAY_HIT_TYPES[int(obs["rays"]["hit_type"][0])]
                        front_dist_u = float(obs["rays"]["distance"][0]) * S.RAY_RANGE
                        if front_dist_u < 40.0:
                            near_wall_any_n += 1
                            fwd_near_wall += int(action[BTN_IDX["MOVE_FORWARD"]])
                        elif front_dist_u >= 128.0:
                            clear_n += 1
                            fwd_clear += int(action[BTN_IDX["MOVE_FORWARD"]])

                        if action[BTN_IDX["SELECT_NEXT_WEAPON"]] == 1:
                            weapon_presses += 1

                        obs, _, term, trunc, _ = env.step(action)
                        priv = env.privileged_state()
                        d_rew = shaper.step(priv)
                        if d_rew["r_locked_doors"] > 0:
                            unlocked_doors += 1

                        speed_upt = float(np.hypot(priv["x"] - prev_priv["x"], priv["y"] - prev_priv["y"]) / S.FRAME_SKIP)
                        if front_type == "wall" and front_dist_u < 40.0:
                            near_wall_steps += 1
                            if speed_upt < 0.5:
                                near_wall_stalls += 1

                        if save_trace_path is not None and saved_trace is None:
                            act_str = "+".join(S.BUTTONS[i] for i in range(len(S.BUTTONS)) if action[i]) or "NOOP"
                            trace.append({
                                "variant": variant,
                                "map": m["name"],
                                "family": m["family"],
                                "env_seed": env_seed,
                                "policy_seed": policy_seed,
                                "step": steps,
                                "front_ray_type": front_type,
                                "front_ray_dist_u": round(front_dist_u, 1),
                                "speed_upt": round(speed_upt, 2),
                                "hp": round(float(priv["health"]), 1),
                                "kills": int(priv["kills"]),
                                "keys": int(np.sum(priv["keys"])),
                                "conflict": conflict,
                                "action": act_str,
                            })

                        prev_priv = priv
                        steps += 1
                        if term or trunc:
                            if save_trace_path is not None and saved_trace is None and not priv["exit_reached"] and variant == "B" and m["family"] == "heldout_cross_arena":
                                saved_trace = trace[-80:]
                            rows.append({
                                "variant": variant,
                                "map": m["name"],
                                "family": m["family"],
                                "env_seed": env_seed,
                                "policy_seed": policy_seed,
                                "episode_ticks": m["episode_ticks"],
                                "steps": steps,
                                "exit_reached": int(priv["exit_reached"]),
                                "survived": int(not priv["dead"]),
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
                                "fwd_near_wall": fwd_near_wall,
                                "near_wall_any_n": near_wall_any_n,
                                "fwd_clear": fwd_clear,
                                "clear_n": clear_n,
                                "weapon_presses": weapon_presses,
                                "lat_mean_ms": round(float(np.mean(lats_ms)), 3),
                                "lat_p95_ms": round(float(np.percentile(lats_ms, 95)), 3),
                                "r_total": round(sum(shaper.totals.values()), 4),
                            })
                            break
        finally:
            env.close()

    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    if save_trace_path is not None and saved_trace:
        with open(save_trace_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(saved_trace[0].keys()))
            w.writeheader()
            w.writerows(saved_trace)

    return rows


def summarize_csv(csv_path: Path) -> dict:
    rows = list(csv.DictReader(open(csv_path)))
    pairs = defaultdict(dict)
    for r in rows:
        pairs[(r["map"], int(r["env_seed"]))][r["variant"]] = r

    paired_overall = {"A_only": 0, "B_only": 0, "both": 0, "neither": 0}
    paired_by_family = defaultdict(lambda: {"A_only": 0, "B_only": 0, "both": 0, "neither": 0})
    for (mname, _), d in pairs.items():
        fam = d["A"]["family"]
        ea, eb = int(d["A"]["exit_reached"]), int(d["B"]["exit_reached"])
        key = "both" if (ea and eb) else ("A_only" if ea else ("B_only" if eb else "neither"))
        paired_overall[key] += 1
        paired_by_family[fam][key] += 1

    by_var = {}
    by_var_fam = defaultdict(dict)
    for var in ("A", "B"):
        sub = [r for r in rows if r["variant"] == var]
        tot_steps = sum(int(r["steps"]) for r in sub)
        nw_s = sum(int(r["near_wall_stalls"]) for r in sub)
        nw_n = sum(int(r["near_wall_steps"]) for r in sub)
        fw_n = sum(int(r["fwd_near_wall"]) for r in sub)
        nwa_n = sum(int(r["near_wall_any_n"]) for r in sub)
        fc_n = sum(int(r["fwd_clear"]) for r in sub)
        cl_n = sum(int(r["clear_n"]) for r in sub)
        wp_n = sum(int(r["weapon_presses"]) for r in sub)

        locked_sub = [r for r in sub if r["family"] in ("heldout_key_backtrack", "heldout_l_gauntlet") and int(r["keys"]) > 0]
        locked_unlocks = sum(1 for r in locked_sub if int(r["locked_unlocked"]) > 0)

        by_var[var] = {
            "episodes": len(sub),
            "exits": sum(int(r["exit_reached"]) for r in sub),
            "survived": sum(int(r["survived"]) for r in sub),
            "kills": sum(int(r["kills"]) for r in sub),
            "keys": sum(int(r["keys"]) for r in sub),
            "unlocks_after_key_num": locked_unlocks,
            "unlocks_after_key_den": len(locked_sub),
            "total_steps": tot_steps,
            "conflicts": sum(int(r["conflicts"]) for r in sub),
            "near_wall_stalls": nw_s,
            "near_wall_steps": nw_n,
            "near_wall_stall_rate": nw_s / max(1, nw_n),
            "fwd_near_wall_rate": fw_n / max(1, nwa_n),
            "fwd_clear_rate": fc_n / max(1, cl_n),
            "weapon_presses": wp_n,
            "weapon_press_rate": wp_n / max(1, tot_steps),
            "lat_mean_ms": float(np.mean([float(r["lat_mean_ms"]) for r in sub])),
            "lat_p95_ms": float(np.mean([float(r["lat_p95_ms"]) for r in sub])),
        }

        for fam in sorted({r["family"] for r in sub}):
            fsub = [r for r in sub if r["family"] == fam]
            by_var_fam[fam][var] = {
                "episodes": len(fsub),
                "exits": sum(int(r["exit_reached"]) for r in fsub),
                "survived": sum(int(r["survived"]) for r in fsub),
                "kills": sum(int(r["kills"]) for r in fsub),
                "keys": sum(int(r["keys"]) for r in fsub),
                "locked_unlocked": sum(int(r["locked_unlocked"]) for r in fsub),
                "mean_cells": float(np.mean([int(r["cells"]) for r in fsub])),
            }

    return {
        "paired_overall": paired_overall,
        "paired_by_family": dict(paired_by_family),
        "by_variant": by_var,
        "by_variant_family": dict(by_var_fam),
    }


def main() -> None:
    DIAG_DIR.mkdir(parents=True, exist_ok=True)
    test_res = run_unit_tests()
    print("UNIT TESTS:", json.dumps(test_res))

    ckpt = torch.load(CKPT_122K, map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    assert int(ckpt["step"]) == 122880
    policy = DoomPolicy(
        hidden_dim=cfg["hidden_dim"],
        scene_dim=cfg["scene_dim"],
        num_slots=cfg["num_slots"],
        mem_dim=cfg["mem_dim"],
        use_memory=cfg["use_memory"],
    )
    policy.load_state_dict(ckpt["model_state"])

    heldout_maps = [m for m in json.loads(MANIFEST_PATH.read_text()) if m["split"] == "heldout"]
    env_seeds = [0, 1]
    seed_offset = 7000
    out_csv = DIAG_DIR / "opt_episodes.csv"
    trace_csv = DIAG_DIR / "opt_failure_trace.csv"

    evaluate_paired(policy, heldout_maps, env_seeds, seed_offset, out_csv, save_trace_path=trace_csv)
    summary = summarize_csv(out_csv)

    # Fresh confirmation on held-out seeds [2, 3, 4] (36 fresh paired cases / 72 episodes)
    confirm_csv = DIAG_DIR / "opt_confirm_episodes.csv"
    evaluate_paired(policy, heldout_maps, [2, 3, 4], 8000, confirm_csv, save_trace_path=None)
    confirm_summary = summarize_csv(confirm_csv)

    meta = {
        "checkpoint_path": str(CKPT_122K),
        "checkpoint_sha256": hashlib.sha256(CKPT_122K.read_bytes()).hexdigest(),
        "checkpoint_step": int(ckpt["step"]),
        "checkpoint_config": cfg,
        "buttons_order": list(S.BUTTONS),
        "opposing_pairs": [[S.BUTTONS[a], S.BUTTONS[b]] for a, b in OPPOSING_PAIRS],
        "unit_tests": test_res,
        "primary_24pairs": {"env_seeds": env_seeds, "seed_offset": seed_offset, "summary": summary},
        "confirm_36pairs": {"env_seeds": [2, 3, 4], "seed_offset": 8000, "summary": confirm_summary},
    }
    (DIAG_DIR / "opt_config.json").write_text(json.dumps(meta, indent=2))
    print("PRIMARY (24 pairs / 48 eps):", json.dumps(summary, indent=2))
    print("CONFIRM (36 pairs / 72 eps):", json.dumps(confirm_summary, indent=2))


if __name__ == "__main__":
    main()
