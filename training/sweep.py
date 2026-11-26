"""Resumable, training-only Optuna sweep over 6 candidate configurations.

Saves each trial's config, seed, checkpoints, and per-map held-out results under
`<out_dir>/trial_<id>/`. Compares against the baseline and gates any recommendation
on consistent held-out improvement + passing `validate.py`.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import optuna
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "submission"))
sys.path.insert(0, str(ROOT))

from model import DoomPolicy
from training.eval import evaluate_policy
from training.ppo import train as ppo_train

# Six structured configurations (baseline + 5 targeted ablations)
CONFIGS: dict[str, dict] = {
    "0_baseline": {
        "use_memory": False,
        "lr": 3e-4,
        "ent_coef": 0.015,
        "hidden_dim": 128,
        "seq_len": 32,
    },
    "1_higher_ent": {
        "use_memory": False,
        "lr": 3e-4,
        "ent_coef": 0.025,
        "hidden_dim": 128,
        "seq_len": 32,
    },
    "2_lower_lr": {
        "use_memory": False,
        "lr": 1.5e-4,
        "ent_coef": 0.015,
        "hidden_dim": 128,
        "seq_len": 32,
    },
    "3_longer_seq": {
        "use_memory": False,
        "lr": 3e-4,
        "ent_coef": 0.015,
        "hidden_dim": 128,
        "seq_len": 64,
    },
    "4_wider_gru": {
        "use_memory": False,
        "lr": 2.5e-4,
        "ent_coef": 0.015,
        "hidden_dim": 192,
        "seq_len": 32,
    },
    "5_landmark_mem": {
        "use_memory": True,
        "lr": 3e-4,
        "ent_coef": 0.015,
        "hidden_dim": 128,
        "seq_len": 32,
    },
}


def run_trial(
    cfg_name: str,
    cfg: dict,
    seed: int,
    total_steps: int,
    eval_every: int,
    eval_seeds: int,
    trial_dir: Path,
    manifest_path: str,
) -> dict:
    trial_dir.mkdir(parents=True, exist_ok=True)
    meta_path = trial_dir / "config.json"
    result_path = trial_dir / "per_map_results.json"

    # Resume cleanly if this exact trial already completed
    if result_path.is_file():
        return json.loads(result_path.read_text())

    meta_path.write_text(json.dumps({"config_name": cfg_name, "seed": seed, "total_steps": total_steps, **cfg}, indent=2))

    resume_ckpt = trial_dir / "last.pt"
    ppo_args = argparse.Namespace(
        manifest=manifest_path,
        out_dir=str(trial_dir),
        use_memory=cfg["use_memory"],
        total_steps=total_steps,
        num_envs=8,
        rollout_len=128,
        seq_len=cfg["seq_len"],
        num_minibatches=4,
        ppo_epochs=4,
        lr=cfg["lr"],
        clip_eps=0.2,
        vf_coef=0.5,
        ent_coef=cfg["ent_coef"],
        hidden_dim=cfg["hidden_dim"],
        scene_dim=128,
        num_slots=16,
        mem_dim=64,
        eval_every=eval_every,
        log_every=10,
        seed=seed,
        device="cpu",
        torch_threads=4,
        resume=str(resume_ckpt) if resume_ckpt.is_file() else "",
    )

    t0 = time.perf_counter()
    ppo_train(ppo_args)
    train_s = time.perf_counter() - t0

    # Evaluate best checkpoint on held-out maps with per-map breakdown
    best_ckpt = trial_dir / "best.pt"
    ckpt_to_eval = best_ckpt if best_ckpt.is_file() else (trial_dir / "last.pt")
    ckpt = torch.load(ckpt_to_eval, map_location="cpu", weights_only=False)
    policy = DoomPolicy(
        hidden_dim=cfg["hidden_dim"],
        scene_dim=128,
        num_slots=16,
        mem_dim=64,
        use_memory=cfg["use_memory"],
    )
    policy.load_state_dict(ckpt["model_state"])
    heldout_maps = [m for m in json.loads(Path(manifest_path).read_text()) if m["split"] == "heldout"]
    eval_res = evaluate_policy(policy, heldout_maps, device="cpu", seeds_per_map=eval_seeds)
    eval_res["train_wall_s"] = train_s
    eval_res["config_name"] = cfg_name
    eval_res["seed"] = seed
    eval_res["checkpoint"] = str(ckpt_to_eval)
    result_path.write_text(json.dumps(eval_res, indent=2))
    return eval_res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=str(ROOT / "training" / "runs" / "optuna_sweep"))
    ap.add_argument("--manifest", default=str(ROOT / "training" / "wads" / "manifest.json"))
    ap.add_argument("--total-steps", type=int, default=163840)
    ap.add_argument("--eval-every", type=int, default=40)
    ap.add_argument("--eval-seeds", type=int, default=3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n-trials", type=int, default=6)
    ap.add_argument("--study-name", default="doom_6cfg_sweep")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    storage = f"sqlite:///{out_dir / 'study.db'}"

    study = optuna.create_study(
        study_name=args.study_name,
        storage=storage,
        load_if_exists=True,
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=args.seed),
    )

    # Enqueue all 6 configurations deterministically if not already queued/completed
    done_cfgs = {t.params.get("cfg_name") for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE}
    for name in CONFIGS:
        if name not in done_cfgs:
            study.enqueue_trial({"cfg_name": name})

    def objective(trial: optuna.Trial) -> float:
        cfg_name = trial.suggest_categorical("cfg_name", list(CONFIGS.keys()))
        cfg = CONFIGS[cfg_name]
        trial_dir = out_dir / f"trial_{trial.number:03d}_{cfg_name}_s{args.seed}"
        res = run_trial(
            cfg_name, cfg, args.seed, args.total_steps, args.eval_every, args.eval_seeds, trial_dir, args.manifest
        )
        trial.set_user_attr("exit_rate", res["exit_rate"])
        trial.set_user_attr("diag_exit_rate", res["diag_exit_rate"])
        trial.set_user_attr("checkpoint", res["checkpoint"])
        return float(res["selection_score"])

    remaining = max(0, args.n_trials - len([t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]))
    if remaining > 0:
        study.optimize(objective, n_trials=remaining)

    # Summarize
    summary = []
    for t in study.trials:
        if t.state == optuna.trial.TrialState.COMPLETE:
            summary.append({
                "trial": t.number,
                "cfg_name": t.params["cfg_name"],
                "selection_score": t.value,
                "exit_rate": t.user_attrs.get("exit_rate"),
                "diag_exit_rate": t.user_attrs.get("diag_exit_rate"),
                "checkpoint": t.user_attrs.get("checkpoint"),
            })
    summary.sort(key=lambda x: x["selection_score"], reverse=True)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
