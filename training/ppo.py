"""Recurrent PPO with GAE, sequence minibatches, episode-boundary masks, and held-out checkpoint selection."""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "submission"))
sys.path.insert(0, str(ROOT))

from model import DoomPolicy, PolicyState
from training.eval import evaluate_policy
from training.vec_env import SubprocVecDoomEnv


def to_torch_obs(obs: dict[str, np.ndarray], device: str) -> dict[str, torch.Tensor]:
    return {
        "rays_dist": torch.as_tensor(obs["rays_dist"], dtype=torch.float32, device=device),
        "rays_type": torch.as_tensor(obs["rays_type"], dtype=torch.int64, device=device),
        "ent_feat": torch.as_tensor(obs["ent_feat"], dtype=torch.float32, device=device),
        "ent_type": torch.as_tensor(obs["ent_type"], dtype=torch.int64, device=device),
        "ent_mask": torch.as_tensor(obs["ent_mask"], dtype=torch.float32, device=device),
        "vitals": torch.as_tensor(obs["vitals"], dtype=torch.float32, device=device),
    }


def compute_gae(
    rewards: torch.Tensor,
    values: torch.Tensor,
    dones: torch.Tensor,
    next_value: torch.Tensor,
    gamma: float = 0.99,
    lam: float = 0.95,
) -> tuple[torch.Tensor, torch.Tensor]:
    """rewards, values, dones: (B, T); next_value: (B,) -> advantages, returns (B, T)."""
    B, T = rewards.shape
    adv = torch.zeros_like(rewards)
    last_gae = torch.zeros(B, device=rewards.device)
    for t in reversed(range(T)):
        next_nonterm = 1.0 - dones[:, t]
        next_v = next_value if t == T - 1 else values[:, t + 1]
        delta = rewards[:, t] + gamma * next_v * next_nonterm - values[:, t]
        last_gae = delta + gamma * lam * next_nonterm * last_gae
        adv[:, t] = last_gae
    return adv, adv + values


def train(args: argparse.Namespace) -> None:
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.torch_threads)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest = json.load(open(args.manifest))
    train_maps = [m for m in manifest if m["split"] == "train"]
    heldout_maps = [m for m in manifest if m["split"] == "heldout"]

    config = {
        "use_memory": args.use_memory,
        "hidden_dim": args.hidden_dim,
        "scene_dim": args.scene_dim,
        "num_slots": args.num_slots,
        "mem_dim": args.mem_dim,
        "seed": args.seed,
        "total_steps": args.total_steps,
        "num_envs": args.num_envs,
        "rollout_len": args.rollout_len,
        "seq_len": args.seq_len,
        "lr": args.lr,
    }

    policy = DoomPolicy(
        hidden_dim=args.hidden_dim,
        scene_dim=args.scene_dim,
        num_slots=args.num_slots,
        mem_dim=args.mem_dim,
        use_memory=args.use_memory,
    ).to(args.device)
    optimizer = torch.optim.Adam(policy.parameters(), lr=args.lr, eps=1e-5)

    start_step = 0
    best_score = -1e9
    history: list[dict] = []

    if args.resume and Path(args.resume).is_file():
        ckpt = torch.load(args.resume, map_location=args.device, weights_only=False)
        policy.load_state_dict(ckpt["model_state"])
        optimizer.load_state_dict(ckpt["optim_state"])
        start_step = int(ckpt["step"])
        best_score = float(ckpt.get("best_score", -1e9))
        history = ckpt.get("history", [])
        print(f"Resumed from {args.resume} at step {start_step} (best_score={best_score:.3f})")

    vec_env = SubprocVecDoomEnv(train_maps, num_envs=args.num_envs, seed=args.seed)
    obs = vec_env.reset()
    state = policy.init_state(args.num_envs, args.device)
    done_prev = np.zeros(args.num_envs, dtype=np.float32)

    steps_per_update = args.num_envs * args.rollout_len
    num_updates = max(1, (args.total_steps - start_step) // steps_per_update)
    global_step = start_step
    recent_eps: list[dict] = []
    t_start = time.perf_counter()

    try:
        for upd in range(1, num_updates + 1):
            policy.eval()
            roll_obs: dict[str, list[torch.Tensor]] = {
                k: [] for k in ("rays_dist", "rays_type", "ent_feat", "ent_type", "ent_mask", "vitals")
            }
            roll_act = []
            roll_logp = []
            roll_val = []
            roll_rew = []
            roll_done_in = []
            roll_done_out = []
            roll_states: list[PolicyState] = []

            chunk_len = args.seq_len
            for t in range(args.rollout_len):
                if t % chunk_len == 0:
                    roll_states.append(state.detach())

                d_in = torch.as_tensor(done_prev, dtype=torch.float32, device=args.device)
                state = state.mask_done(d_in)
                t_obs = to_torch_obs(obs, args.device)

                with torch.no_grad():
                    logits, val, state = policy.forward_step(t_obs, state)
                    dist = torch.distributions.Bernoulli(logits=logits)
                    act = dist.sample()
                    logp = dist.log_prob(act).sum(dim=-1)

                for k in roll_obs:
                    roll_obs[k].append(t_obs[k])
                roll_act.append(act)
                roll_logp.append(logp)
                roll_val.append(val)
                roll_done_in.append(d_in)

                act_np = act.to(torch.int8).cpu().numpy()
                obs, rews, dones, ep_infos = vec_env.step(act_np)
                recent_eps.extend(ep_infos)
                recent_eps = recent_eps[-100:]

                roll_rew.append(torch.as_tensor(rews, dtype=torch.float32, device=args.device))
                roll_done_out.append(torch.as_tensor(dones, dtype=torch.float32, device=args.device))
                done_prev = dones

            # Bootstrap value
            with torch.no_grad():
                d_next = torch.as_tensor(done_prev, dtype=torch.float32, device=args.device)
                boot_state = state.mask_done(d_next)
                _, next_val, _ = policy.forward_step(to_torch_obs(obs, args.device), boot_state)

            # Stack to (B=num_envs, T=rollout_len, ...)
            b_obs = {k: torch.stack(v, dim=1) for k, v in roll_obs.items()}
            b_act = torch.stack(roll_act, dim=1)
            b_logp = torch.stack(roll_logp, dim=1)
            b_val = torch.stack(roll_val, dim=1)
            b_rew = torch.stack(roll_rew, dim=1)
            b_done_in = torch.stack(roll_done_in, dim=1)
            b_done_out = torch.stack(roll_done_out, dim=1)

            adv, ret = compute_gae(b_rew, b_val, b_done_out, next_val)
            adv = (adv - adv.mean()) / (adv.std() + 1e-8)

            # Split into sequences of length chunk_len -> N_seq = num_envs * (rollout_len // chunk_len)
            n_chunks = args.rollout_len // chunk_len
            seq_obs = {k: v.reshape(args.num_envs * n_chunks, chunk_len, *v.shape[2:]) for k, v in b_obs.items()}
            seq_act = b_act.reshape(args.num_envs * n_chunks, chunk_len, -1)
            seq_logp = b_logp.reshape(args.num_envs * n_chunks, chunk_len)
            seq_val = b_val.reshape(args.num_envs * n_chunks, chunk_len)
            seq_adv = adv.reshape(args.num_envs * n_chunks, chunk_len)
            seq_ret = ret.reshape(args.num_envs * n_chunks, chunk_len)
            seq_done = b_done_in.reshape(args.num_envs * n_chunks, chunk_len)

            # Reorder roll_states to match (num_envs * n_chunks)
            # roll_states[c] has shape (num_envs, ...) -> stack over c then transpose (num_envs, n_chunks) -> reshape
            init_h = torch.stack([s.h for s in roll_states], dim=1).reshape(args.num_envs * n_chunks, -1)
            init_mk = torch.stack([s.mem_keys for s in roll_states], dim=1).reshape(args.num_envs * n_chunks, args.num_slots, args.mem_dim)
            init_mv = torch.stack([s.mem_vals for s in roll_states], dim=1).reshape(args.num_envs * n_chunks, args.num_slots, args.mem_dim)

            n_seq = args.num_envs * n_chunks
            mb_size = max(1, n_seq // args.num_minibatches)

            policy.train()
            pg_losses, vf_losses, ent_vals = [], [], []
            for _ in range(args.ppo_epochs):
                perm = torch.randperm(n_seq, device=args.device)
                for start in range(0, n_seq, mb_size):
                    idx = perm[start : start + mb_size]
                    mb_obs = {k: v[idx] for k, v in seq_obs.items()}
                    mb_state = PolicyState(init_h[idx], init_mk[idx], init_mv[idx])

                    logits, val, _ = policy.forward_sequence(mb_obs, seq_done[idx], mb_state)
                    dist = torch.distributions.Bernoulli(logits=logits)
                    new_logp = dist.log_prob(seq_act[idx]).sum(dim=-1)
                    entropy = dist.entropy().sum(dim=-1).mean()

                    ratio = torch.exp(new_logp - seq_logp[idx])
                    surr1 = ratio * seq_adv[idx]
                    surr2 = torch.clamp(ratio, 1.0 - args.clip_eps, 1.0 + args.clip_eps) * seq_adv[idx]
                    pg_loss = -torch.min(surr1, surr2).mean()

                    v_clipped = seq_val[idx] + torch.clamp(val - seq_val[idx], -args.clip_eps, args.clip_eps)
                    vf_loss = 0.5 * torch.max((val - seq_ret[idx]) ** 2, (v_clipped - seq_ret[idx]) ** 2).mean()

                    loss = pg_loss + args.vf_coef * vf_loss - args.ent_coef * entropy
                    optimizer.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(policy.parameters(), 0.5)
                    optimizer.step()

                    pg_losses.append(float(pg_loss.item()))
                    vf_losses.append(float(vf_loss.item()))
                    ent_vals.append(float(entropy.item()))

            global_step += steps_per_update
            elapsed = time.perf_counter() - t_start
            sps = (global_step - start_step) / max(1e-6, elapsed)

            if upd % args.log_every == 0 or upd == num_updates:
                tr_exit = float(np.mean([e["exit_reached"] for e in recent_eps])) if recent_eps else 0.0
                tr_keys = float(np.mean([e["keys"] for e in recent_eps])) if recent_eps else 0.0
                print(
                    f"[step {global_step:7d}/{args.total_steps}] sps={sps:.0f} "
                    f"pg={np.mean(pg_losses):.3f} vf={np.mean(vf_losses):.3f} ent={np.mean(ent_vals):.2f} "
                    f"train_exit={tr_exit:.2%} train_keys={tr_keys:.2f}",
                    flush=True,
                )

            if upd % args.eval_every == 0 or upd == num_updates:
                eval_m = evaluate_policy(policy, heldout_maps, device=args.device, seeds_per_map=2)
                eval_m["step"] = global_step
                history.append(eval_m)
                print(
                    f"  >> HELDOUT @ {global_step}: exit={eval_m['exit_rate']:.2%} "
                    f"surv={eval_m['survival_rate']:.2%} keys={eval_m['mean_keys']:.2f} "
                    f"doors={eval_m['mean_doors']:.2f} cells={eval_m['mean_cells']:.1f} "
                    f"diag_unlock={eval_m['diag_unlock_rate']:.2%} diag_exit={eval_m['diag_exit_rate']:.2%} "
                    f"score={eval_m['selection_score']:.2f}",
                    flush=True,
                )

                ckpt_payload = {
                    "step": global_step,
                    "best_score": max(best_score, eval_m["selection_score"]),
                    "config": config,
                    "model_state": policy.state_dict(),
                    "optim_state": optimizer.state_dict(),
                    "eval_metrics": eval_m,
                    "history": history,
                }
                torch.save(ckpt_payload, out_dir / "last.pt")
                if eval_m["selection_score"] >= best_score:
                    best_score = eval_m["selection_score"]
                    torch.save(ckpt_payload, out_dir / "best.pt")
                    print(f"  >> Saved new best checkpoint (score={best_score:.2f})", flush=True)

                (out_dir / "history.json").write_text(json.dumps(history, indent=2))
    finally:
        vec_env.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default=str(ROOT / "training" / "wads" / "manifest.json"))
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--use-memory", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--total-steps", type=int, default=160000)
    ap.add_argument("--num-envs", type=int, default=8)
    ap.add_argument("--rollout-len", type=int, default=128)
    ap.add_argument("--seq-len", type=int, default=32)
    ap.add_argument("--num-minibatches", type=int, default=4)
    ap.add_argument("--ppo-epochs", type=int, default=4)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--clip-eps", type=float, default=0.2)
    ap.add_argument("--vf-coef", type=float, default=0.5)
    ap.add_argument("--ent-coef", type=float, default=0.015)
    ap.add_argument("--hidden-dim", type=int, default=128)
    ap.add_argument("--scene-dim", type=int, default=128)
    ap.add_argument("--num-slots", type=int, default=16)
    ap.add_argument("--mem-dim", type=int, default=64)
    ap.add_argument("--eval-every", type=int, default=20)
    ap.add_argument("--log-every", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--torch-threads", type=int, default=4)
    ap.add_argument("--resume", default="")
    train(ap.parse_args())
