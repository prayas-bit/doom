# ViZDoom Agent Failure Diagnosis Report

## Most likely cause
The checkpoint (`submission/weights/model.pt`, exported from `training/runs/gru_baseline/best.pt` at `122,880` steps) was **undertrained with excessive entropy regularization (`ent_coef = 0.015`) over 9 unconstrained independent `MultiBinary(9)` Bernoulli heads**. Instead of committing to clean directional movement, aiming, and weapon selection, the policy maintains near-maximal entropy on `ATTACK` (`0.679` nats), `USE` (`0.687` nats), `SELECT_NEXT_WEAPON` (`0.670` nats), `MOVE_LEFT` (`0.652` nats), and `TURN_RIGHT` (`0.641` nats). At inference, `submission/agent.py` samples independently from these flat Bernoulli probabilities, pressing mutually opposing movement/turn buttons on **50.39%** of all steps and repeatedly toggling `SELECT_NEXT_WEAPON` onto unarmed fists during combat.

## Evidence
1. **Wiring & checkpoint verified (`diagnostics/resolved_config.json`, `diagnostics/validator_output.txt`)**:
   - `submission/weights/model.pt` (`sha256: fdac2d357ac930651aae694d331d5a27a491212f213bf046bdf2244f6536d3b3`) loads directly with `weights_only=True` (no silent fallback) from `training/runs/gru_baseline/best.pt` (`sha256: d8adae7db4024977a1c22f5e8528a0cc91467911435d059b0e00a81302525bbe`, `step = 122,880`).
   - Training (`_pack_obs` -> `to_torch_obs`) and inference (`obs_to_tensors`) produce **byte-identical tensors** (`train_infer_tensor_parity = true`).
   - Action indices match `doom_env.spaces.BUTTONS`, `FRAME_SKIP = 4` is applied once in `DoomEnv.step`, and recurrent GRU state persists across steps and zeros cleanly on `reset()`.
   - Unmodified `uv run python validate.py` **PASSED** (`Init: 1.4s`, `525 steps` on `two_rooms.wad:MAP01`, `p50: 3.5 ms`, `p99: 8.1 ms`, `Peak RAM: 245 MB`).
2. **Paired mode comparison (`diagnostics/episodes.csv`, 2 maps × 3 paired seeds = 6 episodes/mode)**:
   - **Sampled (`submission/agent.py` mode)**: `2/6` exits (`heldout_backtrack_00` seeds 0 & 2), `4/6` died, `0.50` keys/ep, `0.83` kills/ep, `23.0` cells/ep, `79.5` mean damage taken, `0` invalid actions, `1.80 ms` mean latency.
   - **Greedy (`probs > 0.5`)**: `0/6` exits, `3/6` died, `3/6` timeouts, `0.50` keys/ep, `0.50` kills/ep, `16.8` cells/ep. On all 3 seeds of `heldout_backtrack_00`, greedy play locked into an identical `15`-cell strafe loop (`p_MOVE_FORWARD = 0.4435 < 0.5`, `p_MOVE_RIGHT = 0.8615`, `p_TURN_RIGHT = 0.6314`) until the `600`-step timeout.
   - **Seeded random (local harness)**: `0/6` exits, `3/6` died, `3/6` timeouts, `0.33` keys/ep, `0.83` kills/ep, `18.7` cells/ep.
3. **Trace analysis (`diagnostics/failure_trace.csv`, `sampled`, `train_arena_00`, `env_seed=0`, `policy_seed=1001`, 60 steps)**:
   - **Walls**: Out of `14` steps with a wall `< 40` units ahead, `5` stalled at `speed < 0.5 units/tic` (e.g., steps `13–15` and `40`: `speed = 0.00–0.01 u/tic`) while pressing opposing movement pairs (`MOVE_FORWARD+MOVE_BACKWARD` and `MOVE_LEFT+MOVE_RIGHT`). Across the 60-step trace, **63.3%** (`38/60`) of steps contained conflicting opposing buttons (`50.39%` across all 6 sampled episodes).
   - **Enemies**: `p_ATTACK` hovered around `0.31–0.47` while `p_SELECT_NEXT_WEAPON` stayed at `0.42–0.63`. At steps `7`, `13–19`, and `29–36`, `SELECT_NEXT_WEAPON` swapped the player off the pistol (`ammo = 50`) onto fists (`ammo = 0`) while facing visible enemies, resulting in `33` HP damage (`15 + 18` at steps `34–35`) with `0` kills.
   - **Traps / Off-FOV Damage**: These procedural maps have **no floor or crusher traps**; all HP drops are enemy combat damage. At steps `51–52` (`hp 31 -> 13 -> 10`), `enemy_visible_cnt = 0` because the player was facing a wall (`19.0` units away), but `13` of the `64` 360° rays reported `RAY_ENEMY` — the enemy was directly sensed in the 360° ray scan outside the 90° entity FOV.
4. **PPO & Reward Component Logs (`diagnostics/updates.csv`, `diagnostics/episodes.csv`)**:
   - Mean reward totals across the 6 `sampled` episodes: `r_exit = +1.833`, `r_death = -1.000`, `r_keys = +0.750`, `r_locked_doors = +0.667`, `r_novelty = +1.083`, `r_kills = +0.208`, `r_damage = -0.398`, `r_step = -0.573` (`r_total = +2.570`).
   - Training `approx_kl`, `clip_fraction`, `value_loss`, and per-step `entropy_per_head` were not written to `history.json` and are marked `unavailable` in `diagnostics/updates.csv`. Inference-time per-head entropies (`diagnostics/resolved_config.json`) confirm high residual entropy (`0.357–0.688` nats per head; `5.38` nats total).

## What remains uncertain
- Because `training/ppo.py` did not persist `approx_kl`, `clip_fraction`, or `per_head_entropy` per update, we cannot determine from logs alone whether late-training PPO updates also experienced KL/value spikes between steps `122,880` and `163,840` (when held-out score plateaued from `6.77` to `6.60`).
- With a `0`-minute retraining budget, we cannot verify how much lowering `ent_coef` and masking/refactoring conflicting action pairs improves exits on `train_arena_00` and `heldout_backtrack_00`.

## Best next experiment
With a non-zero retraining budget (~15–20 minutes for a 2-arm equal-step comparison at `163,840` steps), run **one controlled change**: replace the unconstrained `MultiBinary(9)` action parameterization (or reduce `ent_coef` from `0.015` to `0.003` and mask `SELECT_NEXT_WEAPON` when the selected weapon already has ammo > 0 during training/action factorization) while keeping the observation encoder, reward shaper, and `163,840`-step budget fixed, and evaluate on the same 12 held-out maps.

---

## Baseline vs. Candidate Inference Table (0-Minute Retrain Budget)

| Mode / Variant | Maps × Seeds (Episodes) | Exits | Died | Timeouts | Mean Keys | Mean Kills | Conflict Rate | Notes |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **Sampled Baseline (`temp=1.0`)** | 2 × 3 (`6`) | **2 / 6** | 4 | **0** | **0.50** | **0.83** | 50.39% | Preserved (`submission/agent.py`) |
| **Greedy (`probs > 0.5`)** | 2 × 3 (`6`) | 0 / 6 | 3 | 3 | **0.50** | 0.50 | N/A (det.) | Wall-strafing timeout on all 3 held-out seeds |
| **Seeded Random (`p=0.5`)** | 2 × 3 (`6`) | 0 / 6 | 3 | 3 | 0.33 | **0.83** | N/A | Local harness control |
| **Sampled Candidate (`temp=0.5`)** | 2 × 3 (`6`) | **2 / 6** | **3** | 1 | **0.50** | 0.17 | **37.06%** | Lowered conflicts, but suppressed `ATTACK` (`kills: 0.83 -> 0.17`) |

*Decision*: Inference-only temperature sharpening (`temp=0.5`) did **not** consistently improve held-out gameplay (same `2/6` exits, kills collapsed from `0.83` to `0.17`), and greedy thresholding failed completely (`0/6` exits). Per the diagnostic protocol, **the baseline checkpoint and `submission/agent.py` are preserved unchanged**.

---

## Reproduction Commands & Artifacts
```bash
# 1. Verify wiring, run paired greedy/sampled/random comparison, and generate logs/CSVs
OMP_NUM_THREADS=1 uv run python diagnostics/run_diagnostics.py

# 2. Run unmodified official validator
uv run python validate.py | tee diagnostics/validator_output.txt
```

- Report: `diagnostics/report.md`
- Episode table: `diagnostics/episodes.csv`
- 60-step failure trace: `diagnostics/failure_trace.csv`
- Resolved config & wiring: `diagnostics/resolved_config.json`
- Training checkpoint progression: `diagnostics/updates.csv`
- Validator output: `diagnostics/validator_output.txt`
- Shareable bundle (weights, maps, and secrets excluded): `diagnostics_share.zip`
